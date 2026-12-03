#include "ops/ExecutionPlans.hpp"

#include <algorithm>
#include <cstdlib>
#include <set>
#include <string>
#include <tuple>
#include <stdexcept>

namespace splash::ops {
namespace {

constexpr uint32_t kMaximumLanes = SPLASH_MAXIMUM_BATCH_WIDTH;
constexpr uint32_t kDecodeRows = SPLASH_TARGET_VERIFY_ROWS;
static_assert(kMaximumLanes == 4);

template <typename Workspace, size_t N>
void include(Workspace &bound, const Workspace &required,
             const std::array<uint64_t Workspace::*, N> &fields,
             uint32_t lanes = 1) {
  for (auto field : fields) {
    const uint64_t bytes = required.*field;
    bound.*field = std::max(bound.*field,
                           bytes / lanes + uint64_t{bytes % lanes != 0});
  }
}

} // namespace

ExecutionPlans::ExecutionPlans(const DeviceCapabilities &device)
    : linear_(device), calibration_(Inkling2AttentionCalibration::of(device)),
      family_(gpuFamilyClass(device.appleGpuFamily)),
      gpuCores_(plannedGpuCores(device)),
      cpuBf16Experts_([] {
        const char *value = std::getenv("SPLASH_CPU_BF16_EXPERTS");
        return value && cpuBf16ExpertsEnabled(value);
      }()) {}

PrefillAttentionPlan ExecutionPlans::prefillAttention(
    uint32_t rows, uint32_t queryHeads, kv::Layout layout, AttentionVariant variant) const {
  return PagedAttention::prefillPlan(rows, queryHeads, layout, variant);
}

VerifyAttentionPlan ExecutionPlans::verifyAttention(
    uint32_t lanes, uint32_t queryHeads, kv::Layout layout,
    std::span<const uint32_t> historyTokens, AttentionVariant variant) const {
  return PagedAttention::verifyPlan(lanes, queryHeads, layout, historyTokens, variant);
}

DraftAttentionPlan ExecutionPlans::draftAttention(DraftAttentionShape shape,
                                                 uint32_t lanes) const {
  return DraftAttention::plan(shape, lanes);
}

// The expert tiles and their rows, and the router's tile. Apple9 decodes on
// the register tile, which keeps the decode numerics of its dense projections,
// while GPUs of 10 cores or fewer stage decode in every format; prefill runs
// the staged 32-row tiles on every family, which stream an expert's weights
// once for up to 32 of its rows (16% faster than the register tile on the 35B's
// Q4_K/Q5_K experts and a 40-core M3 Max).
MoeConfig ExecutionPlans::moeConfig(MoeShape shape, uint32_t rows, MoePhase phase) const {
  MoeConfig config;
  config.ggufTile = phase == MoePhase::Prefill ? MoeGgufTile::Staged : moeGgufTile(family_, gpuCores_, shape);
  config.expertTile =
      phase == MoePhase::Prefill ? moeGgufPrefillTile(shape, rows, config.ggufTile) : MoeExpertTile::M8;
  config.ggufRouterTile = linear_.ggufFloatTile(rows, shape.experts, shape.routerFormat);
  config.cpuBf16Experts = cpuBf16Experts_;
  return config;
}

MoePlan ExecutionPlans::moePrefill(MoeShape shape, uint32_t rows) const {
  return MoE::prefillPlan(shape, rows, moeConfig(shape, rows, MoePhase::Prefill));
}

std::vector<uint32_t> ExecutionPlans::prefillRowClasses(
    std::optional<MoeShape> moe, std::span<const RelativeAttentionVariant> relative,
    kv::Layout layout, std::span<const std::pair<uint32_t, uint32_t>> floatSegments) const {
  auto relativeKernels = [&](uint32_t rows) {
    std::set<std::string> kernels;
    if (relative.empty()) return kernels;
    const uint32_t pages = (rows + kv::kPageTokens - 1) / kv::kPageTokens;
    const std::array sequence{Inkling2ChunkedPrefillParams(
        PagedAttention::chunkParams(0, rows, pages * kv::kPageTokens, pages))};
    for (const auto &variant : relative) {
      const auto plan = RelativeAttention::plan(sequence, layout, calibration_,
          linear_.int8Activations(), RelativeAttention::sequenceWorkspace(layout), variant);
      for (const auto &dispatch : plan.dispatches()) {
        if (plan.direct(dispatch)) kernels.insert(plan.directPipeline());
        else {
          kernels.insert(plan.splitPipeline());
          kernels.insert(plan.reducePipeline());
        }
      }
    }
    return kernels;
  };
  std::set<std::string> warmed = relativeKernels(SPLASH_PREFILL_TOKEN_BUDGET);
  std::vector<uint32_t> first;
  std::tuple<LinearTile, uint32_t, MoeExpertTile, FloatTile> last{};
  for (uint32_t rows = 1; rows <= SPLASH_PREFILL_TOKEN_BUDGET; ++rows) {
    const auto linear = linear_.plan(LinearWorkload{{GGUF_TILE_COLUMNS, GGUF_TILE_COLUMNS}, rows,
                                                    LinearPhase::Prefill, LinearEpilogue::None});
    const auto tile = linear.configuration().tile;
    const auto config = moe ? moeConfig(*moe, rows, MoePhase::Prefill) : MoeConfig{};
    const auto key = std::tuple{tile, tile == LinearTile::GgufPrefill ? 0u : linear.storageRows(),
                                config.expertTile, config.ggufRouterTile};
    const auto kernels = relativeKernels(rows);
    const bool floatTransition = rows > 1 && std::ranges::any_of(floatSegments, [&](const auto &segment) {
      const auto [outputSize, formatId] = segment;
      return linear_.ggufFloatTile(rows, outputSize, formatId) !=
             linear_.ggufFloatTile(rows - 1, outputSize, formatId);
    });
    if (first.empty() || key != last || floatTransition ||
        !std::includes(warmed.begin(), warmed.end(), kernels.begin(), kernels.end())) {
      first.push_back(rows);
      warmed.insert(kernels.begin(), kernels.end());
    }
    last = key;
  }
  if (!first.empty() && first.back() == SPLASH_PREFILL_TOKEN_BUDGET) first.pop_back();
  return first;
}

MoePlan ExecutionPlans::moeDecode(MoeShape shape, uint32_t lanes) const {
  // Validate before multiplying an untrusted width into the plan's rows.
  if (!lanes || lanes > kMaximumLanes)
    throw std::invalid_argument("invalid MoE decode width");
  return MoE::decodePlan(shape, lanes, moeConfig(shape, lanes * kDecodeRows, MoePhase::Decode));
}

AttentionWorkspace ExecutionPlans::prefillAttentionWorkspace(
    uint32_t maximumRows, uint32_t queryHeads, kv::Layout layout) const {
  return PagedAttention::prefillWorkspace(maximumRows, queryHeads, layout);
}

// The verify bound is linear in the lanes: one lane's is every width's share.
AttentionWorkspace ExecutionPlans::verifyAttentionWorkspacePerLane(
    uint32_t queryHeads, kv::Layout layout) const {
  return PagedAttention::verifyWorkspace(1, queryHeads, layout);
}

// The draft workspace is linear in the lanes: one lane's is every width's
// share.
DraftAttentionWorkspace ExecutionPlans::draftAttentionWorkspacePerLane(
    DraftAttentionShape shape) const {
  return DraftAttention::plan(shape, 1).workspace();
}

MoeWorkspace ExecutionPlans::moePrefillWorkspace(MoeShape shape,
                                               uint32_t maximumRows) const {
  // Validate the bound before iterating; every row is included even if a
  // future grouped layout's largest field is not monotone in row count.
  auto bound = moePrefill(shape, maximumRows).workspace();
  for (uint32_t rows = 1; rows <= maximumRows; ++rows)
    include(bound, moePrefill(shape, rows).workspace(), kMoeWorkspaceFields);
  return bound;
}

MoeWorkspace ExecutionPlans::moeDecodeWorkspacePerLane(MoeShape shape) const {
  MoeWorkspace bound;
  for (uint32_t lanes = 1; lanes <= kMaximumLanes; ++lanes)
    include(bound, moeDecode(shape, lanes).workspace(), kMoeWorkspaceFields, lanes);
  return bound;
}

uint64_t ExecutionPlans::gateUpWorkspace(ProjectionShape shape) const {
  uint64_t bound = 0;
  for (uint32_t lanes = 1; lanes <= kMaximumLanes; ++lanes) {
    const LinearWorkload workload{{shape.outputSize, shape.inputSize}, lanes * kDecodeRows,
                                  LinearPhase::Decode, LinearEpilogue::GateUp};
    bound = std::max(bound, linear_.plan(workload).gateScratchBytes());
  }
  return bound;
}

} // namespace splash::ops
