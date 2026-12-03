#include "model/QwenTarget.hpp"

#include "ops/LogitFinish.hpp"

#include "model/Qwen3_6Moe.hpp"
#include "model/Qwen3_8.hpp"
#include "model/WeightStore.hpp"
#include "ops/AneFfn.hpp"
#include "ops/AneProjection.hpp"
#include "ops/RowCopy.hpp"
#include "ops/Embedding.hpp"
#include "ops/Normalization.hpp"
#include "ops/PageStorage.hpp"
#include "ops/RowCopy.hpp"

#include <algorithm>
#include <optional>
#include <stdexcept>
#include <utility>
#include <variant>

namespace splash::model {
namespace {

// The rows a decode step verifies of each of its lanes.
constexpr uint32_t kVerifyRows = ExecutionLimits::targetVerifyRows;

// Whether the register tile takes every routed and shared expert weight of a
// MoE block (ops::MoeShape::registerFormats).
bool registerTakes(const ops::BlockMoeWeights &block) {
  for (const ops::BlockExpertProjection *projection : {&block.gate, &block.up, &block.down})
    for (const ops::QuantizedSegment *s : {&projection->routed, &projection->shared})
      if (!s->isFloat() && !quant_register_tensor(s->formatId, s->inputSize)) return false;
  return true;
}

// A prefill sequence binds every GDN layer's state cells, in and out, and so
// does each state it captures; with auxiliary state, its cells too.
void requirePrefillStates(const QwenTargetGeometry &geometry, const QwenTargetPrefillSequence &sequence) {
  const auto everyLayer = [&](std::span<const metal::MetalBuffer> views) {
    return views.size() == geometry.stateLayout.layers;
  };
  const bool auxiliary = geometry.stateLayout.auxiliaryBytes != 0;
  if (!everyLayer(sequence.convolutionIn) || !everyLayer(sequence.convolutionOut) ||
      !everyLayer(sequence.recurrentIn) || !everyLayer(sequence.recurrentOut) ||
      (auxiliary && (!sequence.auxiliaryIn || !sequence.auxiliaryOut)) ||
      !std::ranges::all_of(sequence.stateCaptures, [&](const QwenTargetStateCapture &capture) {
        return everyLayer(capture.convolution) && everyLayer(capture.recurrent) && (capture.auxiliary || !auxiliary);
      }))
    throw std::invalid_argument("Qwen prefill state layer mismatch");
}

} // namespace

void QwenTargetGeometry::include(const ops::Projection &projection) {
  decodeProjections.push_back(projection.shape());
  for (const ops::QuantizedSegment &segment : projection.blocks().segments)
    if (segment.isFloat()) prefillFloatSegments.emplace_back(segment.outputSize, segment.formatId);
}

void QwenTargetGeometry::finish(std::span<const ops::BlockMoeWeights *const> moeBlocks,
                                const ops::Projection &logits) {
  // The format of most routed expert weights, GGUF_FMT_COUNT for none, and
  // of most routers, F32 for none (counted one past the GGUF formats).
  std::array<uint64_t, GGUF_FMT_COUNT> weights{};
  std::array<uint32_t, GGUF_FMT_COUNT + 1> routers{};
  moeRegisterFormats = true;
  moeRotationBlock = 0;
  for (const ops::BlockMoeWeights *block : moeBlocks) {
    moeRegisterFormats &= registerTakes(*block);
    if (block->rotation) {
      if (moeRotationBlock && moeRotationBlock != block->rotation.block)
        throw WeightStoreError("a target's MoE blocks take different rotation blocks");
      moeRotationBlock = block->rotation.block;
    }
    for (const ops::BlockExpertProjection *projection : {&block->gate, &block->up, &block->down})
      if (!projection->routed.isFloat())
        weights[projection->routed.formatId] += uint64_t{projection->routed.outputSize} * projection->routed.inputSize;
    ++routers[std::min<uint32_t>(block->router.formatId, GGUF_FMT_COUNT)];
  }
  const auto most = std::max_element(weights.begin(), weights.end());
  moeExpertFormat = *most ? uint32_t(most - weights.begin()) : GGUF_FMT_COUNT;
  const auto router = std::max_element(routers.begin(), routers.end());
  moeRouterFormat = *router && router < routers.end() - 1 ? uint32_t(router - routers.begin())
                                                          : ops::QuantizedSegment::kFloat32;
  prefillProjections = decodeProjections;
  std::sort(prefillFloatSegments.begin(), prefillFloatSegments.end());
  prefillFloatSegments.erase(std::unique(prefillFloatSegments.begin(), prefillFloatSegments.end()),
                             prefillFloatSegments.end());
  decodeProjections.push_back(logits.shape());
  for (auto *shapes : {&prefillProjections, &decodeProjections, &gateUpProjections}) {
    std::sort(shapes->begin(), shapes->end());
    shapes->erase(std::unique(shapes->begin(), shapes->end()), shapes->end());
  }
}

const ops::BlockMoeWeights *qwenMoeBlock(const Qwen3_8LayerWeights &) noexcept { return nullptr; }

void includeDenseFfn(QwenTargetGeometry &geometry, ops::SwiGluProjections ffn) {
  const ops::ProjectionShape gate = ffn.gate->shape(), up = ffn.up->shape();
  if (gate.outputSize != up.outputSize || gate.inputSize != up.inputSize || gate.rotated != up.rotated)
    throw WeightStoreError("fused gate/up projections must have matching shapes");
  geometry.include(*ffn.gate);
  geometry.include(*ffn.up);
  geometry.include(*ffn.down);
  geometry.gateUpProjections.push_back(up);
}

void includeFamilyProjections(QwenTargetGeometry &geometry, const Qwen3_8Weights &weights) {
  for (const Qwen3_8LayerWeights &layer : weights.layers)
    includeDenseFfn(geometry, {&layer.gateProjection, &layer.upProjection, &layer.downProjection});
}
void includeFamilyProjections(QwenTargetGeometry &, const Qwen3_6MoeWeights &) {}

QwenTarget::QwenTarget(const QwenTargetWeightsBase &weights, const QwenTargetGeometry &geometry,
                       metal::MetalBackend &backend, const ops::ExecutionPlans &operators)
    : weightsBase_(weights), geometry_(geometry), backend_(backend), operators_(operators) {
  if (!geometry_.valid()) throw std::invalid_argument("Qwen target weights do not match execution geometry");
}

void QwenTarget::requireSharedAttention() const {
  if (!ops::PagedAttention::compiles(geometry_.attentionQueryHeads, geometry_.kvLayout, geometry_.attentionGate,
                                     geometry_.rotaryPairs))
    throw std::invalid_argument("no attention kernel for the target's output gate and RoPE");
}

QwenTarget::~QwenTarget() = default;

QwenTargetScratchBytes QwenTarget::allocatedScratchBytes() const noexcept { return {}; }

const ops::Projection &QwenTarget::vocabularyProjection() const noexcept {
  return weightsBase_.logitsProjection;
}

uint32_t QwenTarget::decodeStorageLanes(uint32_t lanes) const {
  const uint32_t rows = lanes * kVerifyRows;
  uint32_t storageRows = rows;
  for (const auto &shape : geometry_.decodeProjections)
    storageRows = std::max(storageRows, operators_.linear().decodeStorageRows(rows, shape));
  // Weight plans can select the staged 16/32-row decode tile based on the
  // loaded segment formats, which ProjectionShape alone cannot identify.
  // Reserve that tile's rows for every lane count; otherwise a three-lane
  // batch stores 24 rows while an MXFP8/staged projection reads its 32-row
  // tile. The padding rows are never selected or committed.
  storageRows = std::max(storageRows, (rows + 15u) / 16u * 16u);
  return (storageRows + kVerifyRows - 1) / kVerifyRows;
}

void QwenTarget::prepareVerifyLane(uint32_t, uint64_t, const QwenTargetRequest &) {}

std::vector<uint32_t> QwenTarget::verifyTableRows(uint32_t) const { return {}; }

void QwenTarget::addVerifyInput(metal::CommandGraph &graph, metal::MetalBuffer draftInput,
                                metal::MetalBuffer proposals, metal::MetalBuffer verifyInput,
                                uint32_t lanes) const {
  ops::Embedding::addVerifyInput(graph, std::move(draftInput), std::move(proposals), std::move(verifyInput),
                                 geometry_.vocabularySize, lanes);
}

void QwenTarget::addEmbedding(metal::CommandGraph &graph,
                              metal::MetalBuffer tokens,
                              metal::MetalBuffer hidden,
                              uint32_t rows) const {
  ops::Embedding::add(graph, std::move(tokens), weightsBase_.tokenEmbedding, std::move(hidden),
                      rows);
}

void QwenTarget::addStateCommit(metal::CommandGraph &, QwenTargetCommitBuffers buffers, uint32_t lanes) const {
  if (!lanes || lanes > ExecutionLimits::maximumBatchWidth)
    throw std::invalid_argument("invalid Qwen state commit batch");
  if (geometry_.stateLayout.auxiliaryBytes)
    for (uint32_t lane = 0; lane < lanes; ++lane)
      if (!buffers.auxiliaryIn[lane] || !buffers.auxiliaryOut[lane])
        throw std::invalid_argument("Qwen state commit lane without its auxiliary state");
}

void QwenTarget::requireLayers(size_t layers, size_t attentionLayers) const {
  if (layers != geometry_.layers || attentionLayers != geometry_.kvLayout.attentionLayers)
    throw std::invalid_argument("Qwen target weights do not match execution geometry");
}

void QwenTarget::requireLayerPartition(uint32_t gdnLayers, uint32_t attentionLayers) const {
  if (gdnLayers != geometry_.stateLayout.layers || attentionLayers != geometry_.kvLayout.attentionLayers)
    throw std::logic_error("Qwen target layer partition mismatch");
}

void QwenTarget::requirePrefill(std::span<const QwenTargetPrefillChunk> chunks, const kv::PageStorage &kv,
                                QwenPrefillLayers layers, const ops::AneFfn *aneFfn,
                                const ops::AneProjection *aneMixerQkv,
                                const ops::AneProjection *aneMixerGdn,
                                const ops::AneProjection *aneMixerOut) const {
  // The Neural Engine splits a dense target's commands, which are one chunk
  // and run whole.
  const bool whole = !layers.first && layers.end == geometry_.layers;
  if (chunks.empty() || kv.layers().size() != geometry_.kvLayout.attentionLayers ||
      ((aneFfn || aneMixerQkv || aneMixerGdn || aneMixerOut) && (chunks.size() > 1 || !whole)) ||
      layers.first >= layers.end || layers.end > geometry_.layers)
    throw std::invalid_argument("invalid Qwen prefill");
}

QwenTarget::PrefillStep QwenTarget::prefillStep(metal::CommandGraph &graph, const QwenTargetPrefillChunk &chunk,
                                                const kv::PageStorage &kv, SpilledKvReads &spilled,
                                                ops::AneFfn *aneFfn, ops::AneProjection *aneMixerQkv,
                                                ops::AneProjection *aneMixerGdn, ops::AneProjection *aneMixerOut) const {
  if (chunk.sequences.empty() || chunk.sequences.size() > ExecutionLimits::maximumBatchWidth || !chunk.rows ||
      chunk.rows > ExecutionLimits::prefillTokenBudget)
    throw std::invalid_argument("invalid Qwen prefill chunk");
  PrefillStep step{graph, chunk.buffers, chunk.sequences, chunk.rows, kv.layers(), spilled};
  step.decode = chunk.decode;
  for (uint32_t index = 0; index < chunk.sequences.size(); ++index) {
    const QwenTargetPrefillSequence &sequence = chunk.sequences[index];
    step.chunks[index] = sequence.chunk;
    step.pageTables[index] = sequence.pageTable;
    requirePrefillStates(geometry_, sequence);
  }
  if (geometry_.ffnKind == QwenFfnKind::SparseMoe) step.moe = operators_.moePrefill(geometry_.moeShape(), chunk.rows);
  if (aneFfn && aneFfn->splits(chunk.rows)) step.aneFfn = aneFfn;
  if (aneMixerQkv && aneMixerQkv->splits(chunk.rows)) step.aneMixerQkv = aneMixerQkv;
  if (aneMixerGdn && aneMixerGdn->splits(chunk.rows)) step.aneMixerGdn = aneMixerGdn;
  if (aneMixerOut && aneMixerOut->splits(chunk.rows)) step.aneMixerOut = aneMixerOut;
  return step;
}

void QwenTarget::planAttention(PrefillStep &step) const {
  const uint32_t window = geometry_.kvLayout.windowTokens;
  for (const QwenTargetPrefillSequence &sequence : step.sequences) {
    step.attention.push_back(
        operators_.prefillAttention(sequence.rows, geometry_.attentionQueryHeads, geometry_.kvLayout));
    if (window)
      step.windowedAttention.push_back(operators_.prefillAttention(
          sequence.rows, geometry_.attentionQueryHeads, geometry_.kvLayout, {.windowTokens = window}));
  }
}

QwenTarget::VerifyStep QwenTarget::verifyStep(metal::CommandGraph &graph, const QwenTargetVerifyBuffers &buffers,
                                              const kv::PageStorage &kv, SpilledKvReads &spilled,
                                              std::span<const kv::ChunkedPrefillParams> chunks,
                                              uint32_t lanes) const {
  const std::span<const SplashKvLayer> kvLayers = kv.layers();
  if (!lanes || lanes > ExecutionLimits::maximumBatchWidth || chunks.size() != lanes ||
      kvLayers.size() != geometry_.kvLayout.attentionLayers ||
      buffers.chunkKeys.size() != geometry_.kvLayout.attentionLayers ||
      buffers.chunkValues.size() != geometry_.kvLayout.attentionLayers) {
    throw std::invalid_argument("invalid Qwen verify batch");
  }
  std::array<uint32_t, ExecutionLimits::maximumBatchWidth> histories{};
  for (uint32_t lane = 0; lane < lanes; ++lane) {
    if (geometry_.stateLayout.auxiliaryBytes && !buffers.auxiliary[lane])
      throw std::invalid_argument("Qwen verify lane without its auxiliary state");
    histories[lane] = chunks[lane].committed_tokens;
  }
  VerifyStep step{graph, buffers, kvLayers, spilled, chunks, lanes, lanes * kVerifyRows,
                  operators_.verifyAttention(lanes, geometry_.attentionQueryHeads, geometry_.kvLayout,
                                             std::span(histories).first(lanes))};
  if (const uint32_t window = geometry_.kvLayout.windowTokens)
    step.windowedAttention.emplace(operators_.verifyAttention(lanes, geometry_.attentionQueryHeads,
                                                              geometry_.kvLayout, std::span(histories).first(lanes),
                                                              {.windowTokens = window}));
  if (geometry_.ffnKind == QwenFfnKind::SparseMoe) step.moe = operators_.moeDecode(geometry_.moeShape(), lanes);
  return step;
}

namespace {

// A mixer's output projection of a prefill step's `hidden` rows.
void addPrefillOutput(const ops::Linear &linear, metal::CommandGraph &graph, metal::MetalBuffer hidden,
                      const ops::Projection &projection, uint32_t rows, ops::LinearScratch scratch,
                      metal::MetalBuffer output, metal::MetalBuffer residual,
                      ops::AneProjection *aneMixerOut = nullptr, uint32_t mixerIndex = 0) {
  if (residual) {
    if (aneMixerOut && aneMixerOut->splits(rows)) {
      // The GPU part reads its own handles: add() takes its copies by value.
      const uint32_t gpuRows = aneMixerOut->gpuRows(rows);
      const metal::MetalBuffer input = hidden, gpuOutput = output, gpuResidual = residual;
      aneMixerOut->add(graph, mixerIndex, hidden, output, rows, [&] {
        linear.addPrefillResidual(graph, input, projection, gpuResidual, gpuOutput, gpuRows, scratch);
      }, residual);
      return;
    }
    linear.addPrefillResidual(graph, std::move(hidden), projection, std::move(residual), std::move(output), rows,
                              scratch);
    return;
  }
  linear.addPrefill(graph, std::move(hidden), projection, std::move(output), rows, scratch);
}

} // namespace

void QwenTarget::addPrefillMixer(PrefillStep &step, const QwenGdnWeights &mixer, BlockOutput output) const {
  const QwenTargetPrefillBuffers &b = step.buffers;
  const uint32_t layer = step.gdnLayer++;
  if (step.aneMixerGdn && step.aneMixerGdn->splits(step.rows)) {
    ops::AneProjection &split = *step.aneMixerGdn;
    const uint32_t gpuRows = split.gpuRows(step.rows), aneRows = step.rows - gpuRows;
    // The split's ANE columns are the leading quantized segments; a float
    // tail (GDN's 96 alpha/beta rows) is the GPU's, for the ANE's rows too.
    ops::BlockWeights tailBlocks;
    uint32_t tailColumns = 0;
    bool tail = false;
    for (const ops::QuantizedSegment &segment : mixer.inputProjection.blocks().segments) {
      if (!tail) {
        if (!segment.isFloat()) continue;
        tail = true;
      }
      ops::QuantizedSegment block = segment;
      block.columnOffset = tailColumns;
      tailBlocks.segments.push_back(block);
      tailColumns += segment.outputSize;
    }
    // The linear tile needs whole 64-row matrices: 96 float alpha/beta rows
    // pad to 128, of which the copy takes the 96.
    const uint32_t tailStride = (tailColumns + 63) / 64 * 64;
    const ops::Projection tailProjection(tailStride, geometry_.hiddenSize, std::move(tailBlocks));
    split.add(step.graph, layer, b.normalized, b.gdnPacked, step.rows, [&] {
      operators_.linear().addPrefill(step.graph, b.normalized, mixer.inputProjection, b.gdnPacked, gpuRows,
                                     b.linearScratch);
      if (tailColumns) {
        const metal::MetalBuffer input =
            backend_.view(b.normalized, uint64_t{gpuRows} * geometry_.hiddenSize * sizeof(uint16_t),
                          uint64_t{aneRows} * geometry_.hiddenSize * sizeof(uint16_t));
        operators_.linear().addPrefill(step.graph, input, tailProjection, split.tail(), aneRows, b.linearScratch);
        ops::RowCopy::add(step.graph, split.tail(), {0, tailStride, 0}, b.gdnPacked,
                          {gpuRows, geometry_.packedGdnWidth, split.columns()}, aneRows, tailColumns);
      }
    });
  } else {
    operators_.linear().addPrefill(step.graph, b.normalized, mixer.inputProjection, b.gdnPacked, step.rows,
                                   b.linearScratch);
  }
  for (const QwenTargetPrefillSequence &sequence : step.sequences) {
    const auto u16 = [&](const metal::MetalBuffer &buffer, uint32_t width) {
      return rowsOf<uint16_t>(buffer, sequence.rowBegin, sequence.rows, width);
    };
    const auto f32 = [&](const metal::MetalBuffer &buffer, uint32_t width) {
      return rowsOf<float>(buffer, sequence.rowBegin, sequence.rows, width);
    };
    std::vector<ops::GdnPrefillCapture> captures;
    captures.reserve(sequence.stateCaptures.size());
    for (const QwenTargetStateCapture &capture : sequence.stateCaptures)
      captures.push_back({capture.row, capture.convolution[layer], capture.recurrent[layer]});
    ops::GDN::addPrefill(
        step.graph, backend_,
        {u16(b.gdnPacked, geometry_.packedGdnWidth), mixer.convolutionWeights, sequence.convolutionIn[layer],
         sequence.convolutionOut[layer], u16(b.gdnQueries, geometry_.gdnKeyWidth()),
         u16(b.gdnKeys, geometry_.gdnKeyWidth()), u16(b.gdnValues, geometry_.attentionWidth), mixer.decay,
         mixer.timeBias, f32(b.gdnDecay, geometry_.gdnValueHeads), u16(b.gdnBeta, geometry_.gdnValueHeads),
         sequence.recurrentIn[layer], sequence.recurrentOut[layer], u16(b.recurrent, geometry_.attentionWidth),
         mixer.mixerNorm, u16(b.gdnHidden, geometry_.attentionWidth)},
        geometry_.gdnShape(), sequence.rows, geometry_.stateLayout.format, mixer.outputHeadOrder, captures);
  }
  addPrefillOutput(operators_.linear(), step.graph, b.gdnHidden, mixer.outputProjection, step.rows, b.linearScratch,
                   std::move(output.rows), std::move(output.residual), step.aneMixerOut, step.mixerIndex++);
}

// A sequence with blocks attends through the lists of its tiles of rows,
// and one whose history holds Index pages attends staging, which the step's
// reads of spilled K/V fill with the layer's history and the chunk's pages
// once stored.
void QwenTarget::addPrefillMixer(PrefillStep &step, const QwenAttentionWeights &mixer, BlockOutput output,
                                 std::span<const ops::AttentionBlocks> blocks) const {
  const QwenTargetPrefillBuffers &b = step.buffers;
  const uint32_t layer = step.attentionLayer++;
  const ops::AttentionVariant variant = geometry_.attentionVariant(layer);
  const std::vector<ops::PrefillAttentionPlan> &plans =
      variant.windowTokens ? step.windowedAttention : step.attention;
  if (!blocks.empty() && blocks.size() != step.sequences.size())
    throw std::invalid_argument("Qwen prefill attention blocks do not match its sequences");
  const auto u16Rows = [&](const metal::MetalBuffer &buffer, const QwenTargetPrefillSequence &sequence,
                           uint32_t width) {
    return rowsOf<uint16_t>(buffer, sequence.rowBegin, sequence.rows, width);
  };
  const auto f32Rows = [&](const metal::MetalBuffer &buffer, const QwenTargetPrefillSequence &sequence,
                           uint32_t width) {
    return rowsOf<float>(buffer, sequence.rowBegin, sequence.rows, width);
  };
  if (step.aneMixerQkv && step.aneMixerQkv->splits(step.rows)) {
    // The ANE takes the chunk's trailing rows of the projection, the GPU its
    // leading ones: the layer is the split's attention ordinal, which a
    // command that runs whole counts from zero.
    const uint32_t gpuRows = step.aneMixerQkv->gpuRows(step.rows);
    step.aneMixerQkv->add(step.graph, layer, b.normalized, b.fullPacked, step.rows, [&] {
      operators_.linear().addPrefill(step.graph, b.normalized, mixer.inputProjection, b.fullPacked, gpuRows,
                                     b.linearScratch);
    });
  } else {
    operators_.linear().addPrefill(step.graph, b.normalized, mixer.inputProjection, b.fullPacked, step.rows,
                                   b.linearScratch);
  }
  for (size_t index = 0; index < step.sequences.size(); ++index) {
    const QwenTargetPrefillSequence &sequence = step.sequences[index];
    const uint64_t headBytes = uint64_t{sequence.attentionStride} * geometry_.attentionHeadDimension * sizeof(uint16_t);
    const uint64_t queryBytes = geometry_.attentionQueryHeads * headBytes;
    const uint64_t kvBytes = geometry_.attentionKvHeads * headBytes;
    const metal::MetalBuffer queries = backend_.view(b.fullQueries, sequence.queryOffset, queryBytes);
    const metal::MetalBuffer attentionRows = backend_.view(b.fullAttention, sequence.queryOffset, queryBytes);
    const metal::MetalBuffer keys = backend_.view(b.chunkKeys, sequence.kvOffset, kvBytes);
    const metal::MetalBuffer values = backend_.view(b.chunkValues, sequence.kvOffset, kvBytes);
    ops::PagedAttention::addPrefillProjection(
        step.graph, u16Rows(b.fullPacked, sequence, geometry_.packedFullWidth), mixer.queryNorm, mixer.keyNorm,
        f32Rows(b.ropeCos, sequence, geometry_.rotaryPairs), f32Rows(b.ropeSin, sequence, geometry_.rotaryPairs),
        queries, keys, values, sequence.rows, sequence.attentionStride, geometry_.attentionQueryHeads,
        geometry_.kvLayout, variant);
    ops::PagedAttention::addPrefillStore(step.graph, step.kvLayers[layer], keys, values, sequence.pageTable,
                                         sequence.chunk, geometry_.kvLayout);
    const uint32_t firstPage = sequence.chunk.committed_tokens / kv::kPageTokens;
    const PrefillKv attended =
        step.spilled.prefill(step.graph, layer, sequence.lane, firstPage,
                             kv::chunkedPrefillRequiredPages(sequence.chunk) - firstPage,
                             {sequence.pageTable, step.kvLayers[layer]});
    ops::PagedAttention::addPrefill(step.graph, attended.kv, queries, attentionRows, b.attentionPartials,
                                    b.attentionStatistics, attended.table, sequence.chunk, plans[index],
                                    blocks.empty() ? ops::AttentionBlocks{} : blocks[index], mixer.sinks);
    ops::PagedAttention::addPrefillGate(
        step.graph, u16Rows(b.fullPacked, sequence, geometry_.packedFullWidth), attentionRows,
        u16Rows(b.attentionHidden, sequence, geometry_.attentionWidth), sequence.rows, sequence.attentionStride,
        geometry_.attentionQueryHeads, geometry_.kvLayout);
  }
  addPrefillOutput(operators_.linear(), step.graph, b.attentionHidden, mixer.outputProjection, step.rows,
                   b.linearScratch, std::move(output.rows), std::move(output.residual), step.aneMixerOut, step.mixerIndex++);
}

ops::LinearInput QwenTarget::decodeInput(const ops::Projection &projection, uint32_t lanes) const {
  return operators_.linear().decodePlan(projection, lanes).input();
}

void QwenTarget::addDecodeProjection(metal::CommandGraph &graph, metal::MetalBuffer input,
                                     const ops::Projection &projection, metal::MetalBuffer output, uint32_t lanes,
                                     ops::LinearScratch scratch, ops::PreparedInput prepared) const {
  const ops::Linear &linear = operators_.linear();
  linear.add(graph,
             {.input = std::move(input), .output = std::move(output), .scratch = scratch,
              .prepared = std::move(prepared)},
             projection, linear.decodePlan(projection, lanes));
}

// Each producer emits the table (if any) its consumer's plan reads.
void QwenTarget::addVerifyMixer(VerifyStep &step, const QwenGdnWeights &mixer, ops::PreparedInput normalized,
                                BlockOutput output) const {
  const QwenTargetVerifyBuffers &b = step.buffers;
  const ops::Linear &linear = operators_.linear();
  const uint32_t layer = step.gdnLayer++;
  addDecodeProjection(step.graph, b.normalized, mixer.inputProjection, b.gdnPacked, step.lanes, b.linearScratch,
                      std::move(normalized));
  const ops::LinearPlan outputPlan = linear.decodePlan(
      mixer.outputProjection, step.lanes, output.residual ? ops::LinearEpilogue::Residual : ops::LinearEpilogue::None);
  const ops::PreparedInput hidden = ops::GDN::addDecode(
      step.graph,
      {b.gdnPacked, mixer.convolutionWeights, b.currentGdnStates, b.nextGdnStates, b.gdnTape,
       std::span(b.gdnTapeLanes).first(step.lanes), mixer.decay, mixer.timeBias, mixer.mixerNorm, b.gdnHidden,
       b.linearScratch},
      geometry_.gdnShape(), step.lanes, layer, geometry_.stateLayout.strides(),
      mixer.outputHeadOrder, outputPlan.input());
  linear.add(step.graph,
             {.input = b.gdnHidden, .output = std::move(output.rows), .residual = std::move(output.residual),
              .scratch = b.linearScratch, .prepared = hidden},
             mixer.outputProjection, outputPlan);
}

// With `blocks`, each lane's rows attend through its list (ops::AttentionBlocks),
// whose blocks on Index pages the step's reads of spilled K/V locate. Rows
// that read their page table instead read only Full pages (SparseKvShape),
// so a step whose lanes hold Index pages attends through lists.
void QwenTarget::addVerifyMixer(VerifyStep &step, const QwenAttentionWeights &mixer, ops::PreparedInput normalized,
                                BlockOutput output, const ops::AttentionBlocks &blocks) const {
  const QwenTargetVerifyBuffers &b = step.buffers;
  const ops::Linear &linear = operators_.linear();
  const uint32_t layer = step.attentionLayer++;
  const ops::AttentionVariant variant = geometry_.attentionVariant(layer);
  addDecodeProjection(step.graph, b.normalized, mixer.inputProjection, b.fullPacked, step.lanes, b.linearScratch,
                      std::move(normalized));
  ops::PagedAttention::addVerifyProjection(step.graph, b.fullPacked, mixer.queryNorm, mixer.keyNorm, b.ropeCos,
                                           b.ropeSin, b.fullQueries, b.chunkKeys[layer], b.chunkValues[layer],
                                           geometry_.attentionQueryHeads, geometry_.kvLayout, step.lanes, variant);
  ops::AttentionBlocks attended = blocks;
  if (step.spilled.active()) {
    if (!blocks.stride) throw std::logic_error("a verify over spilled K/V attends without block lists");
    attended = step.spilled.verify(step.graph, layer, blocks);
  }
  ops::PagedAttention::addVerify(step.graph, step.kvLayers[layer],
                                 {b.chunkKeys[layer], b.chunkValues[layer], b.fullQueries, b.attentionPartials,
                                  b.attentionStatistics, b.fullAttention, b.pageTables, mixer.sinks},
                                 step.chunks, variant.windowTokens ? *step.windowedAttention : step.attention,
                                 attended);
  const ops::LinearPlan outputPlan = linear.decodePlan(
      mixer.outputProjection, step.lanes, output.residual ? ops::LinearEpilogue::Residual : ops::LinearEpilogue::None);
  const ops::PreparedInput hidden = ops::PagedAttention::addVerifyGate(
      step.graph, b.fullPacked, b.fullAttention, b.attentionHidden, geometry_.attentionQueryHeads,
      geometry_.kvLayout, step.lanes, b.linearScratch, outputPlan.input());
  linear.add(step.graph,
             {.input = b.attentionHidden, .output = std::move(output.rows), .residual = std::move(output.residual),
              .scratch = b.linearScratch, .prepared = hidden},
             mixer.outputProjection, outputPlan);
}

void QwenTarget::addPrefillDenseFfn(PrefillStep &step, uint32_t index, const ops::NormWeights &norm,
                                    ops::SwiGluProjections ffn, metal::MetalBuffer residual,
                                    metal::MetalBuffer output) const {
  ops::Normalization::addRms(step.graph, residual, norm, step.buffers.normalized, geometry_.hiddenSize, step.rows);
  const ops::PrefillFfnBuffers buffers = step.buffers.ffn();
  if (step.aneFfn)
    step.aneFfn->add(step.graph, index, buffers, std::move(residual), std::move(output), step.rows);
  else
    operators_.linear().addPrefillSwiGlu(step.graph, ffn, buffers, std::move(residual), std::move(output),
                                         step.rows);
}

void QwenTarget::addPrefillMoeRouting(PrefillStep &step, const ops::NormWeights &norm,
                                      const ops::BlockMoeWeights &ffn, metal::MetalBuffer residual,
                                      metal::MetalBuffer output) const {
  const QwenTargetPrefillBuffers &b = step.buffers;
  ops::Normalization::addRms(step.graph, residual, norm, b.normalized, geometry_.hiddenSize, step.rows);
  step.ffn = {b.normalized, std::move(residual), std::move(output), b.moe, {}, {}, {}};
  ops::MoE::addRouting(step.graph, step.ffn, ffn, *step.moe);
}

void QwenTarget::addVerifyDenseFfn(VerifyStep &step, const ops::NormWeights &norm, ops::SwiGluProjections ffn,
                                   metal::MetalBuffer residual, metal::MetalBuffer output) const {
  const QwenTargetVerifyBuffers &b = step.buffers;
  const ops::Linear &linear = operators_.linear();
  const ops::LinearPlan gateUpPlan =
      linear.decodePlan(*ffn.up, step.lanes, ops::LinearEpilogue::GateUp, ffn.gate);
  const ops::PreparedInput normalized =
      ops::Normalization::addRms(step.graph, residual, norm, b.normalized, geometry_.hiddenSize, step.rows,
                                 b.linearScratch, gateUpPlan.input());
  linear.add(step.graph,
             {.input = b.normalized, .output = b.denseIntermediate, .gateScratch = b.denseGateScratch,
              .scratch = b.linearScratch, .prepared = normalized},
             *ffn.up, gateUpPlan, ffn.gate);
  linear.add(step.graph,
             {.input = b.denseIntermediate, .output = std::move(output), .residual = std::move(residual),
              .scratch = b.linearScratch},
             *ffn.down, linear.decodePlan(*ffn.down, step.lanes, ops::LinearEpilogue::Residual));
}

void QwenTarget::addVerifyMoe(VerifyStep &step, const ops::NormWeights &norm, const ops::BlockMoeWeights &ffn,
                              metal::MetalBuffer residual, metal::MetalBuffer output) const {
  const QwenTargetVerifyBuffers &b = step.buffers;
  ops::Normalization::addRms(step.graph, residual, norm, b.normalized, geometry_.hiddenSize, step.rows);
  ops::MoE::add(step.graph, {b.normalized, std::move(residual), std::move(output), b.moe, b.verifyRows, {}, {}}, ffn,
                *step.moe);
}

void QwenTarget::addNormalizedHead(metal::CommandGraph &graph, const ops::NormWeights &finalNorm,
                                   metal::MetalBuffer hidden, metal::MetalBuffer finalHidden,
                                   metal::MetalBuffer logits, uint32_t lanes, ops::LinearScratch scratch) const {
  const ops::PreparedInput normalized =
      ops::Normalization::addRms(graph, std::move(hidden), finalNorm, finalHidden, geometry_.hiddenSize,
                                 lanes * kVerifyRows, scratch, decodeInput(vocabularyProjection(), lanes));
  addDecodeProjection(graph, std::move(finalHidden), vocabularyProjection(), std::move(logits), lanes, scratch,
                      normalized);
}

void QwenTarget::addCapture(metal::CommandGraph &graph, uint32_t slot, metal::MetalBuffer output,
                            uint32_t sourceRow, metal::MetalBuffer captured, uint32_t destinationRow,
                            uint32_t rows) const {
  const uint32_t width = geometry_.hiddenSize, capturedWidth = geometry_.capturedHiddenSize();
  if (slot >= capturedWidth / width)
    throw std::logic_error("Qwen target capture slot past the captured hidden rows");
  ops::RowCopy::add(graph, std::move(output), {sourceRow, width, 0}, std::move(captured),
                    {destinationRow, capturedWidth, slot * width}, rows, width);
}

void QwenTarget::addDraftCapture(const PrefillStep &step, uint32_t id, metal::MetalBuffer rows) const {
  if (step.decode) {
    if (const auto slot = geometry_.captureSlot(id))
      addCapture(step.graph, *slot, rows, 0, step.decode->capturedTargetHidden, 0, step.rows);
    return;
  }
  forEachPrefillCapture(step, id, [&](uint32_t slot, uint32_t source, uint32_t destination, uint32_t count) {
    addCapture(step.graph, slot, rows, source, step.buffers.captured, destination, count);
  });
}

namespace {

// The rows a mixer's output projection adds to the layer's input rows into.
template <class Buffers> metal::MetalBuffer mixerOutput(const Buffers &b, const QwenGdnWeights &) {
  return b.gdnOutput;
}
template <class Buffers> metal::MetalBuffer mixerOutput(const Buffers &b, const QwenAttentionWeights &) {
  return b.attentionOutput;
}

// The Qwen3.5 architecture: Qwen3.8-27B (model/Qwen3_8.hpp, a dense FFN) and
// Qwen3.6-35B-A3B (model/Qwen3_6Moe.hpp, a sparse MoE). Layer l reads its
// input rows from buffers.hidden[l & 1]; its mixer and its FFN each read the
// RMS norm of the rows before them and add their output to them, into the
// other buffer. The layers the draft reads copy their output rows into the
// captured rows, and the head reads the final norm of the last layer's.
template <class Layout, class Layer> class Qwen3_5Target final : public QwenTarget {
public:
  Qwen3_5Target(const QwenTargetWeights<Layout, Layer> &weights, const QwenTargetGeometry &geometry,
                metal::MetalBackend &backend, const ops::ExecutionPlans &operators)
      : QwenTarget(weights, geometry, backend, operators), weights_(weights) {
    static_assert(Layout{}.relativeAttention().empty(), "the layout states the attention its target's layers run");
    requireLayers(std::span<const Layer>(weights.layers));
    requireSharedAttention();
  }

  std::vector<metal::MetalBuffer> addPrefill(metal::CommandGraph &graph, std::span<const QwenTargetPrefillChunk> chunks,
                                             const kv::PageStorage &kv, SpilledKvReads &spilled,
                                             QwenPrefillLayers layers, ops::AneFfn *aneFfn, ops::AneProjection *aneMixerQkv,
                                                                                  ops::AneProjection *aneMixerGdn,
                                                                                  ops::AneProjection *aneMixerOut) override {
    std::vector<PrefillStep> steps = prefillSteps(graph, chunks, kv, spilled, layers, aneFfn, aneMixerQkv, aneMixerGdn, aneMixerOut);
    return addPrefillLayers(std::span(steps), *this, layers);
  }

  void addVerify(metal::CommandGraph &graph, QwenTargetVerifyBuffers buffers, const kv::PageStorage &kv,
                 SpilledKvReads &spilled, std::span<const kv::ChunkedPrefillParams> chunks,
                 uint32_t lanes) const override {
    VerifyStep step = verifyStep(graph, buffers, kv, spilled, chunks, lanes);
    for (uint32_t index = 0; index < geometry_.layers; ++index) {
      const Layer &layer = weights_.layers[index];
      const metal::MetalBuffer input = buffers.hidden[index & 1];
      const metal::MetalBuffer output = buffers.hidden[(index & 1) ^ 1];
      const metal::MetalBuffer residual = std::visit(
          [&](const auto &mixer) {
            const ops::PreparedInput normalized = ops::Normalization::addRms(
                step.graph, input, layer.inputNorm, buffers.normalized, geometry_.hiddenSize, step.rows,
                buffers.linearScratch, decodeInput(mixer.inputProjection, step.lanes));
            const BlockOutput block{mixerOutput(buffers, mixer), input};
            addVerifyMixer(step, mixer, normalized, block);
            return block.rows;
          },
          layer.mixer);
      addVerifyFfn(step, layer, residual, output);
      if (const auto slot = geometry_.captureSlot(index))
        addCapture(step.graph, *slot, output, 0, buffers.capturedTargetHidden, 0, step.rows);
    }
    requireLayerPartition(step.gdnLayer, step.attentionLayer);
    addHeadBatch(step.graph, buffers.hidden[geometry_.layers & 1], buffers.finalHidden, buffers.logits, step.lanes,
                 buffers.linearScratch);
  }

  void addHeadBatch(metal::CommandGraph &graph, metal::MetalBuffer hidden, metal::MetalBuffer finalHidden,
                    metal::MetalBuffer logits, uint32_t lanes, ops::LinearScratch scratch) const override {
    addNormalizedHead(graph, weights_.finalNorm, std::move(hidden), std::move(finalHidden), std::move(logits), lanes,
                      scratch);
  }

private:
  // The shared prefill's layer loop runs the family's (QwenTarget::addPrefillLayers).
  friend class QwenTarget;

  void addPrefillBegin(PrefillStep &) const {}
  [[nodiscard]] bool attends(uint32_t index) const {
    return std::holds_alternative<QwenAttentionWeights>(weights_.layers[index].mixer);
  }
  void addPrefillLayer(PrefillStep &step, uint32_t index) const {
    const Layer &layer = weights_.layers[index];
    const QwenTargetPrefillBuffers &b = step.buffers;
    const metal::MetalBuffer input = b.hidden[index & 1];
    ops::Normalization::addRms(step.graph, input, layer.inputNorm, b.normalized, geometry_.hiddenSize, step.rows);
    const metal::MetalBuffer residual = std::visit(
        [&](const auto &mixer) {
          const BlockOutput block{mixerOutput(b, mixer), input};
          addPrefillMixer(step, mixer, block);
          return block.rows;
        },
        layer.mixer);
    addPrefillFfn(step, index, layer, residual, b.hidden[(index & 1) ^ 1]);
  }
  [[nodiscard]] const ops::BlockMoeWeights *moe(uint32_t index) const { return qwenMoeBlock(weights_.layers[index]); }
  void addPrefillExperts(PrefillStep &step, uint32_t index) const {
    const QwenTargetPrefillBuffers &b = step.buffers;
    if (const ops::BlockMoeWeights *ffn = moe(index)) ops::MoE::addRouted(step.graph, step.ffn, *ffn, *step.moe);
    forEachPrefillCapture(step, index, [&](uint32_t slot, uint32_t source, uint32_t destination, uint32_t rows) {
      addCapture(step.graph, slot, b.hidden[(index & 1) ^ 1], source, b.captured, destination, rows);
    });
  }
  [[nodiscard]] metal::MetalBuffer addPrefillEnd(PrefillStep &step) const {
    return step.buffers.hidden[geometry_.layers & 1];
  }

  // The FFN of layer `index` (QwenTarget::addPrefillDenseFfn and its kin): a
  // dense FFN, or a MoE's routing, whose routed work addPrefillExperts adds.
  void addPrefillFfn(PrefillStep &step, uint32_t index, const Qwen3_8LayerWeights &layer,
                     metal::MetalBuffer residual, metal::MetalBuffer output) const {
    addPrefillDenseFfn(step, index, layer.postAttentionNorm, swiGlu(layer), std::move(residual), std::move(output));
  }
  void addPrefillFfn(PrefillStep &step, uint32_t, const Qwen3_6MoeLayerWeights &layer,
                     metal::MetalBuffer residual, metal::MetalBuffer output) const {
    addPrefillMoeRouting(step, layer.postAttentionNorm, layer.ffn, std::move(residual), std::move(output));
  }

  void addVerifyFfn(VerifyStep &step, const Qwen3_8LayerWeights &layer, metal::MetalBuffer residual,
                    metal::MetalBuffer output) const {
    addVerifyDenseFfn(step, layer.postAttentionNorm, swiGlu(layer), std::move(residual), std::move(output));
  }
  void addVerifyFfn(VerifyStep &step, const Qwen3_6MoeLayerWeights &layer, metal::MetalBuffer residual,
                    metal::MetalBuffer output) const {
    addVerifyMoe(step, layer.postAttentionNorm, layer.ffn, std::move(residual), std::move(output));
  }
  static ops::SwiGluProjections swiGlu(const Qwen3_8LayerWeights &layer) {
    return {&layer.gateProjection, &layer.upProjection, &layer.downProjection};
  }

  const QwenTargetWeights<Layout, Layer> &weights_;
};

} // namespace

template <class Layout, class Layer>
std::unique_ptr<QwenTarget> makeQwenTarget(const QwenTargetWeights<Layout, Layer> &weights,
                                           const QwenTargetGeometry &geometry, metal::MetalBackend &backend,
                                           const ops::ExecutionPlans &operators, uint32_t) {
  return std::make_unique<Qwen3_5Target<Layout, Layer>>(weights, geometry, backend, operators);
}

template std::unique_ptr<QwenTarget> makeQwenTarget(const Qwen3_8Weights &, const QwenTargetGeometry &,
                                                    metal::MetalBackend &, const ops::ExecutionPlans &, uint32_t);
template std::unique_ptr<QwenTarget> makeQwenTarget(const Qwen3_6MoeWeights &, const QwenTargetGeometry &,
                                                    metal::MetalBackend &, const ops::ExecutionPlans &, uint32_t);

// A target without a verify implementation must not consume stale logits or
// commit state as if its decode step had run.
void QwenTarget::addVerify(metal::CommandGraph &, QwenTargetVerifyBuffers, const kv::PageStorage &,
                           SpilledKvReads &, std::span<const kv::ChunkedPrefillParams>, uint32_t) const {
  throw std::logic_error("target verify is not implemented for this model family");
}

// The vocabulary head of a step, as upstream 1.7.2's QwenTarget::addHead,
// used by the ported Inkling-2 family. The fork's plans come from operators_,
// so `linear` is recognized but not used to plan here.
void QwenTarget::addHead(metal::CommandGraph &graph, const ops::Linear &linear, metal::MetalBuffer input,
                         metal::MetalBuffer logits, uint32_t rows, ops::LinearScratch scratch,
                         ops::PreparedInput prepared) const {
  // The fork's decode plans take lanes, while this interface takes rows.
  // Only its fixed-width layout is available until packed decode is wired in.
  if (!rows || rows % kVerifyRows)
    throw std::invalid_argument("target head requires fixed-width decode rows");
  const ops::Projection &head = vocabularyProjection();
  linear.add(graph, {.input = std::move(input), .output = logits, .scratch = scratch,
                     .prepared = std::move(prepared)}, head, linear.decodePlan(head, rows / kVerifyRows));
  if (geometry_.finishesLogits())
    ops::LogitFinish::add(graph, std::move(logits), geometry_.vocabularySize, rows, geometry_.logitFinish());
}

// The two addPrefill forms forward to each other so a family overrides either
// the fork's nine-argument form or upstream 1.7.2's six-argument form. Every
// target overrides at least one, so the six-argument fallback is never reached
// in a working build.
std::vector<metal::MetalBuffer> QwenTarget::addPrefill(metal::CommandGraph &graph,
                                                       std::span<const QwenTargetPrefillChunk> chunks,
                                                       const kv::PageStorage &kv, SpilledKvReads &spilled,
                                                       QwenPrefillLayers layers, ops::AneFfn *aneFfn,
                                                       ops::AneProjection *aneMixerQkv, ops::AneProjection *aneMixerGdn,
                                                       ops::AneProjection *aneMixerOut) {
  (void)aneMixerQkv;
  (void)aneMixerGdn;
  (void)aneMixerOut;
  return addPrefill(graph, chunks, kv, spilled, layers, aneFfn);
}

std::vector<metal::MetalBuffer> QwenTarget::addPrefill(metal::CommandGraph &graph,
                                                       std::span<const QwenTargetPrefillChunk> chunks,
                                                       const kv::PageStorage &kv, SpilledKvReads &spilled,
                                                       QwenPrefillLayers layers, ops::AneFfn *aneFfn) {
  (void)graph;
  (void)chunks;
  (void)kv;
  (void)spilled;
  (void)layers;
  (void)aneFfn;
  throw std::logic_error("a target must override addPrefill");
}

// The shared target hooks used by Inkling-2's decode and cache lifecycle.
// State commit validates auxiliary buffers; unsupported family-specific
// operations fail explicitly instead of leaving partially committed state.

void QwenTarget::requireDraftRows(bool inputs, bool normedTokens) const {
  if (geometry_.draftReadsLayerInputs != inputs || geometry_.draftEmbeddingNorm != normedTokens)
    throw std::invalid_argument("the target captures and embeds other rows than its family's drafts read");
}

void QwenTarget::addDraftEmbedding(metal::CommandGraph &graph, metal::MetalBuffer tokens, metal::MetalBuffer hidden,
                                   uint32_t rows) const {
  addEmbedding(graph, std::move(tokens), std::move(hidden), rows);
}

void QwenTarget::addStateFold(metal::CommandGraph &, QwenTargetFoldBuffers, uint32_t, const ops::StepRows &) const {
  // A family may fold only auxiliary state after calling this base method.
  // Silently skipping recurrent state would cache an incomplete snapshot.
  if (geometry_.stateLayout.layers)
    throw std::logic_error("target recurrent state fold is not implemented for this model family");
}

void QwenTarget::addKvPathCommit(metal::CommandGraph &, kv::Layout, uint32_t,
                                 std::span<const metal::MetalBuffer>, std::span<const uint32_t>, uint32_t,
                                 const metal::MetalBuffer &) const {
  throw std::logic_error("target KV path commit is not implemented for this model family");
}

} // namespace splash::model
