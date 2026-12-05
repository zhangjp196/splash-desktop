#pragma once

#include <cstdint>
#include <string>
#include <filesystem>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace splash::model {

using ExpertPriorityHints = std::unordered_map<uint32_t, std::vector<uint32_t>>;

// A missing path disables profiles. Invalid or mismatched documents are
// ignored as a whole and reported to stderr.
// `pending`'s experts in a profile's rank order, each with the slot it holds
// (kNoSlot before a claim): the profile's experts first, in the order it ranks
// them, then the rest by expert id. An expert store claims a load's slots in
// this order and stages the reads in expert order, which is the order they
// coalesce in.
void rankPendingExperts(std::vector<std::pair<uint32_t, uint32_t>> &pending,
                        const std::vector<uint32_t> *ranked);

// The name a profile and its trace bind to, from the directory the engine was
// given: its last path component, without the whitespace a folder name may
// carry. A descriptor names an installation's own directory, an absolute path
// whose leading components say where one machine keeps it, which a profile of
// the same model on another machine must still match.
[[nodiscard]] std::string expertModelIdentity(std::string name);

[[nodiscard]] ExpertPriorityHints loadExpertPriorityProfile(const std::filesystem::path &path,
                                                           std::string_view modelIdentity,
                                                           std::string_view weightManifestHash,
                                                           uint32_t topK = 8);

} // namespace splash::model
