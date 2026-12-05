// --expert-priority's profile loader (runtime/model/ExpertPriorityProfile):
// what it accepts, and what it ignores whole — another model's profile, one
// of weights installed differently, another schema, an impossible load count.
#import <Foundation/Foundation.h>

#include "TestChecks.hpp"
#include "model/ExpertPriorityProfile.hpp"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <string>
#include <utility>
#include <vector>
#include <unistd.h>

using splash::model::loadExpertPriorityProfile;
using splash::model::expertModelIdentity;
using splash::model::rankPendingExperts;
using splash::test::require;

namespace {

std::filesystem::path &filePath() {
  static std::filesystem::path path =
      std::filesystem::temp_directory_path() /
      ("expert-priority-profile-" + std::to_string(getpid()) + ".json");
  return path;
}

} // namespace

int main() {
  @autoreleasepool {
    const std::filesystem::path &path = filePath();
    // No path disables profiles.
    require(loadExpertPriorityProfile({}, "model", "hash-a").empty(),
            "an empty path loaded a profile");
    std::ofstream file(path, std::ios::trunc);
    file << R"({"schema_version":3,"model_identity":"model","weight_manifest_hash":"hash-a",)"
            R"("groups":[{"block":3,"phase":"prefill","experts":[{"expert":9,"loads":2},)"
            R"({"expert":4,"loads":2}]},{"block":3,"phase":"decode","experts":[{"expert":9,"loads":3}]}]})";
    file.close();
    // Two phases of one block sum, and the most-loaded expert comes first; a
    // top-k of one keeps it alone.
    const auto one = loadExpertPriorityProfile(path, "model", "hash-a", 1);
    require(one.size() == 1 && one.at(3).size() == 1 && one.at(3)[0] == 9,
            "a profile's busiest expert did not rank first");
    const auto both = loadExpertPriorityProfile(path, "model", "hash-a", 8);
    require(both.at(3) == std::vector<uint32_t>({9, 4}),
            "a profile's experts did not rank by their loads");
    // Another model's profile, or one of weights installed differently, is
    // ignored as a whole.
    require(loadExpertPriorityProfile(path, "model", "hash-b").empty(),
            "a profile of other weights was followed");
    require(loadExpertPriorityProfile(path, "other", "hash-a").empty(),
            "another model's profile was followed");
    // Another schema, and a load count of zero, are refusals.
    file.open(path, std::ios::trunc);
    file << R"({"schema_version":1,"model_identity":"model","groups":[]})";
    file.close();
    require(loadExpertPriorityProfile(path, "model", "hash-a").empty(),
            "a profile of another schema was followed");
    file.open(path, std::ios::trunc);
    file << R"({"schema_version":3,"model_identity":"model","weight_manifest_hash":"hash-a",)"
            R"("groups":[{"block":0,"phase":"decode","experts":[{"expert":1,"loads":0}]}]})";
    file.close();
    require(loadExpertPriorityProfile(path, "model", "hash-a").empty(),
            "a profile with an impossible load count was followed");
    // A load claims its slots in a profile's rank order, then stages the
    // reads in expert order: the ranked experts first, then the rest by id.
    // A profile binds to an installation's directory name, not to the path
    // this machine keeps it under.
    require(expertModelIdentity("/models/a/Inkling 2 Mini ") == "Inkling 2 Mini",
            "the identity kept the path or its trailing space");
    require(expertModelIdentity("/x/.resolved/8f2c") == "8f2c",
            "the identity of an assembly is its resolved directory");
    require(expertModelIdentity("Qwen3.8-27B") == "Qwen3.8-27B",
            "a bare name was not the identity");
    std::vector<std::pair<uint32_t, uint32_t>> pending{{7, 0}, {4, 0}, {9, 0}};
    const std::vector<uint32_t> ranked{9, 4};
    rankPendingExperts(pending, &ranked);
    require(pending == std::vector<std::pair<uint32_t, uint32_t>>{{9, 0}, {4, 0}, {7, 0}},
            "the pending experts did not take the profile's rank order");
    // Without a profile the expert order is what it was.
    std::ranges::sort(pending);
    rankPendingExperts(pending, nullptr);
    require(pending == std::vector<std::pair<uint32_t, uint32_t>>{{4, 0}, {7, 0}, {9, 0}},
            "an unranked load did not keep the expert order");
    std::filesystem::remove(path);
  }
  return 0;
}
