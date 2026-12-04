// --expert-priority's profile loader (runtime/model/ExpertPriorityProfile):
// what it accepts, and what it ignores whole — another model's profile, one
// of weights installed differently, another schema, an impossible load count.
#import <Foundation/Foundation.h>

#include "TestChecks.hpp"
#include "model/ExpertPriorityProfile.hpp"

#include <filesystem>
#include <fstream>
#include <string>
#include <unistd.h>

using splash::model::loadExpertPriorityProfile;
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
    std::filesystem::remove(path);
  }
  return 0;
}
