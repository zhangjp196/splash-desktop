#include "model/WeightImages.hpp"

#include "model/Bfloat16.hpp"
#include "StderrLine.hpp"

#include <CommonCrypto/CommonDigest.h>
#include <dispatch/dispatch.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fcntl.h>
#include <limits>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>

namespace splash::model {
namespace {

constexpr std::string_view kWeightImageCacheVersion = "image-v2";
std::atomic<uint64_t> nextWeightImageTemporary{0};
using WeightImageMd5 = std::array<uint8_t, CC_MD5_DIGEST_LENGTH>;
constexpr uint32_t kWeightImageDigestChunkBytes = 16u << 20;
constexpr uint32_t kWeightImageChunksPerGroup = 64;
constexpr char kWeightImageManifestMagic[8] = {'S', 'P', 'W', 'M', 'D', '5', '2', '\0'};

struct WeightImageManifestHeader final {
  char magic[8]{};
  uint64_t bytes = 0;
  uint64_t device = 0;
  uint64_t inode = 0;
  int64_t modifiedSeconds = 0;
  int64_t modifiedNanoseconds = 0;
  int64_t changedSeconds = 0;
  int64_t changedNanoseconds = 0;
  uint32_t chunkBytes = kWeightImageDigestChunkBytes;
  uint32_t chunkCount = 0;
  uint32_t groupCount = 0;
  WeightImageMd5 root{};
};

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
WeightImageMd5 weightImageMd5(const void *bytes, size_t length) {
  WeightImageMd5 digest{};
  if (!CC_MD5(bytes, static_cast<CC_LONG>(length), digest.data()))
    throw std::runtime_error("MD5 failed for a prepared weight image");
  return digest;
}

uint64_t weightImageChunkCount(uint64_t bytes) noexcept {
  return bytes ? 1 + (bytes - 1) / kWeightImageDigestChunkBytes : 0;
}

std::vector<WeightImageMd5> weightImageChunkDigests(const uint8_t *bytes,
                                                     uint64_t length) {
  const uint64_t count = weightImageChunkCount(length);
  if (count > std::numeric_limits<uint32_t>::max())
    throw std::length_error("prepared weight image has too many MD5 chunks");
  std::vector<WeightImageMd5> digests;
  digests.reserve(static_cast<size_t>(count));
  for (uint64_t offset = 0; offset < length;) {
    const size_t size = static_cast<size_t>(std::min<uint64_t>(
        kWeightImageDigestChunkBytes, length - offset));
    digests.push_back(weightImageMd5(bytes + offset, size));
    offset += size;
  }
  return digests;
}

std::vector<WeightImageMd5>
weightImageGroupDigests(const std::vector<WeightImageMd5> &chunks) {
  std::vector<WeightImageMd5> groups;
  groups.reserve((chunks.size() + kWeightImageChunksPerGroup - 1) /
                 kWeightImageChunksPerGroup);
  for (size_t offset = 0; offset < chunks.size();
       offset += kWeightImageChunksPerGroup) {
    const size_t count = std::min<size_t>(kWeightImageChunksPerGroup,
                                         chunks.size() - offset);
    groups.push_back(weightImageMd5(chunks.data() + offset,
                                    count * sizeof(WeightImageMd5)));
  }
  return groups;
}

WeightImageMd5 weightImageRootDigest(
    const WeightImageManifestHeader &header,
    const std::vector<WeightImageMd5> &groups) {
  CC_MD5_CTX context;
  if (CC_MD5_Init(&context) != 1 ||
      CC_MD5_Update(&context, &header,
                    static_cast<CC_LONG>(offsetof(WeightImageManifestHeader, root))) != 1 ||
      (!groups.empty() &&
       CC_MD5_Update(&context, groups.data(),
                     static_cast<CC_LONG>(groups.size() * sizeof(WeightImageMd5))) != 1))
    throw std::runtime_error("MD5 tree failed for a prepared weight image");
  WeightImageMd5 digest{};
  if (CC_MD5_Final(digest.data(), &context) != 1)
    throw std::runtime_error("MD5 tree failed for a prepared weight image");
  return digest;
}
#pragma clang diagnostic pop

void setWeightImageManifestStat(WeightImageManifestHeader &header,
                                const struct stat &status) noexcept {
  header.device = static_cast<uint64_t>(status.st_dev);
  header.inode = static_cast<uint64_t>(status.st_ino);
  header.modifiedSeconds = status.st_mtimespec.tv_sec;
  header.modifiedNanoseconds = status.st_mtimespec.tv_nsec;
  header.changedSeconds = status.st_ctimespec.tv_sec;
  header.changedNanoseconds = status.st_ctimespec.tv_nsec;
}

bool weightImageStatMatches(const WeightImageManifestHeader &header,
                            const struct stat &status) noexcept {
  return header.device == static_cast<uint64_t>(status.st_dev) &&
         header.inode == static_cast<uint64_t>(status.st_ino) &&
         header.bytes == static_cast<uint64_t>(status.st_size) &&
         header.modifiedSeconds == status.st_mtimespec.tv_sec &&
         header.modifiedNanoseconds == status.st_mtimespec.tv_nsec &&
         header.changedSeconds == status.st_ctimespec.tv_sec &&
         header.changedNanoseconds == status.st_ctimespec.tv_nsec;
}

bool readAll(int descriptor, void *destination, size_t bytes) noexcept {
  auto *cursor = static_cast<uint8_t *>(destination);
  while (bytes) {
    const ssize_t count = ::read(descriptor, cursor, bytes);
    if (count < 0 && errno == EINTR) continue;
    if (count <= 0) return false;
    cursor += count;
    bytes -= static_cast<size_t>(count);
  }
  return true;
}

bool writeAll(int descriptor, const void *source, size_t bytes) noexcept {
  const auto *cursor = static_cast<const uint8_t *>(source);
  while (bytes) {
    const ssize_t count = ::write(descriptor, cursor, bytes);
    if (count < 0 && errno == EINTR) continue;
    if (count <= 0) return false;
    cursor += count;
    bytes -= static_cast<size_t>(count);
  }
  return true;
}

bool writeWeightImageManifest(const std::filesystem::path &path,
                              const WeightImageManifestHeader &header,
                              const std::vector<WeightImageMd5> &chunks,
                              const std::vector<WeightImageMd5> &groups) {
  const size_t bytes = sizeof(header) +
                       (chunks.size() + groups.size()) * sizeof(WeightImageMd5);
  std::vector<uint8_t> contents(bytes);
  size_t offset = 0;
  std::memcpy(contents.data() + offset, &header, sizeof(header));
  offset += sizeof(header);
  if (!chunks.empty()) {
    const size_t size = chunks.size() * sizeof(WeightImageMd5);
    std::memcpy(contents.data() + offset, chunks.data(), size);
    offset += size;
  }
  if (!groups.empty())
    std::memcpy(contents.data() + offset, groups.data(),
                groups.size() * sizeof(WeightImageMd5));

  const std::filesystem::path temporary = path.string() + ".tmp-" +
      std::to_string(::getpid()) + "-" +
      std::to_string(nextWeightImageTemporary.fetch_add(1, std::memory_order_relaxed));
  const int descriptor = ::open(temporary.c_str(),
                                O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
  if (descriptor < 0) return false;
  const bool written = writeAll(descriptor, contents.data(), contents.size()) &&
                       ::fsync(descriptor) == 0;
  const bool closed = ::close(descriptor) == 0;
  if (!written || !closed || ::rename(temporary.c_str(), path.c_str()) != 0) {
    ::unlink(temporary.c_str());
    return false;
  }
  const int directory = ::open(path.parent_path().c_str(), O_RDONLY | O_CLOEXEC);
  if (directory >= 0) {
    (void)::fsync(directory);
    ::close(directory);
  }
  return true;
}

bool readWeightImageManifest(const std::filesystem::path &path, uint64_t bytes,
                             WeightImageManifestHeader &header,
                             std::vector<WeightImageMd5> &chunks,
                             std::vector<WeightImageMd5> &groups) {
  const int descriptor = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (descriptor < 0) return false;
  struct stat status {};
  if (::fstat(descriptor, &status) != 0 || !S_ISREG(status.st_mode) ||
      status.st_size < static_cast<off_t>(sizeof(header)) ||
      !readAll(descriptor, &header, sizeof(header))) {
    ::close(descriptor);
    return false;
  }
  const uint64_t chunkCount = weightImageChunkCount(bytes);
  const uint64_t groupCount =
      (chunkCount + kWeightImageChunksPerGroup - 1) / kWeightImageChunksPerGroup;
  const uint64_t expectedSize = sizeof(header) +
      (chunkCount + groupCount) * sizeof(WeightImageMd5);
  if (chunkCount > std::numeric_limits<uint32_t>::max() ||
      expectedSize > std::numeric_limits<off_t>::max() ||
      static_cast<uint64_t>(status.st_size) != expectedSize ||
      std::memcmp(header.magic, kWeightImageManifestMagic,
                  sizeof(kWeightImageManifestMagic)) != 0 ||
      header.bytes != bytes || header.chunkBytes != kWeightImageDigestChunkBytes ||
      header.chunkCount != chunkCount || header.groupCount != groupCount) {
    ::close(descriptor);
    return false;
  }
  chunks.resize(static_cast<size_t>(chunkCount));
  groups.resize(static_cast<size_t>(groupCount));
  const bool read = readAll(descriptor, chunks.data(),
                            chunks.size() * sizeof(WeightImageMd5)) &&
                    readAll(descriptor, groups.data(),
                            groups.size() * sizeof(WeightImageMd5));
  ::close(descriptor);
  if (!read) return false;
  if (weightImageGroupDigests(chunks) != groups ||
      weightImageRootDigest(header, groups) != header.root)
    return false;
  return true;
}

bool validateWeightImageManifest(const std::filesystem::path &imagePath,
                                 uint64_t bytes, const uint8_t *image,
                                 const struct stat &status) {
  try {
    const std::filesystem::path manifestPath = imagePath.string() + ".md5";
    WeightImageManifestHeader header{};
    std::vector<WeightImageMd5> chunks;
    std::vector<WeightImageMd5> groups;
    if (!readWeightImageManifest(manifestPath, bytes, header, chunks, groups))
      return false;
    if (weightImageStatMatches(header, status)) return true;
    if (weightImageChunkDigests(image, bytes) != chunks) return false;
    setWeightImageManifestStat(header, status);
    header.root = weightImageRootDigest(header, groups);
    // The image remains usable this start if the refreshed sidecar cannot be
    // written; the next start will perform the same chunk verification again.
    (void)writeWeightImageManifest(manifestPath, header, chunks, groups);
    return true;
  } catch (...) {
    return false;
  }
}

class MappedWeightImage final {
public:
  ~MappedWeightImage() {
    if (address_ && address_ != MAP_FAILED) ::munmap(address_, bytes_);
    if (descriptor_ >= 0) ::close(descriptor_);
    if (!temporary_.empty()) ::unlink(temporary_.c_str());
  }

  MappedWeightImage(const MappedWeightImage &) = delete;
  MappedWeightImage &operator=(const MappedWeightImage &) = delete;

  [[nodiscard]] uint8_t *data() const noexcept {
    return static_cast<uint8_t *>(address_);
  }

  [[nodiscard]] bool publish() noexcept {
    if (temporary_.empty()) return true;
    try {
      if (::msync(address_, bytes_, MS_SYNC) != 0 || ::fsync(descriptor_) != 0)
        return false;
      if (::rename(temporary_.c_str(), final_.c_str()) != 0) return false;
      temporary_.clear();
      const int directory = ::open(final_.parent_path().c_str(), O_RDONLY | O_CLOEXEC);
      if (directory >= 0) {
        (void)::fsync(directory);
        ::close(directory);
      }

      struct stat status {};
      if (::fstat(descriptor_, &status) != 0) return false;
      const auto chunks = weightImageChunkDigests(data(), bytes_);
      const auto groups = weightImageGroupDigests(chunks);
      WeightImageManifestHeader header{};
      std::memcpy(header.magic, kWeightImageManifestMagic,
                  sizeof(kWeightImageManifestMagic));
      header.bytes = bytes_;
      header.chunkCount = static_cast<uint32_t>(chunks.size());
      header.groupCount = static_cast<uint32_t>(groups.size());
      setWeightImageManifestStat(header, status);
      header.root = weightImageRootDigest(header, groups);
      return writeWeightImageManifest(final_.string() + ".md5", header,
                                      chunks, groups);
    } catch (...) {
      return false;
    }
  }

  [[nodiscard]] static std::shared_ptr<MappedWeightImage>
  openExisting(const std::filesystem::path &path, uint64_t bytes,
               std::string_view magic, uint32_t layer, uint32_t type) {
    if (!bytes || bytes > std::numeric_limits<size_t>::max()) return {};
    const int descriptor = ::open(path.c_str(), O_RDWR | O_CLOEXEC);
    if (descriptor < 0) return {};
    struct stat status {};
    if (::fstat(descriptor, &status) != 0 || !S_ISREG(status.st_mode) ||
        status.st_size < 0 || static_cast<uint64_t>(status.st_size) != bytes) {
      ::close(descriptor);
      return {};
    }
    void *address = ::mmap(nullptr, static_cast<size_t>(bytes), PROT_READ | PROT_WRITE,
                           MAP_SHARED, descriptor, 0);
    if (address == MAP_FAILED) {
      ::close(descriptor);
      return {};
    }
    const auto expected = weightFileHeader(magic, layer, type);
    if (bytes < expected.size() ||
        std::memcmp(address, expected.data(), expected.size()) != 0 ||
        !validateWeightImageManifest(path, bytes,
                                     static_cast<const uint8_t *>(address), status)) {
      ::munmap(address, static_cast<size_t>(bytes));
      ::close(descriptor);
      return {};
    }
    return std::shared_ptr<MappedWeightImage>(
        new MappedWeightImage(path, {}, descriptor, address, static_cast<size_t>(bytes)));
  }

  [[nodiscard]] static std::shared_ptr<MappedWeightImage>
  create(const std::filesystem::path &path, uint64_t bytes) {
    if (!bytes || bytes > std::numeric_limits<size_t>::max() ||
        bytes > static_cast<uint64_t>(std::numeric_limits<off_t>::max()))
      return {};
    std::error_code error;
    std::filesystem::create_directories(path.parent_path(), error);
    if (error) return {};

    for (unsigned attempt = 0; attempt != 4; ++attempt) {
      const uint64_t serial = nextWeightImageTemporary.fetch_add(1, std::memory_order_relaxed);
      const std::filesystem::path temporary =
          path.string() + ".tmp-" + std::to_string(::getpid()) + "-" + std::to_string(serial);
      const int descriptor = ::open(temporary.c_str(), O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
      if (descriptor < 0) {
        if (errno == EEXIST) continue;
        return {};
      }
      fstore_t reservation{};
      reservation.fst_flags = F_ALLOCATECONTIG | F_ALLOCATEALL;
      reservation.fst_posmode = F_PEOFPOSMODE;
      reservation.fst_length = static_cast<off_t>(bytes);
      if (::fcntl(descriptor, F_PREALLOCATE, &reservation) == -1) {
        reservation.fst_flags = F_ALLOCATEALL;
        if (::fcntl(descriptor, F_PREALLOCATE, &reservation) == -1) {
          ::close(descriptor);
          ::unlink(temporary.c_str());
          return {};
        }
      }
      if (::ftruncate(descriptor, static_cast<off_t>(bytes)) != 0) {
        ::close(descriptor);
        ::unlink(temporary.c_str());
        return {};
      }
      void *address = ::mmap(nullptr, static_cast<size_t>(bytes), PROT_READ | PROT_WRITE,
                             MAP_SHARED, descriptor, 0);
      if (address == MAP_FAILED) {
        ::close(descriptor);
        ::unlink(temporary.c_str());
        return {};
      }
      return std::shared_ptr<MappedWeightImage>(new MappedWeightImage(
          path, temporary, descriptor, address, static_cast<size_t>(bytes)));
    }
    return {};
  }

private:
  MappedWeightImage(std::filesystem::path final, std::filesystem::path temporary,
                    int descriptor, void *address, size_t bytes)
      : final_(std::move(final)), temporary_(std::move(temporary)),
        descriptor_(descriptor), address_(address), bytes_(bytes) {}

  std::filesystem::path final_;
  std::filesystem::path temporary_;
  int descriptor_ = -1;
  void *address_ = nullptr;
  size_t bytes_ = 0;
};

std::filesystem::path weightImageCachePath(const std::string &contentIdentity,
                                           std::string_view buildIdentity,
                                           const ImagePlan &image) {
  const char *root = std::getenv("SPLASH_WEIGHT_CACHE");
  if (!root || !*root || buildIdentity.empty()) return {};
  std::ostringstream identity;
  identity << kWeightImageCacheVersion << '\n' << buildIdentity << '\n'
           << contentIdentity << '\n' << image.component << '\n' << image.magic << '\n'
           << image.layer << '\n' << image.type << '\n' << image.bytes << '\n'
           << image.declaredBytes;
  return std::filesystem::path(root) / std::string(kWeightImageCacheVersion) /
         weightDigest(buildIdentity) / weightDigest(contentIdentity) /
         (weightDigest(identity.str()) + ".bin");
}

void reportCacheProblem(const std::string &component, const char *reason) noexcept {
  static std::atomic_flag reported = ATOMIC_FLAG_INIT;
  if (!reported.test_and_set(std::memory_order_relaxed))
    logWarning("prepared weight image cache ", reason, " for ", component,
               "; continuing with normal weight loading");
}

} // namespace

WeightFile WeightImages::load(ImagePlan image) {
  if (released_) throw std::logic_error("weights load while their memory is released");
  const char *build = std::getenv("SPLASH_WEIGHT_CACHE_BUILD_ID");
  const std::filesystem::path cachePath =
      weightImageCachePath(contentIdentity_, build ? build : "", image);
  if (!cachePath.empty()) {
    bool mappingFailed = false;
    if (auto mapped = MappedWeightImage::openExisting(
            cachePath, image.bytes, image.magic, image.layer, image.type)) {
      metal::MetalBuffer buffer;
      try {
        buffer = backend_->wrapSharedMemory(
            mapped->data(), image.bytes, mapped, image.component, true);
      } catch (const metal::MetalBackendError &) {
        mappingFailed = true;
        reportCacheProblem(image.component, "could not map a cached image");
      }
      if (buffer) {
        WeightFile file(*backend_, buffer, image.component, image.magic, image.layer, image.type,
                        image.declaredBytes ? image.declaredBytes : buffer.sizeBytes(), contentIdentity_);
        if (!cacheNoticeLogged_) {
          logLine("Using prepared weight image cache for ", contentIdentity_);
          cacheNoticeLogged_ = true;
        }
        images_.push_back({std::move(image.component), std::move(buffer),
                           std::move(image.write), true});
        return file;
      }
    }

    if (!mappingFailed) {
      if (auto mapped = MappedWeightImage::create(cachePath, image.bytes)) {
        metal::MetalBuffer buffer;
        try {
          buffer = backend_->wrapSharedMemory(
              mapped->data(), image.bytes, mapped, image.component, true);
        } catch (const metal::MetalBackendError &) {
          mappingFailed = true;
          reportCacheProblem(image.component, "could not create a mapped image");
        }
        if (buffer) {
          image.write(contentsOf(buffer), buffer);
          WeightFile file(*backend_, buffer, image.component, image.magic, image.layer, image.type,
                          image.declaredBytes ? image.declaredBytes : buffer.sizeBytes(), contentIdentity_);
          if (!mapped->publish())
            reportCacheProblem(image.component, "could not publish a complete image");
          if (!cacheNoticeLogged_) {
            logLine("Preparing the weight image cache for ", contentIdentity_);
            cacheNoticeLogged_ = true;
          }
          images_.push_back({std::move(image.component), std::move(buffer),
                             std::move(image.write), true});
          return file;
        }
      } else {
        reportCacheProblem(image.component, "could not reserve disk space");
      }
    }
  }

  metal::MetalBuffer buffer = backend_->allocateBuffer(image.bytes, metal::BufferStorage::Shared, image.component);
  image.write(contentsOf(buffer), buffer);
  WeightFile file(*backend_, buffer, image.component, image.magic, image.layer, image.type,
                  image.declaredBytes ? image.declaredBytes : buffer.sizeBytes(), contentIdentity_);
  images_.push_back({std::move(image.component), std::move(buffer), std::move(image.write), false});
  return file;
}

void WeightImages::release() {
  // During a restore, only the images it wrote back hold memory.
  const size_t held = released_ ? restored_ : images_.size();
  for (size_t index = 0; index < held; ++index) backend_->releaseMemory(images_[index].buffer);
  released_ = true;
  restored_ = 0;
}

bool WeightImages::restore(const metal::AllocationAdmission &admit) {
  if (!released_) throw std::logic_error("weights are not released");
  if (restored_ < images_.size()) {
    Image &image = images_[restored_];
    const metal::AllocationResult admitted = admit(image.buffer.sizeBytes(), [&] {
      backend_->restoreMemory(image.buffer);
      if (!image.cacheBacked) {
        try {
          image.write(contentsOf(image.buffer), image.buffer);
        } catch (const metal::MetalAllocationError &) {
          // A writer refused memory of its own leaves the image released too.
          backend_->releaseMemory(image.buffer);
          throw;
        }
      }
    });
    if (!admitted)
      throw metal::MetalAllocationError("unable to restore " + image.component + ": " +
                                            metal::allocationFailureName(admitted.failure),
                                        admitted.failure);
    ++restored_;
  }
  released_ = restored_ < images_.size();
  return !released_;
}

std::vector<WeightImages::Contents> WeightImages::contents() const {
  std::vector<Contents> result;
  for (const Image &image : images_) {
    const auto *bytes = static_cast<const uint8_t *>(image.buffer.contents());
    result.push_back({image.component, {bytes, bytes ? image.buffer.sizeBytes() : 0}});
  }
  return result;
}

unsigned loadThreads() noexcept { return std::max(1u, std::thread::hardware_concurrency()); }

void parallelFor(size_t count, const std::function<void(size_t index, unsigned thread)> &task) {
  struct Work {
    Work(const std::function<void(size_t, unsigned)> &task, size_t count) : task(task), count(count) {}
    const std::function<void(size_t, unsigned)> &task;
    const size_t count;
    std::atomic<size_t> next{0};
    std::atomic<bool> failed{false};
    std::mutex failureMutex;
    std::exception_ptr failure;
  } work(task, count);
  // Each worker takes indices until none is left; libdispatch runs the
  // workers on its own threads.
  dispatch_apply_f(std::min<size_t>(count, loadThreads()), DISPATCH_APPLY_AUTO, &work, [](void *context, size_t thread) {
    auto &work = *static_cast<Work *>(context);
    for (size_t index; !work.failed.load(std::memory_order_relaxed) && (index = work.next++) < work.count;) {
      try {
        work.task(index, static_cast<unsigned>(thread));
      } catch (...) {
        std::lock_guard lock(work.failureMutex);
        if (!work.failure) work.failure = std::current_exception();
        work.failed = true;
      }
    }
  });
  if (work.failure) std::rethrow_exception(work.failure);
}

void writeGdnDecay(const uint8_t *values, uint64_t count, bool bfloat16, uint8_t *to) {
  for (uint64_t i = 0; i < count; ++i) {
    float logarithm;
    if (bfloat16) {
      uint16_t bits;
      std::memcpy(&bits, values + 2 * i, 2);
      logarithm = widenBfloat16(bits);
    } else {
      std::memcpy(&logarithm, values + 4 * i, 4);
    }
    const auto decay = static_cast<float>(-std::exp(static_cast<double>(logarithm)));
    if (!std::isfinite(decay)) throw std::runtime_error("non-finite GDN decay");
    std::memcpy(to + 4 * i, &decay, 4);
  }
}

void zeroUnwritten(std::span<uint8_t> image, std::vector<std::pair<uint64_t, uint64_t>> extents) {
  std::sort(extents.begin(), extents.end());
  uint64_t written = 0;
  for (const auto &[offset, bytes] : extents) {
    if (offset > image.size() || bytes > image.size() - offset)
      throw std::out_of_range("weight image extent is out of bounds");
    if (offset > written) std::memset(image.data() + written, 0, offset - written);
    written = std::max(written, offset + bytes);
  }
  std::memset(image.data() + written, 0, image.size() - written);
}

} // namespace splash::model
