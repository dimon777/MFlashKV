#pragma once
// A bounded cache of fixed-size KV blocks in front of a backing store that
// holds every block. It knows nothing about a model: a block is an opaque
// run of bytes with a 64-bit ID that the caller chooses, such as one layer's
// keys and values for a group of consecutive tokens.
//
// Blocks are immutable once written, so eviction never writes back: `put`
// writes through to the store and `acquire` reads the misses from it.
// Calls on one cache are serialized by the caller.
#include <fcntl.h>
#include <unistd.h>
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <vector>

namespace mflashkv::kvcache {
inline constexpr size_t kPageBytes = 4096;

// Holds every block. Calls return 0 or a negative errno.
class Store {
  public:
    virtual ~Store() = default;
    // Page-aligned memory that this store can read into and write from. The
    // cache places its slots here. The store owns it.
    virtual uint8_t* allocate(size_t bytes) = 0;
    // The most bytes one allocate call can return. The cache splits its slots
    // over several allocations when they need more.
    virtual size_t max_allocation() const { return SIZE_MAX; }
    // Fill dst[i] with block ids[i]. A block that was never written is an error.
    virtual int read(const uint64_t* ids, uint8_t* const* dst, uint32_t n) = 0;
    virtual int write(const uint64_t* ids, const uint8_t* const* src, uint32_t n) = 0;
};

namespace detail {
struct Free {
    void operator()(uint8_t* p) const { std::free(p); }
};
using Pages = std::unique_ptr<uint8_t, Free>;
inline Pages allocate_pages(size_t bytes) {
    void* p = nullptr;
    if (posix_memalign(&p, kPageBytes, bytes ? bytes : kPageBytes))
        return nullptr;
    return Pages(static_cast<uint8_t*>(p));
}
} // namespace detail

// Blocks in host memory. For tests, and for runs where the history fits in DRAM.
class MemoryStore final : public Store {
  public:
    explicit MemoryStore(uint32_t block_bytes) : block_bytes_(block_bytes) {}
    uint8_t* allocate(size_t bytes) override {
        arenas_.push_back(detail::allocate_pages(bytes));
        return arenas_.back().get();
    }
    int read(const uint64_t* ids, uint8_t* const* dst, uint32_t n) override {
        for (uint32_t i = 0; i < n; ++i) {
            const auto found = blocks_.find(ids[i]);
            if (found == blocks_.end())
                return -ENOENT;
            std::memcpy(dst[i], found->second.data(), block_bytes_);
        }
        return 0;
    }
    int write(const uint64_t* ids, const uint8_t* const* src, uint32_t n) override {
        for (uint32_t i = 0; i < n; ++i)
            blocks_[ids[i]].assign(src[i], src[i] + block_bytes_);
        return 0;
    }
    size_t blocks() const { return blocks_.size(); }

  private:
    uint32_t block_bytes_;
    std::vector<detail::Pages> arenas_;
    std::unordered_map<uint64_t, std::vector<uint8_t>> blocks_;
};

// Blocks in one file or block device: block `id` starts at id * block_bytes.
// Block sizes that are whole pages can bypass the page cache. A call's blocks
// are read or written by `threads` threads at once, the caller among them, so
// an SSD sees a queue of that depth.
class FileStore final : public Store {
  public:
    explicit FileStore(uint32_t block_bytes, uint32_t threads = 16) : block_bytes_(block_bytes) {
        for (uint32_t t = 1; t < threads; ++t)
            workers_.emplace_back([this] { work(); });
    }
    FileStore(const FileStore&) = delete;
    FileStore& operator=(const FileStore&) = delete;
    ~FileStore() override {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stop_ = true;
        }
        wake_.notify_all();
        for (auto& w : workers_)
            w.join();
        if (fd_ >= 0)
            close(fd_);
    }
    int open(const char* path, bool direct) {
        if (fd_ >= 0 || (direct && block_bytes_ % kPageBytes))
            return -EINVAL;
        fd_ = ::open(path, O_RDWR | O_CREAT | O_CLOEXEC | (direct ? O_DIRECT : 0), 0600);
        return fd_ < 0 ? -errno : 0;
    }
    uint8_t* allocate(size_t bytes) override {
        arenas_.push_back(detail::allocate_pages(bytes));
        return arenas_.back().get();
    }
    int read(const uint64_t* ids, uint8_t* const* dst, uint32_t n) override { return run(ids, dst, nullptr, n); }
    int write(const uint64_t* ids, const uint8_t* const* src, uint32_t n) override {
        return run(ids, nullptr, src, n);
    }

  private:
    // Fewer blocks than this per thread are not worth waking it.
    static constexpr uint32_t kBlocksPerThread = 4;

    int one(uint32_t i) const {
        const off_t at = off_t(ids_[i] * block_bytes_);
        if (dst_) {
            const ssize_t got = pread(fd_, dst_[i], block_bytes_, at);
            return got == ssize_t(block_bytes_) ? 0 : got < 0 ? -errno : -ENOENT;
        }
        const ssize_t put = pwrite(fd_, src_[i], block_bytes_, at);
        return put == ssize_t(block_bytes_) ? 0 : put < 0 ? -errno : -EIO;
    }
    // Take blocks of the current call until none are left.
    void drain() {
        for (uint32_t i; (i = next_.fetch_add(1, std::memory_order_relaxed)) < n_;)
            if (const int rc = one(i)) {
                int none = 0;
                error_.compare_exchange_strong(none, rc);
            }
    }
    int run(const uint64_t* ids, uint8_t* const* dst, const uint8_t* const* src, uint32_t n) {
        ids_ = ids;
        dst_ = dst;
        src_ = src;
        error_ = 0;
        const uint32_t helpers = std::min<uint32_t>(uint32_t(workers_.size()), n / kBlocksPerThread);
        {
            std::lock_guard<std::mutex> lock(mutex_);
            n_ = n;
            next_ = 0;
            wanted_ = helpers;
            busy_ = helpers;
        }
        if (helpers == 1)
            wake_.notify_one();
        else if (helpers)
            wake_.notify_all();
        drain();
        if (helpers) {
            std::unique_lock<std::mutex> lock(mutex_);
            done_.wait(lock, [this] { return !busy_; });
        }
        return error_;
    }
    void work() {
        std::unique_lock<std::mutex> lock(mutex_);
        for (;;) {
            wake_.wait(lock, [this] { return stop_ || wanted_; });
            if (stop_)
                return;
            --wanted_;
            lock.unlock();
            drain();
            lock.lock();
            if (!--busy_)
                done_.notify_one();
        }
    }

    uint32_t block_bytes_;
    int fd_ = -1;
    std::vector<detail::Pages> arenas_;
    // The call in progress. Workers read these after taking a share under the mutex.
    const uint64_t* ids_ = nullptr;
    uint8_t* const* dst_ = nullptr;
    const uint8_t* const* src_ = nullptr;
    uint32_t n_ = 0;
    std::atomic<uint32_t> next_{0};
    std::atomic<int> error_{0};
    std::vector<std::thread> workers_;
    std::mutex mutex_;
    std::condition_variable wake_, done_;
    uint32_t wanted_ = 0, busy_ = 0; // workers still to join the call, workers not finished
    bool stop_ = false;
};

struct Stats {
    uint64_t hits = 0, misses = 0, evictions = 0, writes = 0;
};

// One exact-LRU pool of `slots` blocks.
class BlockCache {
  public:
    BlockCache(Store& store, uint32_t slots, uint32_t block_bytes)
        : store_(store), slots_(slots), block_bytes_(block_bytes), ids_(slots, kEmpty), prev_(slots), next_(slots) {
        const size_t fit = block_bytes ? store.max_allocation() / block_bytes : 0;
        per_arena_ = uint32_t(std::min<size_t>(fit, slots));
        for (uint32_t s = 0; per_arena_ && s < slots; s += per_arena_) {
            arenas_.push_back(store.allocate(size_t(std::min(per_arena_, slots - s)) * block_bytes));
            if (!arenas_.back()) {
                arenas_.clear();
                break;
            }
        }
        // Every slot starts empty, linked in one chain from hot to cold.
        for (uint32_t s = 0; s < slots; ++s) {
            prev_[s] = s ? s - 1 : kNone;
            next_[s] = s + 1 < slots ? s + 1 : kNone;
        }
        hot_ = slots ? 0 : kNone;
        cold_ = slots ? slots - 1 : kNone;
        map_.reserve(slots);
    }
    bool valid() const { return !arenas_.empty(); }
    uint32_t slots() const { return slots_; }
    uint32_t block_bytes() const { return block_bytes_; }
    const Stats& stats() const { return stats_; }

    // out[i] points to block ids[i]. Misses are read from the store in one
    // call. The pointers stay valid until the next acquire or put. At most
    // `slots` blocks per call.
    int acquire(const uint64_t* ids, uint32_t n, const uint8_t** out) {
        if (n > slots_)
            return -ENOSPC;
        miss_ids_.clear();
        miss_slots_.clear();
        // Hits move to the hot end first, so the cold end holds no block of this call.
        for (uint32_t i = 0; i < n; ++i) {
            const auto found = map_.find(ids[i]);
            out[i] = nullptr;
            if (found == map_.end())
                continue;
            touch(found->second);
            out[i] = slot(found->second);
            ++stats_.hits;
        }
        for (uint32_t i = 0; i < n; ++i) {
            if (out[i])
                continue;
            // A block listed twice was claimed by its first entry.
            const auto found = map_.find(ids[i]);
            uint32_t s = 0;
            if (found != map_.end()) {
                s = found->second;
                touch(s);
            } else {
                s = claim(ids[i]);
                miss_ids_.push_back(ids[i]);
                miss_slots_.push_back(slot(s));
                ++stats_.misses;
            }
            out[i] = slot(s);
        }
        if (miss_ids_.empty())
            return 0;
        const int rc = store_.read(miss_ids_.data(), miss_slots_.data(), uint32_t(miss_ids_.size()));
        if (rc)
            for (uint64_t id : miss_ids_)
                forget(id);
        return rc;
    }

    // Store new blocks and keep them cached. At most `slots` blocks per call.
    int put(const uint64_t* ids, const uint8_t* const* data, uint32_t n) {
        if (n > slots_)
            return -ENOSPC;
        miss_slots_.clear();
        for (uint32_t i = 0; i < n; ++i) {
            const auto found = map_.find(ids[i]);
            const uint32_t s = found != map_.end() ? found->second : claim(ids[i]);
            if (found != map_.end())
                touch(s);
            std::memcpy(slot(s), data[i], block_bytes_);
            miss_slots_.push_back(slot(s));
        }
        stats_.writes += n;
        const int rc = store_.write(ids, miss_slots_.data(), n);
        if (rc)
            for (uint32_t i = 0; i < n; ++i)
                forget(ids[i]);
        return rc;
    }

    // Forget every cached block. The store keeps them.
    void clear() {
        for (auto& id : ids_)
            id = kEmpty;
        map_.clear();
    }

  private:
    static constexpr uint32_t kNone = UINT32_MAX;
    static constexpr uint64_t kEmpty = UINT64_MAX;

    uint8_t* slot(uint32_t s) const { return arenas_[s / per_arena_] + size_t(s % per_arena_) * block_bytes_; }
    void unlink(uint32_t s) {
        (prev_[s] == kNone ? hot_ : next_[prev_[s]]) = next_[s];
        (next_[s] == kNone ? cold_ : prev_[next_[s]]) = prev_[s];
    }
    void touch(uint32_t s) {
        if (hot_ == s)
            return;
        unlink(s);
        prev_[s] = kNone;
        next_[s] = hot_;
        prev_[hot_] = s;
        hot_ = s;
    }
    // Take the coldest slot for `id` and make it the hottest.
    uint32_t claim(uint64_t id) {
        const uint32_t s = cold_;
        if (ids_[s] != kEmpty) {
            map_.erase(ids_[s]);
            ++stats_.evictions;
        }
        ids_[s] = id;
        map_.emplace(id, s);
        touch(s);
        return s;
    }
    void forget(uint64_t id) {
        const auto found = map_.find(id);
        if (found == map_.end())
            return;
        ids_[found->second] = kEmpty;
        map_.erase(found);
    }

    Store& store_;
    uint32_t slots_, block_bytes_;
    uint32_t per_arena_ = 0; // slots in each allocation but the last
    std::vector<uint8_t*> arenas_;
    std::vector<uint64_t> ids_;         // block in each slot
    std::vector<uint32_t> prev_, next_; // toward hot, toward cold
    uint32_t hot_ = kNone, cold_ = kNone;
    std::unordered_map<uint64_t, uint32_t> map_;
    std::vector<uint64_t> miss_ids_;
    std::vector<uint8_t*> miss_slots_;
    Stats stats_;
};
} // namespace mflashkv::kvcache
