// Checks the KV block cache against a reference LRU model, on host memory
// and on a file.
#include "mflashkv/kvcache.hpp"
#include <algorithm>
#include <cstdio>
#include <list>
#include <random>
#include <string>

using namespace mflashkv::kvcache;

#define REQUIRE(condition)                                                   \
    do {                                                                     \
        if (!(condition)) {                                                  \
            std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #condition); \
            std::exit(1);                                                    \
        }                                                                    \
    } while (0)

namespace {
// Every byte of a block is determined by its ID and a version.
void fill(uint8_t* block, uint32_t bytes, uint64_t id, uint32_t version) {
    for (uint32_t i = 0; i < bytes; ++i)
        block[i] = uint8_t(id * 131 + i * 7 + version);
}
bool holds(const uint8_t* block, uint32_t bytes, uint64_t id, uint32_t version) {
    for (uint32_t i = 0; i < bytes; ++i)
        if (block[i] != uint8_t(id * 131 + i * 7 + version))
            return false;
    return true;
}

// Counts store traffic so the test can tell hits from misses.
struct CountingStore final : Store {
    Store& inner;
    uint64_t reads = 0, writes = 0;
    bool fail_reads = false;
    explicit CountingStore(Store& s) : inner(s) {}
    uint8_t* allocate(size_t bytes) override { return inner.allocate(bytes); }
    size_t max_allocation() const override { return inner.max_allocation(); }
    int read(const uint64_t* ids, uint8_t* const* dst, uint32_t n) override {
        if (fail_reads)
            return -EIO;
        reads += n;
        return inner.read(ids, dst, n);
    }
    int write(const uint64_t* ids, const uint8_t* const* src, uint32_t n) override {
        writes += n;
        return inner.write(ids, src, n);
    }
};

// A store that hands out small allocations, as one over pinned buffers does.
struct SmallArenas final : Store {
    MemoryStore inner;
    size_t limit;
    uint32_t allocations = 0;
    SmallArenas(uint32_t block_bytes, size_t limit) : inner(block_bytes), limit(limit) {}
    uint8_t* allocate(size_t bytes) override {
        ++allocations;
        return bytes <= limit ? inner.allocate(bytes) : nullptr;
    }
    size_t max_allocation() const override { return limit; }
    int read(const uint64_t* ids, uint8_t* const* dst, uint32_t n) override { return inner.read(ids, dst, n); }
    int write(const uint64_t* ids, const uint8_t* const* src, uint32_t n) override { return inner.write(ids, src, n); }
};

void put_block(BlockCache& cache, uint64_t id, uint32_t version) {
    std::vector<uint8_t> data(cache.block_bytes());
    fill(data.data(), cache.block_bytes(), id, version);
    const uint8_t* source = data.data();
    REQUIRE(!cache.put(&id, &source, 1));
}

// Random batches against a reference list that is kept in exact LRU order.
void test_lru(Store& backing, uint32_t slots, uint32_t block_bytes, uint32_t universe, uint32_t batch) {
    CountingStore store(backing);
    BlockCache cache(store, slots, block_bytes);
    REQUIRE(cache.valid());
    std::list<uint64_t> order; // hot to cold
    const auto reference_touch = [&](uint64_t id) {
        const auto at = std::find(order.begin(), order.end(), id);
        const bool hit = at != order.end();
        if (hit)
            order.erase(at);
        else if (order.size() == slots)
            order.pop_back();
        order.push_front(id);
        return hit;
    };
    for (uint64_t id = 0; id < universe; ++id) {
        put_block(cache, id, 0);
        reference_touch(id);
    }
    REQUIRE(store.writes == universe);

    std::mt19937 random(slots * 7919 + universe);
    std::vector<uint64_t> ids(batch);
    std::vector<const uint8_t*> out(batch);
    for (int round = 0; round < 400; ++round) {
        // Skewed draws, so batches repeat blocks and mix hits with misses.
        for (auto& id : ids)
            id = uint64_t(random() % universe) * (random() % 4 ? 1 : 0) + random() % 3;
        for (auto& id : ids)
            id %= universe;
        // The cache serves a batch's hits before its misses.
        uint64_t expected_misses = 0;
        std::vector<uint64_t> missing;
        for (uint64_t id : ids)
            if (std::find(order.begin(), order.end(), id) != order.end())
                reference_touch(id);
            else
                missing.push_back(id);
        for (uint64_t id : missing)
            expected_misses += !reference_touch(id);
        const uint64_t before = store.reads;
        REQUIRE(!cache.acquire(ids.data(), batch, out.data()));
        REQUIRE(store.reads - before == expected_misses);
        for (uint32_t i = 0; i < batch; ++i)
            REQUIRE(holds(out[i], block_bytes, ids[i], 0));
    }
    REQUIRE(cache.stats().misses == store.reads);
    REQUIRE(cache.stats().hits + cache.stats().misses >= 400);

    // A rewritten block is served in its new version, cached or not.
    put_block(cache, 1, 9);
    uint64_t id = 1;
    REQUIRE(!cache.acquire(&id, 1, out.data()) && holds(out[0], block_bytes, 1, 9));
    cache.clear();
    REQUIRE(!cache.acquire(&id, 1, out.data()) && holds(out[0], block_bytes, 1, 9));
}

void test_errors() {
    MemoryStore memory(4096);
    CountingStore store(memory);
    BlockCache cache(store, 4, 4096);
    std::vector<uint64_t> ids{0, 1, 2, 3, 4};
    std::vector<const uint8_t*> out(5);
    REQUIRE(cache.acquire(ids.data(), 5, out.data()) == -ENOSPC);
    // A block that was never written.
    REQUIRE(cache.acquire(ids.data(), 1, out.data()) == -ENOENT);
    put_block(cache, 0, 3);
    put_block(cache, 1, 3);
    cache.clear();
    // A failed read leaves no block behind that later looks cached.
    store.fail_reads = true;
    REQUIRE(cache.acquire(ids.data(), 2, out.data()) == -EIO);
    store.fail_reads = false;
    const uint64_t before = store.reads;
    REQUIRE(!cache.acquire(ids.data(), 2, out.data()));
    REQUIRE(store.reads - before == 2 && holds(out[0], 4096, 0, 3) && holds(out[1], 4096, 1, 3));
}
} // namespace

int main(int argc, char** argv) {
    for (uint32_t slots : {1u, 5u, 64u}) {
        MemoryStore memory(512);
        test_lru(memory, slots, 512, 200, std::min(slots, 9u));
    }
    {
        MemoryStore memory(8192);
        test_lru(memory, 300, 8192, 257, 40);
    }
    // Slots spread over allocations of three and a half blocks at most.
    {
        SmallArenas small(512, 1800);
        test_lru(small, 10, 512, 200, 7);
        REQUIRE(small.allocations == 4);
        SmallArenas tiny(512, 100);
        REQUIRE(!BlockCache(tiny, 4, 512).valid());
    }
    // A file, through the page cache and around it where the filesystem allows.
    const std::string path = std::string(argc > 1 ? argv[1] : "build/test") + "/kvcache_test.bin";
    for (bool direct : {false, true}) {
        FileStore file(8192);
        const int rc = file.open(path.c_str(), direct);
        if (rc == -EINVAL && direct) {
            std::puts("kv cache: direct I/O unsupported here, skipped");
            continue;
        }
        REQUIRE(!rc);
        test_lru(file, 32, 8192, 100, 16);
    }
    // Large calls are shared between the store's threads; one thread does them alone.
    for (uint32_t threads : {1u, 3u, 16u}) {
        FileStore file(4096, threads);
        REQUIRE(!file.open(path.c_str(), false));
        test_lru(file, 512, 4096, 2000, 300);
        // A block past the end of the file fails the call on any thread.
        std::vector<uint64_t> ids(64);
        std::vector<uint8_t*> dst(64);
        uint8_t* memory = file.allocate(64 * 4096);
        for (uint32_t i = 0; i < 64; ++i) {
            ids[i] = i == 40 ? 1u << 30 : i;
            dst[i] = memory + i * 4096;
        }
        REQUIRE(file.read(ids.data(), dst.data(), 64) == -ENOENT);
        ids[40] = 40;
        REQUIRE(!file.read(ids.data(), dst.data(), 64));
    }
    std::remove(path.c_str());
    test_errors();
    std::puts("kv cache: all tests passed");
    return 0;
}
