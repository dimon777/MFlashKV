#include "common.hpp"
#include "mflashkv/hip_kvstore.hpp"
#include <chrono>
#include <random>
#include <vector>

using namespace mflashkv;
using example::check;
using example::number;
namespace io = mflashkv::hip;

namespace {
constexpr uint32_t kBlock = 8192; // the K and V rows of one Qwen4 block
constexpr uint32_t kBatch = 512;  // blocks one layer selects per token

void fill(uint8_t* p, uint64_t id) {
    std::mt19937_64 random(id * 0x9e3779b97f4a7c15ull + 1);
    for (uint32_t i = 0; i < kBlock; i += 8) {
        const uint64_t word = random();
        std::memcpy(p + i, &word, 8);
    }
}
double seconds_since(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}
} // namespace

// Writes BLOCKS 8 KiB blocks to a stripe over the listed controllers through
// a KV block cache of SLOTS blocks, reads them back in random batches and
// compares them. This overwrites the start of every listed SSD.
int main(int argc, char** argv) {
    if (argc < 5) {
        std::fprintf(stderr, "Usage: kvstore_check GPU BLOCKS SLOTS CONTROLLER...\n");
        return 2;
    }
    int exit_code = 0;
    io::StripeStore store(kBlock);
    try {
        const uint64_t blocks = number(argv[2], "BLOCKS");
        const uint32_t slots = uint32_t(number(argv[3], "SLOTS"));
        if (slots < kBatch || blocks < kBatch)
            throw std::runtime_error("BLOCKS and SLOTS must be at least 512");
        std::vector<uint32_t> controllers;
        for (int i = 4; i < argc; ++i)
            controllers.push_back(uint32_t(number(argv[i], "CONTROLLER")));
        io::StripeOptions options;
        options.gpu = int(number(argv[1], "GPU"));
        options.controllers = controllers.data();
        options.drives = uint32_t(controllers.size());
        const char* memory = std::getenv("MFLASHKV_QUEUE_MEMORY");
        const char* doorbell = std::getenv("MFLASHKV_DOORBELL");
        if (memory && !std::strcmp(memory, "host"))
            options.queue_memory = io::QueueMemory::Host;
        if (doorbell && !std::strcmp(doorbell, "direct"))
            options.doorbell = io::DoorbellPath::Direct;
        check(store.open(options), "open");
        if (blocks > store.blocks())
            throw std::runtime_error("The stripe holds " + std::to_string(store.blocks()) + " blocks");

        kvcache::BlockCache cache(store, slots, kBlock);
        if (!cache.valid())
            throw std::runtime_error("Cannot allocate the cache slots");

        std::vector<uint8_t> data(size_t(kBatch) * kBlock);
        std::vector<uint64_t> ids(kBatch);
        std::vector<const uint8_t*> pointers(kBatch);
        auto start = std::chrono::steady_clock::now();
        for (uint64_t first = 0; first < blocks; first += kBatch) {
            const uint32_t n = uint32_t(std::min<uint64_t>(kBatch, blocks - first));
            for (uint32_t i = 0; i < n; ++i) {
                ids[i] = first + i;
                pointers[i] = data.data() + size_t(i) * kBlock;
                fill(data.data() + size_t(i) * kBlock, ids[i]);
            }
            check(cache.put(ids.data(), pointers.data(), n), "put");
        }
        double elapsed = seconds_since(start);
        std::printf("wrote %llu blocks: %.0f blocks/s, %.0f MiB/s\n", static_cast<unsigned long long>(blocks),
                    blocks / elapsed, blocks / elapsed * kBlock / (1 << 20));

        // Uniform draws: with fewer slots than blocks most of them miss.
        const uint32_t rounds = 200;
        std::mt19937_64 random(7);
        const auto before = cache.stats();
        start = std::chrono::steady_clock::now();
        for (uint32_t round = 0; round < rounds; ++round) {
            for (auto& id : ids)
                id = random() % blocks;
            check(cache.acquire(ids.data(), kBatch, pointers.data()), "acquire");
            for (uint32_t i = 0; i < kBatch; ++i) {
                fill(data.data(), ids[i]);
                if (std::memcmp(data.data(), pointers[i], kBlock))
                    throw std::runtime_error("Block " + std::to_string(ids[i]) + " differs");
            }
        }
        elapsed = seconds_since(start);
        const uint64_t misses = cache.stats().misses - before.misses;
        std::printf("read %u batches of %u blocks, all correct: %llu misses, %.2f ms per batch", rounds, kBatch,
                    static_cast<unsigned long long>(misses), elapsed / rounds * 1e3);
        if (misses)
            std::printf(", %.1f us per miss including the comparison", elapsed / misses * 1e6);
        std::printf("\n");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        exit_code = 1;
    }
    if (int rc = store.close()) {
        std::fprintf(stderr, "close: %s\n", std::strerror(-rc));
        return 1;
    }
    return exit_code;
}
