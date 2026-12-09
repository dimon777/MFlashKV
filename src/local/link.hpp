#pragma once
#include "mflashkv/batch.hpp"
#include "mflashkv/nvme.hpp"

// Same-host link: the accelerator reads and writes the NVMe queues in place
// and the SSD moves payload directly to and from the caller's pages.
namespace mflashkv::local {
inline constexpr uint32_t kMaxDepth = 2048;
inline constexpr uint32_t kMaxBuffers = 64;
// Entries of one PRP list page, and the most pages one command carries here.
inline constexpr uint32_t kPrpEntries = 512;

// One registered payload range. dma[i] is the SSD's address of page i.
struct BufferEntry {
    uint64_t base = 0;
    uint64_t pages = 0; // zero marks a free entry
    const uint64_t* dma = nullptr;
};
struct Statistics {
    uint64_t nvme_submitted = 0;
    uint64_t stale_polls = 0;
    uint64_t sq_doorbells = 0;
    uint64_t cq_doorbells = 0;
    uint64_t batches = 0;
    uint64_t failures = 0;
};
struct alignas(64) DeviceLink : IoLinkDevice {
    uint64_t first_block = 0, block_count = 0;
    uint32_t nsid = 0, qid = 0, depth = 0, lba_bytes = 0;
    uint32_t max_polls = 0; // stale CQ polls allowed per wave
    uint32_t fua = 1;       // writes carry Force Unit Access
    nvme::Command* sq = nullptr;
    const volatile nvme::Completion* cq = nullptr;
    // The SSD's registers, or shadow words that a host relay forwards to them.
    volatile uint32_t* sq_doorbell = nullptr;
    volatile uint32_t* cq_doorbell = nullptr;
    const BufferEntry* buffers = nullptr; // kMaxBuffers entries; lkey is index + 1
    // Commands of more than two pages name the rest in a PRP list. SQ slot s
    // owns page s of prp_lists, which the SSD reads at prp_dma[s]. Null when
    // max_pages is at most 2.
    uint64_t* prp_lists = nullptr;
    const uint64_t* prp_dma = nullptr;
    uint32_t max_pages = 1; // most pages in one request

    uint32_t tail = 0, head = 0, phase = 1;
    uint16_t next_cid = 0, base_cid = 0;
    uint32_t count = 0;       // requests in the wave in flight
    uint32_t batch_count = 0; // requests in the batch that owns that wave
    Operation op = Operation::Read;
    uint32_t fault = 0;
    Statistics statistics{};
    uint32_t seen[kMaxDepth / 32]{};
};
} // namespace mflashkv::local
