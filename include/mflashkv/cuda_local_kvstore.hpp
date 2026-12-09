#pragma once
#include "cuda_local_stripe.hpp"
#include "kvcache.hpp"

// The KV block cache's store on same-host SSDs: block `id` is the logical
// 4 KiB blocks id * pages .. id * pages + pages - 1 of a stripe, where pages
// is block_bytes / 4096. The cache's slots are pinned host pages that the
// SSDs read into and write from directly, on commands the GPU issues. On a
// single drive a block travels in one NVMe command where the drive takes that
// many pages; otherwise in the largest commands it takes.
//
// A block that was never written reads as whatever the SSD holds there.
namespace mflashkv::cuda_local {
class StripeStore final : public kvcache::Store {
  public:
    // block_bytes is a multiple of 4096.
    explicit StripeStore(uint32_t block_bytes);
    StripeStore(const StripeStore&) = delete;
    StripeStore& operator=(const StripeStore&) = delete;
    ~StripeStore() override;

    // Takes the listed SSDs. options.capacity is the most 4 KiB blocks in one
    // GPU batch; zero selects 8192. options.fua is ignored: a cache's blocks
    // need not survive a power loss, so writes go without Force Unit Access.
    [[nodiscard]] int open(StripeOptions options);
    // Stops the SSDs and releases the slots. Reload the target module before
    // opening again.
    [[nodiscard]] int close();
    uint64_t blocks() const; // blocks of block_bytes that the stripe holds

    // At most 64 MiB or the kernel's udmabuf limit per call, in whole pages.
    // Each call uses one of the 64 registrations of every drive.
    uint8_t* allocate(size_t bytes) override;
    size_t max_allocation() const override;
    // Every pointer lies in memory that allocate returned.
    int read(const uint64_t* ids, uint8_t* const* dst, uint32_t n) override;
    int write(const uint64_t* ids, const uint8_t* const* src, uint32_t n) override;

  private:
    struct State;
    int run(const uint64_t* ids, const uint8_t* const* pages, uint32_t n, Operation op);
    uint32_t block_bytes_;
    State* state_ = nullptr;
};
} // namespace mflashkv::cuda_local
