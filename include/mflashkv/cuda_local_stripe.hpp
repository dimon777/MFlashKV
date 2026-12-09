#pragma once
#include "cuda_local.hpp"

// Several same-host SSDs presented as one block range: RAID 0 with a stripe
// unit of one 4 KiB block. Logical block b is block b / drives on drive
// b % drives, so the drive order is part of the on-disk layout. There is no
// redundancy: losing one drive loses the range.
namespace mflashkv::cuda_local {
struct StripeState;

struct StripeOptions {
    int gpu = 0;
    const char* target = "/dev/mflashkv_target";
    // Drive order: each entry is an SSD's index in the target module's bdfs
    // list. One to eight distinct entries.
    const uint32_t* controllers = nullptr;
    uint32_t drives = 0;
    uint32_t qid = 1;      // the queue used on every drive
    uint32_t capacity = 0; // most requests in one batch
    QueueMemory queue_memory = QueueMemory::Device;
    DoorbellPath doorbell = DoorbellPath::Direct;
    uint32_t relay_idle_us = 50;
    uint32_t max_polls = 50000000;
    bool fua = true; // as ContextOptions::fua
};
struct Stripe {
    StripeState* state = nullptr;
    uint32_t drives = 0;
    uint64_t block_count = 0; // drives times the smallest drive's blocks
    // Most pages in one request. One when there are several drives: the stripe
    // unit is one block, so a longer request would span drives.
    uint32_t max_pages = 1;
    Stripe() = default;
    Stripe(const Stripe&) = delete;
    Stripe& operator=(const Stripe&) = delete;
};
// Memory every drive can address. Requests carry view.lkey, which is valid
// for this stripe only.
struct StripeBuffer {
    Stripe* stripe = nullptr;
    BufferView view{};
    uint8_t* host = nullptr; // allocate_stripe_host_buffer: the same pages in this process
    StripeBuffer() = default;
    StripeBuffer(const StripeBuffer&) = delete;
    StripeBuffer& operator=(const StripeBuffer&) = delete;
};
// A batch in logical blocks: device arrays as in IoBatch, without a link.
struct StripeBatch {
    RequestView requests{};
    IoStatus* results = nullptr;
};

// Host calls on one stripe follow the rules of the context calls in
// cuda_local.hpp. The stripe owns every listed controller until close_stripe.
[[nodiscard]] int open_stripe(const StripeOptions&, Stripe*);
// As register_buffer and allocate_host_buffer, for all drives at once. Each
// uses one of the 64 registrations of every drive.
[[nodiscard]] int register_stripe_buffer(Stripe*, void* gpu_address, size_t bytes, StripeBuffer*);
[[nodiscard]] int allocate_stripe_host_buffer(Stripe*, size_t bytes, StripeBuffer*);
[[nodiscard]] int unregister_stripe_buffer(StripeBuffer*);
// Stops every controller. Reload the target module before opening again.
[[nodiscard]] int close_stripe(Stripe*);

// Enqueue submit, then finish with the same batch, in stream order. A stripe
// runs one batch at a time. results[i] describes items[i]; an invalid request
// rejects the wave it falls in on its own drive only.
[[nodiscard]] int submit_stripe(Stripe*, const StripeBatch&, cudaStream_t stream, Operation op);
[[nodiscard]] int finish_stripe(Stripe*, const StripeBatch&, cudaStream_t stream);
} // namespace mflashkv::cuda_local
