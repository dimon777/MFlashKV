#include "mflashkv/cuda_local_stripe.hpp"
#include "mflashkv/target_uapi.h"
#include "../local/stripe.hpp"
#include <cuda_runtime.h>
#include <new>
#include <vector>

namespace mflashkv::cuda_local {
namespace {
using local::kMaxBuffers;
constexpr uint32_t kMaxDrives = MFLASHKV_MAX_TARGETS;

struct Barrier {
    __device__ void operator()() const { __syncthreads(); }
};
__global__ void split(local::StripeMap map, RequestView in) {
    __shared__ uint32_t offsets[local::kStripeLanes];
    local::scatter(map, blockIdx.x, in, local::Lane{threadIdx.x, blockDim.x}, offsets, Barrier{});
}
__global__ void merge(local::StripeMap map, RequestView in, IoStatus* out) {
    local::gather(map, blockIdx.x, in, out, local::Lane{threadIdx.x, blockDim.x});
}
int launch_status(cudaError_t e) {
    if (e == cudaSuccess)
        return 0;
    if (e == cudaErrorStreamCaptureInvalidated || e == cudaErrorStreamCaptureUnsupported)
        return -ECANCELED;
    return -EIO;
}
int status(cudaError_t e) {
    return e == cudaSuccess ? 0 : e == cudaErrorMemoryAllocation ? -ENOMEM : -EIO;
}
template <class T> int device_alloc(T** out, size_t count) {
    void* p = nullptr;
    const int rc = status(cudaMalloc(&p, count * sizeof(T)));
    *out = static_cast<T*>(p);
    return rc;
}
} // namespace

struct StripeState {
    uint32_t drives = 0;
    IoContext* contexts[kMaxDrives]{};
    IoLink links[kMaxDrives];
    local::StripeMap map{};
    IoBatch* d_batches = nullptr;
    // Host image and device copy of StripeMap::lkeys.
    uint32_t lkeys[kMaxDrives * kMaxBuffers]{};
    uint32_t* d_lkeys = nullptr;
    // Row k holds each drive's registration behind logical lkey k + 1.
    IoBuffer buffers[kMaxBuffers][kMaxDrives];
    bool used[kMaxBuffers]{};
};

namespace {
int upload_lkeys(StripeState* s) {
    return status(cudaMemcpy(s->d_lkeys, s->lkeys, sizeof(s->lkeys), cudaMemcpyHostToDevice));
}
int allocate_scratch(StripeState* s, uint32_t capacity, uint64_t drive_blocks) {
    auto& m = s->map;
    const size_t entries = size_t(s->drives) * capacity;
    if (int rc = device_alloc(&m.items, entries))
        return rc;
    if (int rc = device_alloc(&m.results, entries))
        return rc;
    if (int rc = device_alloc(&m.origin, entries))
        return rc;
    if (int rc = device_alloc(&m.counts, s->drives))
        return rc;
    if (int rc = device_alloc(&s->d_lkeys, kMaxDrives * kMaxBuffers))
        return rc;
    if (int rc = device_alloc(&s->d_batches, s->drives))
        return rc;
    m.drives = s->drives;
    m.capacity = capacity;
    m.block_count = drive_blocks * s->drives;
    m.lkeys = s->d_lkeys;
    std::vector<IoBatch> batches(s->drives);
    for (uint32_t d = 0; d < s->drives; ++d)
        batches[d] = {s->links[d].device,
                      {m.items + size_t(d) * capacity, m.counts + d, capacity},
                      m.results + size_t(d) * capacity};
    if (int rc = status(cudaMemset(m.counts, 0, s->drives * sizeof(uint32_t))))
        return rc;
    if (int rc = upload_lkeys(s))
        return rc;
    return status(cudaMemcpy(s->d_batches, batches.data(), s->drives * sizeof(IoBatch), cudaMemcpyHostToDevice));
}
// Hide the logical lkey from device code, then release each drive's registration.
int drop_buffer(StripeState* s, uint32_t slot) {
    for (uint32_t d = 0; d < s->drives; ++d)
        s->lkeys[d * kMaxBuffers + slot] = 0;
    if (int rc = upload_lkeys(s))
        return rc;
    for (uint32_t d = 0; d < s->drives; ++d)
        if (s->buffers[slot][d].context)
            if (int rc = unregister_buffer(&s->buffers[slot][d]))
                return rc;
    s->used[slot] = false;
    return 0;
}
// `add(d, buffer)` registers the memory with drive d.
template <class Add> int add_buffer(Stripe* stripe, StripeBuffer* out, Add add) {
    if (!stripe || !stripe->state || !out || out->stripe)
        return -EINVAL;
    auto* s = stripe->state;
    uint32_t slot = 0;
    while (slot < kMaxBuffers && s->used[slot])
        ++slot;
    if (slot == kMaxBuffers)
        return -ENOSPC;
    s->used[slot] = true;
    int rc = 0;
    for (uint32_t d = 0; d < s->drives && !rc; ++d) {
        rc = add(d, &s->buffers[slot][d]);
        if (!rc)
            s->lkeys[d * kMaxBuffers + slot] = s->buffers[slot][d].view.lkey;
    }
    if (!rc)
        rc = upload_lkeys(s);
    if (rc) {
        (void)drop_buffer(s, slot);
        return rc;
    }
    out->stripe = stripe;
    out->view = s->buffers[slot][0].view;
    out->view.lkey = slot + 1;
    out->host = s->buffers[slot][0].host;
    return 0;
}
bool valid_batch(const Stripe* stripe, const StripeBatch& b) {
    return stripe && stripe->state && b.requests.items && b.requests.count && b.results && b.requests.capacity &&
           b.requests.capacity <= stripe->state->map.capacity;
}
} // namespace

int open_stripe(const StripeOptions& options, Stripe* out) {
    if (!out || out->state || !options.controllers || !options.drives || options.drives > kMaxDrives ||
        !options.capacity)
        return -EINVAL;
    for (uint32_t d = 0; d < options.drives; ++d)
        for (uint32_t e = 0; e < d; ++e)
            if (options.controllers[d] == options.controllers[e])
                return -EINVAL;
    auto* s = new (std::nothrow) StripeState;
    if (!s)
        return -ENOMEM;
    s->drives = options.drives;
    out->state = s;
    int rc = 0;
    uint64_t drive_blocks = UINT64_MAX;
    for (uint32_t d = 0; d < s->drives && !rc; ++d) {
        ContextOptions context;
        context.gpu = options.gpu;
        context.target = options.target;
        context.controller = options.controllers[d];
        context.queue_memory = options.queue_memory;
        context.doorbell = options.doorbell;
        context.relay_idle_us = options.relay_idle_us;
        context.max_polls = options.max_polls;
        context.fua = options.fua;
        rc = create_context(context, &s->contexts[d]);
        LinkOptions link;
        link.qid = options.qid;
        if (!rc)
            rc = open_link(s->contexts[d], link, &s->links[d]);
        if (!rc && s->links[d].block_count < drive_blocks)
            drive_blocks = s->links[d].block_count;
    }
    if (!rc)
        rc = allocate_scratch(s, options.capacity, drive_blocks);
    if (rc) {
        const int cleanup = close_stripe(out);
        return cleanup ? cleanup : rc;
    }
    out->drives = s->drives;
    out->block_count = s->map.block_count;
    out->max_pages = s->drives == 1 ? s->links[0].max_pages : 1;
    return 0;
}

int register_stripe_buffer(Stripe* stripe, void* address, size_t bytes, StripeBuffer* out) {
    return add_buffer(stripe, out, [&](uint32_t d, IoBuffer* buffer) {
        return register_buffer(stripe->state->contexts[d], address, bytes, buffer);
    });
}

int allocate_stripe_host_buffer(Stripe* stripe, size_t bytes, StripeBuffer* out) {
    IoBuffer* first = nullptr;
    return add_buffer(stripe, out, [&](uint32_t d, IoBuffer* buffer) {
        if (d)
            return share_host_buffer(stripe->state->contexts[d], *first, buffer);
        first = buffer;
        return allocate_host_buffer(stripe->state->contexts[0], bytes, buffer);
    });
}

int unregister_stripe_buffer(StripeBuffer* buffer) {
    if (!buffer || !buffer->stripe || !buffer->stripe->state || !buffer->view.lkey ||
        buffer->view.lkey > kMaxBuffers || !buffer->stripe->state->used[buffer->view.lkey - 1])
        return -EINVAL;
    if (int rc = drop_buffer(buffer->stripe->state, buffer->view.lkey - 1))
        return rc;
    buffer->stripe = nullptr;
    buffer->view = {};
    buffer->host = nullptr;
    return 0;
}

int close_stripe(Stripe* stripe) {
    if (!stripe)
        return -EINVAL;
    auto* s = stripe->state;
    if (!s)
        return 0;
    // Each close waits for device work before it stops its controller. Drive
    // 0 owns the shared host buffers and goes last.
    for (uint32_t d = kMaxDrives; d-- > 0;)
        if (int rc = close_context(&s->contexts[d]))
            return rc;
    (void)cudaFree(s->map.items);
    (void)cudaFree(s->map.results);
    (void)cudaFree(s->map.origin);
    (void)cudaFree(s->map.counts);
    (void)cudaFree(s->d_lkeys);
    (void)cudaFree(s->d_batches);
    delete s;
    stripe->state = nullptr;
    stripe->drives = 0;
    stripe->max_pages = 1;
    stripe->block_count = 0;
    return 0;
}

int submit_stripe(Stripe* stripe, const StripeBatch& batch, cudaStream_t stream, Operation op) {
    if (!valid_batch(stripe, batch) || (op != Operation::Read && op != Operation::Write))
        return -EINVAL;
    const auto* s = stripe->state;
    split<<<s->drives, local::kStripeLanes, 0, stream>>>(s->map, batch.requests);
    if (int rc = launch_status(cudaGetLastError()))
        return rc;
    return submit_batches(s->d_batches, s->drives, stream, op);
}

int finish_stripe(Stripe* stripe, const StripeBatch& batch, cudaStream_t stream) {
    if (!valid_batch(stripe, batch))
        return -EINVAL;
    const auto* s = stripe->state;
    if (int rc = finish_batches(s->d_batches, s->drives, stream))
        return rc;
    merge<<<s->drives, local::kStripeLanes, 0, stream>>>(s->map, batch.requests, batch.results);
    return launch_status(cudaGetLastError());
}
} // namespace mflashkv::cuda_local
