#include "mflashkv/cuda_local_kvstore.hpp"
#include <cuda_runtime.h>
#include <cstdio>
#include <memory>
#include <new>
#include <vector>

namespace mflashkv::cuda_local {
namespace {
constexpr uint32_t kDefaultCapacity = 8192;
int status(cudaError_t e) {
    return e == cudaSuccess ? 0 : e == cudaErrorMemoryAllocation ? -ENOMEM : -EIO;
}
// The kernel refuses a larger udmabuf.
size_t udmabuf_limit() {
    size_t megabytes = 64;
    if (FILE* f = std::fopen("/sys/module/udmabuf/parameters/size_limit_mb", "r")) {
        unsigned long value = 0;
        if (std::fscanf(f, "%lu", &value) == 1 && value)
            megabytes = value;
        std::fclose(f);
    }
    return megabytes << 20;
}
} // namespace

struct StripeStore::State {
    int gpu = 0;
    Stripe stripe;
    uint32_t capacity = 0;
    size_t arena_limit = 0;
    cudaStream_t stream = nullptr;
    IoRequest* d_requests = nullptr;
    uint32_t* d_count = nullptr;
    IoStatus* d_results = nullptr;
    std::vector<std::unique_ptr<StripeBuffer>> arenas;
    std::vector<IoRequest> requests;
    std::vector<IoStatus> results;
};

StripeStore::StripeStore(uint32_t block_bytes) : block_bytes_(block_bytes) {}
StripeStore::~StripeStore() {
    (void)close();
}

int StripeStore::open(StripeOptions options) {
    if (state_ || !block_bytes_ || block_bytes_ % kBlockBytes)
        return -EINVAL;
    if (!options.capacity)
        options.capacity = kDefaultCapacity;
    if (options.capacity < block_bytes_ / kBlockBytes)
        return -EINVAL;
    options.fua = false;
    auto* s = new (std::nothrow) State;
    if (!s)
        return -ENOMEM;
    state_ = s;
    s->gpu = options.gpu;
    s->capacity = options.capacity;
    s->arena_limit = udmabuf_limit() / block_bytes_ * block_bytes_;
    int rc = open_stripe(options, &s->stripe);
    void* p = nullptr;
    if (!rc)
        rc = status(cudaStreamCreate(&s->stream));
    if (!rc && !(rc = status(cudaMalloc(&p, s->capacity * sizeof(IoRequest)))))
        s->d_requests = static_cast<IoRequest*>(p);
    if (!rc && !(rc = status(cudaMalloc(&p, sizeof(uint32_t)))))
        s->d_count = static_cast<uint32_t*>(p);
    if (!rc && !(rc = status(cudaMalloc(&p, s->capacity * sizeof(IoStatus)))))
        s->d_results = static_cast<IoStatus*>(p);
    if (rc) {
        const int cleanup = close();
        return cleanup ? cleanup : rc;
    }
    s->requests.resize(s->capacity);
    s->results.resize(s->capacity);
    return 0;
}

int StripeStore::close() {
    auto* s = state_;
    if (!s)
        return 0;
    // The SSDs stop before the memory they address goes away.
    if (int rc = close_stripe(&s->stripe))
        return rc;
    (void)cudaFree(s->d_requests);
    (void)cudaFree(s->d_count);
    (void)cudaFree(s->d_results);
    if (s->stream)
        (void)cudaStreamDestroy(s->stream);
    delete s;
    state_ = nullptr;
    return 0;
}

uint64_t StripeStore::blocks() const {
    return state_ ? state_->stripe.block_count / (block_bytes_ / kBlockBytes) : 0;
}

size_t StripeStore::max_allocation() const {
    return state_ ? state_->arena_limit : 0;
}

uint8_t* StripeStore::allocate(size_t bytes) {
    if (!state_ || !bytes || bytes % kBlockBytes || bytes > state_->arena_limit)
        return nullptr;
    auto buffer = std::make_unique<StripeBuffer>();
    if (allocate_stripe_host_buffer(&state_->stripe, bytes, buffer.get()))
        return nullptr;
    state_->arenas.push_back(std::move(buffer));
    return state_->arenas.back()->host;
}

int StripeStore::read(const uint64_t* ids, uint8_t* const* dst, uint32_t n) {
    return run(ids, dst, n, Operation::Read);
}
int StripeStore::write(const uint64_t* ids, const uint8_t* const* src, uint32_t n) {
    return run(ids, src, n, Operation::Write);
}

int StripeStore::run(const uint64_t* ids, const uint8_t* const* pages, uint32_t n, Operation op) {
    auto* s = state_;
    if (!s)
        return -EINVAL;
    // This may be a thread that has not used the GPU yet.
    if (int rc = status(cudaSetDevice(s->gpu)))
        return rc;
    const uint32_t per_block = block_bytes_ / kBlockBytes;
    // Pages per NVMe command: the whole block where the stripe takes that many,
    // else the largest part of it. Fewer, larger commands measured faster than
    // many small ones for reads of every size.
    uint32_t span = 1;
    while (span * 2 <= s->stripe.max_pages && per_block % (span * 2) == 0)
        span *= 2;
    const uint32_t per_request = per_block / span;
    const uint32_t blocks_per_batch = s->capacity / per_request;
    const uint64_t limit = blocks();
    const StripeBatch batch{{s->d_requests, s->d_count, s->capacity}, s->d_results};
    for (uint32_t done = 0; done < n;) {
        const uint32_t take = std::min(n - done, blocks_per_batch);
        uint32_t count = 0;
        for (uint32_t i = done; i < done + take; ++i) {
            if (ids[i] >= limit)
                return -ENOSPC;
            // The slot's device address, through the allocation that holds it.
            const StripeBuffer* arena = nullptr;
            for (const auto& a : s->arenas)
                if (pages[i] >= a->host && pages[i] + block_bytes_ <= a->host + a->view.bytes)
                    arena = a.get();
            if (!arena)
                return -EFAULT;
            uint8_t* address = arena->view.address + (pages[i] - arena->host);
            for (uint32_t k = 0; k < per_block; k += span)
                s->requests[count++] = {ids[i] * per_block + k, address + size_t(k) * kBlockBytes, arena->view.lkey, span};
        }
        if (int rc = status(cudaMemcpyAsync(s->d_requests, s->requests.data(), count * sizeof(IoRequest),
                                            cudaMemcpyHostToDevice, s->stream)))
            return rc;
        if (int rc = status(cudaMemcpyAsync(s->d_count, &count, sizeof(count), cudaMemcpyHostToDevice, s->stream)))
            return rc;
        if (int rc = submit_stripe(&s->stripe, batch, s->stream, op))
            return rc;
        if (int rc = finish_stripe(&s->stripe, batch, s->stream))
            return rc;
        if (int rc = status(cudaMemcpyAsync(s->results.data(), s->d_results, count * sizeof(IoStatus),
                                            cudaMemcpyDeviceToHost, s->stream)))
            return rc;
        if (int rc = status(cudaStreamSynchronize(s->stream)))
            return rc;
        for (uint32_t i = 0; i < count; ++i)
            if (s->results[i].code != IoCode::Success)
                return -EIO;
        done += take;
    }
    return 0;
}
} // namespace mflashkv::cuda_local
