#include "mflashkv/cuda_local.hpp"
#include "../local/protocol.hpp"
#include <cuda_runtime.h>

namespace mflashkv::cuda_local {
namespace {
// Lanes that build commands for one link. Lane 0 alone polls the queue.
constexpr uint32_t kLanes = 64;

struct Barrier {
    __device__ void operator()() const { __syncthreads(); }
};
__global__ void issue(const IoBatch* batches, Operation op) {
    __shared__ local::Shared shared;
    local::submit(batches[blockIdx.x], local::Lane{threadIdx.x, blockDim.x}, op, &shared, Barrier{});
}
__global__ void complete(const IoBatch* batches) {
    __shared__ local::Shared shared;
    local::finish(batches[blockIdx.x], local::Lane{threadIdx.x, blockDim.x}, &shared, Barrier{});
}
int launch_status(cudaError_t e) {
    if (e == cudaSuccess)
        return 0;
    if (e == cudaErrorStreamCaptureInvalidated || e == cudaErrorStreamCaptureUnsupported)
        return -ECANCELED;
    return -EIO;
}
} // namespace

int submit_batches(const IoBatch* batches, uint32_t n, cudaStream_t stream, Operation op) {
    if (!n)
        return 0;
    if (!batches || (op != Operation::Read && op != Operation::Write))
        return -EINVAL;
    issue<<<n, kLanes, 0, stream>>>(batches, op);
    return launch_status(cudaGetLastError());
}

int finish_batches(const IoBatch* batches, uint32_t n, cudaStream_t stream) {
    if (!n)
        return 0;
    if (!batches)
        return -EINVAL;
    complete<<<n, kLanes, 0, stream>>>(batches);
    return launch_status(cudaGetLastError());
}
} // namespace mflashkv::cuda_local
