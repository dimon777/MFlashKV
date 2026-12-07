#include "mflashkv/hip.hpp"
#include "../local/protocol.hpp"
#include <hip/hip_runtime.h>

namespace mflashkv::hip {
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
int launch_status() {
    return hipGetLastError() == hipSuccess ? 0 : -EIO;
}
} // namespace

int submit_batches(const IoBatch* batches, uint32_t n, hipStream_t stream, Operation op) {
    if (!n)
        return 0;
    if (!batches || (op != Operation::Read && op != Operation::Write))
        return -EINVAL;
    hipLaunchKernelGGL(issue, dim3(n), dim3(kLanes), 0, stream, batches, op);
    return launch_status();
}

int finish_batches(const IoBatch* batches, uint32_t n, hipStream_t stream) {
    if (!n)
        return 0;
    if (!batches)
        return -EINVAL;
    hipLaunchKernelGGL(complete, dim3(n), dim3(kLanes), 0, stream, batches);
    return launch_status();
}
} // namespace mflashkv::hip
