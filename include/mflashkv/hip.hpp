#pragma once
#include "batch.hpp"
#include <hip/hip_runtime_api.h>
#include <cerrno>
#include <cstddef>
#include <type_traits>

// AMD HIP initiator for an SSD on the same host. There is no NIC: the GPU
// builds NVMe commands in the queue itself and the SSD transfers each block
// directly to or from the caller's GPU page.
namespace mflashkv::hip {
struct IoContext;

// Where the NVMe submission and completion queues live.
enum class QueueMemory : uint32_t {
    Device, // GPU memory exported to the SSD as a DMA-BUF
    Host,   // pinned host memory that the GPU maps
};
// How the GPU's queue tail and head values reach the SSD's doorbell registers.
enum class DoorbellPath : uint32_t {
    Relay,  // the GPU writes shadow words in host memory; a host thread forwards them
    Direct, // the GPU writes the registers; needs a runtime that maps I/O memory
};

struct ContextOptions {
    int gpu = 0;
    const char* target = "/dev/mflashkv_target";
    uint32_t controller = 0; // index of the SSD in the target module's bdfs list
    QueueMemory queue_memory = QueueMemory::Device;
    DoorbellPath doorbell = DoorbellPath::Relay;
    // The relay spins while doorbells arrive, then sleeps this long between
    // scans. Zero keeps one core spinning.
    uint32_t relay_idle_us = 50;
    // Stale NVMe CQ polls allowed per wave before the link faults. HIP device
    // code has no clock, so this bounds the wait by iterations.
    uint32_t max_polls = 50000000;
};
struct LinkOptions {
    uint32_t qid = 1;
    uint64_t first_block = 0;
    uint64_t block_count = 0; // zero selects the remainder of the namespace
};

// Borrowed GPU memory that the SSD can address. Requests carry the lkey of
// the registration that covers their page.
struct BufferView {
    uint8_t* address = nullptr;
    uint64_t bytes = 0;
    uint32_t lkey = 0;
};
static_assert(std::is_trivially_copyable_v<BufferView>);
struct IoBuffer {
    IoContext* context = nullptr;
    BufferView view{};
    IoBuffer() = default;
    IoBuffer(const IoBuffer&) = delete;
    IoBuffer& operator=(const IoBuffer&) = delete;
};
struct IoLink {
    IoContext* context = nullptr;
    IoLinkDevice* device = nullptr; // store in IoBatch::link
    uint32_t qid = 0, depth = 0, lba_bytes = 0;
    uint64_t first_block = 0, block_count = 0;
    IoLink() = default;
    IoLink(const IoLink&) = delete;
    IoLink& operator=(const IoLink&) = delete;
};

// Host calls on one context are serialized by the caller and made while no
// submit or finish kernel is running. Each returns 0 or a negative errno.
// The context owns the SSD controller from its first registration until
// close_context; the process needs CAP_SYS_RAWIO.
[[nodiscard]] int create_context(const ContextOptions&, IoContext**);
// A page-aligned range of hipMalloc memory, in whole 4 KiB pages. The SSD's
// mapping lasts until close_context, so a context accepts 64 registrations
// and links in total over its lifetime.
[[nodiscard]] int register_buffer(IoContext*, void* gpu_address, size_t bytes, IoBuffer*);
// Requests that name the lkey are rejected from now on.
[[nodiscard]] int unregister_buffer(IoBuffer*);
// Creates NVMe queue pair `qid`. A queue serves one link per target start.
[[nodiscard]] int open_link(IoContext*, const LinkOptions&, IoLink*);
// Waits for the device, stops the SSD controller and releases every link and
// registration. Reload the target module before creating another context.
[[nodiscard]] int close_context(IoContext**);

// One thread block per descriptor. Enqueue submit, then finish, in stream
// order; the caller owns each link exclusively through finish.
[[nodiscard]] int submit_batches(const IoBatch* d_batches, uint32_t num_batches, hipStream_t stream,
                                 Operation op);
[[nodiscard]] int finish_batches(const IoBatch* d_batches, uint32_t num_batches, hipStream_t stream);
} // namespace mflashkv::hip
