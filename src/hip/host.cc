#include "mflashkv/hip.hpp"
#include "../local/host.hpp"
#include "../local/link.hpp"
#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>
#include <memory>
#include <new>

namespace mflashkv::hip {
namespace {
using local::kMaxBuffers;
using local::kMaxDepth;
// One allocation per link. A 2 MiB block is the unit both the GPU memory
// manager and huge pages hand out whole, which keeps each queue contiguous
// in the SSD's address space.
constexpr size_t kQueueBytes = 2u << 20;
constexpr uint64_t kSqOffset = 0, kCqOffset = uint64_t(kMaxDepth) * sizeof(nvme::Command);
constexpr uint32_t kMaxLinks = local::Relay::kSlots;
struct LinkResources {
    void* queue = nullptr;      // GPU address of the SQ/CQ allocation
    local::HostPages host;      // QueueMemory::Host: the same pages in this process
    bool queue_registered = false;
    void* doorbells = MAP_FAILED; // the SSD's doorbell page
    bool doorbells_registered = false;
    local::DeviceLink* device = nullptr;
};

// HIP allocators return void*.
template <class T> hipError_t device_alloc(T** out, size_t bytes) {
    void* p = nullptr;
    const hipError_t e = hipMalloc(&p, bytes);
    *out = static_cast<T*>(p);
    return e;
}
int hip_status(hipError_t e) {
    if (e == hipSuccess)
        return 0;
    return e == hipErrorOutOfMemory ? -ENOMEM : e == hipErrorNotSupported ? -ENOTSUP : -EIO;
}
} // namespace

struct IoContext {
    ContextOptions options{};
    int fd = -1;
    bool hsa = false;
    // Device copy and host image of the registration table shared by all links.
    local::BufferEntry* d_buffers = nullptr;
    local::BufferEntry buffers[kMaxBuffers]{};
    uint64_t* d_tables[kMaxBuffers]{};
    std::vector<std::unique_ptr<LinkResources>> links;
    // Relay: shadow words in pinned host memory, two per link.
    uint32_t* shadow = nullptr;
    uint32_t* d_shadow = nullptr;
    local::Relay relay;
};

namespace {
// Export a range of GPU memory and let the SSD map it. The kernel's mapping
// holds its own reference to the allocation.
int map_device_range(IoContext* c, void* address, size_t bytes, std::vector<uint64_t>& dma, uint32_t* handle) {
    int dmabuf = -1;
    uint64_t offset = 0;
    if (hsa_amd_portable_export_dmabuf(address, bytes, &dmabuf, &offset) != HSA_STATUS_SUCCESS)
        return -ENOTSUP;
    const int rc = offset % kBlockBytes
                       ? -EINVAL
                       : local::map_range(c->fd, c->options.controller, dmabuf, offset, bytes, dma, handle);
    hsa_amd_portable_close_dmabuf(dmabuf);
    return rc;
}

int allocate_queue(IoContext* c, LinkResources& l, uint32_t* handle) {
    std::vector<uint64_t> dma;
    if (c->options.queue_memory == QueueMemory::Device) {
        if (int rc = hip_status(hipMalloc(&l.queue, kQueueBytes)))
            return rc;
        if (reinterpret_cast<uintptr_t>(l.queue) % kBlockBytes)
            return -ENOTSUP;
        if (int rc = hip_status(hipMemset(l.queue, 0, kQueueBytes)))
            return rc;
        return map_device_range(c, l.queue, kQueueBytes, dma, handle);
    }
    // Host pages reach the SSD through udmabuf and the GPU through registration.
    if (int rc = l.host.allocate_mapped(c->fd, c->options.controller, kQueueBytes, true, dma, handle))
        return rc;
    if (int rc = hip_status(hipHostRegister(l.host.address, kQueueBytes, hipHostRegisterMapped)))
        return rc;
    l.queue_registered = true;
    return hip_status(hipHostGetDevicePointer(&l.queue, l.host.address, 0));
}

void release_link(LinkResources& l) {
    if (l.doorbells_registered)
        (void)hipHostUnregister(l.doorbells);
    if (l.doorbells != MAP_FAILED)
        munmap(l.doorbells, kBlockBytes);
    if (l.device)
        (void)hipFree(l.device);
    if (l.queue_registered)
        (void)hipHostUnregister(l.host.address);
    else if (l.queue && !l.host.address)
        (void)hipFree(l.queue);
    l.host.release();
}
} // namespace

int create_context(const ContextOptions& options, IoContext** out) {
    if (!out || *out || !options.target || !*options.target || options.gpu < 0 ||
        options.controller >= MFLASHKV_MAX_TARGETS || !options.max_polls)
        return -EINVAL;
    auto* c = new (std::nothrow) IoContext;
    if (!c)
        return -ENOMEM;
    c->options = options;
    *out = c;
    int rc = hip_status(hipSetDevice(options.gpu));
    if (!rc && hsa_init() != HSA_STATUS_SUCCESS)
        rc = -EIO;
    c->hsa = !rc;
    if (!rc && (c->fd = open(options.target, O_RDWR | O_CLOEXEC)) < 0)
        rc = -errno;
    if (!rc)
        rc = hip_status(device_alloc(&c->d_buffers, sizeof(c->buffers)));
    if (!rc)
        rc = hip_status(hipMemcpy(c->d_buffers, c->buffers, sizeof(c->buffers), hipMemcpyHostToDevice));
    if (!rc && options.doorbell == DoorbellPath::Relay) {
        const size_t bytes = sizeof(uint32_t) * 2 * kMaxLinks;
        void* host = nullptr;
        void* device = nullptr;
        rc = hip_status(hipHostMalloc(&host, bytes, hipHostMallocDefault));
        c->shadow = static_cast<uint32_t*>(host);
        if (!rc) {
            std::memset(host, 0, bytes);
            rc = hip_status(hipHostGetDevicePointer(&device, host, 0));
        }
        c->d_shadow = static_cast<uint32_t*>(device);
        if (!rc)
            c->relay.start(options.relay_idle_us);
    }
    if (rc) {
        const int cleanup = close_context(out);
        return cleanup ? cleanup : rc;
    }
    return 0;
}

int register_buffer(IoContext* c, void* address, size_t bytes, IoBuffer* out) {
    if (!c || !out || out->context || !address || !bytes || bytes % kBlockBytes ||
        reinterpret_cast<uintptr_t>(address) % kBlockBytes || bytes / kBlockBytes > MFLASHKV_LOCAL_MAX_PAGES)
        return -EINVAL;
    uint32_t index = 0;
    while (index < kMaxBuffers && c->buffers[index].pages)
        ++index;
    if (index == kMaxBuffers)
        return -ENOSPC;
    std::vector<uint64_t> dma;
    uint32_t handle = 0;
    if (int rc = map_device_range(c, address, bytes, dma, &handle))
        return rc;
    const size_t table_bytes = dma.size() * sizeof(uint64_t);
    uint64_t* table = nullptr;
    int rc = hip_status(device_alloc(&table, table_bytes));
    if (!rc)
        rc = hip_status(hipMemcpy(table, dma.data(), table_bytes, hipMemcpyHostToDevice));
    const local::BufferEntry entry{reinterpret_cast<uintptr_t>(address), dma.size(), table};
    if (!rc)
        rc = hip_status(hipMemcpy(c->d_buffers + index, &entry, sizeof(entry), hipMemcpyHostToDevice));
    if (rc) {
        if (table)
            (void)hipFree(table);
        return rc;
    }
    c->buffers[index] = entry;
    c->d_tables[index] = table;
    out->context = c;
    out->view = {static_cast<uint8_t*>(address), bytes, index + 1};
    return 0;
}

int unregister_buffer(IoBuffer* buffer) {
    if (!buffer || !buffer->context || !buffer->view.lkey || buffer->view.lkey > kMaxBuffers)
        return -EINVAL;
    auto* c = buffer->context;
    const uint32_t index = buffer->view.lkey - 1;
    if (c->buffers[index].base != reinterpret_cast<uintptr_t>(buffer->view.address) || !c->buffers[index].pages)
        return -EINVAL;
    const local::BufferEntry empty{};
    if (int rc = hip_status(hipMemcpy(c->d_buffers + index, &empty, sizeof(empty), hipMemcpyHostToDevice)))
        return rc;
    (void)hipFree(c->d_tables[index]);
    c->buffers[index] = empty;
    c->d_tables[index] = nullptr;
    buffer->context = nullptr;
    buffer->view = {};
    return 0;
}

int open_link(IoContext* c, const LinkOptions& options, IoLink* out) {
    if (!c || !out || out->context || !options.qid || options.qid > kMaxLinks || c->links.size() >= kMaxLinks)
        return -EINVAL;
    // Recorded before any resource exists so close_context releases a partial link.
    c->links.push_back(std::make_unique<LinkResources>());
    auto& l = *c->links.back();
    uint32_t handle = 0;
    if (int rc = allocate_queue(c, l, &handle))
        return rc;
    mflashkv_local_queue r{};
    r.index = c->options.controller;
    r.qid = options.qid;
    r.handle = handle;
    r.sq_offset = kSqOffset;
    r.cq_offset = kCqOffset;
    if (ioctl(c->fd, MFLASHKV_LOCAL_QUEUE, &r))
        return -errno;
    if (r.abi != MFLASHKV_LOCAL_ABI || !r.depth || r.depth > kMaxDepth || !r.lba_bytes ||
        kBlockBytes % r.lba_bytes || r.sq_doorbell + 4 > kBlockBytes || r.cq_doorbell + 4 > kBlockBytes)
        return -EPROTO;
    const uint64_t blocks = r.ns_blocks / (kBlockBytes / r.lba_bytes);
    if (options.first_block > blocks || options.block_count > blocks - options.first_block)
        return -ERANGE;

    l.doorbells = mmap(nullptr, kBlockBytes, PROT_READ | PROT_WRITE, MAP_SHARED, c->fd, off_t(r.doorbell_mmap));
    if (l.doorbells == MAP_FAILED)
        return -errno;
    auto* registers = static_cast<char*>(l.doorbells);
    local::DeviceLink image{};
    if (c->options.doorbell == DoorbellPath::Relay) {
        const uint32_t n = c->relay.size();
        image.sq_doorbell = c->d_shadow + 2 * n;
        image.cq_doorbell = c->d_shadow + 2 * n + 1;
        c->relay.add(c->shadow + 2 * n, reinterpret_cast<volatile uint32_t*>(registers + r.sq_doorbell),
                     reinterpret_cast<volatile uint32_t*>(registers + r.cq_doorbell), r.depth);
    } else {
        void* mapped = nullptr;
        if (hipHostRegister(l.doorbells, kBlockBytes, hipHostRegisterMapped | hipHostRegisterIoMemory) != hipSuccess)
            return -ENOTSUP;
        l.doorbells_registered = true;
        if (int rc = hip_status(hipHostGetDevicePointer(&mapped, l.doorbells, 0)))
            return rc;
        image.sq_doorbell = reinterpret_cast<volatile uint32_t*>(static_cast<char*>(mapped) + r.sq_doorbell);
        image.cq_doorbell = reinterpret_cast<volatile uint32_t*>(static_cast<char*>(mapped) + r.cq_doorbell);
    }
    image.first_block = options.first_block;
    image.block_count = options.block_count ? options.block_count : blocks - options.first_block;
    image.nsid = r.nsid;
    image.qid = r.qid;
    image.depth = r.depth;
    image.lba_bytes = r.lba_bytes;
    image.max_polls = c->options.max_polls;
    image.sq = reinterpret_cast<nvme::Command*>(static_cast<char*>(l.queue) + kSqOffset);
    image.cq = reinterpret_cast<const volatile nvme::Completion*>(static_cast<char*>(l.queue) + kCqOffset);
    image.buffers = c->d_buffers;
    if (int rc = hip_status(device_alloc(&l.device, sizeof(image))))
        return rc;
    if (int rc = hip_status(hipMemcpy(l.device, &image, sizeof(image), hipMemcpyHostToDevice)))
        return rc;
    out->context = c;
    out->device = l.device;
    out->qid = r.qid;
    out->depth = r.depth;
    out->lba_bytes = r.lba_bytes;
    out->first_block = image.first_block;
    out->block_count = image.block_count;
    return 0;
}

int close_context(IoContext** context) {
    if (!context)
        return -EINVAL;
    auto* c = *context;
    if (!c)
        return 0;
    // Device work must be over before any doorbell or queue goes away.
    if (int rc = hip_status(hipDeviceSynchronize()))
        return rc;
    c->relay.stop();
    // The doorbell mappings hold the target file open. With the last one
    // gone, closing the file stops the controller and unpins GPU memory.
    for (auto& l : c->links) {
        if (l->doorbells_registered)
            (void)hipHostUnregister(l->doorbells);
        if (l->doorbells != MAP_FAILED)
            munmap(l->doorbells, kBlockBytes);
        l->doorbells_registered = false;
        l->doorbells = MAP_FAILED;
    }
    if (c->fd >= 0)
        close(c->fd);
    for (auto& l : c->links)
        release_link(*l);
    for (auto* table : c->d_tables)
        if (table)
            (void)hipFree(table);
    if (c->d_buffers)
        (void)hipFree(c->d_buffers);
    if (c->shadow)
        (void)hipHostFree(c->shadow);
    if (c->hsa)
        hsa_shut_down();
    delete c;
    *context = nullptr;
    return 0;
}
} // namespace mflashkv::hip
