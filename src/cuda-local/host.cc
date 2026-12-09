#include "mflashkv/cuda_local.hpp"
#include "../local/host.hpp"
#include "../local/link.hpp"
#include <cuda.h>
#include <cuda_runtime.h>
#include <memory>
#include <new>

namespace mflashkv::cuda_local {
namespace {
using local::kMaxBuffers;
using local::kMaxDepth;
// One allocation per link. A 2 MiB block is the unit both the GPU memory
// manager and huge pages hand out whole, which keeps each queue contiguous
// in the SSD's address space.
constexpr size_t kQueueBytes = 2u << 20;
constexpr uint64_t kSqOffset = 0, kCqOffset = uint64_t(kMaxDepth) * sizeof(nvme::Command);
constexpr uint32_t kMaxLinks = local::Relay::kSlots;
// CU_MEM_RANGE_FLAG_DMA_BUF_MAPPING_TYPE_PCIE. Spelled by value because
// older toolkits lack the name; older drivers reject it and are retried without.
constexpr unsigned long long kPcieMapping = 0x1;

struct LinkResources {
    void* queue = nullptr; // GPU address of the SQ/CQ allocation
    local::HostPages host; // QueueMemory::Host: the same pages in this process
    bool queue_registered = false;
    void* doorbells = MAP_FAILED; // the SSD's doorbell page
    bool doorbells_registered = false;
    local::DeviceLink* device = nullptr;
    // The SSD's address of each page of the queue allocation, and the device
    // copy of the part that holds the PRP lists.
    std::vector<uint64_t> dma;
    uint64_t* d_list_dma = nullptr;
};

template <class T> cudaError_t device_alloc(T** out, size_t bytes) {
    void* p = nullptr;
    const cudaError_t e = cudaMalloc(&p, bytes);
    *out = static_cast<T*>(p);
    return e;
}
int status(cudaError_t e) {
    if (e == cudaSuccess)
        return 0;
    return e == cudaErrorMemoryAllocation ? -ENOMEM : e == cudaErrorNotSupported ? -ENOTSUP : -EIO;
}
} // namespace

struct IoContext {
    ContextOptions options{};
    int fd = -1;
    // Device copy and host image of the registration table shared by all links.
    local::BufferEntry* d_buffers = nullptr;
    local::BufferEntry buffers[kMaxBuffers]{};
    uint64_t* d_tables[kMaxBuffers]{};
    // allocate_host_buffer: pages owned by the context and registered with CUDA.
    local::HostPages host_buffers[kMaxBuffers]{};
    bool host_registered[kMaxBuffers]{};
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
    // The driver API below needs this thread's context to be the runtime's.
    if (int rc = status(cudaSetDevice(c->options.gpu)))
        return rc;
    const CUdeviceptr pointer = reinterpret_cast<CUdeviceptr>(address);
    // Peer DMA reads and writes the memory behind CUDA's back, so memory
    // operations on it must not be deferred. Not every pointer accepts this.
    unsigned int sync = 1;
    (void)cuPointerSetAttribute(&sync, CU_POINTER_ATTRIBUTE_SYNC_MEMOPS, pointer);
    int dmabuf = -1;
    CUresult e =
        cuMemGetHandleForAddressRange(&dmabuf, pointer, bytes, CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD, kPcieMapping);
    if (e != CUDA_SUCCESS)
        e = cuMemGetHandleForAddressRange(&dmabuf, pointer, bytes, CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD, 0);
    if (e != CUDA_SUCCESS)
        return e == CUDA_ERROR_INVALID_VALUE ? -EINVAL : -ENOTSUP;
    const int rc = local::map_range(c->fd, c->options.controller, dmabuf, 0, bytes, dma, handle);
    close(dmabuf);
    return rc;
}

int allocate_queue(IoContext* c, LinkResources& l, uint32_t* handle) {
    auto& dma = l.dma;
    if (c->options.queue_memory == QueueMemory::Device) {
        if (int rc = status(cudaMalloc(&l.queue, kQueueBytes)))
            return rc;
        if (reinterpret_cast<uintptr_t>(l.queue) % kBlockBytes)
            return -ENOTSUP;
        if (int rc = status(cudaMemset(l.queue, 0, kQueueBytes)))
            return rc;
        return map_device_range(c, l.queue, kQueueBytes, dma, handle);
    }
    // Host pages reach the SSD through udmabuf and the GPU through registration.
    if (int rc = l.host.allocate_mapped(c->fd, c->options.controller, kQueueBytes, true, dma, handle))
        return rc;
    if (int rc = status(cudaHostRegister(l.host.address, kQueueBytes, cudaHostRegisterMapped)))
        return rc;
    l.queue_registered = true;
    return status(cudaHostGetDevicePointer(&l.queue, l.host.address, 0));
}

void release_link(LinkResources& l) {
    if (l.doorbells_registered)
        (void)cudaHostUnregister(l.doorbells);
    if (l.doorbells != MAP_FAILED)
        munmap(l.doorbells, kBlockBytes);
    if (l.device)
        (void)cudaFree(l.device);
    if (l.d_list_dma)
        (void)cudaFree(l.d_list_dma);
    if (l.queue_registered)
        (void)cudaHostUnregister(l.host.address);
    else if (l.queue && !l.host.address)
        (void)cudaFree(l.queue);
    l.host.release();
}

int free_entry(const IoContext* c, uint32_t* index) {
    for (uint32_t i = 0; i < kMaxBuffers; ++i)
        if (!c->buffers[i].pages && !c->host_buffers[i].address) {
            *index = i;
            return 0;
        }
    return -ENOSPC;
}
// Upload the page table and make the registration visible to device code.
int publish_buffer(IoContext* c, uint32_t index, void* address, const std::vector<uint64_t>& dma, IoBuffer* out) {
    const size_t table_bytes = dma.size() * sizeof(uint64_t);
    uint64_t* table = nullptr;
    int rc = status(device_alloc(&table, table_bytes));
    if (!rc)
        rc = status(cudaMemcpy(table, dma.data(), table_bytes, cudaMemcpyHostToDevice));
    const local::BufferEntry entry{reinterpret_cast<uintptr_t>(address), dma.size(), table};
    if (!rc)
        rc = status(cudaMemcpy(c->d_buffers + index, &entry, sizeof(entry), cudaMemcpyHostToDevice));
    if (rc) {
        if (table)
            (void)cudaFree(table);
        return rc;
    }
    c->buffers[index] = entry;
    c->d_tables[index] = table;
    out->context = c;
    out->view = {static_cast<uint8_t*>(address), dma.size() * kBlockBytes, index + 1};
    return 0;
}
bool valid_size(size_t bytes) {
    return bytes && !(bytes % kBlockBytes) && bytes / kBlockBytes <= MFLASHKV_LOCAL_MAX_PAGES;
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
    int rc = status(cudaSetDevice(options.gpu));
    if (!rc && (c->fd = open(options.target, O_RDWR | O_CLOEXEC)) < 0)
        rc = -errno;
    if (!rc)
        rc = status(device_alloc(&c->d_buffers, sizeof(c->buffers)));
    if (!rc)
        rc = status(cudaMemcpy(c->d_buffers, c->buffers, sizeof(c->buffers), cudaMemcpyHostToDevice));
    if (!rc && options.doorbell == DoorbellPath::Relay) {
        const size_t bytes = sizeof(uint32_t) * 2 * kMaxLinks;
        void* host = nullptr;
        void* device = nullptr;
        rc = status(cudaHostAlloc(&host, bytes, cudaHostAllocMapped));
        c->shadow = static_cast<uint32_t*>(host);
        if (!rc) {
            std::memset(host, 0, bytes);
            rc = status(cudaHostGetDevicePointer(&device, host, 0));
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
    if (!c || !out || out->context || !address || !valid_size(bytes) ||
        reinterpret_cast<uintptr_t>(address) % kBlockBytes)
        return -EINVAL;
    uint32_t index = 0, handle = 0;
    if (int rc = free_entry(c, &index))
        return rc;
    std::vector<uint64_t> dma;
    if (int rc = map_device_range(c, address, bytes, dma, &handle))
        return rc;
    return publish_buffer(c, index, address, dma, out);
}

int allocate_host_buffer(IoContext* c, size_t bytes, IoBuffer* out) {
    if (!c || !out || out->context || !valid_size(bytes))
        return -EINVAL;
    uint32_t index = 0, handle = 0;
    if (int rc = free_entry(c, &index))
        return rc;
    // The entry keeps its pages on failure; close_context releases them.
    auto& pages = c->host_buffers[index];
    std::vector<uint64_t> dma;
    if (int rc = pages.allocate_mapped(c->fd, c->options.controller, bytes, false, dma, &handle))
        return rc;
    if (int rc = status(cudaHostRegister(pages.address, bytes, cudaHostRegisterMapped)))
        return rc;
    c->host_registered[index] = true;
    void* device = nullptr;
    if (int rc = status(cudaHostGetDevicePointer(&device, pages.address, 0)))
        return rc;
    if (int rc = publish_buffer(c, index, device, dma, out))
        return rc;
    out->host = static_cast<uint8_t*>(pages.address);
    return 0;
}

int share_host_buffer(IoContext* c, const IoBuffer& source, IoBuffer* out) {
    const auto* owner = source.context;
    if (!c || !out || out->context || !owner || owner == c || owner->options.gpu != c->options.gpu ||
        !source.host || !source.view.lkey || source.view.lkey > kMaxBuffers)
        return -EINVAL;
    const auto& pages = owner->host_buffers[source.view.lkey - 1];
    if (pages.address != source.host)
        return -EINVAL;
    uint32_t index = 0, handle = 0;
    if (int rc = free_entry(c, &index))
        return rc;
    int dmabuf = -1;
    if (int rc = pages.export_dmabuf(&dmabuf))
        return rc;
    std::vector<uint64_t> dma;
    const int rc = local::map_range(c->fd, c->options.controller, dmabuf, 0, pages.bytes, dma, &handle);
    close(dmabuf);
    if (rc)
        return rc;
    if (int e = publish_buffer(c, index, source.view.address, dma, out))
        return e;
    out->host = source.host;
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
    if (int rc = status(cudaMemcpy(c->d_buffers + index, &empty, sizeof(empty), cudaMemcpyHostToDevice)))
        return rc;
    (void)cudaFree(c->d_tables[index]);
    c->buffers[index] = empty;
    c->d_tables[index] = nullptr;
    // Host pages stay with the context: the SSD's mapping outlives the lkey.
    buffer->context = nullptr;
    buffer->view = {};
    buffer->host = nullptr;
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
        // The page is another device's register space, not memory.
        void* mapped = nullptr;
        if (cudaHostRegister(l.doorbells, kBlockBytes, cudaHostRegisterMapped | cudaHostRegisterIoMemory) !=
            cudaSuccess)
            return -ENOTSUP;
        l.doorbells_registered = true;
        if (int rc = status(cudaHostGetDevicePointer(&mapped, l.doorbells, 0)))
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
    image.fua = c->options.fua;
    image.sq = reinterpret_cast<nvme::Command*>(static_cast<char*>(l.queue) + kSqOffset);
    image.cq = reinterpret_cast<const volatile nvme::Completion*>(static_cast<char*>(l.queue) + kCqOffset);
    image.buffers = c->d_buffers;
    // One command per request of several pages, where the controller takes
    // them: the pages after the two queues hold one PRP list per SQ slot.
    const size_t list_first = (kCqOffset + size_t(kMaxDepth) * sizeof(nvme::Completion)) / kBlockBytes;
    const uint32_t max_pages = r.max_pages < local::kPrpEntries ? r.max_pages : local::kPrpEntries;
    if (max_pages > 1 && list_first + r.depth <= l.dma.size()) {
        const size_t bytes = r.depth * sizeof(uint64_t);
        if (int rc = status(device_alloc(&l.d_list_dma, bytes)))
            return rc;
        if (int rc = status(cudaMemcpy(l.d_list_dma, l.dma.data() + list_first, bytes, cudaMemcpyHostToDevice)))
            return rc;
        image.prp_lists = reinterpret_cast<uint64_t*>(static_cast<char*>(l.queue) + list_first * kBlockBytes);
        image.prp_dma = l.d_list_dma;
        image.max_pages = max_pages;
    }
    if (int rc = status(device_alloc(&l.device, sizeof(image))))
        return rc;
    if (int rc = status(cudaMemcpy(l.device, &image, sizeof(image), cudaMemcpyHostToDevice)))
        return rc;
    out->context = c;
    out->device = l.device;
    out->qid = r.qid;
    out->depth = r.depth;
    out->lba_bytes = r.lba_bytes;
    out->max_pages = image.max_pages;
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
    if (int rc = status(cudaDeviceSynchronize()))
        return rc;
    c->relay.stop();
    // The doorbell mappings hold the target file open. With the last one
    // gone, closing the file stops the controller and unpins GPU memory.
    for (auto& l : c->links) {
        if (l->doorbells_registered)
            (void)cudaHostUnregister(l->doorbells);
        if (l->doorbells != MAP_FAILED)
            munmap(l->doorbells, kBlockBytes);
        l->doorbells_registered = false;
        l->doorbells = MAP_FAILED;
    }
    if (c->fd >= 0)
        close(c->fd);
    for (auto& l : c->links)
        release_link(*l);
    for (uint32_t i = 0; i < kMaxBuffers; ++i) {
        if (c->d_tables[i])
            (void)cudaFree(c->d_tables[i]);
        if (c->host_registered[i])
            (void)cudaHostUnregister(c->host_buffers[i].address);
        c->host_buffers[i].release();
    }
    if (c->d_buffers)
        (void)cudaFree(c->d_buffers);
    if (c->shadow)
        (void)cudaFreeHost(c->shadow);
    delete c;
    *context = nullptr;
    return 0;
}
} // namespace mflashkv::cuda_local
