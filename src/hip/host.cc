#include "mflashkv/hip.hpp"
#include "../local/host.hpp"
#include "../local/link.hpp"
#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>
#include <cstdio>
#include <cstdlib>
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
constexpr uint32_t kMaxLinks = local::Relay::kSlots;
constexpr uint32_t kMinDepth = 64;
// Tried when the first allocation holds less than this depth.
constexpr uint32_t kWantedDepth = 256;
constexpr size_t kLargeQueueBytes = 64u << 20;
struct LinkResources {
    void* queue = nullptr;      // GPU address of the SQ/CQ allocation
    local::HostPages host;      // QueueMemory::Host: the same pages in this process
    bool queue_registered = false;
    bool queue_pool = false; // QueueMemory::Device: allocated from the GPU's HSA pool
    // Where the SQ and CQ lie in the allocation: each in a run of pages that is
    // contiguous for the SSD.
    uint64_t sq_offset = 0, cq_offset = 0;
    uint32_t max_depth = 0; // the deepest queue those runs hold
    // PRP lists: max_depth pages of the allocation, one per SQ slot, and the
    // SSD's address of each. No lists when list_dma is empty.
    uint64_t list_offset = 0;
    std::vector<uint64_t> list_dma;
    uint64_t* d_list_dma = nullptr;
    void* spare = nullptr;  // a first allocation that was too fragmented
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
    hsa_amd_memory_pool_t pool{}; // the GPU's own memory, for uncached allocations
    bool has_pool = false;
    // Device copy and host image of the registration table shared by all links.
    local::BufferEntry* d_buffers = nullptr;
    local::BufferEntry buffers[kMaxBuffers]{};
    uint64_t* d_tables[kMaxBuffers]{};
    // allocate_host_buffer: pages owned by the context.
    local::HostPages host_buffers[kMaxBuffers]{};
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

// The HSA memory pool of the GPU that HIP calls `gpu`, matched by PCI address.
struct PoolSearch {
    uint32_t domain, bdf;
    hsa_amd_memory_pool_t pool;
    bool found;
};
hsa_status_t visit_pool(hsa_amd_memory_pool_t pool, void* data) {
    auto* search = static_cast<PoolSearch*>(data);
    hsa_amd_segment_t segment{};
    hsa_amd_memory_pool_location_t location{};
    bool allocatable = false;
    if (hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_SEGMENT, &segment) != HSA_STATUS_SUCCESS ||
        hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_LOCATION, &location) != HSA_STATUS_SUCCESS ||
        hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_RUNTIME_ALLOC_ALLOWED, &allocatable) !=
            HSA_STATUS_SUCCESS)
        return HSA_STATUS_SUCCESS;
    if (segment != HSA_AMD_SEGMENT_GLOBAL || location != HSA_AMD_MEMORY_POOL_LOCATION_GPU || !allocatable)
        return HSA_STATUS_SUCCESS;
    search->pool = pool;
    search->found = true;
    return HSA_STATUS_INFO_BREAK;
}
hsa_status_t visit_agent(hsa_agent_t agent, void* data) {
    auto* search = static_cast<PoolSearch*>(data);
    hsa_device_type_t type{};
    uint32_t bdf = 0, domain = 0;
    if (hsa_agent_get_info(agent, HSA_AGENT_INFO_DEVICE, &type) != HSA_STATUS_SUCCESS || type != HSA_DEVICE_TYPE_GPU)
        return HSA_STATUS_SUCCESS;
    if (hsa_agent_get_info(agent, static_cast<hsa_agent_info_t>(HSA_AMD_AGENT_INFO_BDFID), &bdf) != HSA_STATUS_SUCCESS)
        return HSA_STATUS_SUCCESS;
    (void)hsa_agent_get_info(agent, static_cast<hsa_agent_info_t>(HSA_AMD_AGENT_INFO_DOMAIN), &domain);
    if ((bdf & 0xffff) != search->bdf || domain != search->domain)
        return HSA_STATUS_SUCCESS;
    (void)hsa_amd_agent_iterate_memory_pools(agent, visit_pool, search);
    return search->found ? HSA_STATUS_INFO_BREAK : HSA_STATUS_SUCCESS;
}
int find_pool(IoContext* c) {
    int bus = 0, device = 0, domain = 0;
    if (hipDeviceGetAttribute(&bus, hipDeviceAttributePciBusId, c->options.gpu) != hipSuccess ||
        hipDeviceGetAttribute(&device, hipDeviceAttributePciDeviceId, c->options.gpu) != hipSuccess ||
        hipDeviceGetAttribute(&domain, hipDeviceAttributePciDomainId, c->options.gpu) != hipSuccess)
        return -EIO;
    PoolSearch search{uint32_t(domain), uint32_t(bus) << 8 | uint32_t(device) << 3, {}, false};
    (void)hsa_iterate_agents(visit_agent, &search);
    if (!search.found)
        return -ENOTSUP;
    c->pool = search.pool;
    c->has_pool = true;
    return 0;
}

int allocate_queue_memory(IoContext* c, LinkResources& l, size_t bytes, std::vector<uint64_t>& dma, uint32_t* handle) {
    if (c->options.queue_memory == QueueMemory::Device) {
        // A Radeon GPU keeps its writes to ordinary memory in its cache while a
        // kernel runs, so the SSD would fetch a command before it is there.
        // Uncached memory makes each queue access reach the memory itself.
        if (!c->has_pool)
            if (int rc = find_pool(c))
                return rc;
        if (hsa_amd_memory_pool_allocate(c->pool, bytes, HSA_AMD_MEMORY_POOL_UNCACHED_FLAG, &l.queue) !=
            HSA_STATUS_SUCCESS)
            return -ENOTSUP;
        l.queue_pool = true;
        if (reinterpret_cast<uintptr_t>(l.queue) % kBlockBytes)
            return -ENOTSUP;
        if (hsa_amd_memory_fill(l.queue, 0, bytes / sizeof(uint32_t)) != HSA_STATUS_SUCCESS)
            return -EIO;
        return map_device_range(c, l.queue, bytes, dma, handle);
    }
    // Host pages reach the SSD through udmabuf and the GPU through registration.
    if (int rc = l.host.allocate_mapped(c->fd, c->options.controller, kQueueBytes, true, dma, handle))
        return rc;
    if (int rc = hip_status(hipHostRegister(l.host.address, kQueueBytes, hipHostRegisterMapped)))
        return rc;
    l.queue_registered = true;
    return hip_status(hipHostGetDevicePointer(&l.queue, l.host.address, 0));
}

// The first run of `bytes` that is contiguous in the SSD's address space, at
// or after page `from`. Returns the page after the run, or 0 if there is none.
size_t find_run(const std::vector<uint64_t>& dma, size_t from, size_t bytes, uint64_t* offset) {
    const size_t pages = (bytes + kBlockBytes - 1) / kBlockBytes;
    for (size_t first = from, length = 1; first + pages <= dma.size(); ++length) {
        if (length == pages) {
            *offset = first * kBlockBytes;
            return first + pages;
        }
        if (dma[first + length] != dma[first + length - 1] + kBlockBytes) {
            first += length;
            length = 0;
        }
    }
    return 0;
}
// The memory behind a GPU allocation is not contiguous for the SSD in general,
// so the queues go where it happens to be, for the deepest queue that fits.
// A queue of kMinDepth needs one page each and always fits.
// The lists need no contiguity for the SSD, only `depth` pages in a row for
// the GPU that the queues do not use: before the SQ, between the two, or
// after the CQ.
int place_queues(const std::vector<uint64_t>& dma, LinkResources& l) {
    for (uint32_t depth = kMaxDepth; depth >= kMinDepth; depth /= 2) {
        const size_t sq_end = find_run(dma, 0, depth * sizeof(nvme::Command), &l.sq_offset);
        const size_t cq_end = sq_end ? find_run(dma, sq_end, depth * sizeof(nvme::Completion), &l.cq_offset) : 0;
        if (!cq_end)
            continue;
        const size_t sq_first = l.sq_offset / kBlockBytes, cq_first = l.cq_offset / kBlockBytes;
        size_t first = dma.size();
        if (sq_first >= depth)
            first = 0;
        else if (cq_first - sq_end >= depth)
            first = sq_end;
        else if (dma.size() - cq_end >= depth)
            first = cq_end;
        if (first == dma.size())
            continue;
        l.max_depth = depth;
        l.list_offset = first * kBlockBytes;
        l.list_dma.assign(dma.begin() + first, dma.begin() + first + depth);
        return 0;
    }
    return -EXDEV;
}

void report_layout(const std::vector<uint64_t>& dma, const LinkResources& l) {
    const char* debug = std::getenv("MFLASHKV_DEBUG");
    if (!debug || *debug != '1')
        return;
    size_t breaks = 0;
    for (size_t i = 1; i < dma.size(); ++i)
        breaks += dma[i] != dma[i - 1] + kBlockBytes;
    std::fprintf(stderr, "mflashkv: queue memory of %zu pages has %zu breaks for the SSD, room for depth %u\n",
                 dma.size(), breaks, l.max_depth);
}

int allocate_queue(IoContext* c, LinkResources& l, uint32_t* handle) {
    std::vector<uint64_t> dma;
    if (int rc = allocate_queue_memory(c, l, kQueueBytes, dma, handle))
        return rc;
    int rc = place_queues(dma, l);
    report_layout(dma, l);
    if (c->options.queue_memory != QueueMemory::Device || (!rc && l.max_depth >= kWantedDepth))
        return rc;
    // The driver may have built the allocation from single pages it had kept.
    // A larger one gets past those. The first stays mapped until the context closes.
    LinkResources large;
    uint32_t large_handle = 0;
    if (allocate_queue_memory(c, large, kLargeQueueBytes, dma, &large_handle) || place_queues(dma, large) ||
        large.max_depth <= l.max_depth) {
        if (large.queue_pool)
            (void)hsa_amd_memory_pool_free(large.queue);
        return rc;
    }
    report_layout(dma, large);
    l.spare = l.queue;
    l.queue = large.queue;
    l.sq_offset = large.sq_offset;
    l.cq_offset = large.cq_offset;
    l.max_depth = large.max_depth;
    l.list_offset = large.list_offset;
    l.list_dma = std::move(large.list_dma);
    *handle = large_handle;
    return 0;
}

void release_link(LinkResources& l) {
    if (l.doorbells_registered)
        (void)hipHostUnregister(l.doorbells);
    if (l.doorbells != MAP_FAILED)
        munmap(l.doorbells, kBlockBytes);
    if (l.device)
        (void)hipFree(l.device);
    if (l.d_list_dma)
        (void)hipFree(l.d_list_dma);
    if (l.queue_registered)
        (void)hipHostUnregister(l.host.address);
    else if (l.queue_pool)
        (void)hsa_amd_memory_pool_free(l.queue);
    if (l.spare)
        (void)hsa_amd_memory_pool_free(l.spare);
    l.host.release();
}

// MFLASHKV_DEBUG=1: the first entries of each queue as the GPU sees them and,
// for host queues, as this process sees the pages the SSD addresses.
void dump_words(const char* name, const void* p, size_t bytes) {
    const auto* w = static_cast<const uint32_t*>(p);
    std::fprintf(stderr, "mflashkv: %s", name);
    for (size_t i = 0; i < bytes / 4; ++i)
        std::fprintf(stderr, " %08x", w[i]);
    std::fprintf(stderr, "\n");
}
void dump_queue(const LinkResources& l) {
    uint32_t words[2 * 16 + 2 * 4]{};
    auto* queue = static_cast<char*>(l.queue);
    const auto copy = [&](void* to, const void* from, size_t bytes) {
        return l.queue_pool ? hsa_memory_copy(to, from, bytes) == HSA_STATUS_SUCCESS
                            : hipMemcpy(to, from, bytes, hipMemcpyDeviceToHost) == hipSuccess;
    };
    const bool sq = copy(words, queue + l.sq_offset, 128);
    const bool cq = copy(words + 32, queue + l.cq_offset, 32);
    std::fprintf(stderr, "mflashkv: queue at GPU address %p, host address %p, SQ at %llu, CQ at %llu, room for depth %u\n",
                 l.queue, l.host.address, static_cast<unsigned long long>(l.sq_offset),
                 static_cast<unsigned long long>(l.cq_offset), l.max_depth);
    if (sq)
        dump_words("SQ[0..1] GPU view: ", words, 128);
    if (cq)
        dump_words("CQ[0..1] GPU view: ", words + 32, 32);
    if (l.host.address) {
        dump_words("SQ[0..1] host view:", static_cast<char*>(l.host.address) + l.sq_offset, 128);
        dump_words("CQ[0..1] host view:", static_cast<char*>(l.host.address) + l.cq_offset, 32);
    }
    if (l.device) {
        local::DeviceLink link;
        if (hipMemcpy(static_cast<void*>(&link), l.device, sizeof(link), hipMemcpyDeviceToHost) == hipSuccess)
            std::fprintf(stderr,
                         "mflashkv: link nsid=%u qid=%u depth=%u lba=%u tail=%u head=%u phase=%u fault=%u submitted=%llu "
                         "stale=%llu sq=%p cq=%p\n",
                         link.nsid, link.qid, link.depth, link.lba_bytes, link.tail, link.head, link.phase, link.fault,
                         static_cast<unsigned long long>(link.statistics.nvme_submitted),
                         static_cast<unsigned long long>(link.statistics.stale_polls), static_cast<void*>(link.sq),
                         static_cast<const void*>(const_cast<const nvme::Completion*>(link.cq)));
    }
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
        // Coherent: the relay must see each store while the kernel runs.
        rc = hip_status(hipHostMalloc(&host, bytes, hipHostMallocCoherent));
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
    // Device code only looks the address up in the table, so the host address serves.
    if (int rc = publish_buffer(c, index, pages.address, dma, out))
        return rc;
    out->host = static_cast<uint8_t*>(pages.address);
    return 0;
}

int share_host_buffer(IoContext* c, const IoBuffer& source, IoBuffer* out) {
    const auto* owner = source.context;
    if (!c || !out || out->context || !owner || owner == c || !source.host || !source.view.lkey ||
        source.view.lkey > kMaxBuffers)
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
    if (int rc = hip_status(hipMemcpy(c->d_buffers + index, &empty, sizeof(empty), hipMemcpyHostToDevice)))
        return rc;
    (void)hipFree(c->d_tables[index]);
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
    r.max_depth = l.max_depth;
    r.sq_offset = l.sq_offset;
    r.cq_offset = l.cq_offset;
    if (ioctl(c->fd, MFLASHKV_LOCAL_QUEUE, &r))
        return -errno;
    if (r.depth > l.max_depth)
        return -EXDEV;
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
    image.fua = c->options.fua;
    image.sq = reinterpret_cast<nvme::Command*>(static_cast<char*>(l.queue) + l.sq_offset);
    image.cq = reinterpret_cast<const volatile nvme::Completion*>(static_cast<char*>(l.queue) + l.cq_offset);
    image.buffers = c->d_buffers;
    // One command per request of several pages, where the controller takes them.
    const uint32_t max_pages = r.max_pages < local::kPrpEntries ? r.max_pages : local::kPrpEntries;
    if (max_pages > 1 && l.list_dma.size() >= r.depth) {
        const size_t bytes = r.depth * sizeof(uint64_t);
        if (int rc = hip_status(device_alloc(&l.d_list_dma, bytes)))
            return rc;
        if (int rc = hip_status(hipMemcpy(l.d_list_dma, l.list_dma.data(), bytes, hipMemcpyHostToDevice)))
            return rc;
        image.prp_lists = reinterpret_cast<uint64_t*>(static_cast<char*>(l.queue) + l.list_offset);
        image.prp_dma = l.d_list_dma;
        image.max_pages = max_pages;
    }
    if (int rc = hip_status(device_alloc(&l.device, sizeof(image))))
        return rc;
    if (int rc = hip_status(hipMemcpy(l.device, &image, sizeof(image), hipMemcpyHostToDevice)))
        return rc;
    out->context = c;
    out->device = l.device;
    out->qid = r.qid;
    out->depth = r.depth;
    out->lba_bytes = r.lba_bytes;
    out->max_pages = image.max_pages;
    if (const char* debug = std::getenv("MFLASHKV_DEBUG"); debug && *debug == '1')
        std::fprintf(stderr, "mflashkv: queue depth %u, one command carries up to %u pages (the controller takes %u)\n",
                     r.depth, image.max_pages, r.max_pages);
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
    if (const char* debug = std::getenv("MFLASHKV_DEBUG"); debug && *debug == '1')
        for (auto& l : c->links)
            dump_queue(*l);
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
    for (uint32_t i = 0; i < kMaxBuffers; ++i) {
        if (c->d_tables[i])
            (void)hipFree(c->d_tables[i]);
        c->host_buffers[i].release();
    }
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
