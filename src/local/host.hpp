#pragma once
// Host-side helpers shared by the same-host backends: the target module's
// mapping call, pinned host pages the SSD can address, and the doorbell relay.
#include "mflashkv/batch.hpp"
#include "mflashkv/local_uapi.h"
#include <linux/memfd.h>
#include <linux/udmabuf.h>
#include <fcntl.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>
#include <atomic>
#include <cerrno>
#include <cstring>
#include <thread>
#include <vector>

namespace mflashkv::local {
// Let the SSD map `bytes` of a DMA-BUF. dma[i] is its address of page i.
inline int map_range(int target, uint32_t controller, int dmabuf, uint64_t offset, size_t bytes,
                     std::vector<uint64_t>& dma, uint32_t* handle) {
    mflashkv_local_map r{};
    dma.assign(bytes / kBlockBytes, 0);
    r.index = controller;
    r.dma_buf_fd = dmabuf;
    r.offset = offset;
    r.dma_addresses = reinterpret_cast<uintptr_t>(dma.data());
    r.pages = uint32_t(dma.size());
    if (ioctl(target, MFLASHKV_LOCAL_MAP, &r))
        return -errno;
    *handle = r.handle;
    return 0;
}

// Zeroed, populated host pages backed by a memfd. They reach the SSD through
// udmabuf and the GPU through its runtime's host registration.
struct HostPages {
    void* address = nullptr;
    size_t bytes = 0;
    int memfd = -1;

    void release() {
        if (address)
            munmap(address, bytes);
        if (memfd >= 0)
            close(memfd);
        address = nullptr;
        memfd = -1;
        bytes = 0;
    }
    // On success *dmabuf is a new DMA-BUF of the whole range, owned by the caller.
    int export_dmabuf(int* dmabuf) const {
        const int device = open("/dev/udmabuf", O_RDWR | O_CLOEXEC);
        if (device < 0)
            return -errno;
        udmabuf_create create{};
        create.memfd = uint32_t(memfd);
        create.flags = UDMABUF_FLAGS_CLOEXEC;
        create.size = bytes;
        const int fd = ioctl(device, UDMABUF_CREATE, &create);
        const int rc = fd < 0 ? -errno : 0;
        close(device);
        if (!rc)
            *dmabuf = fd;
        return rc;
    }
    // A huge page is contiguous by construction; ordinary pages are contiguous
    // for the SSD only where an IOMMU presents them as one range.
    int allocate(size_t size, bool huge, int* dmabuf) {
        memfd = memfd_create("mflashkv", MFD_CLOEXEC | MFD_ALLOW_SEALING | (huge ? MFD_HUGETLB : 0));
        if (memfd < 0)
            return -errno;
        if (ftruncate(memfd, off_t(size)) || fcntl(memfd, F_ADD_SEALS, F_SEAL_SHRINK))
            return -errno;
        void* p = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, memfd, 0);
        if (p == MAP_FAILED)
            return -errno;
        address = p;
        bytes = size;
        std::memset(p, 0, size);
        return export_dmabuf(dmabuf);
    }
    // Allocate and map for the SSD, preferring a huge page when asked.
    int allocate_mapped(int target, uint32_t controller, size_t size, bool prefer_huge, std::vector<uint64_t>& dma,
                        uint32_t* handle) {
        int rc = -ENOTSUP;
        for (int attempt = prefer_huge ? 0 : 1; attempt < 2 && rc; ++attempt) {
            int dmabuf = -1;
            release();
            rc = allocate(size, attempt == 0, &dmabuf);
            if (!rc) {
                rc = map_range(target, controller, dmabuf, 0, size, dma, handle);
                close(dmabuf);
            }
        }
        return rc;
    }
};

// Forwards queue indices from shadow words the GPU writes to the SSD's
// doorbell registers. It never reads a command, a completion or a page.
class Relay {
  public:
    static constexpr uint32_t kSlots = 255;
    // Idle scans before the thread starts sleeping between them.
    static constexpr uint32_t kSpins = 1u << 16;

    // The thread spins while doorbells arrive, then sleeps idle_us between
    // scans. Zero keeps it spinning.
    void start(uint32_t idle_us) {
        idle_us_ = idle_us;
        thread_ = std::thread([this] { run(); });
    }
    // shadow points to {SQ tail, CQ head}. Slots are immutable once added.
    void add(const volatile uint32_t* shadow, volatile uint32_t* sq, volatile uint32_t* cq, uint32_t depth) {
        const uint32_t n = count_.load(std::memory_order_relaxed);
        slots_[n] = {shadow, sq, cq, depth, 0, 0};
        count_.store(n + 1, std::memory_order_release);
    }
    uint32_t size() const { return count_.load(std::memory_order_relaxed); }
    void stop() {
        if (!thread_.joinable())
            return;
        stop_ = true;
        thread_.join();
    }

  private:
    struct Slot {
        const volatile uint32_t* shadow;
        volatile uint32_t* sq;
        volatile uint32_t* cq;
        uint32_t depth, last_sq, last_cq;
    };
    // A doorbell value is an absolute ring index, so forwarding only the
    // latest one is equivalent to forwarding each.
    static bool forward(volatile uint32_t* reg, uint32_t value, uint32_t depth, uint32_t& last) {
        if (value == last || value >= depth)
            return false;
        *reg = value;
        last = value;
        return true;
    }
    void run() {
        uint32_t idle = 0;
        while (!stop_.load(std::memory_order_relaxed)) {
            const uint32_t n = count_.load(std::memory_order_acquire);
            bool active = false;
            for (uint32_t i = 0; i < n; ++i) {
                auto& s = slots_[i];
                active |= forward(s.sq, s.shadow[0], s.depth, s.last_sq);
                active |= forward(s.cq, s.shadow[1], s.depth, s.last_cq);
            }
            if (active)
                idle = 0;
            else if (idle < kSpins)
                ++idle;
            else if (idle_us_)
                usleep(idle_us_);
        }
    }
    Slot slots_[kSlots]{};
    std::atomic<uint32_t> count_{0};
    std::atomic<bool> stop_{false};
    std::thread thread_;
    uint32_t idle_us_ = 0;
};
} // namespace mflashkv::local
