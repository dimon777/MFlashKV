// Drives one SSD of the same-host target from the CPU alone: the queue, the
// payload page and the doorbells are all host memory, and no accelerator is
// involved. It separates a problem of the drive or the module from a problem
// of the accelerator's view of the queue.
//
//   sudo build/test/local_host_probe CONTROLLER BLOCK [nofua]
//
// Writes a pattern to 4 KiB block BLOCK, reads it back and compares. The
// controller stops when the program exits; reload the module afterwards.
#include "../src/local/host.hpp"
#include "mflashkv/nvme.hpp"
#include <chrono>
#include <cstdio>
#include <cstdlib>

using namespace mflashkv;

namespace {
constexpr size_t kQueueBytes = 2u << 20;
constexpr uint64_t kCqOffset = 2048 * sizeof(nvme::Command);

int fail(const char* what, int rc) {
    std::fprintf(stderr, "%s: %s\n", what, std::strerror(rc < 0 ? -rc : rc));
    return 1;
}
} // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "Usage: local_host_probe CONTROLLER BLOCK [nofua]\n");
        return 2;
    }
    const uint32_t controller = uint32_t(std::strtoul(argv[1], nullptr, 10));
    const uint64_t block = std::strtoull(argv[2], nullptr, 10);
    const bool fua = argc < 4 || std::strcmp(argv[3], "nofua");

    const int fd = open("/dev/mflashkv_target", O_RDWR | O_CLOEXEC);
    if (fd < 0)
        return fail("open /dev/mflashkv_target", errno);
    local::HostPages queue, payload;
    std::vector<uint64_t> queue_dma, payload_dma;
    uint32_t queue_handle = 0, payload_handle = 0;
    if (int rc = queue.allocate_mapped(fd, controller, kQueueBytes, true, queue_dma, &queue_handle))
        return fail("queue memory", rc);
    if (int rc = payload.allocate_mapped(fd, controller, 2 * kBlockBytes, false, payload_dma, &payload_handle))
        return fail("payload memory", rc);

    mflashkv_local_queue r{};
    r.index = controller;
    r.qid = 1;
    r.handle = queue_handle;
    r.sq_offset = 0;
    r.cq_offset = kCqOffset;
    if (ioctl(fd, MFLASHKV_LOCAL_QUEUE, &r))
        return fail("MFLASHKV_LOCAL_QUEUE", errno);
    std::printf("queue: depth=%u nsid=%u lba_bytes=%u ns_blocks=%llu\n", r.depth, r.nsid, r.lba_bytes,
                static_cast<unsigned long long>(r.ns_blocks));
    void* page = mmap(nullptr, kBlockBytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, off_t(r.doorbell_mmap));
    if (page == MAP_FAILED)
        return fail("mmap doorbells", errno);
    auto* sq_doorbell = reinterpret_cast<volatile uint32_t*>(static_cast<char*>(page) + r.sq_doorbell);
    auto* cq_doorbell = reinterpret_cast<volatile uint32_t*>(static_cast<char*>(page) + r.cq_doorbell);
    auto* sq = static_cast<nvme::Command*>(queue.address);
    auto* cq = reinterpret_cast<const volatile nvme::Completion*>(static_cast<char*>(queue.address) + kCqOffset);
    auto* data = static_cast<uint8_t*>(payload.address);

    uint32_t tail = 0, head = 0, phase = 1;
    // One command at a time. Returns the NVMe status field without the phase bit, or -1 on a timeout.
    auto run = [&](uint8_t opcode, uint64_t dma) -> int {
        nvme::Command cmd{};
        nvme::fill_rw(cmd, opcode, uint16_t(tail), r.nsid, dma, block, kBlockBytes / r.lba_bytes);
        if (!fua)
            cmd.control = 0;
        sq[tail] = cmd;
        tail = (tail + 1) % r.depth;
        std::atomic_thread_fence(std::memory_order_seq_cst);
        *sq_doorbell = tail;
        const auto start = std::chrono::steady_clock::now();
        while ((cq[head].status & 1u) != phase)
            if (std::chrono::steady_clock::now() - start > std::chrono::seconds(10))
                return -1;
        const int status = cq[head].status >> 1;
        if (++head == r.depth) {
            head = 0;
            phase ^= 1;
        }
        *cq_doorbell = head;
        return status;
    };
    auto report = [](const char* name, int status) {
        if (status < 0)
            std::printf("%s: no completion in 10 s\n", name);
        else if (status)
            std::printf("%s: NVMe error SCT=%d SC=0x%02x\n", name, (status >> 8) & 7, status & 0xff);
        else
            std::printf("%s: ok\n", name);
        return status == 0;
    };

    for (uint32_t i = 0; i < kBlockBytes; ++i)
        data[i] = uint8_t(i * 7 + block);
    bool ok = report("read before", run(nvme::kRead, payload_dma[1]));
    ok = report(fua ? "write (FUA)" : "write (no FUA)", run(nvme::kWrite, payload_dma[0])) && ok;
    std::memset(data + kBlockBytes, 0, kBlockBytes);
    ok = report("read back", run(nvme::kRead, payload_dma[1])) && ok;
    if (ok) {
        ok = !std::memcmp(data, data + kBlockBytes, kBlockBytes);
        std::printf("compare: %s\n", ok ? "the block read back is the block written" : "DIFFERENT");
    }
    return ok ? 0 : 1;
}
