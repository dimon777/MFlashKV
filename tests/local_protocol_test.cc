// Runs the same-host device protocol on CPU threads against a simulated NVMe
// queue pair. Lanes are threads and the barrier is std::barrier. The SSD
// model treats each DMA address as a host pointer.
#include "../src/local/protocol.hpp"
#include <atomic>
#include <barrier>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

using namespace mflashkv;
using namespace mflashkv::local;

#define REQUIRE(condition)                                                   \
    do {                                                                     \
        if (!(condition)) {                                                  \
            std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #condition); \
            std::exit(1);                                                    \
        }                                                                    \
    } while (0)

namespace {
constexpr uint32_t kDiskBlocks = 4096;

struct Ssd {
    uint32_t depth;
    std::vector<nvme::Command> sq;
    std::vector<nvme::Completion> cq;
    std::atomic<uint32_t> sq_doorbell{0}, cq_doorbell{0};
    std::vector<uint8_t> disk = std::vector<uint8_t>(size_t(kDiskBlocks) * kBlockBytes);
    uint64_t fail_block = UINT64_MAX;
    bool dead = false, reverse = false;
    uint32_t sq_head = 0, cq_tail = 0, cq_phase = 1;
    std::atomic<bool> stop{false};
    std::thread worker;

    explicit Ssd(uint32_t d) : depth(d), sq(d), cq(d) {
        for (size_t i = 0; i < disk.size(); ++i)
            disk[i] = uint8_t(i * 31 + i / kBlockBytes);
        worker = std::thread([this] { run(); });
    }
    ~Ssd() {
        stop = true;
        worker.join();
    }
    void run() {
        while (!stop) {
            const uint32_t tail = sq_doorbell.load();
            if (dead || tail == sq_head) {
                std::this_thread::yield();
                continue;
            }
            std::vector<nvme::Command> commands;
            for (; sq_head != tail; sq_head = (sq_head + 1) % depth)
                commands.push_back(sq[sq_head]);
            if (reverse)
                for (size_t i = 0; i < commands.size() / 2; ++i)
                    std::swap(commands[i], commands[commands.size() - 1 - i]);
            for (const auto& c : commands) {
                uint16_t status = 0;
                const uint64_t block = c.slba / (kBlockBytes / 512);
                if (c.nsid != 1 || c.nlb != kBlockBytes / 512 - 1 || block >= kDiskBlocks)
                    status = 0x80; // LBA out of range
                else if (block == fail_block)
                    status = 0x281; // media error, unrecovered read
                else if (c.opcode == nvme::kRead)
                    std::memcpy(reinterpret_cast<void*>(c.prp1), &disk[block * kBlockBytes], kBlockBytes);
                else if (c.opcode == nvme::kWrite)
                    std::memcpy(&disk[block * kBlockBytes], reinterpret_cast<void*>(c.prp1), kBlockBytes);
                else
                    status = 0x01;
                nvme::Completion e{};
                e.sq_head = uint16_t(sq_head);
                e.sq_id = 1;
                e.cid = c.cid;
                // The status word, which carries the phase, lands last.
                e.status = 0;
                cq[cq_tail] = e;
                reinterpret_cast<std::atomic<uint16_t>*>(&cq[cq_tail].status)
                    ->store(uint16_t(status << 1 | cq_phase));
                if (++cq_tail == depth) {
                    cq_tail = 0;
                    cq_phase ^= 1;
                }
            }
        }
    }
};

struct Rig {
    Ssd ssd;
    DeviceLink link;
    BufferEntry buffers[kMaxBuffers]{};
    std::vector<uint8_t> payload;
    std::vector<uint64_t> dma;
    std::vector<IoRequest> requests;
    std::vector<IoStatus> results;
    uint32_t count = 0;
    IoBatch batch;

    Rig(uint32_t depth, uint32_t pages, uint32_t lanes_) : ssd(depth), lanes(lanes_) {
        payload.resize(size_t(pages + 1) * kBlockBytes);
        // Page-align the payload inside its allocation.
        base = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(payload.data()) + 4095) & ~uintptr_t(4095));
        for (uint32_t i = 0; i < pages; ++i)
            dma.push_back(reinterpret_cast<uintptr_t>(base) + uint64_t(i) * kBlockBytes);
        buffers[2] = {reinterpret_cast<uintptr_t>(base), pages, dma.data()};
        link.first_block = 16;
        link.block_count = kDiskBlocks - 16;
        link.nsid = 1;
        link.qid = 1;
        link.depth = depth;
        link.lba_bytes = 512;
        link.max_polls = 200000000;
        link.sq = ssd.sq.data();
        link.cq = ssd.cq.data();
        link.sq_doorbell = reinterpret_cast<volatile uint32_t*>(&ssd.sq_doorbell);
        link.cq_doorbell = reinterpret_cast<volatile uint32_t*>(&ssd.cq_doorbell);
        link.buffers = buffers;
        requests.resize(pages);
        results.resize(pages);
        batch = {&link, {requests.data(), &count, pages}, results.data()};
    }
    uint8_t* base = nullptr;
    uint32_t lanes;

    template <class Body> void run_lanes(Body body) {
        std::barrier<> barrier(lanes);
        Shared shared{};
        std::vector<std::thread> threads;
        for (uint32_t rank = 0; rank < lanes; ++rank)
            threads.emplace_back([&, rank] { body(Lane{rank, lanes}, &shared, [&] { barrier.arrive_and_wait(); }); });
        for (auto& t : threads)
            t.join();
    }
    void run(Operation op) {
        run_lanes([&](Lane L, Shared* s, auto sync) { submit(batch, L, op, s, sync); });
        run_lanes([&](Lane L, Shared* s, auto sync) { finish(batch, L, s, sync); });
    }
    void request(uint32_t i, uint64_t block, uint32_t page) {
        requests[i] = {block, base + size_t(page) * kBlockBytes, 3};
    }
    const uint8_t* disk(uint64_t block) const { return &ssd.disk[(16 + block) * kBlockBytes]; }
};

void test_multi_wave(uint32_t depth, uint32_t lanes, bool reverse) {
    const uint32_t n = 3 * depth + 17;
    Rig rig(depth, n, lanes);
    rig.ssd.reverse = reverse;
    // Repeat so the queue indices and the CQ phase wrap several times.
    for (int round = 0; round < 3; ++round) {
        for (uint32_t i = 0; i < n; ++i)
            rig.request(i, (i * 7 + round) % 2000, n - 1 - i);
        rig.count = n;
        std::memset(rig.base, 0, size_t(n) * kBlockBytes);
        rig.run(Operation::Read);
        for (uint32_t i = 0; i < n; ++i) {
            REQUIRE(rig.results[i].code == IoCode::Success);
            REQUIRE(!std::memcmp(rig.base + size_t(n - 1 - i) * kBlockBytes, rig.disk((i * 7 + round) % 2000),
                                 kBlockBytes));
        }
    }
    REQUIRE(!rig.link.fault && !rig.link.count && !rig.link.batch_count);
    REQUIRE(rig.link.statistics.nvme_submitted == 3ull * n);
    REQUIRE(rig.ssd.cq_doorbell.load() == rig.link.head);
}

void test_write_then_read() {
    Rig rig(256, 40, 4);
    for (uint32_t i = 0; i < 40; ++i) {
        std::memset(rig.base + size_t(i) * kBlockBytes, 0xc0 + i, kBlockBytes);
        rig.request(i, 3000 + i, i);
    }
    rig.count = 40;
    rig.run(Operation::Write);
    for (uint32_t i = 0; i < 40; ++i) {
        REQUIRE(rig.results[i].code == IoCode::Success);
        REQUIRE(rig.disk(3000 + i)[100] == uint8_t(0xc0 + i));
    }
    std::memset(rig.base, 0, 40 * kBlockBytes);
    rig.run(Operation::Read);
    for (uint32_t i = 0; i < 40; ++i)
        REQUIRE(rig.base[size_t(i) * kBlockBytes + 4095] == uint8_t(0xc0 + i));
    // A zero count leaves the link idle.
    rig.count = 0;
    rig.run(Operation::Read);
    REQUIRE(rig.link.statistics.batches == 2);
}

void test_rejections() {
    Rig rig(256, 300, 3);
    const auto expect_rejected = [&](uint32_t n) {
        const uint64_t before = rig.link.statistics.nvme_submitted;
        rig.count = n;
        rig.run(Operation::Read);
        REQUIRE(rig.link.statistics.nvme_submitted == before);
        for (uint32_t i = 0; i < n && i < 300; ++i)
            REQUIRE(rig.results[i].code == IoCode::NotCompleted);
        REQUIRE(!rig.link.fault);
    };
    for (uint32_t i = 0; i < 300; ++i)
        rig.request(i, i, i);
    rig.request(5, rig.link.block_count, 5); // past the link's range
    expect_rejected(10);
    rig.request(5, 5, 5);
    rig.requests[7].lkey = 2; // free buffer entry
    expect_rejected(10);
    rig.requests[7].lkey = 65;
    expect_rejected(10);
    rig.requests[7] = {7, rig.base + 7 * kBlockBytes + 8, 3}; // not page aligned
    expect_rejected(10);
    rig.requests[7] = {7, rig.base + 300 * size_t(kBlockBytes), 3}; // one page past the range
    expect_rejected(10);
    rig.requests[7] = {7, rig.base - kBlockBytes, 3};
    expect_rejected(10);
    rig.request(7, 7, 7);
    expect_rejected(301); // count beyond capacity

    // An invalid request in the second wave: the first wave completes.
    rig.request(280, rig.link.block_count + 1, 280);
    rig.count = 300;
    rig.run(Operation::Read);
    for (uint32_t i = 0; i < 300; ++i)
        REQUIRE(rig.results[i].code == (i < 255 ? IoCode::Success : IoCode::NotCompleted));
    REQUIRE(!rig.link.fault);
    rig.request(280, 280, 280);
    rig.run(Operation::Read);
    for (uint32_t i = 0; i < 300; ++i)
        REQUIRE(rig.results[i].code == IoCode::Success);
}

void test_nvme_error() {
    Rig rig(256, 600, 2);
    for (uint32_t i = 0; i < 600; ++i)
        rig.request(i, i, i);
    rig.ssd.fail_block = 16 + 300; // in the second wave
    rig.count = 600;
    rig.run(Operation::Read);
    for (uint32_t i = 0; i < 600; ++i) {
        const IoCode expected = i == 300 ? IoCode::NvmeError : i < 510 ? IoCode::Success : IoCode::NotCompleted;
        REQUIRE(rig.results[i].code == expected);
    }
    REQUIRE(rig.results[300].nvme_sct == 2 && rig.results[300].nvme_sc == 0x81);
    REQUIRE(!rig.link.fault);
    rig.ssd.fail_block = UINT64_MAX;
    rig.run(Operation::Read);
    REQUIRE(rig.results[599].code == IoCode::Success);
}

void test_timeout() {
    Rig rig(256, 8, 2);
    rig.link.max_polls = 100000;
    rig.ssd.dead = true;
    for (uint32_t i = 0; i < 8; ++i)
        rig.request(i, i, i);
    rig.count = 8;
    rig.run(Operation::Read);
    for (uint32_t i = 0; i < 8; ++i)
        REQUIRE(rig.results[i].code == IoCode::TransportError);
    REQUIRE(rig.link.fault && rig.link.statistics.failures == 1);
    // A faulted link refuses further work.
    rig.run(Operation::Read);
    for (uint32_t i = 0; i < 8; ++i)
        REQUIRE(rig.results[i].code == IoCode::TransportError);
    REQUIRE(rig.link.statistics.nvme_submitted == 8);
}
} // namespace

int main() {
    for (uint32_t depth : {256u, 2048u})
        for (uint32_t lanes : {1u, 5u, 32u})
            for (bool reverse : {false, true})
                test_multi_wave(depth, lanes, reverse);
    test_write_then_read();
    test_rejections();
    test_nvme_error();
    test_timeout();
    std::puts("local protocol: all tests passed");
    return 0;
}
