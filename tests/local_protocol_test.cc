// Runs the same-host device protocol on CPU threads against a simulated NVMe
// queue pair, and the striping code against several of them. Lanes are
// threads and the barrier is std::barrier. The SSD model treats each DMA
// address as a host pointer.
#include "../src/local/protocol.hpp"
#include "../src/local/stripe.hpp"
#include <atomic>
#include <barrier>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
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
                const uint32_t sectors = uint32_t(c.nlb) + 1, pages = sectors / (kBlockBytes / 512);
                if (c.nsid != 1 || sectors % (kBlockBytes / 512) || block >= kDiskBlocks || pages > kDiskBlocks - block)
                    status = 0x80; // LBA out of range
                else if (fail_block >= block && fail_block < block + pages)
                    status = 0x281; // media error, unrecovered read
                else if (c.opcode != nvme::kRead && c.opcode != nvme::kWrite)
                    status = 0x01;
                else
                    for (uint32_t k = 0; k < pages; ++k) {
                        // PRP: the first page, then the second page or a list of the rest.
                        const uint64_t page = !k ? c.prp1 : pages == 2 ? c.prp2 : reinterpret_cast<const uint64_t*>(c.prp2)[k - 1];
                        uint8_t* stored = &disk[(block + k) * kBlockBytes];
                        if (c.opcode == nvme::kRead)
                            std::memcpy(reinterpret_cast<void*>(page), stored, kBlockBytes);
                        else
                            std::memcpy(stored, reinterpret_cast<void*>(page), kBlockBytes);
                    }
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
    // One PRP list page per SQ slot; the simulated SSD's addresses are host pointers.
    std::vector<uint64_t> prp_lists, prp_dma;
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
        prp_lists.resize(size_t(depth) * kPrpEntries);
        for (uint32_t slot = 0; slot < depth; ++slot)
            prp_dma.push_back(reinterpret_cast<uintptr_t>(prp_lists.data() + size_t(slot) * kPrpEntries));
        link.prp_lists = prp_lists.data();
        link.prp_dma = prp_dma.data();
        link.max_pages = 64;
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

// Requests of 1, 2, 3 and 16 pages in one batch, over several waves and queue wraps.
void test_multi_page(uint32_t depth, uint32_t lanes, bool reverse) {
    const uint32_t sizes[] = {16, 1, 2, 3, 16, 5};
    const uint32_t n = 2 * depth + 9;
    uint32_t pages = 0;
    for (uint32_t i = 0; i < n; ++i)
        pages += sizes[i % 6];
    Rig rig(depth, pages, lanes);
    rig.ssd.reverse = reverse;
    std::vector<uint32_t> first(n);
    for (int round = 0; round < 3; ++round) {
        // Write blocks [100, 100 + pages) from the payload, then read them back shuffled.
        for (int pass = 0; pass < 2; ++pass) {
            uint32_t page = 0;
            for (uint32_t i = 0; i < n; ++i) {
                const uint32_t j = pass ? n - 1 - i : i; // the request order differs between the passes
                first[j] = page;
                page += sizes[j % 6];
            }
            // Request j covers the same disk blocks in both passes and different payload pages.
            uint32_t block = 100;
            for (uint32_t j = 0; j < n; ++j) {
                rig.request(j, block, first[j]);
                rig.requests[j].pages = sizes[j % 6] == 1 && (j & 1) ? 0 : sizes[j % 6]; // zero means one
                block += sizes[j % 6];
            }
            rig.count = n;
            if (!pass) {
                for (size_t b = 0; b < size_t(pages) * kBlockBytes; ++b)
                    rig.base[b] = uint8_t(b * 13 + b / kBlockBytes + round);
                rig.run(Operation::Write);
                for (uint32_t i = 0; i < n; ++i)
                    REQUIRE(rig.results[i].code == IoCode::Success);
                REQUIRE(!std::memcmp(rig.base, rig.disk(100), size_t(pages) * kBlockBytes));
            } else {
                std::memset(rig.base, 0, size_t(pages) * kBlockBytes);
                rig.run(Operation::Read);
                block = 100;
                for (uint32_t j = 0; j < n; ++j) {
                    REQUIRE(rig.results[j].code == IoCode::Success);
                    REQUIRE(!std::memcmp(rig.base + size_t(first[j]) * kBlockBytes, rig.disk(block),
                                         size_t(sizes[j % 6]) * kBlockBytes));
                    block += sizes[j % 6];
                }
            }
        }
    }
    REQUIRE(!rig.link.fault && rig.link.statistics.nvme_submitted == 6ull * n);

    // Rejected: more pages than the link allows, past the buffer, past the link's range.
    const auto rejected = [&](IoRequest r) {
        const uint64_t before = rig.link.statistics.nvme_submitted;
        rig.requests[0] = r;
        rig.count = 1;
        rig.run(Operation::Read);
        REQUIRE(rig.results[0].code == IoCode::NotCompleted && rig.link.statistics.nvme_submitted == before);
    };
    rejected({0, rig.base, 3, 65});
    rejected({0, rig.base + size_t(pages - 3) * kBlockBytes, 3, 4});
    rejected({rig.link.block_count - 3, rig.base, 3, 4});
    rig.link.max_pages = 1;
    rejected({0, rig.base, 3, 2});
    REQUIRE(!rig.link.fault);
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

// Several simulated SSDs behind one logical block range. Every drive maps the
// same payload under its own lkey.
struct StripeRig {
    static constexpr uint32_t kLogicalKey = 5;
    uint32_t drives, capacity, lanes;
    std::vector<std::unique_ptr<Rig>> rigs;
    std::vector<IoRequest> items, requests;
    std::vector<IoStatus> drive_results, results;
    std::vector<uint32_t> origin, counts, lkeys;
    uint32_t count = 0;
    StripeMap map;
    RequestView view;

    StripeRig(uint32_t drives_, uint32_t capacity_, uint32_t lanes_)
        : drives(drives_), capacity(capacity_), lanes(lanes_), items(size_t(drives_) * capacity_),
          requests(capacity_), drive_results(size_t(drives_) * capacity_), results(capacity_),
          origin(size_t(drives_) * capacity_), counts(drives_), lkeys(size_t(drives_) * kMaxBuffers) {
        for (uint32_t d = 0; d < drives; ++d) {
            rigs.push_back(std::make_unique<Rig>(256, capacity, 3));
            auto& rig = *rigs[d];
            rig.buffers[2] = {};
            rig.buffers[d] = {reinterpret_cast<uintptr_t>(base()), capacity, rigs[0]->dma.data()};
            lkeys[d * kMaxBuffers + kLogicalKey - 1] = d + 1;
            rig.batch = {&rig.link, {&items[size_t(d) * capacity], &counts[d], capacity},
                         &drive_results[size_t(d) * capacity]};
        }
        map.drives = drives;
        map.capacity = capacity;
        map.block_count = rigs[0]->link.block_count * drives;
        map.items = items.data();
        map.results = drive_results.data();
        map.origin = origin.data();
        map.counts = counts.data();
        map.lkeys = lkeys.data();
        view = {requests.data(), &count, capacity};
    }
    uint8_t* base() { return rigs[0]->base; }
    uint8_t* page(uint32_t i) { return base() + size_t(i) * kBlockBytes; }
    void request(uint32_t i, uint64_t block, uint32_t page_index) {
        requests[i] = {block, page(page_index), kLogicalKey};
    }
    const uint8_t* disk(uint64_t block) const { return rigs[block % drives]->disk(block / drives); }
    uint64_t submitted() const {
        uint64_t total = 0;
        for (const auto& rig : rigs)
            total += rig->link.statistics.nvme_submitted;
        return total;
    }
    template <class Body> void run_lanes(Body body) {
        std::barrier<> barrier(lanes);
        std::vector<std::thread> threads;
        for (uint32_t rank = 0; rank < lanes; ++rank)
            threads.emplace_back([&, rank] { body(Lane{rank, lanes}, [&] { barrier.arrive_and_wait(); }); });
        for (auto& t : threads)
            t.join();
    }
    void run(Operation op) {
        // Not a final status: every request must receive one.
        for (auto& s : results)
            s.code = IoCode::Pending;
        for (uint32_t d = 0; d < drives; ++d) {
            std::vector<uint32_t> offsets(lanes);
            run_lanes([&](Lane L, auto sync) { scatter(map, d, view, L, offsets.data(), sync); });
        }
        for (auto& rig : rigs)
            rig->run(op);
        for (uint32_t d = 0; d < drives; ++d)
            run_lanes([&](Lane L, auto) { gather(map, d, view, results.data(), L); });
    }
};

void test_stripe(uint32_t drives, uint32_t lanes) {
    const uint32_t n = 700;
    StripeRig stripe(drives, n, lanes);
    const auto block = [](uint32_t i) { return 11 + uint64_t(i) * 3; };
    for (uint32_t i = 0; i < n; ++i) {
        std::memset(stripe.page(i), int(i * 7 + 1), kBlockBytes);
        stripe.request(i, block(i), i);
    }
    stripe.count = n;
    stripe.run(Operation::Write);
    uint32_t total = 0;
    for (uint32_t d = 0; d < drives; ++d) {
        // Each drive keeps the order of the logical batch.
        for (uint32_t j = 1; j < stripe.counts[d]; ++j)
            REQUIRE(stripe.origin[size_t(d) * n + j - 1] < stripe.origin[size_t(d) * n + j]);
        total += stripe.counts[d];
    }
    REQUIRE(total == n);
    for (uint32_t i = 0; i < n; ++i) {
        REQUIRE(stripe.results[i].code == IoCode::Success);
        REQUIRE(stripe.disk(block(i))[9] == uint8_t(i * 7 + 1));
    }
    // Read back into the pages in reverse order.
    std::memset(stripe.base(), 0, size_t(n) * kBlockBytes);
    for (uint32_t i = 0; i < n; ++i)
        stripe.request(i, block(i), n - 1 - i);
    stripe.run(Operation::Read);
    for (uint32_t i = 0; i < n; ++i) {
        REQUIRE(stripe.results[i].code == IoCode::Success);
        REQUIRE(stripe.page(n - 1 - i)[4095] == uint8_t(i * 7 + 1));
    }

    // An invalid request stops the wave on its own drive only.
    const auto expect_drive_rejected = [&](uint32_t bad) {
        const uint64_t drive = stripe.requests[bad].block_id % drives;
        stripe.count = 40;
        stripe.run(Operation::Read);
        for (uint32_t i = 0; i < 40; ++i)
            REQUIRE(stripe.results[i].code ==
                    (stripe.requests[i].block_id % drives == drive ? IoCode::NotCompleted : IoCode::Success));
    };
    stripe.request(9, stripe.map.block_count, 9); // first block past the range
    expect_drive_rejected(9);
    stripe.request(9, block(9), 9);
    stripe.requests[9].lkey = 6; // no drive registered it
    expect_drive_rejected(9);
    stripe.requests[9].lkey = kMaxBuffers + 1;
    expect_drive_rejected(9);
    stripe.request(9, block(9), 9);

    const uint64_t before = stripe.submitted();
    stripe.count = n + 1; // beyond capacity
    stripe.run(Operation::Read);
    for (uint32_t i = 0; i < n; ++i)
        REQUIRE(stripe.results[i].code == IoCode::NotCompleted);
    stripe.count = 0;
    stripe.run(Operation::Read);
    REQUIRE(stripe.submitted() == before);
    for (const auto& rig : stripe.rigs)
        REQUIRE(!rig->link.fault);
}
} // namespace

int main() {
    for (uint32_t depth : {64u, 256u})
        for (uint32_t lanes : {1u, 5u, 64u})
            for (bool reverse : {false, true})
                test_multi_page(depth, lanes, reverse);
    for (uint32_t depth : {256u, 2048u})
        for (uint32_t lanes : {1u, 5u, 32u})
            for (bool reverse : {false, true})
                test_multi_wave(depth, lanes, reverse);
    test_write_then_read();
    test_rejections();
    test_nvme_error();
    test_timeout();
    for (uint32_t drives : {1u, 2u, 3u, 4u, 8u})
        for (uint32_t lanes : {1u, 7u, 64u})
            test_stripe(drives, lanes);
    std::puts("local protocol: all tests passed");
    return 0;
}
