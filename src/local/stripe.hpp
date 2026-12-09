#pragma once
#include "protocol.hpp"

// Backend-neutral device code that presents several links as one block
// range, RAID 0 with a stripe unit of one block: logical block b is block
// b / drives on drive b % drives. `scatter` splits a batch into one batch per
// drive before submit; `gather` returns the results after finish. One group
// of lanes runs per drive.
namespace mflashkv::local {
inline constexpr uint32_t kStripeLanes = 256;

// Scratch arrays hold `capacity` entries per drive; drive d starts at d * capacity.
struct StripeMap {
    uint32_t drives = 0, capacity = 0;
    uint64_t block_count = 0; // logical blocks
    IoRequest* items = nullptr;
    IoStatus* results = nullptr;
    uint32_t* origin = nullptr; // index of the logical request behind each entry
    uint32_t* counts = nullptr; // one per drive
    // lkeys[d * kMaxBuffers + k - 1] is drive d's lkey for logical lkey k, zero when free.
    const uint32_t* lkeys = nullptr;
};

// Collect this drive's requests in their original order. Each lane owns a
// contiguous share of the batch; `offsets` holds one word per lane. An
// invalid block or lkey becomes one that the drive's link rejects.
template <class Sync>
MFLASHKV_LOCAL_FN inline void scatter(const StripeMap& m, uint32_t drive, const RequestView& in, Lane L,
                                      uint32_t* offsets, Sync sync) {
    const uint32_t count = *in.count;
    const uint32_t n = count <= in.capacity ? count : 0;
    const uint32_t begin = uint32_t(uint64_t(n) * L.rank / L.size);
    const uint32_t end = uint32_t(uint64_t(n) * (L.rank + 1) / L.size);
    uint32_t mine = 0;
    for (uint32_t i = begin; i < end; ++i)
        mine += in.items[i].block_id % m.drives == drive;
    offsets[L.rank] = mine;
    sync();
    if (!L.rank) {
        uint32_t total = 0;
        for (uint32_t r = 0; r < L.size; ++r) {
            const uint32_t share = offsets[r];
            offsets[r] = total;
            total += share;
        }
        m.counts[drive] = total;
    }
    sync();
    IoRequest* items = m.items + size_t(drive) * m.capacity;
    uint32_t* origin = m.origin + size_t(drive) * m.capacity;
    uint32_t j = offsets[L.rank];
    for (uint32_t i = begin; i < end; ++i) {
        const IoRequest r = in.items[i];
        if (r.block_id % m.drives != drive)
            continue;
        // A request of several blocks stays whole only on a single drive.
        const bool whole = r.pages <= 1 || m.drives == 1;
        items[j].block_id = whole && r.block_id < m.block_count ? r.block_id / m.drives : UINT64_MAX;
        items[j].address = r.address;
        items[j].pages = r.pages;
        items[j].lkey = r.lkey && r.lkey <= kMaxBuffers ? m.lkeys[size_t(drive) * kMaxBuffers + r.lkey - 1] : 0;
        origin[j] = i;
        ++j;
    }
}

// Copy this drive's results to the positions of the logical requests.
MFLASHKV_LOCAL_FN inline void gather(const StripeMap& m, uint32_t drive, const RequestView& in, IoStatus* out,
                                     Lane L) {
    if (*in.count > in.capacity) {
        // Scatter issued nothing. One drive's lanes report it.
        for (uint32_t i = L.rank; !drive && i < in.capacity; i += L.size)
            set_status(out[i], IoCode::NotCompleted);
        return;
    }
    const IoStatus* results = m.results + size_t(drive) * m.capacity;
    const uint32_t* origin = m.origin + size_t(drive) * m.capacity;
    const uint32_t n = m.counts[drive];
    for (uint32_t j = L.rank; j < n; j += L.size)
        out[origin[j]] = results[j];
}
} // namespace mflashkv::local
