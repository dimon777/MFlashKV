#pragma once
#include "link.hpp"

// Device-only under a GPU compiler: the barrier hook is a device function.
#if defined(__CUDACC__)
#define MFLASHKV_LOCAL_FN __device__
#elif defined(__HIP__)
#define MFLASHKV_LOCAL_FN __attribute__((device))
#else
#define MFLASHKV_LOCAL_FN
#endif

// Backend-neutral device protocol. A group of lanes serves one link: every
// lane builds commands, lane 0 alone touches queue state and doorbells.
// `sync` is a barrier that all lanes reach together.
namespace mflashkv::local {
struct Lane {
    uint32_t rank, size;
};
// Written by lane 0 and read by the others only across a barrier, except
// `bad`, which any lane may raise.
struct Shared {
    uint32_t bad, next, first;
};
enum class WaveResult { Success, NvmeError, TransportError };

MFLASHKV_LOCAL_FN inline void set_status(IoStatus& s, IoCode code, uint16_t raw = 0) {
    s.code = code;
    s.nvme_sct = uint8_t((raw >> 9) & 7);
    s.nvme_sc = uint8_t(raw >> 1);
    s.reserved = 0;
}
// The SSD's addresses of the request's pages, or null for an invalid request.
MFLASHKV_LOCAL_FN inline const uint64_t* translate(const DeviceLink* q, const IoRequest& r, uint32_t pages) {
    if (!r.lkey || r.lkey > kMaxBuffers)
        return nullptr;
    const BufferEntry& b = q->buffers[r.lkey - 1];
    // An address below the base wraps to a page number beyond the range.
    const uint64_t offset = uint64_t(reinterpret_cast<uintptr_t>(r.address)) - b.base;
    const uint64_t first = offset / kBlockBytes;
    if ((offset & (kBlockBytes - 1)) || first >= b.pages || pages > b.pages - first)
        return nullptr;
    for (uint32_t k = 0; k < pages; ++k)
        if (!b.dma[first + k])
            return nullptr;
    return b.dma + first;
}
// Each lane writes its share of the wave into free SQ entries. Nothing is
// visible to the SSD until publish. Returns false for an invalid request.
MFLASHKV_LOCAL_FN inline bool fill(DeviceLink* q, Lane L, Operation op, const IoRequest* req, uint32_t n,
                                   IoStatus* results) {
    const uint32_t lbas = kBlockBytes / q->lba_bytes;
    const uint8_t opcode = op == Operation::Write ? nvme::kWrite : nvme::kRead;
    bool valid = true;
    for (uint32_t i = L.rank; i < n; i += L.size) {
        const uint32_t pages = req[i].pages ? req[i].pages : 1;
        const uint64_t* dma = nullptr;
        if (pages > q->max_pages || req[i].block_id >= q->block_count || pages > q->block_count - req[i].block_id ||
            !(dma = translate(q, req[i], pages))) {
            valid = false;
            continue;
        }
        const uint32_t slot = (q->tail + i) % q->depth;
        nvme::Command cmd{};
        nvme::fill_rw(cmd, opcode, nvme::advance_cid(q->next_cid, i), q->nsid, dma[0],
                      q->first_block + req[i].block_id, lbas);
        cmd.nlb = uint16_t(pages * lbas - 1);
        if (pages == 2) {
            cmd.prp2 = dma[1];
        } else if (pages > 2) {
            uint64_t* list = q->prp_lists + size_t(slot) * kPrpEntries;
            for (uint32_t k = 1; k < pages; ++k)
                list[k - 1] = dma[k];
            cmd.prp2 = q->prp_dma[slot];
        }
        if (!q->fua)
            cmd.control = 0;
        q->sq[slot] = cmd;
        set_status(results[i], IoCode::Pending);
    }
    return valid;
}
// Lane 0, after a barrier that follows every lane's fill.
MFLASHKV_LOCAL_FN inline void publish(DeviceLink* q, Operation op, uint32_t n) {
    const uint32_t tail = nvme::ring_advance(q->tail, n, q->depth);
    *q->sq_doorbell = tail;
    q->tail = tail;
    q->base_cid = q->next_cid;
    q->next_cid = nvme::advance_cid(q->next_cid, n);
    q->count = n;
    q->op = op;
    q->statistics.nvme_submitted += n;
    ++q->statistics.sq_doorbells;
}
// Lane 0: consume one CQE per command of the wave in flight. CIDs identify
// request slots, so completions may arrive in any order.
MFLASHKV_LOCAL_FN inline WaveResult retire(DeviceLink* q, IoStatus* results) {
    const uint32_t n = q->count;
    for (uint32_t i = 0; i < (n + 31) / 32; ++i)
        q->seen[i] = 0;
    uint32_t done = 0, stale = 0;
    bool nvme_error = false, valid = true;
    while (done < n) {
        const volatile nvme::Completion* c = q->cq + q->head;
        // The phase bit is in the last word the SSD writes.
        const uint16_t status = c->status;
        if ((status & 1u) != q->phase) {
            if (++stale > q->max_polls)
                break;
            continue;
        }
        const uint32_t slot = nvme::cid_slot(c->cid, q->base_cid);
        const uint32_t bit = 1u << (slot % 32);
        if (c->sq_id != q->qid || c->sq_head >= q->depth || slot >= n || (q->seen[slot / 32] & bit)) {
            valid = false;
            break;
        }
        q->seen[slot / 32] |= bit;
        if (status >> 1) {
            set_status(results[slot], IoCode::NvmeError, status);
            nvme_error = true;
        } else {
            set_status(results[slot], IoCode::Success);
        }
        ++done;
        if (++q->head == q->depth) {
            q->head = 0;
            q->phase ^= 1;
        }
    }
    q->statistics.stale_polls += stale;
    q->count = 0;
    if (done != n || !valid) {
        q->fault = 1;
        ++q->statistics.failures;
        for (uint32_t i = 0; i < n; ++i)
            if (results[i].code == IoCode::Pending)
                set_status(results[i], IoCode::TransportError);
        return WaveResult::TransportError;
    }
    *q->cq_doorbell = q->head;
    ++q->statistics.cq_doorbells;
    return nvme_error ? WaveResult::NvmeError : WaveResult::Success;
}

// Issue the first wave of a batch. A rejected batch publishes nothing.
template <class Sync>
MFLASHKV_LOCAL_FN inline void submit(const IoBatch& b, Lane L, Operation op, Shared* shared, Sync sync) {
    auto* q = static_cast<DeviceLink*>(b.link);
    const uint32_t count = *b.requests.count, capacity = b.requests.capacity;
    const bool accepted =
        count <= capacity && !q->fault && (op == Operation::Read || op == Operation::Write);
    const uint32_t wave = accepted ? nvme::wave_size(count, q->depth) : 0;
    if (!L.rank) {
        shared->bad = 0;
        q->count = 0;
        q->batch_count = 0;
    }
    sync();
    if (wave && !fill(q, L, op, b.requests.items, wave, b.results))
        shared->bad = 1;
    sync();
    const uint32_t issued = shared->bad ? 0 : wave;
    if (!L.rank && issued) {
        publish(q, op, issued);
        q->batch_count = count;
        ++q->statistics.batches;
    }
    const IoCode code = q->fault ? IoCode::TransportError : IoCode::NotCompleted;
    for (uint32_t i = issued + L.rank; i < (count < capacity ? count : capacity); i += L.size)
        set_status(b.results[i], code);
    sync();
}

// Complete the wave in flight, then issue and complete the rest of the batch.
template <class Sync> MFLASHKV_LOCAL_FN inline void finish(const IoBatch& b, Lane L, Shared* shared, Sync sync) {
    auto* q = static_cast<DeviceLink*>(b.link);
    uint32_t first = 0;
    for (;;) {
        if (!L.rank) {
            shared->bad = 0;
            shared->next = 0;
            if (q->count) {
                const uint32_t done = first + q->count;
                if (retire(q, b.results + first) == WaveResult::Success && done < q->batch_count)
                    shared->next = nvme::wave_size(q->batch_count - done, q->depth);
                first = done;
            }
            shared->first = first;
        }
        sync();
        const uint32_t wave = shared->next;
        first = shared->first;
        if (!wave)
            break;
        if (!fill(q, L, q->op, b.requests.items + first, wave, b.results + first))
            shared->bad = 1;
        sync();
        if (shared->bad) {
            for (uint32_t i = L.rank; i < wave; i += L.size)
                set_status(b.results[first + i], IoCode::NotCompleted);
            break;
        }
        if (!L.rank)
            publish(q, q->op, wave);
        sync();
    }
    sync();
    if (!L.rank) {
        q->count = 0;
        q->batch_count = 0;
    }
}
} // namespace mflashkv::local
