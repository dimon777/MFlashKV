#pragma once
#include "target_uapi.h"

/* Same-host transport: no NIC. The accelerator's own memory holds the NVMe
 * queues and payload pages; the SSD reaches it by DMA-BUF. The initiator
 * process maps the queue's doorbell page and owns the controller until its
 * file closes. Every capability here requires CAP_SYS_RAWIO. */
#define MFLASHKV_LOCAL_ABI 2
#define MFLASHKV_LOCAL_MAPS 64
/* One registration: at most 64 GiB of 4 KiB pages. */
#define MFLASHKV_LOCAL_MAX_PAGES (1U << 24)

/* Map [offset, offset + pages * 4096) of a DMA-BUF for the SSD. The module
 * writes one SSD DMA address per page to dma_addresses. The mapping stays
 * pinned until the controller stops. */
struct mflashkv_local_map {
    __u32 index;
    __s32 dma_buf_fd;
    __u64 offset;
    __u64 dma_addresses; /* user pointer to pages * __u64 */
    __u32 pages;
    __u32 handle; /* out */
};
/* Create NVMe queue pair `qid` in a mapped range. The SQ needs depth * 64
 * bytes and the CQ depth * 16 bytes, each page aligned and contiguous in the
 * SSD's DMA address space. The caller zeroes both before this call.
 * max_depth, if not zero, is a power of two from 2 up: the queue is no deeper
 * than that, for a caller whose memory has no longer contiguous run. */
struct mflashkv_local_queue {
    __u32 index, qid;
    __u32 handle, max_depth;
    __u64 sq_offset, cq_offset; /* byte offsets within the mapped range */
    /* out */
    __u32 abi, depth, nsid, lba_bytes, db_stride;
    /* Offsets of the two 32-bit doorbells in the mmap()ed page. The page
     * also holds adjacent queues' doorbells. max_pages is the most 4 KiB
     * pages the controller takes in one command, at most 1024. */
    __u32 sq_doorbell, cq_doorbell, max_pages;
    __u64 ns_blocks;
    __u64 doorbell_mmap; /* mmap offset of the 4 KiB doorbell page */
};
#define MFLASHKV_LOCAL_MAP   _IOWR('G', 7, struct mflashkv_local_map)
#define MFLASHKV_LOCAL_QUEUE _IOWR('G', 8, struct mflashkv_local_queue)
