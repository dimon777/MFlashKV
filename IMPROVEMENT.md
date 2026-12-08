# Improvements

Work that is known to be worth doing and has not been started.

## Host memory buffer for DRAM-less SSDs

**Problem.** The target module never enables the NVMe Host Memory Buffer (HMB). A DRAM-less SSD keeps its logical-to-physical map in that buffer. Without it the drive falls back to a small internal cache, and 4 KiB writes slow down far more than reads.

**Evidence.** Measured on 2026-12-07 with an RTX 4080 and an SPCC M.2 SSD (MAXIO MAP1602, DRAM-less, PCIe 4.0 on an x1 link). The same-host CUDA backend ran with host payload, host queues and relayed doorbells. Linux allocates a 40 MiB host memory buffer for this drive (`nvme nvme1: allocated 40 MiB host memory buffer`).

| 4 KiB at depth 256 | Linux `nvme` driver, `fio` with `io_uring` | MFlashKV, `kvstore_check 0 100000 4096 0` |
|---|---|---|
| Writes | 118k/s, 459 MiB/s | about 37k/s, 146 MiB/s |
| Reads | 298k/s, 1162 MiB/s | about 155k/s, 600 MiB/s |

The MFlashKV figures include the example's CPU work: it generates every block and compares every block it reads. That accounts for part of the read gap and cannot account for a threefold write gap. A raw `stripe_io` write of 64 MiB was as slow as the KV store, so the block cache is not the cause.

The missing buffer is the leading explanation and has not been confirmed by experiment. The doorbell relay thread is the other candidate. It carries reads at 155k/s through the same path, so it is unlikely to hold writes at 37k/s.

**Affected drives.** Any controller that reports a nonzero preferred buffer size. That includes the MAXIO MAP1602 and the Phison PS5021-E21, both of which the module accepts.

**Proposed change.** All of it belongs in the controller setup in [target/mflashkv_target.c](target/mflashkv_target.c), after Identify Controller and before the first I/O queue is created.

1. Read `hmpre` (preferred size) and `hmmin` (minimum size) from the Identify Controller data. Both count 4 KiB units. Skip the feature when `hmpre` is zero.
2. Allocate the buffer with `dma_alloc_coherent` in as few chunks as possible, falling back to smaller chunks. Honor `hmminds` (smallest chunk) and `hmmaxd` (most descriptors). Give up, and continue without a buffer, when less than `hmmin` can be allocated.
3. Fill a descriptor list: one 16-byte entry per chunk with the chunk's DMA address and its size in pages.
4. Send Set Features with feature `0x0D`: enable bit in `cdw11`, total size in pages in `cdw12`, the descriptor list address in `cdw13` and `cdw14`, the entry count in `cdw15`.
5. On stop, disable the feature, or disable the controller, before the memory is freed. The drive owns the buffer while the feature is on.

A module parameter should cap the size, as `nvme.max_host_mem_size_mb` does in Linux, and a value of zero should turn the feature off. The buffer is ordinary kernel memory owned by the module. It does not go through the initiator, so no transport or user-space interface changes.

**How to verify.** Load the module with and without the buffer on a DRAM-less drive and compare write rates. Success is a write rate close to the native driver's figure above. Comparable numbers need a mode in `stripe_io` or `kvstore_check` that times only the I/O, without generating or comparing data on the CPU. That mode does not exist yet and is part of this work.
