# Findings: first runs on Radeon GPUs with a real SSD

What was learned when the same-host design ran for the first time on AMD hardware with a real NVMe drive, on 2026-12-09. Each finding gives the symptom, what was established, what was changed, and what is still open.

For how the design works see [DESIGN.md](DESIGN.md). For the model results before the SSD was added see [MODELS.md](MODELS.md#on-amd-radeon-gpus).

## Summary

- **The HIP backend works on a real GPU and SSD.** A Radeon GPU writes NVMe commands into a queue and the SSD moves each block to and from host pages. 100,000 blocks written and 102,400 read back at random were all correct.
- **The llama.cpp pager works with its blocks on that SSD.** Its logits are bit-identical to the same run with blocks in memory, across 184,893 blocks read from the SSD.
- **Three things had to change to get there:** the queue must be in uncached GPU memory, the queue must be placed where its memory is contiguous for the SSD, and cache writes must not force the drive to flush.
- **The real MiniMax-M3 on 8 GPUs runs at the same speed with its blocks on the SSD as with them in memory**, 65 ms per token, but at 8,192 tokens it hardly reads the SSD, so this is not yet a test under read load.
- **SSD reads inside llama.cpp are 4 to 5 times slower than on the RTX 4080 machine.** The queue there is only 64 to 128 entries deep because the process's GPU memory is scattered. This is the main open item.

## Test setup

| | |
|---|---|
| Machine | `ai-rig1`, Debian 13, kernel 6.12.90, 251 GB RAM, booted with `iommu=pt` |
| GPUs | 8 × Radeon AI PRO R9700 (32 GB, `gfx1201`), ROCm 7.2.4 |
| SSD | Crucial P3 Plus 2 TB (`CT2000P3PSSD8`), PCI `0000:46:00.0`, 512-byte LBAs, on a different root complex from every GPU |
| Module | `mflashkv_target` built with `TRANSPORT=local`, one queue pair, default depth 256 |
| llama.cpp | the fork's `mflashkv` branch, built with `-DGGML_HIP=ON -DGPU_TARGETS=gfx1201 -DLLAMA_MFLASHKV_DIR=...` |

Root commands were run by hand; everything else was built and checked without root.

## Results

### The transport alone

`kvstore_check`: 100,000 blocks of 8 KiB through a 4,096-slot cache of host pages, then 200 batches of 512 random reads, each compared with what was written.

| | Result |
|---|---|
| Blocks compared | 102,400, all correct |
| Write | 58,300 blocks/s, 455 MiB/s |
| Read | 16.9 µs per missed block, including the comparison |
| Queue depth obtained | 512 |

### Synthetic MiniMax-M3 (real shape) on one GPU

8,192-token prompt in batches of 512, then single tokens. Blocks are 64 KiB.

| Run | Prompt | Per token | Blocks read from the store | Time reading |
|---|---|---|---|---|
| Memory store, host 2,048, VRAM 4,096, window 2,048 | 399 tok/s | 33.5 ms | 76,825 | not recorded |
| SSD, host 2,048, VRAM 4,096, window 2,048 | 209 tok/s | 44.2 ms | 80,190 | 26.2 s |
| SSD, host 512, no VRAM cache, window 2,048 | 147 tok/s | 1,057 ms | 452,644 | 128.3 s |

Storing 15,048 blocks took 3.1 s. The queue was 64 deep in these runs, which were made before the larger retry allocation of finding 4 existed.

### Correctness through the SSD

| Check | Result |
|---|---|
| Logits, SSD store against memory store, same settings | bit-identical (1,732,608 logits, 184,893 blocks read from the SSD) |
| Logits, paged against unpaged | NMSE 5.1e-4, the same for both stores |
| Every row read checked against the K/V cache, 2,048 tokens | 24,514,560 rows match, but no block came back from the SSD in this run |

The row check as run is not an SSD test: at 2,048 tokens the host and VRAM caches held every block that was read. The logit comparison is the SSD test.

### Real MiniMax-M3 on 8 GPUs

MiniMax-M3 Q3_K_M (192 GB) across all 8 GPUs, 8,192-token prompt of random tokens in batches of 512, then 100 single tokens. VRAM cache 4,096 blocks per GPU, window 2,048.

| Run | Prompt | Per token | Blocks read from the SSD | Time reading |
|---|---|---|---|---|
| Unpaged (the day before) | 316 tok/s | 48.4 ms | | |
| Memory store, host 32,768 (the day before) | 221 tok/s | 65.1 ms | none | |
| SSD, host 4,096 | 216 tok/s | 65.0 ms | 0 | 1.2 s |
| SSD, host 512 | 213 tok/s | 65.0 ms | 3,563 | 2.1 s |

Storing 14,592 blocks took 3.0 s. The row-checked run (2,048 tokens, no window) matched 24,514,560 rows and read nothing from the SSD.

**What this does and does not show.** With the blocks on the SSD the real model runs at the speed it had with the blocks in memory. But at this context the SSD is hardly read: the eight VRAM caches together hold 32,768 blocks and the whole run wrote 14,592, so almost every read is served from VRAM. These runs show that the write path, the eviction to the SSD and the few reads that happened do no harm. They do not measure the real model under SSD read load. That needs a longer context or smaller VRAM caches.

## Findings

### 1. The module refused the drive's vendor

- **Symptom.** None on the rig, because it was caught by reading the code first: the module takes only a fixed list of PCI vendor IDs.
- **Established.** The Crucial P3 Plus reports vendor `0xc0a9`, which was not on the list.
- **Change.** `0xc0a9` (Micron/Crucial) added to [mflashkv_target.c](target/mflashkv_target.c).
- **Status.** Done. A CPU-only probe reads, writes and reads back correctly on this drive, with and without Force Unit Access.

### 2. A drive with an empty partition table is refused

- **Symptom.** `ssd_setup.sh` stopped with `has signatures: gpt gpt PMBR`.
- **Established.** This is the script working as intended. The drive had a GPT with no partitions.
- **Change.** None. `sudo wipefs -a /dev/nvmeXn1` after checking the model and serial clears it.
- **Status.** Done.

### 3. Every command from the GPU was rejected with NVMe status 0x0B

- **Symptom.** The first write and every later read or write from the GPU completed with status type 0, code 0x0B, "Invalid Namespace or Format". The completion was genuine: right queue, right command ID.
- **Established.**

  | Queue memory | Who writes the command | Result |
  |---|---|---|
  | Host huge page | CPU (the probe) | works |
  | Host huge page, registered with `hipHostRegister` | GPU | 0x0B |
  | GPU memory from `hipMalloc`, exported as a DMA-BUF | GPU | 0x0B |
  | GPU memory from the HSA pool with `HSA_AMD_MEMORY_POOL_UNCACHED_FLAG`, exported as a DMA-BUF | GPU | works |

  In the failing cases the queue held the correct command when it was read back after the kernel ended. An all-zero command (opcode 0, namespace 0) would produce exactly this status. So the SSD fetched the entry before the GPU's store was in the memory the SSD reads.
- **Not established.** Why the store is late for registered host memory. A test without the SSD gave mixed results: single-word stores to a registered huge page were visible to the host while the kernel still ran, and a later variant of the test did not behave consistently. "The GPU caches its writes" is the working explanation for ordinary GPU memory; for registered host memory it is unproven.
- **Change.** In [src/hip/host.cc](src/hip/host.cc) the queue is allocated from the GPU's own HSA memory pool with the uncached flag. The pool is found by matching the HIP device's PCI address to the HSA agent's. The doorbell shadow words are allocated with `hipHostMallocCoherent`.
- **Status.** Done for queues in GPU memory. `MFLASHKV_QUEUE_MEMORY=host` still fails on Radeon and should not be used there.

### 4. The queue's memory is not contiguous for the SSD

- **Symptom.** `open_link` failed with `EXDEV`, "Invalid cross-device link": sometimes in the examples, always inside llama.cpp.
- **Established.** The SSD and the GPUs are on different root complexes, and the DMA addresses the SSD gets are in system RAM, so the driver moves the exported GPU memory there. How it is laid out varies:

  | Process | Breaks in a 2 MiB allocation (512 pages) |
  |---|---|
  | `kvstore_check` | 64 or 65: runs of 8 pages |
  | llama.cpp after loading a model | 511: every page separate |

  An NVMe queue must be contiguous. A 256-deep queue needs 4 pages for commands and 1 for completions.
- **Change.**
  - The library reads the addresses and places the two queues on contiguous runs, for the deepest queue that fits, from 2,048 down to 64. A 64-deep queue needs one page each and always fits.
  - The module's queue call takes a `max_depth` so the caller can ask for a shallower queue than the module's default. This changed the local interface: `MFLASHKV_LOCAL_ABI` is now 2, and the module and both libraries must be rebuilt together.
  - If the first allocation holds less than depth 256, the library tries a 64 MiB one and uses it if it does better.
- **Status.** Opens reliably. Inside llama.cpp the depth is 64 from the first allocation. The 64 MiB retry raised it to 128 in the two runs that used it: that allocation was scattered too, with 15,830 and 16,382 breaks in 16,384 pages. So the retry helps a little and does not solve it.

### 5. Writes with Force Unit Access were 24 times slower

- **Symptom.** The store wrote at 19 MiB/s on this drive. The RTX 4080 machine's drive wrote at 220 MiB/s with the same code.
- **Established.** Every write carried Force Unit Access, which makes the drive put the block on its media before it completes. This drive does that slowly.
- **Change.** `fua` is now an option of the same-host contexts and stripes on both backends, on by default. The KV stores turn it off: a cache's blocks need not survive a power loss.
- **Status.** 455 MiB/s on this drive. The CUDA side compiles and passes the protocol test but has not been re-run on its SSD.

### 6. Payload pages do not need a GPU mapping

- **Established.** Device code never reads or writes a payload page. It only looks the page's address up in a table to get the address the SSD uses.
- **Change.** The HIP host buffers ([allocate_host_buffer](include/mflashkv/hip.hpp)) are plain pinned host pages, exported to the SSD through udmabuf and not registered with the GPU at all. Requests carry the host address.
- **Status.** Done. This is what the KV store's cache slots use.

### 7. The HIP library had no KV store, and llama.cpp could only link the CUDA one

- **Change.** Host buffers, `allocate_stripe_host_buffer` and a `StripeStore` were ported from the CUDA side ([hip_kvstore.hpp](include/mflashkv/hip_kvstore.hpp), [src/hip/kvstore.cpp](src/hip/kvstore.cpp)), with a `kvstore_check` example. The fork links `libmflashkv_hip.a` in a HIP build, so `LLAMA_KV_PAGER=ssd:<n>` works there.
- **Status.** Done.

### 8. The module must be built on the machine that loads it

- **Symptom.** None, caught by checking: the module on the rig had been copied from another machine and was built for kernel 6.12.73, while the rig runs 6.12.90.
- **Change.** [scripts/sync_rig.sh](scripts/sync_rig.sh) no longer copies kernel build by-products or `target_ctl`.
- **Status.** Done. Run `make target TRANSPORT=local` on the machine itself.

### 9. Earlier Radeon findings, without the SSD

These are recorded in [MODELS.md](MODELS.md#on-amd-radeon-gpus) and listed here so the set is complete.

- llama.cpp's ROCm backend ran attention with a row list on the CPU, copying the whole VRAM cache per layer. The fork lets the vector kernel take it. The AMD matrix kernel gives wrong results with row lists and is not used.
- A model spread over several GPUs has sparse layers on all of them, so the pager keeps one VRAM cache per GPU.
- In tensor-split mode the pager is switched off.

## Tools added for bring-up

| Tool | What it is for |
|---|---|
| [tests/local_host_probe.cc](tests/local_host_probe.cc), `make probe` | Drives one SSD from the CPU alone: read, write, read back, compare. Separates a drive or module problem from a GPU problem. |
| `MFLASHKV_DEBUG=1` (HIP) | Prints how fragmented the queue memory is, where the queues were placed and the depth they hold, and at close the first queue entries and the link's counters. |

## Open items

1. **Queue depth inside llama.cpp.** A 64-deep queue issues 63 commands per wave, about 4 blocks of 64 KiB. Reading cost about 325 µs per block there, against 73 µs on the RTX 4080 machine. The 64 MiB retry only reaches depth 128. Options, in order of effort: open the SSD before the model loads; use several queue pairs; issue one NVMe command per block with a PRP list instead of one per 4 KiB page; peer DMA (item 5).
2. **The real MiniMax-M3 under SSD read load.** The runs so far read at most 3,563 blocks from the SSD. A longer context, or VRAM caches small enough that reads miss them, is needed. Real text instead of random tokens is still unmeasured as well.
3. **Why registered host memory fails as queue memory on Radeon.** See finding 3.
4. **A row-verified run that reads from the SSD.** It needs a context long enough, or caches small enough, that verified reads miss both caches.
5. **Peer DMA into VRAM.** The SSD currently reads and writes system RAM in every case. With peer DMA allowed between the SSD and a GPU, the queue would stay in VRAM and be contiguous.
6. **The CUDA side after the shared changes.** The ABI change, the `fua` option and the store's no-FUA writes have not been run on the RTX 4080 and its SSD.
7. **More than one SSD.** Striping on HIP compiles and shares the code path used here, but has only run with one drive.

## Reproducing

On the machine with the GPU and the SSD. The drive is overwritten.

```bash
make -j hip && make probe && make target TRANSPORT=local

sudo scripts/ssd_setup.sh /dev/nvmeXn1                       # refuses a drive that is not clean
sudo build/test/local_host_probe 0 1000                      # CPU only
sudo scripts/ssd_giveback.sh && sudo scripts/ssd_setup.sh /dev/nvmeXn1
sudo MFLASHKV_DEBUG=1 build/hip/gfx1201/kvstore_check 0 100000 4096 0
sudo scripts/ssd_giveback.sh
```

The module serves one program per load, so give the drive back and take it again between runs.

For llama.cpp, build MFlashKV's HIP library before configuring the fork, then run any of its programs as root after `ssd_setup.sh` with these set. The runs above used a small benchmark program and [tests/llama_decode_check.cpp](tests/llama_decode_check.cpp) this way; `llama-cli` and `llama-server` have not been run with the SSD store on this machine.

```bash
LLAMA_KV_PAGER=ssd:0 LLAMA_KV_PAGER_SLOTS=2048 LLAMA_KV_PAGER_VRAM_SLOTS=4096 LLAMA_KV_PAGER_WINDOW=2048
```
