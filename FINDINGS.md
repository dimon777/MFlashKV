# Findings: first runs on Radeon GPUs with a real SSD

What was learned when the same-host design ran for the first time on AMD hardware with a real NVMe drive, on 2026-12-09. Each finding gives the symptom, what was established, what was changed, and what is still open.

For how the design works see [DESIGN.md](DESIGN.md). For the model results before the SSD was added see [MODELS.md](MODELS.md#on-amd-radeon-gpus).

## Summary

- **The HIP backend works on a real GPU and SSD.** A Radeon GPU writes NVMe commands into a queue and the SSD moves each block to and from host pages. 100,000 blocks written and 102,400 read back at random were all correct.
- **The llama.cpp pager works with its blocks on that SSD.** Its logits are bit-identical to the same run with blocks in memory, across 184,893 blocks read from the SSD.
- **Four things had to change to get there:** the queue must be in uncached GPU memory, the queue must be placed where its memory is contiguous for the SSD, cache writes must not force the drive to flush, and a block must travel in one NVMe command instead of one per 4 KiB page.
- **Under SSD read load the real MiniMax-M3 on 8 GPUs is close to the memory store on the prompt and behind it per token.** With VRAM caches too small for the context: 196 against 206 tok/s on the prompt, 122 against 89 ms per token. A block read from the SSD costs about 85 µs there, against 51 µs from memory.
- **The VRAM cache size matters more than the SSD.** Doubling it from 512 to 1,024 blocks per GPU cut SSD reads by two thirds.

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

8,192-token prompt in batches of 512, then single tokens. Blocks are 64 KiB. Host cache 2,048 blocks, VRAM cache 4,096, window 2,048, unless the row says otherwise.

| Run | Prompt | Per token | Blocks read from the store | Time reading |
|---|---|---|---|---|
| Memory store | 399 tok/s | 33.5 ms | 76,825 | not recorded |
| SSD, one command per 4 KiB page, queue depth 64 | 209 tok/s | 44.2 ms | 80,190 | 26.2 s |
| SSD, one command per block, queue depth 128 | 387 tok/s | 37.2 ms | 80,190 | 6.4 s |
| SSD, one command per page, host 512, no VRAM cache | 147 tok/s | 1,057 ms | 452,644 | 128.3 s |

Storing 15,048 blocks takes 2.2 to 3.1 s.

### Correctness through the SSD

| Check | Result |
|---|---|
| Logits, SSD store against memory store, same settings | bit-identical (1,732,608 logits, 184,893 blocks read from the SSD), with one command per page and again with one command per block |
| Logits, paged against unpaged | NMSE 5.1e-4, the same for both stores |
| Every row read checked against the K/V cache, 2,048 tokens | 24,514,560 rows match, but no block came back from the SSD in this run |

The row check as run is not an SSD test: at 2,048 tokens the host and VRAM caches held every block that was read. The logit comparison is the SSD test.

### Real MiniMax-M3 on 8 GPUs

MiniMax-M3 Q3_K_M (192 GB) across all 8 GPUs, 8,192-token prompt of random tokens in batches of 512, then 100 single tokens. Window 2,048. The run writes 14,592 blocks, which takes 2.1 to 3.2 s on the SSD.

**VRAM caches that hold the whole context** (4,096 blocks per GPU). The SSD is hardly read, so these show only that writing and evicting to it does no harm.

| Run | Prompt | Per token | Blocks read from the store |
|---|---|---|---|
| Unpaged (the day before) | 316 tok/s | 48.4 ms | |
| Memory store, host 32,768 (the day before) | 221 tok/s | 65.1 ms | none |
| SSD, host 4,096 | 216 tok/s | 65.0 ms | 0 |
| SSD, host 512 | 213 tok/s | 65.0 ms | 3,563 |

**VRAM caches too small for the context**, host cache 512 blocks. This is the run under SSD read load.

| Run | Prompt | Per token | Blocks read from the store | Time reading |
|---|---|---|---|---|
| Memory store, VRAM 512 per GPU | 206 tok/s | 89.0 ms | 143,179 | 7.3 s |
| SSD, one command per page, VRAM 512 | 129 tok/s | 248.8 ms | 143,179 | 45.9 s |
| SSD, one command per block, VRAM 512 | 196 tok/s | 122.0 ms | 143,179 | 12.1 s |
| SSD, one command per page, VRAM 1,024 | 180 tok/s | 81.8 ms | 45,731 | 10.6 s |
| SSD, one command per block, VRAM 1,024 | 206 tok/s | 72.3 ms | 45,731 | 4.6 s |

The row-checked run (2,048 tokens, no window) matched 24,514,560 rows and read nothing from the SSD.

The real model's logits have not been compared between the SSD and memory stores; that comparison was made on the synthetic model only.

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
- **Status.** Opens reliably. Inside llama.cpp the depth is 64 from the first allocation. The 64 MiB retry usually raises it to 128 and once did not: that allocation is scattered too, with 11,731 to 16,382 breaks in 16,384 pages. The queue also now shares its allocation with the PRP lists of finding 10, one page per queue slot, which limits a 2 MiB allocation to depth 256. With one command per block the depth matters much less than it did.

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

### 10. One NVMe command per 4 KiB page made SSD reads four times too slow

- **Symptom.** A 64 KiB block read from the SSD cost about 320 µs inside llama.cpp, on the synthetic and the real model alike, against 73 µs on the RTX 4080 machine.
- **Established.** The store issued 16 commands per block, and the queue of finding 4 holds only 63 or 127 at a time, so a read of many blocks took many passes over the queue. This drive takes 64 pages in one command.
- **Change.**
  - A request has a page count ([IoRequest::pages](include/mflashkv/batch.hpp)). For more than two pages the GPU writes a PRP list naming them. Each queue slot owns one list page, in spare pages of the queue allocation, so on Radeon the lists are uncached GPU memory like the queue.
  - The module reports the controller's transfer limit through the queue call and the library never exceeds it.
  - The KV stores send a block as one request on a single drive. With several drives they still send one per page, because the stripe unit is one 4 KiB block.
  - The simulated SSD in [tests/local_protocol_test.cc](tests/local_protocol_test.cc) follows PRP lists, with a test of mixed 1, 2, 3, 5 and 16-page requests over several waves and queue wraps.
- **Measured.** How many commands a read is split into, on the same two cases:

  | About this many commands per read | Synthetic M3: prompt, per token | Real M3, VRAM 512: prompt, per token |
  |---|---|---|
  | 1 (one per block) | 387 tok/s, 37.2 ms | 196 tok/s, 122.0 ms |
  | 8 | 383 tok/s, 37.2 ms | 194 tok/s, 122.4 ms |
  | 32 | 378 tok/s, 44.3 ms | 192 tok/s, 135.0 ms |
  | 127 | 369 tok/s, 44.3 ms | 189 tok/s, 137.9 ms |

  Fewer, larger commands were at least as fast in every case, so the store always uses the largest command the drive takes and the setting used for this sweep was removed again.
- **A wrong turn.** The first run with one command per block showed 60.5 ms per token on the synthetic model, slower than the 44.2 ms before. That led to splitting small reads into many small commands, on the idea that the drive works on separate commands in parallel but not inside one. The sweep refuted it, and the 60.5 ms did not come back in two later runs of the same configuration (37.2 ms). Its cause is unknown.
- **Status.** Done on HIP. The CUDA side shares the code and has not been run with it.

## Tools added for bring-up

| Tool | What it is for |
|---|---|
| [tests/local_host_probe.cc](tests/local_host_probe.cc), `make probe` | Drives one SSD from the CPU alone: read, write, read back, compare. Separates a drive or module problem from a GPU problem. |
| `MFLASHKV_DEBUG=1` (HIP) | Prints how fragmented the queue memory is, the queue depth, how many pages one command carries, and at close where the queues were placed, their first entries and the link's counters. |

## Open items

1. **The remaining gap per token under read load.** On the real model with small VRAM caches a token costs 122 ms on the SSD against 89 ms from memory. A block read costs about 85 µs against 51 µs. What is left has not been broken down: SSD latency, the passes over a 128-deep queue, and the host thread that relays doorbells all take part.
2. **Longer contexts and real text.** Every run is 8,192 random tokens. How often a trained model on real text reads old blocks, and so how large the VRAM caches must be, is unmeasured.
3. **The real model's logits through the SSD** have not been compared with the memory store's. The synthetic model's are bit-identical.
4. **Why registered host memory fails as queue memory on Radeon.** See finding 3.
5. **A row-verified run that reads from the SSD.** It needs a context long enough, or caches small enough, that verified reads miss both caches.
6. **Peer DMA into VRAM.** The SSD currently reads and writes system RAM in every case. With peer DMA allowed between the SSD and a GPU, the queue would stay in VRAM and be contiguous.
7. **The CUDA side after the shared changes.** The interface change, the `fua` option, the stores' writes without it and one command per block have not been run on the RTX 4080 and its SSD.
8. **More than one SSD.** Striping on HIP compiles and shares the code path used here, but has only run with one drive, and a stripe of several drives still issues one command per page.
9. **One slow run that did not repeat.** See the wrong turn in finding 10.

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
