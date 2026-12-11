# MFlashKV design

This document explains what MFlashKV is for, how the code in this repository works, and how its two transport designs differ: the original design that reaches the SSD through an RDMA NIC, and the same-host design that needs no NIC.

Background and measurements come from the [MFlashKV paper](docs/MFlashKV-MiniMax.pdf). For the public types and call rules, see the [API guide](API_IOLINK.md). For kernel module parameters, see the [target guide](target/README.md).


## Prerequisites

### Nvidia systems
```bash
wget https://developer.download.nvidia.com/compute/cuda/repos/debian12/x86_64/cuda-keyring_1.1-1_all.deb
sudo dpkg -i cuda-keyring_1.1-1_all.deb
sudo apt update
sudo apt install cuda-toolkit-13-0
```

### AMD systems
ROCm 7.2.4 on Debian 12. AMD publishes no Debian repository, so this uses the Ubuntu 22.04 (`jammy`) packages: the `noble` ones did not install here.

```bash
wget https://repo.radeon.com/amdgpu-install/7.2.4/ubuntu/jammy/amdgpu-install_7.2.4.70204-1_all.deb
sudo apt install ./amdgpu-install_7.2.4.70204-1_all.deb
sudo apt update
sudo apt install "linux-headers-$(uname -r)"
sudo apt install amdgpu-dkms              # AMD's kernel driver, only on a machine with a Radeon GPU
sudo usermod -a -G render,video $LOGNAME  # log in again afterwards
sudo apt install rocm-hip-runtime-dev     # hipcc and ROCr, all that `make hip` needs
```

The full `rocm` package is not needed. `make -j hip` then builds for `gfx1201` (RDNA4) from `/opt/rocm`; set `ROCM` or `ARCH` for another location or GPU family. The HIP backend has since run on 8 Radeon AI PRO R9700 with a real SSD, see [FINDINGS.md](FINDINGS.md).

## What problem this solves

**MFlashKV extends the context a model can keep, by storing the attention KV cache on SSDs. It does not store model weights or layers.**

During inference a transformer keeps a key and a value vector for every past token in every layer. This KV cache is what lets the model attend to earlier context without recomputing it. It grows with every token, and in multi-turn agent sessions it grows across every tool call and reasoning turn. The paper reports a median coding-agent session of 5.48 GB and thousands of paused sessions per serving unit, which is tens of terabytes.

Model weights already fill most of GPU memory, so the KV cache is what runs out of room. The paper's cost comparison is the reason to move it:

| Tier | Cost per GB | Typical capacity per node |
|---|---|---|
| GPU memory (HBM) | about $220 | about 100 GB |
| Host DRAM | $10–34 | up to 4 TB |
| NVMe SSD | about $1.25 | tens of TB, more when pooled across nodes |

| Question | Answer |
|---|---|
| Does SSD storage expand context? | Yes. This is the purpose. The full KV history lives on SSDs; GPU memory holds a small cache of recently used blocks. |
| Does it hold model weights? | No. Weights stay in GPU memory. Every step uses them, so they cannot wait for an SSD read. |
| Does it hold layers or activations? | No. It holds the per-layer KV history only. Each layer's history is stored and fetched separately. |

### Why this works only with sparse attention

With ordinary dense attention, each step reads the KV of every past token, so all of it must be in GPU memory. Offloading to SSD only helps when a step needs a small part of the history.

The paper's model uses block sparse attention. A small per-layer indexer scores the history and selects the 128 most relevant 16-token blocks; attention reads only those. The model is co-designed with storage so that an SSD read never stalls a layer:

- **One block is one SSD page.** A token's key and value share one 256-byte vector. Sixteen tokens fill exactly 4096 bytes, so each missing block is a single 4 KiB read.
- **The read set is known early.** Layer ℓ's indexer runs on the state of layer ℓ − 2. The SSD reads then overlap the computation of layer ℓ − 1.
- **The index stays in GPU memory.** Compressed index keys take 18 bytes per token per layer, so selection never waits on storage.
- **A cache absorbs most reads.** Selections repeat between steps, so one LRU pool per GPU serves most blocks from GPU memory. Only the misses go to SSD.

### What this repository contains

The paper describes four parts: the lookahead indexer, the index compression, the cache planner and the I/O engine. **This repository is the I/O engine only.** It is a transport that lets a GPU kernel read and write 4 KiB blocks on an NVMe SSD without CPU work per request. It has no model, indexer or cache.

To extend context with it, a model must select KV in page-sized blocks and announce its selection ahead of use, as the paper's model does. On its own the transport is a general GPU-initiated 4 KiB block store.

### Open-weight models and llama.cpp

Several open models are trained with learned sparse attention, and llama.cpp implements it for them. None has a lookahead indexer: each selects its blocks at the layer that reads them, so a read cannot overlap the previous layer and the layer waits for its misses.

| Model | Sparse layers | Block | Selected per step | K and V per block |
|---|---|---|---|---|
| Qwen4-35B-A3B | 10 of 40; the rest use linear attention, which keeps no history | 4 tokens | 512 blocks and the unfinished tail | 8 KiB, two SSD pages |
| MiniMax-M3 | 57 of 60 | 128 tokens | 16 blocks for each of 4 head groups, and the local block | 64 KiB per group |

Figures come from the models' published configurations, with K and V stored in 16-bit floats.

Each model selects and lays out its blocks differently, so each needs its own hook in llama.cpp. [Model notes](MODELS.md) records those differences, the state of each hook and the plan for MiniMax-M3.

**The KV block cache** in [kvcache.hpp](include/mflashkv/kvcache.hpp) is the model-agnostic part: a fixed pool of blocks with exact LRU eviction in front of a store that holds every block. A block is opaque bytes under a 64-bit ID. Blocks never change once written, so a new block is written through to the store and an evicted one is simply dropped. The store is host memory, a file, or a stripe of same-host SSDs. The file store reads and writes the blocks of one call from 16 threads, so the SSD sees a queue instead of one request at a time. The SSD store in [cuda_local_kvstore.hpp](include/mflashkv/cuda_local_kvstore.hpp) places the cache's slots in pinned host pages that every drive of the stripe can address, and turns the misses of one call into one GPU batch: the GPU issues the NVMe commands and the SSDs write the blocks straight into the slots.

**The llama.cpp adapter** is a patch to llama.cpp, kept in a fork outside this repository. For Qwen4 it writes each block to the cache when its last token arrives. Attention then reads the selected blocks from the cache, for prompt batches and for single tokens alike: the adapter reads each block that any token of the batch selected once, and gives every token the list of rows it selected. With `LLAMA_KV_PAGER_WINDOW` set, llama.cpp's own K/V tensor keeps only the newest tokens, which no block holds yet, and its size no longer depends on the context.

| | State |
|---|---|
| Prefill and decode, one sequence, 16-bit K/V cache, flash attention on | Paged. On llama.cpp's synthetic Qwen4 model the logits match on CPU and CUDA, with and without a window. On Qwen4-35B-A3B all 4.1 million rows paged at decode matched the K/V tensor |
| Memory saved | With a window of 4,096 tokens the K/V tensor of a 1M-token context is 80 MiB instead of 20,480 MiB |
| Still sized by the context | llama.cpp's indexer cache, 512 bytes per token and sparse layer: 5,120 MiB at 1M tokens. The paper's index is 18 bytes |
| Rewinding | With a window, a sequence can be cut back by at most half the window, or removed whole. Saving and restoring a session is refused |
| Store | Host memory, a file, or GPU-driven SSDs. On one SSD, all 4.1 million rows paged at decode matched the K/V tensor. Blocks land in host memory, not GPU memory, so each still crosses to the GPU once when attention uses it |
| MiniMax-M3 | Hook complete on llama.cpp's synthetic model: batches, single tokens and a window for the sparse layers. Not run on the real model: [notes](MODELS.md#minimax-m3) |

**Usage.** Build llama.cpp with `-DLLAMA_MFLASHKV_DIR=<this repository>`, then select the store with environment variables when running. Flash attention (`-fa on`), one sequence (`-np 1`) and the default 16-bit K/V cache are required; without them llama.cpp runs unpaged, and ignores the window with a warning.

```sh
LLAMA_KV_PAGER=file:/mnt/kv/session.bin LLAMA_KV_PAGER_DIRECT=1 \
LLAMA_KV_PAGER_SLOTS=32768 LLAMA_KV_PAGER_WINDOW=4096 \
    llama-cli -m Qwen4-35B-A3B-UD-IQ1_M-00001-of-00002.gguf -fa on -np 1 -c 1048576 -f prompt.txt
```

| Variable | Meaning |
|---|---|
| `LLAMA_KV_PAGER` | `mem` keeps the store in host memory, `file:<path>` in a file or block device |
| `LLAMA_KV_PAGER_SLOTS` | Blocks the cache holds. Default 16,384 |
| `LLAMA_KV_PAGER_VRAM_SLOTS` | Blocks of a second cache in the GPU's memory, in front of the first. Attention reads a block found there in place, so nothing is copied for it. Every GPU that holds paged layers gets its own cache of this many blocks. A read that may pick more blocks than it holds uses the first cache alone. Unset: for MiniMax-M3 the size the model and the context (`-c`) need, see [MODELS.md](MODELS.md#minimax-m3), and no second cache for Qwen4. A value below that need prints a warning. `0` turns the second cache off |
| `LLAMA_KV_PAGER_WINDOW` | Tokens whose K/V rows llama.cpp keeps. Unset keeps every token's rows, so no memory is saved. llama.cpp raises a value below the batch size (`-ub`) plus one block |
| `LLAMA_KV_PAGER_DIRECT=1` | Bypass the page cache for a file |
| `LLAMA_KV_PAGER_THREADS` | Threads that read and write the file at once. Default 16 |
| `LLAMA_KV_PAGER_VERIFY=1` | Compare the rows paged at decode with llama.cpp's own K/V tensor and abort on a difference. Works only without a window |

llama.cpp prints the hit and miss counts on exit.

**On real SSDs.** Build the same-host library before configuring llama.cpp, which then links it and accepts `LLAMA_KV_PAGER=ssd:<n>[,<n>...]`. Each number is an SSD's index in the target module's `bdfs` list, and their order is the stripe order. The module takes the whole drive and everything on it is lost.

```sh
make cuda-local && make target TRANSPORT=local
sudo insmod target/mflashkv_target.ko bdfs="$SSD_BDF" serials="$SSD_SERIAL" queue_count=1 queue_depth=256

# The store alone: write 100,000 blocks through a 4,096-block cache, read them back at random and compare.
sudo build/cuda-local/kvstore_check 0 100000 4096 0

# Reload the module after every run that opened the SSDs.
sudo rmmod mflashkv_target && sudo insmod target/mflashkv_target.ko ...
sudo LLAMA_KV_PAGER=ssd:0 LLAMA_KV_PAGER_SLOTS=32768 LLAMA_KV_PAGER_WINDOW=4096 \
    llama-cli -m Qwen4-35B-A3B-UD-IQ1_M-00001-of-00002.gguf -ngl 99 --cpu-moe -fa on -np 1 -c 1048576 -f prompt.txt
```

Root stands in for `CAP_SYS_RAWIO`. On a GPU driver that cannot export its memory, which includes NVIDIA's proprietary kernel modules, add `MFLASHKV_QUEUE_MEMORY=host`; if the GPU cannot write the SSD's doorbell registers, add `MFLASHKV_DOORBELL=relay`. The cache's slots are pinned in pieces of 64 MiB, the kernel's default limit for one such buffer, and each piece uses one of a drive's 64 registrations.

Runs on an RTX 4080 with the expert weights in host memory: a 37,600-token prompt, then 200 generated tokens. Each generated token reads 5,120 blocks. The window is 4,096 tokens. The file is on an NVMe RAID 1 array, opened for direct I/O. GPU memory is the peak for the whole card, of which the desktop uses about 0.6 GiB.

| Store | Cache | Context | GPU memory | Prompt, tokens/s | Generation, tokens/s |
|---|---|---|---|---|---|
| None: stock llama.cpp | | 64K | 4.2 GiB | 1,127 | 72 |
| None: stock llama.cpp | | 1M | Fails: 20 GiB for K/V | | |
| Host memory | 131,072 blocks, 1 GiB | 64K | 3.0 GiB | 896 | 54 |
| Host memory | 131,072 blocks, 1 GiB | 1M | 9.9 GiB | 900 | 54 |
| File | 32,768 blocks, 256 MiB | 1M | 9.9 GiB | 661 | 43 |
| File | 8,192 blocks, 64 MiB | 64K | 3.0 GiB | 637 | 34 |
| File, one thread | 32,768 blocks, 256 MiB | 64K | 3.0 GiB | 185 | 27 |
| File, one thread | 8,192 blocks, 64 MiB | 64K | 3.0 GiB | 162 | 8.8 |

The gap between stock and the host memory rows is the cost of the hook itself, which runs on the CPU and copies the selected rows to the GPU.

Runs with the SSD store on the same RTX 4080, on 2026-12-07. The drive is one DRAM-less MAXIO MAP1602 on a PCIe 4.0 x1 link, with host queues and relayed doorbells because NVIDIA's proprietary driver cannot export GPU memory. The prompt is longer than in the table above, so compare the rows of this table with each other only. A block is 8 KiB and holds four tokens of one layer. Each run generates 200 tokens.

| Store | Cache | Window | Context | Prompt tokens | GPU memory | Prompt, tokens/s | Generation, tokens/s | Misses |
|---|---|---|---|---|---|---|---|---|
| Host memory, verifying | 4,096 blocks | None | 64K | 59,500 | | 817 | 20.2 | 6.45 million |
| SSD, verifying | 4,096 blocks | None | 64K | 59,500 | | 517 | 11.2 | 6.44 million |
| Host memory | 32,768 blocks | 4,096 | 64K | 59,500 | 2.8 GiB | 823 | 53.7 | 4.80 million |
| SSD | 32,768 blocks | 4,096 | 64K | 59,500 | 2.8 GiB | 542 | 41.7 | 4.78 million |
| Host memory | 32,768 blocks | 4,096 | 256K | 235,000 | 4.6 GiB | 618 | 48.6 | 51.2 million |
| SSD | 32,768 blocks | 4,096 | 256K | 235,000 | 4.7 GiB | 318 | 36.3 | 51.1 million |

Both verifying runs compared 4,075,520 rows without a difference. The prompt on the SSD takes about 40 seconds longer than in host memory at 64K and about 6 minutes longer at 256K, which is 6 to 8 microseconds per missed block in every pair of runs. That matches the drive's rate under the Linux driver, about 300,000 random 4 KiB reads per second, so the GPU-driven path adds little of its own. Prompt processing misses on most reads whatever the cache size, so the drive's read rate bounds it. Generation reuses blocks from token to token and gains from a larger cache. The share of time spent on misses grows with the context: at 256K the SSD halves the prompt rate.

**Limits at a 1M-token context.** The K/V tensor no longer grows with the context, but these do, or constrain how the context is used:

- **Indexer cache.** llama.cpp keeps 512 bytes per token and sparse layer for block selection: 5,120 MiB at 1M tokens, now the largest item sized by the context. It is not paged.
- **Work buffers.** About 2.4 GiB on the GPU, and as much in host memory, at the default `-ub 512`. Part is the adapter's buffer for the blocks a prompt batch reads. It is sized for every token of the batch selecting different blocks, so a smaller `-ub` shrinks it and slows the prompt: 369 tokens per second at `-ub 128`, 242 at `-ub 64`.
- **Rewinding.** With a window, a sequence can be cut back by at most half the window, or removed whole. llama.cpp refuses a deeper cut, and the server then processes the prompt again. Context shifting is off.
- **Sessions.** Saving and restoring a session is refused with a window: the K/V tensor no longer holds the history, and the store is not reopened across runs.
- **Store address range.** A block's ID is its first cache cell times the number of sparse layers, plus the layer. Blocks start every four cells, so the range is four times the data written: 80 GiB of addresses for 20 GiB of blocks at 1M tokens. A file hides that as holes; a raw SSD range has to be sized for it.
- **Verification.** `LLAMA_KV_PAGER_VERIFY` needs the whole K/V tensor, so it cannot run with a window. The windowed path and prompt batches are checked by llama.cpp's synthetic Qwen4 test only.
- **Store.** With the SSD store the GPU issues the reads, but the blocks land in pinned host memory and are copied to the GPU for attention. Reading into GPU memory needs a GPU driver that exports its memory, and an attention hook that runs on the GPU.

## How the framework works

### Roles

| Component | Runs on | Job |
|---|---|---|
| Target kernel module | CPU of the host that holds the SSD | Takes the NVMe controller from the Linux driver, creates I/O queues, and exposes them to the accelerator. Involved in setup, teardown and recovery only. |
| Initiator library | CPU of the accelerator host | Sets up a link to one NVMe queue pair and launches the two device kernels. |
| Device kernels | The accelerator | Build NVMe commands, ring doorbells, and process completions. |

An NVMe queue pair is a submission queue (SQ) of 64-byte commands, a completion queue (CQ) of 16-byte entries, and two doorbell registers on the SSD. The host writes commands to the SQ and writes the new tail index to the SQ doorbell. The SSD executes them, moves data by DMA, posts completions, and the host acknowledges them through the CQ doorbell. In MFlashKV the accelerator plays the host's part.

### Links and batches

An `IoLink` connects an accelerator to one NVMe queue pair. An `IoBatch` describes work for one link: a request list, a device-side count, and one result per request. Each request names a 4 KiB block and the device page to fill or to write from.

The application owns the payload memory and chooses a link for each request. The descriptors live in device memory, so a device kernel can produce the request list and the next kernel can consume it with no host involvement.

### Submit and finish

Every backend runs I/O as two kernels on the accelerator's stream:

1. **`submit_batches`** reads each link's count, builds the commands for the first wave, publishes them and rings the SQ doorbell. It returns at once. The SSD now works on its own.
2. **`finish_batches`** collects the completions, makes the data available, and acknowledges the SSD. If the batch is larger than one wave, it issues and completes the remaining waves. A wave holds at most `depth − 1` requests.

The split is the point of the design. Between the two kernels the accelerator runs model computation while the SSD reads. In the paper's schedule, submit runs when layer ℓ's selection is known, layer ℓ − 1 executes during the reads, and finish runs just before layer ℓ's attention.

Because the request list and count are read from device memory, the application can capture the pair in a device execution graph and replay it each decode step with a different workload. The host CPU never waits for a miss list and never joins the per-layer path.

### Results and faults

Each request gets an `IoStatus`: `Success`, `NvmeError` with the SSD's status code, `TransportError`, or `NotCompleted`. A transport failure, an invalid completion or a timeout faults the link, which then refuses further work. Other links are unaffected.

## The target kernel module

All transports share one module, [mflashkv_target.c](target/mflashkv_target.c), built with a transport chosen at compile time.

The shared part unbinds nothing itself; the operator unbinds the native `nvme` driver first. The module then resets the controller, verifies the serial number, reads the namespace geometry and creates the I/O queues. It never formats or erases media. Stopping disables the controller, waits for its DMA to drain, and only then releases memory.

| Transport | Build | Exposes the queues as |
|---|---|---|
| Verbs | `TRANSPORT=verbs` | Five RDMA memory regions on a queue pair of an mlx5 NIC |
| URMA | `TRANSPORT=urma` | UDMA segments on a CPU URMA device |
| Local | `TRANSPORT=local` | DMA-BUF mappings and an `mmap` of the doorbell page |

## Design 1: through an RDMA NIC

This is the paper's design and the original code in this repository.

### Hardware

```
 Accelerator host                         SSD host
 ┌────────────────────────┐              ┌──────────────────────────────┐
 │ GPU                    │              │ NVMe SSDs                    │
 │   │ PCIe peer DMA      │    RoCEv2    │   ▲ PCIe peer DMA            │
 │ RDMA NIC ──────────────┼──────────────┼─ RDMA NIC                    │
 └────────────────────────┘              │ DRAM or GPU memory: SQ, CQ   │
                                         │ and one 4 KiB slot per entry │
                                         └──────────────────────────────┘
```

The two hosts can be the same machine. The paper reaches local SSDs through NIC loopback so that every SSD is addressed the same way.

### Why a NIC

A GPU kernel can only touch memory mapped into its address space. NVIDIA's DOCA GPUNetIO maps a NIC's send queue, completion queue and doorbell there, so a kernel can post RDMA work to the NIC directly. One-sided RDMA then makes the NIC a remote memory engine:

- An RDMA Write stores bytes at a remote address, including a device register.
- An RDMA Read fetches bytes from a remote address.
- Neither needs software on the far side.

The NIC also supplies ordering, through fenced operations, and protection, through bounded memory regions with access keys. Above all it supplies reach: SSDs can sit in separate storage nodes, pooled across the cluster, and a paused session can resume on any GPU.

### The five regions

For each queue pair the module registers five regions with the NIC:

| Region | Access | Contents |
|---|---|---|
| SQ | read, write | NVMe commands |
| CQ | read | NVMe completions |
| Data slots | read, write | One 4 KiB staging page per queue entry |
| SQ doorbell | write | Exactly the four-byte tail register in the SSD's BAR |
| CQ doorbell | write | Exactly the four-byte head register |

A write to a doorbell region arrives at the SSD as a PCIe peer-to-peer register write from the NIC.

### A read, step by step

1. **Submit.** GPU threads build one command per request in GPU staging memory. Each command points the SSD at a staging slot.
2. The GPU posts one chain of RDMA operations: Write the commands to the SQ, Read back a few bytes of the SQ, then a fenced Write to the SQ doorbell. The readback and fence guarantee the SSD sees the commands before the doorbell. Submit returns.
3. The SSD fetches the commands, reads flash, writes each page into its slot and posts completions.
4. **Finish.** The GPU posts a second chain: Read the CQ entries, and Read the slots into the caller's pages. It validates each completion by command ID, phase and status.
5. The GPU Writes the CQ doorbell to release the entries.

A write runs the same chain with the payload uploaded to the slots first. Writes use force unit access and complete only on a valid NVMe completion.

### CUDA and Ascend

| | CUDA | Ascend 950 |
|---|---|---|
| Transport | RoCEv2 through an mlx5 NIC | UDMA to a CPU URMA device on the same host |
| Device code | One 32-lane warp per link, [batch.cuh](src/cuda/batch.cuh) | One AIV worker per link, [queue_protocol.hpp](src/ascend/queue_protocol.hpp) |
| Queue depth | 256 to 2048 | 256 |
| Slots | DRAM, or GPU memory on the SSD host | DRAM |

The Ascend backend runs on the SSD's host, but it still moves every byte through a transport device rather than touching the queues itself.

### Cost of the NIC on one host

When the GPU and SSD share a host, the NIC is still on every operation:

- It is required hardware, and specifically an mlx5 NIC with DOCA GPUNetIO.
- Each read costs RDMA operations for commands, ordering, doorbell, completions and data.
- Data is copied once more than necessary: SSD to slot, then slot to GPU page.
- There is no path at all for a GPU without a GPU-drivable NIC stack, which includes AMD GPUs.

## Design 2: same host, no NIC

This design serves a GPU and an SSD in one machine. It is implemented for NVIDIA CUDA and for AMD HIP (RDNA4, `gfx1201`). Both use the same kernel transport and the same device protocol.

> **Status:** both backends have run on a GPU and one real SSD: CUDA on an RTX 4080, HIP on a Radeon AI PRO R9700. On both machines the SSD moves payload to and from pinned host pages, not VRAM. What the Radeon runs needed is in [FINDINGS.md](FINDINGS.md).

### The idea

The NIC in Design 1 carries four things between the GPU and memory the SSD can reach: commands, completions, payload and doorbell values. On one host the SSD can reach GPU memory by itself, through PCIe peer DMA. So the queues and the payload can simply be GPU memory, and the transport reduces to shared memory plus two registers.

```
 One host
 ┌───────────────────────────────────────────────┐
 │ GPU memory:  SQ, CQ, payload pages            │
 │      ▲  the GPU reads and writes in place     │
 │      │                                        │
 │      └──── PCIe DMA ────  NVMe SSD            │
 │                              ▲ doorbells      │
 │ GPU, or a host thread, writes two indices ────┘
 └───────────────────────────────────────────────┘
```

| Step | Through a NIC | Same host |
|---|---|---|
| Commands | RDMA Write from staging memory to the SQ | The GPU writes SQ entries in place |
| Payload | The SSD fills a slot; an RDMA Read copies it to the caller's page | The command names the caller's GPU page; the SSD transfers it directly |
| Completions | RDMA Read of a CQ snapshot | The GPU polls CQ entries in place |
| Doorbells | Fenced RDMA Write to the SSD's BAR | A store to the register itself (CUDA), or to a shadow word that a host thread forwards (HIP) |
| Setup | Endpoint files exchanged between two hosts, `target_ctl` | Two `ioctl` calls and one `mmap` from the application |

### Giving the SSD addresses for GPU memory

An NVMe command carries a DMA address for its data. The SSD therefore needs an address for every GPU page it will touch.

1. The library exports a range of GPU memory as a DMA-BUF.
2. `MFLASHKV_LOCAL_MAP` attaches the buffer to the SSD, pins it, and returns one SSD-side address per 4 KiB page.
3. The library keeps those addresses in a device table. A request's `lkey` selects the table and its address selects the entry.

The `IoRequest` layout is the same as in Design 1. A request whose page lies outside its registration is rejected on the device before anything is published.

Where the GPU's memory can be exported depends on the driver:

- **AMD.** The driver decides where pinned pages live. Where the platform allows peer DMA between the SSD and the GPU they stay in video memory. Otherwise the driver moves them to system memory. The SSD receives valid addresses and the GPU keeps the same pointer in both cases.
- **NVIDIA.** Export needs the open kernel modules and a GPU that supports DMA-BUF. Where it is unavailable, `allocate_host_buffer` provides pinned host pages that the SSD addresses through `udmabuf` and the GPU maps. The SSD then writes to host memory and the GPU reads it across PCIe: one hop more, but no dependence on peer DMA.

### Queues

`open_link` allocates 2 MiB for one queue pair, zeroes it, maps it as above, and calls `MFLASHKV_LOCAL_QUEUE`. On HIP the allocation is uncached GPU memory, and the two queues go on whatever runs of it are contiguous for the SSD, at the deepest depth that fits. The module checks that the SQ and the CQ are each contiguous as the SSD sees them, then creates the queue pair there. Queue memory is GPU memory by default. `QueueMemory::Host` places it in pinned host memory that the GPU maps, which is slower to access but a useful fallback.

### Doorbells

Doorbells are device registers, not memory. There are two paths, chosen by `DoorbellPath`:

**Direct.** The process maps the doorbell page with `mmap` and registers it with the GPU runtime as I/O memory. The GPU kernel then stores the tail or head to the register itself, and no CPU takes part in I/O. CUDA supports this registration, and it is the CUDA default. It is the same mechanism Design 1 uses to let the GPU ring the NIC.

**Relay.** HIP offers no supported way to map another device's registers into a kernel, so it is the HIP default:

1. The GPU stores the new SQ tail or CQ head to a shadow word in pinned host memory.
2. One host thread scans the shadow words and writes changed values to the SSD's registers, which the process has mapped with `mmap`.

The thread forwards two 32-bit indices per queue. It never reads a command, a completion or a data page. A doorbell value is an absolute ring index, so forwarding only the latest value is correct. The thread spins while doorbells arrive and sleeps between scans when idle.

Either backend accepts either path. Where the runtime cannot register I/O memory, `Direct` fails with `ENOTSUP`.

### A read, step by step

1. **Submit.** Every thread of the block translates its share of requests to SSD addresses and writes commands into free SQ entries.
2. After a barrier, thread 0 stores the new tail to the SQ doorbell word. Submit returns.
3. The tail reaches the SSD, directly or through the relay. The SSD fetches the commands, reads flash, writes each page directly into the caller's GPU page and posts completions.
4. **Finish.** Thread 0 polls the CQ in place, validates each entry by command ID, queue ID and phase, and records the result.
5. Thread 0 stores the new head to the CQ doorbell word.

The data is in its final place when the completion appears. There is no staging slot and no copy.

### Device protocol

The protocol in [protocol.hpp](src/local/protocol.hpp) is plain C++ with one hook, a barrier that all threads of a block reach together. The [CUDA](src/cuda-local/kernels.cu) and [HIP](src/hip/kernels.cpp) kernels supply `__syncthreads()` and are otherwise identical. The [CPU test](tests/local_protocol_test.cc) supplies `std::barrier` and a simulated SSD, and covers multi-wave batches, queue wrap, out-of-order completions, rejected requests, NVMe errors and timeouts.

HIP device code has no clock, so both backends bound a wave's wait by a poll count rather than by time.

### Ownership and teardown

The first mapping makes the calling process the controller's owner. When the owner exits, or on `target_ctl stop`, the module revokes the doorbell mappings, disables the controller, and then unpins every range. The kernel holds its own reference to mapped GPU memory until then, so an application that frees memory early cannot expose the SSD to a dangling address.

### What real runs settled

These depend on hardware behavior that only a real run can settle. The [target guide](target/README.md#what-to-verify-first) lists the symptom and fallback for each, and [FINDINGS.md](FINDINGS.md) has the Radeon runs in full.

| Question | Why it matters | Answer |
|---|---|---|
| Does the GPU see completions the SSD writes while a kernel is running? | Finish polls the CQ in place. Stale reads would look like timeouts. | Yes on both machines. |
| Does the SSD see the GPU's SQ stores before the doorbell arrives? | Design 1 enforces this with a fenced readback. Design 2 relies on the SQ stores reaching memory before the doorbell store does. | On Radeon only when the queue is uncached GPU memory, which the HIP backend now allocates. On the RTX 4080 with host queues, yes. |
| Does a GPU store to the doorbell arrive as one four-byte write? | The page holds neighboring queues' doorbells. `Direct` assumes the GPU writes exactly the word it was asked to. | Still open: both machines ran with relayed doorbells. |
| Is the queue allocation contiguous for the SSD? | NVMe queues must be contiguous. A fragmented range is refused with `EXDEV`. | Not on Radeon, where the exported memory lands in scattered system RAM. The HIP backend places the queues on contiguous runs and lowers the depth to fit. |

## Choosing between the designs

| | Through a NIC | Same host |
|---|---|---|
| Extra hardware | An RDMA NIC per host, GPU-drivable | None |
| SSD location | Any node in the cluster | The GPU's own host |
| Copies per read | Two: SSD to slot, slot to GPU | One: SSD to GPU |
| CPU work per I/O | None | None with direct doorbells; otherwise one thread forwards indices |
| Sessions move between nodes | Yes | No |
| Accelerators | NVIDIA (CUDA), Ascend 950 | NVIDIA (CUDA), AMD (HIP) |
| Maturity | Deployed, per the paper | Compile-tested and simulated |

Design 1 is the choice for a cluster, where a shared SSD pool lets capacity grow independently of GPUs. Design 2 is the choice for a single machine, where the NIC adds cost and latency without adding reach.

The paper notes one limit that applies to both: on a typical server the SSDs have fewer PCIe lanes than the GPUs, so SSD bandwidth, not the transport, bounds how much KV can be fetched per layer.

## Sizing: how many SSDs

These are estimates worked from the layouts above, not measurements from the paper. The example is a model with 200 GB of weights and a context of one million tokens. The KV cache depends on the attention layout and the number of layers, not on the weight size, so the example assumes 80 layers; scale the figures by `layers / 80` for another model.

| KV layout | Per token | 1M-token session | Sessions per 2 TB SSD |
|---|---|---|---|
| The paper's format: one 256-byte vector per token per layer | 20.5 KB | 20.5 GB | about 95 |
| Conventional cache, grouped-query attention, 8 KV heads of 128, 16-bit | 0.33 MB | 330 GB | 6 |
| Conventional cache, full multi-head attention, 8192 wide, 16-bit | 2.6 MB | 2.6 TB | none; one session needs two |

The conventional rows show the size of the cache such a model would write. A dense-attention model still needs all of it in GPU memory at every step, so storing it on SSDs parks a session without extending its context. [Why this works only with sparse attention](#why-this-works-only-with-sparse-attention)

For the paper's format, with 2 TB drives:

| Question | Estimate |
|---|---|
| Drives for one 1M-token session | One, with room for about 95 sessions |
| Sessions on four striped drives | About 390 |
| GPU memory for the index of one session | 1.4 GB: 18 bytes per token per layer |
| Reads per generated token if every block misses the cache | 10,240 reads of 4 KiB: 128 blocks in each of 80 layers, 42 MB in all |
| Tokens per second one drive sustains at that worst case | About 100, for a drive that serves one million random reads per second |
| Full rewrites of a session before a 1,200 TBW drive wears out | About 58,000 |

Capacity is rarely what sets the drive count. More drives add read rate, which the worst-case row shows is the tighter limit, and they add it only when each drive has its own PCIe lanes: four drives behind a switch on four lanes share one drive's bandwidth. The model weights are not part of this budget, because they stay in GPU memory.

Both same-host backends can present several SSDs as one block range. [Striping across SSDs](API_IOLINK.md#striping-across-ssds)

## Code map

| Path | Contents |
|---|---|
| [include/mflashkv/batch.hpp](include/mflashkv/batch.hpp) | `IoBatch`, `IoRequest`, `IoStatus`, shared by every backend |
| [include/mflashkv/nvme.hpp](include/mflashkv/nvme.hpp) | NVMe command and completion layouts, ring arithmetic |
| [target/](target/) | Kernel module, one header per transport, `target_ctl` |
| [src/cuda/](src/cuda/), [include/mflashkv/cuda.hpp](include/mflashkv/cuda.hpp) | Design 1 on CUDA |
| [src/ascend/](src/ascend/), [include/mflashkv/ascend.hpp](include/mflashkv/ascend.hpp) | Design 1 on Ascend |
| [src/local/](src/local/) | Design 2 device protocol and host helpers, independent of any GPU SDK |
| [src/cuda-local/](src/cuda-local/), [include/mflashkv/cuda_local.hpp](include/mflashkv/cuda_local.hpp) | Design 2 on CUDA |
| [src/local/stripe.hpp](src/local/stripe.hpp), [include/mflashkv/cuda_local_stripe.hpp](include/mflashkv/cuda_local_stripe.hpp), [include/mflashkv/hip_stripe.hpp](include/mflashkv/hip_stripe.hpp) | Several same-host SSDs as one block range, on CUDA and AMD HIP |
| [src/hip/](src/hip/), [include/mflashkv/hip.hpp](include/mflashkv/hip.hpp) | Design 2 on AMD HIP |
| [include/mflashkv/local_uapi.h](include/mflashkv/local_uapi.h) | Design 2 kernel interface |
| [include/mflashkv/kvcache.hpp](include/mflashkv/kvcache.hpp) | KV block cache: an exact-LRU pool in front of a store in host memory or a file, with parallel file I/O |
| [tests/local_protocol_test.cc](tests/local_protocol_test.cc) | Design 2 protocol and striping against simulated SSDs |
| [include/mflashkv/cuda_local_kvstore.hpp](include/mflashkv/cuda_local_kvstore.hpp), [src/cuda-local/kvstore.cc](src/cuda-local/kvstore.cc) | KV block cache store on a stripe of same-host SSDs, driven by the GPU |
| [examples/cuda-local/kvstore_check.cc](examples/cuda-local/kvstore_check.cc) | Writes, reads back and times blocks through that store |
| [tests/kvcache_test.cc](tests/kvcache_test.cc) | KV block cache against a reference LRU model |
