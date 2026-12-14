# Model notes

What each sparse-attention model needs from the K/V pager, and how far its llama.cpp hook has come. [DESIGN.md](DESIGN.md#open-weight-models-and-llamacpp) describes the pager and the block cache. This file records the differences between models.

The pager, the block cache and the stores are shared by all models. Each model needs a hook in its own graph file in the llama.cpp fork, because each selects and lays out its blocks differently.

| | Qwen4-35B-A3B | MiniMax-M3 |
|---|---|---|
| Hook | Done, verified on an SSD | Done: batches, single tokens and the window, on synthetic models and on the real model across 8 GPUs. Not run on the real model with an SSD |
| Graph file in the fork | `src/models/qwen4exp.cpp` | `src/models/minimax-m3.cpp` |
| Layers | 40, of which 10 sparse | 60, of which 57 sparse |
| Other layers | Linear attention, no K/V history | 3 leading layers with dense attention over the whole context |
| Block | 4 tokens | 128 tokens |
| Who selects | One selection per layer, shared by all heads | Each of 4 head groups selects its own blocks |
| Selected per token | 512 blocks and the unfinished tail | 16 blocks per group, the newest block always among them |
| Block in the store | 8 KiB: K and V of 4 tokens, all heads | 64 KiB: K and V of 128 tokens, one head group |
| Blocks are defined over | Cache cells | Token positions, mapped to cells per batch |
| Read per generated token, no hits | 5,120 blocks, 40 MiB | 3,420 blocks, 214 MiB |
| K/V per token | 20 KiB | 120 KiB, of which 6 KiB in the dense layers |
| K/V at a 1M-token context | 20 GiB | 120 GiB |
| Selection index per token | 512 bytes per sparse layer, 5 KiB | 256 bytes per sparse layer, 14 KiB |
| Smallest window | One batch and 4 tokens | One batch and 128 tokens |
| Stays sized by the context with a window | Selection index: 5 GiB at 1M | Selection index and the dense layers' K/V: about 20 GiB at 1M |

Qwen4 figures are measured. MiniMax-M3 figures are computed from the metadata of the published GGUF files and from the shapes in the fork's graph code: 6,144-wide embedding, 64 heads in 4 key/value groups, 128-wide keys, block size 128, top-k 16, 1 local block. They assume 16-bit K, V and index keys.

## What every model needs

- **One sequence, flash attention, 16-bit K/V.** The pager stores rows as 16-bit floats and reads one stream. Without these llama.cpp runs unpaged.
- **Unrotated K/V rows.** llama.cpp can rotate K and V before caching them. The Qwen4 hook pages a layer only when it is not rotated.
- **Blocks that never change.** A block is written once, when its last token arrives. The cache drops evicted blocks without writing them back.
- **A window at least one batch plus the unfinished rows.** The K/V tensor keeps the newest tokens, which no block holds yet. llama.cpp raises a smaller window.
- **With a window, only the newest tokens can be removed.** llama.cpp can drop the last tokens of the conversation, as it does to regenerate a reply, but only as many as half of the window. It cannot drop the oldest tokens to make room, shift positions, or save and restore a session.
- **Verification on the synthetic model.** `test-llama-archs -a '^<arch>$'` must give the same logits with and without the pager, with and without a window, on CPU and CUDA. That test decodes batches only, and its models select every block and have one or two sparse layers. [tests/llama_decode_check.cpp](tests/llama_decode_check.cpp) covers batches and single tokens around a restored session and cut sequences, and [tests/gguf_set_u32.py](tests/gguf_set_u32.py) lowers a synthetic model's top-k so that the selection matters. On the real model, `LLAMA_KV_PAGER_VERIFY=1` compares every row paged at decode with the K/V tensor.
- **Exact checks on a deep model.** Rounding grows with depth, so on a model with many sparse layers the logits no longer separate rounding from a wrong row. Rely there on the row comparison and, for MiniMax-M3, on the visibility check that `LLAMA_KV_PAGER_VERIFY=1` also runs.

## Qwen4-35B-A3B

The hook is in place and has run on a GPU-driven SSD. [Measurements](DESIGN.md#open-weight-models-and-llamacpp)

- **Selection is over pooled blocks.** The model pools every 4 tokens into one index key and picks 512 pooled blocks per layer. The picked blocks' cells come from the same table the stock code uses.
- **The tail is short.** Up to 3 tokens are not in a block yet. Their rows are read from the K/V tensor and appended to the picked rows.
- **Every attention layer is paged or keeps no history.** That is why the window can cover the whole K/V cache. llama.cpp refuses the window otherwise.
- **Prompt batches are paged like single tokens.** Each block picked by any token of the batch is read once, and every token gets the list of rows it picked.
- **The VRAM cache makes a paged token as fast as an unpaged one.** Measured on the real model on an RTX 4080 with the expert weights on the CPU, a prompt of 8,192 tokens and then 300 single tokens, every block in a cache:

  | | Single token | Prompt |
  |---|---|---|
  | Unpaged | 15.7 ms | 1,472 tokens/s |
  | Paged, host cache only | 19.4 ms | 1,216 tokens/s |
  | Paged, 32,768 blocks (256 MiB) in VRAM | 15.5 ms | 1,291 tokens/s |
  | The same with a window of 1,024 tokens | 15.7 ms | 1,292 tokens/s |

  The window shrank the K/V tensor from 175 MiB to 20 MiB at this context. `LLAMA_KV_PAGER_VERIFY=1` compared 4,259,840 rows read through the VRAM cache and all matched.
- **Give the VRAM cache at least one token's blocks.** A token reads up to 5,120 blocks over the 10 sparse layers. With 2,048 slots nearly every read missed the VRAM cache and refilled it.
- **Output is not reproducible run to run** on this model even at temperature 0, with or without the pager. Compare runs by the verification and the counters, not by the text.

## MiniMax-M3

The hook is complete on the synthetic model: prompt batches and single tokens attend through the pager, and `LLAMA_KV_PAGER_WINDOW` shrinks the sparse layers' K/V tensors to the newest rows. The dense layers keep a row per token.

**State.** Checked on two synthetic models on CUDA and ROCm, and run on the real model across 8 Radeon GPUs, see [On AMD Radeon GPUs](#on-amd-radeon-gpus). The real model has not been run with its blocks on an SSD or at a long context.

**Generating the synthetic models.** The generator is the `test-llama-archs` program of the llama.cpp fork, branch `mflashkv`. [scripts/make_synth_m3.sh](scripts/make_synth_m3.sh) runs it and names the results.

1. Build the fork, see [DESIGN.md](DESIGN.md#open-weight-models-and-llamacpp): `cmake -S . -B build -DGGML_CUDA=ON -DLLAMA_MFLASHKV_DIR=/path/to/MFlashKV` and `cmake --build build -j 20`.
2. Run `LLAMA_CPP=/path/to/llama.cpp scripts/make_synth_m3.sh OUT_DIR`. It takes a few seconds and needs 2.6 GB in `OUT_DIR`. Without `LLAMA_CPP` it looks for the fork in `../llama.cpp`.
3. Build and run the decode check on the results as the header of [tests/llama_decode_check.cpp](tests/llama_decode_check.cpp) shows.

| File | What it is |
|---|---|
| `m3-small.gguf` | 7 MB, blocks of 4 tokens, selects every block |
| `m3-small-topk3.gguf` | The same with top-k 3, so that the selection matters |
| `m3-real-shape.gguf` | 2.6 GB, the published model's attention shape, described below |

The weights are random and come from a seed, 1 unless `-s SEED` is given: the same seed and the same fork build write the same files. The models whose results this file records were generated before the script existed, from other seeds.

**Model with the real attention shape.** With `LLAMA_TEST_M3_REAL=1` set, which the script does for `m3-real-shape.gguf`, the generator writes a 2.6 GB model with 60 layers of which 3 dense, 64 heads in 4 key/value groups, 128-wide keys, blocks of 128 tokens and top-k 16. Its embedding is 512 wide and it has 2 small experts, so its K/V, its blocks and its selection are those of the published model while its weights fit a 16 GB GPU. The decode check ran on it with `block=128 batch=512`: 13,536 tokens up to position 12,576, which is 98 blocks, on CUDA.

| Check on the real-shape model | Result |
|---|---|
| Unpaged, twice | Bit-identical, 66 to 70 s |
| Rows read through the pager against the K/V tensor, 256-block cache | All 1,961,892,736 match. 15.3 million of 15.3 million block reads missed the cache |
| The same with a 32,768-block cache | All match, no misses |
| Positions visible through the pager against the stock path, every token and group | All match |
| Rows and visible positions with the VRAM cache, batch of 128 | All 1,988,061,824 rows and all positions match |
| The same at a batch of 512, where the VRAM cache evicts and refills | All 1,961,895,296 rows and all positions match |
| Paged against unpaged logits | Normalized squared error 6.6e-5 |
| Paged with the VRAM cache against unpaged logits, without and with the window | 6.6e-5 |
| Window of 2,048 rows in a context of 16,384, against unpaged without the restored session | 6.6e-5 |
| Unpaged batches against unpaged single tokens, for scale | 1.3e-4 |

The logit error is below this model's own rounding between batches and single tokens, and it cannot rule out a wrong row at this depth. The two exact checks do that. The visibility check stopped at the first affected token when a fault was injected.

The window shrank the K/V tensors from 1,920 MiB to 324 MiB: 228 MiB for the 57 sparse layers and 96 MiB for the 3 dense ones, which keep every row. The 456 MiB selection index did not change.

**Speed.** With the block cache in host memory every token copied its picked blocks to the GPU, about 250 MiB, and that made paging four times slower than the unpaged path. `LLAMA_KV_PAGER_VRAM_SLOTS` adds a cache in the GPU's memory that attention reads in place. Measured on the real-shape model on an RTX 4080, with a prompt of 8,192 tokens and then 300 single tokens, every block in a cache:

| | Single token | Prompt |
|---|---|---|
| Unpaged | 15.2 ms | 3,526 tokens/s |
| Paged, host cache only | 52.4 ms | 409 tokens/s |
| Paged, 32,768 blocks (2 GiB) in VRAM | 13.0 ms | 1,392 tokens/s |
| Paged, 4,096 blocks in VRAM, 8% of reads miss it | 12.6 ms | 1,224 tokens/s |

A paged single token is no slower than an unpaged one. Each layer makes one read for its 4 head groups, and only the place of each picked block crosses between the GPU and the host. The whole decode check takes 61 s with the VRAM cache, with or without a window, against 66 to 70 s unpaged and 4 min 51 s with the host cache alone.

**On an SSD.** The same run with the blocks on the GPU-driven test SSD (one consumer NVMe drive, host queue memory, relayed doorbells) and 4,096 blocks in VRAM unless noted:

| | Single token | Prompt | Blocks read from the SSD |
|---|---|---|---|
| Every block in a cache, 32,768 in VRAM | 12.9 ms | 921 tokens/s | 0 |
| Host cache of 2,048 blocks, window of 2,048 tokens | 16.3 ms | 619 tokens/s | 82,199 of 1,146,648 |
| Host cache of 512 blocks, same window | 16.6 ms | 620 tokens/s | 83,941 |
| Host cache of 512 blocks, no VRAM cache, same window | 223 ms | 305 tokens/s | 1,138,497 |

With every block cached a single token costs what it costs with the memory store. With 8% of the reads going to the SSD it costs 3.4 ms more, a quarter. A block read from the SSD takes 54 to 73 microseconds, about 1 GiB/s. Without the VRAM cache every token reads its 3,420 blocks from the SSD and takes 223 ms, so the VRAM cache is what makes the SSD usable here.

The host cache adds almost nothing behind the VRAM cache: a block the VRAM cache dropped has left the smaller host cache too. It can be small.

**Room on the drive.** The pager numbered a block in the store by its first cell, so it used one number in 128 and a context of 262,144 tokens asked for 3.9 TB. The real model at `-c 262144` stopped with `cannot store 1 blocks of layer 0: No space left on device` once the conversation outgrew the drive: 67,000 tokens per TB. Blocks are now numbered in the order of their first use, and a cell that starts a block again keeps its number. A context of 262,144 tokens takes 30.6 GB and a 1 TB drive holds 8.5 million tokens. llama.cpp logs the cells of context that the drive holds when it opens it. On the real-shape model with the blocks in a file, the 98 blocks of the decode check took 22,344 blocks of the file, 98 for each of the 228 streams, and the logits are identical to the earlier run's.

Storing is the slow part of a prompt on this drive: 4.3 s for 15,048 blocks, 283 microseconds per block or 220 MiB/s, against 0.9 s with the memory store. The decode check through the SSD, with 1,024 host and 4,096 VRAM blocks, took 87 s and its logits are 6.6e-5 from the unpaged ones, the same as with the memory store. These figures come from random weights. Trained weights will pick blocks differently, and the share of reads that reach the SSD will differ.

**Micro-batch size.** The work buffer of a prompt batch no longer grows with the context, so `-ub` can be raised. Real-shape model on an RTX 4080, memory store, 4,096 blocks in the host cache and in VRAM, window of 4,096 tokens, a prompt of 32,768 tokens:

| `-ub` | Prompt before | Prompt now | GPU work buffer before | now |
|---|---|---|---|---|
| 512 | 732 tokens/s | 909 tokens/s | 429 MiB | 173 MiB |
| 1,024 | 799 tokens/s | 1,056 tokens/s | 826 MiB | 300 MiB |
| 2,048 | 869 tokens/s | 1,151 tokens/s | 1,652 MiB | 596 MiB |

The pager read the same blocks before and after, to the block: 1,028,311 at 512, 813,345 at 1,024 and 666,433 at 2,048. At `-ub 2048` the buffer is 580 MiB with a prompt of 8,192 tokens and 644 MiB with 65,536, where it was 1,652 MiB at 32,768 and growing in proportion. What remains grows with `-ub` alone, apart from the attention mask of the 3 dense layers, which is llama.cpp's own: 2 bytes for every pair of a context token and a batch token.

A larger batch also reads fewer blocks, because its tokens share them, and that is part of the gain.

**On the Radeon GPUs a batch attends in calls of at most 512 tokens.** A kernel launch takes at most 65,535 slices in its last dimension, and the vector attention kernel that ROCm uses makes one per token, head group and query head: 64 per token. A batch of 1,024 tokens or more stopped with `ROCm error: invalid configuration argument`. The graph now gives attention the columns of at most 512 tokens per call, on every backend. On the RTX 4080 that costs nothing: 1,134 tokens per second at `-ub 2048` against 1,151 in one call.

The real model on the 8 Radeon GPUs, memory store, window of 4,096 tokens, a prompt of 32,768 tokens and then 100 single tokens:

| `-ub` | Blocks in each VRAM cache | Prompt | Single token |
|---|---|---|---|
| 512 | 1,040 | 178 tokens/s | 78.4 ms |
| 512 | 8,192 | 225 tokens/s | 71.4 ms |
| 1,024 | 1,040 | 237 tokens/s | 77.9 ms |
| 2,048 | 1,040 | 270 tokens/s | 78.6 ms |
| 2,048 | 4,096 | 297 tokens/s | 72.2 ms |
| 2,048 | 8,192 | 305 tokens/s | 71.4 ms |

At `-ub 512` and 8,192 blocks a prompt of 8,192 tokens runs at 232 tokens per second, so the prompt speed no longer falls with the context while the blocks stay cached. The GPU work buffers at `-ub 2048` are 1,865 MiB on the first GPU, 2,330 MiB on the last and about 950 MiB on the others, against 458, 583 and 245 MiB at 512. Micro-batches above 512 have not been run on the real model with the blocks on an SSD, nor beyond this context.

Before the change the work buffer of one of these GPUs at `-ub 512` was 727 MiB with a prompt of 8,192 tokens, and a server run stopped at 60,681 tokens when it asked for 4,600 MiB on a GPU that did not have it: `cudaMalloc failed: out of memory`, then `Compute error`. Now it is 215 MiB at 8,192 tokens, 245 MiB at 32,768 and 400 MiB at 61,440, where the prompt runs at 197 tokens per second with 4,096 blocks in each VRAM cache.

| Check after the change, real-shape model on CUDA | Result |
|---|---|
| Decode check at a batch of 512, paged with the VRAM cache, against the logits recorded before the change | The same bytes |
| The same with `LLAMA_KV_PAGER_VERIFY=1` | All 1,961,895,296 rows and all positions match, and the logits are the same bytes again |
| Decode check at a batch of 2,048, paged against unpaged | 7.9e-5. Unpaged at 2,048 against unpaged at 512 is 6.9e-5 |
| The same with a window of 2,304 rows, against paged without a window | The same bytes |
| Small models, batches of 64 and 256, CPU and CUDA: paged and verified, and windowed, against unpaged | 1.0e-7 to 1.2e-7 |
| `test-llama-archs`, unpaged, paged, 24-block cache, window, VRAM cache, CPU and CUDA | Pass |

The unpaged run at a batch of 2,048 needed a work buffer of 5,492 MiB for a context of 16,384 tokens.

Prompts are still slower than unpaged on this model, 2.5 times before this change. Of 5.9 s for the 8,192 tokens the pager's own work is 1.4 s: 0.9 s storing blocks and 0.5 s reading. The rest is the copy of the completed blocks' rows to the host and the attention call, which takes one query per row list. This model computes little per token, so the real model will show a smaller ratio.

These figures use the memory store. A read that misses both caches goes to the SSD, and that cost is not measured for this model.

**Small model.** llama.cpp's stock synthetic model: 2 layers of which 1 is sparse, 2 head groups, a block of 4 tokens.

| Check, CPU and CUDA | Result |
|---|---|
| `test-llama-archs`, unpaged, paged, and paged with a 24-block cache | Pass |
| Decode check, every block selected: paged against unpaged logits | Normalized squared error 1.1e-7 on CPU, 1.2e-7 on CUDA |
| Decode check, top-k lowered to 3: paged against unpaged logits | 1.1e-7 on CPU, 1.3e-7 on CUDA |
| Rows read through a 24-block cache against the K/V tensor | All 40,264 match, and all 3,564 with top-k 3 |
| Decode check with a window of 68 rows in a context of 512, without the restored session | 1.1e-7 on CPU, 1.2e-7 on CUDA, and 1.1e-7 and 1.3e-7 with top-k 3 |
| `test-llama-archs` with a window of 68 rows in a context of 256 | Pass |

The error of 1e-7 is rounding. Unpaged batches differ from unpaged single tokens by 3e-7 on the same input, and single tokens match between paged and unpaged to 1e-13, both on CPU. Two deliberate faults, a token that sees one later row of its own block and a block that is never read, gave 2e-4 and 7e-4. Lowering the top-k to 3 changes the unpaged logits by 1.6e-2, so that run does exercise the selection.

**Limits**

- **With a window, only the newest tokens can be removed.** The last tokens of the conversation can be dropped, as llama.cpp does to regenerate a reply, but only as many as half of the window. The oldest tokens cannot be dropped to make room, positions cannot be shifted, and a session cannot be saved or restored. This follows from the window and stays.
- **Removing recent tokens from the middle stops the next decode.** With a window the cache accepts the removal and the next decode aborts with an error. Refusing the removal up front would be better and is not done yet.
- **A large batch reserves a lot of memory.** Up to 512 MiB per head group at a batch of 512, for the blocks its tokens may pick. A smaller batch size bounds it. This worst case stays.
- **The real model has only run at a short context with random tokens.** Up to 12,576 tokens, with every block in a cache. The block choices of trained weights on real text at a long context, and so the share of reads that reach an SSD, are not measured.
- **Prompts are slower through the pager.** 2.5 times on the real-shape model, see Speed above. Single tokens are not.
- **A read larger than the VRAM cache uses the host cache.** When the tokens of a batch may pick more blocks in one layer than `LLAMA_KV_PAGER_VRAM_SLOTS` holds, that batch reads through the host cache, at the host cache's speed. Single tokens still use the VRAM cache. The VRAM cache holds at most 16.7 million rows, 131,000 blocks of 128 tokens or 8 GiB. The default size avoids this, see the note below.
- **Tensor-split mode runs unpaged.** With llama.cpp's split mode `tensor`, which spreads each tensor over several GPUs, the pager is off and a window is ignored. The usual layer split is paged, with one VRAM cache per GPU.

**Note: the size of the VRAM cache.** Leave `LLAMA_KV_PAGER_VRAM_SLOTS` unset. llama.cpp then sizes the cache of each GPU for the model and the context and logs the size at startup. It takes the largest of:

- **One read of a prompt batch.** A layer's read may need every block of the context for each of the 4 head groups: 4 × (`-c` ÷ 128) blocks, or 64 per token of the batch if that is less. A cache below this sends the batch through the host cache once the conversation passes slots × 32 tokens. On the real model at a prompt of 8,192 tokens that path ran at 112 tokens per second against 221.
- **One token in every sparse layer of the GPU.** A token reads up to 64 blocks per sparse layer: 3,648 blocks where all 57 layers are on one GPU. A cache below this is refilled for every token. On the real-shape model, 1,024 slots gave 66.7 ms per token and no cache hits, against 18.0 ms at 3,648.
- **4,096 blocks.** The two needs above are the least that works. At a context of 32,768 tokens on 8 GPUs they come to 1,040 blocks, and the layers of a GPU then evict each other's blocks: see the table under Micro-batch size.

| Context (`-c`) | Blocks per GPU | VRAM per GPU |
|---|---|---|
| Up to 131,072 | 4,096 | 256 MiB |
| 262,144 | 8,192 | 512 MiB |
| 1,048,576 | 32,768 | 2 GiB |

A larger cache than this keeps more of the conversation in VRAM and misses less, up to the blocks of all the sparse layers of a GPU: about 32 × (tokens ÷ 128) per GPU on 8 GPUs. Set the variable to use the memory a GPU has left.

A value set below the first two needs still works and prints a warning that names the value to use. `LLAMA_KV_PAGER_VRAM_SLOTS=0` turns the VRAM cache off, which the runs called "host cache only" in this file had by leaving it unset. If the cache does not fit in a GPU's memory, llama.cpp says so and uses the host cache alone: set a lower value then.

The size comes from the model's graph, which gives the pager one number, so the pager has no model in it. Only the MiniMax-M3 hook gives it. Qwen4 keeps the VRAM cache off unless the variable is set: at a 1M-token context its need is 262,144 blocks, 2 GiB, and that default has not been run on the 16 GB GPU its figures come from.

The need grows with the context. Splitting a batch's read into parts that fit a smaller cache would remove that, and is not done.

### On AMD Radeon GPUs

Run on 8 Radeon AI PRO R9700 (32 GB each) with ROCm 7.2.4, the fork built with `-DGGML_HIP=ON -DGPU_TARGETS=gfx1201`, blocks in the memory store.

**What ROCm needed.** llama.cpp's ROCm backend ran the attention that reads K/V through a row list on the CPU, which copied the whole VRAM cache to the host for every layer. The fork now lets the vector attention kernel take it there. The pager also keeps one VRAM cache per GPU, because a model this size has its sparse layers on all of them.

**Checks.** `test-llama-archs` passes for both models on each of the 8 GPUs and on the CPU, paged and unpaged, with and without the VRAM cache and the window. On one GPU the decode check gives 6e-8 between paged and unpaged logits on the small MiniMax-M3 model with top-k 3, and 2e-9 on a synthetic Qwen4 model.

**The real model.** MiniMax-M3 Q3_K_M, 192 GB, split by layers over the 8 GPUs, a prompt of 8,192 tokens and then 100 single tokens:

| | Single token | Prompt |
|---|---|---|
| Unpaged | 48.4 ms | 316 tokens/s |
| Paged, 4,096 blocks (256 MiB) of VRAM cache per GPU | 65.1 ms | 221 tokens/s |
| The same with a window of 2,048 tokens | 65.1 ms | 221 tokens/s |
| Paged, host cache only | 184.6 ms | 112 tokens/s |

A paged token costs a third more than an unpaged one here. On the RTX 4080 it cost the same, so the difference is in the ROCm attention kernel and has not been profiled.

With `LLAMA_KV_PAGER_VERIFY=1` all 24,514,560 rows read through the pager matched the K/V cache and the visibility check found nothing, on a prompt of 2,048 tokens in batches of 128 and 40 single tokens.

The decode check ran with `block=128 batch=512 nostate`, 13,536 tokens of 200,064 logits each. Its logits do not separate rounding from an error on this model: two unpaged runs with batches of 512 and 256 differ by a median of 4.3e-4 per token and agree on the top token for 91.0% of the tokens. Paged against unpaged differs by 4.5e-4 and agrees for 91.1%. Paged with and without the window gives the same bytes. The tokens are random, which makes the logits this sensitive.

**Vulkan on the same GPUs.** The fork built with `-DGGML_VULKAN=ON` pages too: the Vulkan backend has the attention that reads K/V through a row list, and the pager fills its VRAM cache through the backend's own calls. `test-llama-archs` passes there for both models, unpaged, verified, with a 24-block cache, the window and the VRAM cache, on both drivers below. A Vulkan build has no `ssd:` store, which needs CUDA or ROCm, so these runs use the memory store. The system driver, RADV of Mesa 25.0.7, reports no cooperative matrices for these GPUs. RADV of Mesa 26.3.2 reports `KHR_coopmat`. It was built alone into a folder of its own, with Mesa's bundled libdrm linked in, and chosen for a run with `VK_DRIVER_FILES`. The real model, with 4,096 blocks in each VRAM cache where paged, single token and prompt:

| | Vulkan, Mesa 25.0.7 | Vulkan, Mesa 26.3.2 | ROCm |
|---|---|---|---|
| Unpaged, prompt of 8,192 tokens, `-ub 512` | 122.4 ms, 151 tokens/s | 114.3 ms, 263 tokens/s | 48.4 ms, 316 tokens/s |
| Paged, the same prompt | 135.5 ms, 142 tokens/s | 122.3 ms, 214 tokens/s | 65.1 ms, 221 tokens/s |
| Paged, prompt of 32,768 tokens, `-ub 2048`, window of 4,096 tokens | 144.7 ms, 203 tokens/s | 133.8 ms, 306 tokens/s | 72.2 ms, 297 tokens/s |

With cooperative matrices a paged prompt runs as fast on Vulkan as on ROCm. A single token still takes about twice as long, paged or not, and the cause is not profiled. Paging costs less on Vulkan, 7 to 11% of a single token against 35% on ROCm. The paged runs read the same blocks everywhere: 705,744, 706,122 and 705,184 for the last row.

**The other models on one GPU**, a prompt of 8,192 tokens and then 300 single tokens:

| | Unpaged | Paged, host cache | Paged, VRAM cache |
|---|---|---|---|
| Qwen4-35B-A3B, single token | 14.4 ms | 24.5 ms | 17.8 ms |
| Qwen4-35B-A3B, prompt | 1,430 tokens/s | 935 tokens/s | 905 tokens/s |
| MiniMax-M3 real-shape synthetic, single token | 23.9 ms | 132.7 ms | 33.6 ms |
| MiniMax-M3 real-shape synthetic, prompt | 923 tokens/s | 252 tokens/s | 455 tokens/s |

**What differs from Qwen4**

- **Per-group selection.** Each of the 4 key/value head groups scores the blocks with its own index head and picks its own 16. The 16 query heads of a group share that pick.
- **The newest block is forced.** The block that holds the current token always ranks first. It is unfinished for 127 tokens out of 128, so its rows can only come from the K/V tensor.
- **Blocks follow positions.** Selection runs over token positions. llama.cpp translates positions to cache cells through maps it fills for every batch.
- **Prompt batches use a mask, not a gather.** The stock graph gathers picked rows only when it decodes single tokens. For a prompt batch it masks the whole K/V tensor, which a window does not hold.
- **Three layers attend densely.** They have no index and read every token's K and V.

**Hook design**

1. **One store namespace per layer and head group.** A block is the K and V rows of one group for 128 consecutive positions: 64 KiB, as in the table of DESIGN.md. The pager sees 57 × 4 = 228 paged layers. Groups that pick different blocks then read only what they picked. The pager's interface already allows this geometry.
2. **Write.** When a batch completes a position block, store it for each of the 4 groups, after the batch's rows have reached the K/V tensor. A batch completes at most its token count divided by 128, plus one.
3. **Read at decode.** Replace the stock gather from the K/V tensor with a read through the pager for the 15 picks that are finished blocks. The stock code already computes the picked positions and their cells.
4. **The forced block comes from the K/V tensor.** Pass its rows to the pager as the tail, 128 rows per token, masked so that a token sees only positions up to its own.
5. **Read for prompt batches.** Build the same per-token row lists as at decode and attend through them, as the Qwen4 hook does, in place of the mask over the whole tensor. Every pick except the forced block is a finished block that lies entirely before the token, so it needs no per-row mask. A block that the batch itself completes is stored and read back in the same graph. The tokens of a batch share one copy of the rows of the blocks the batch writes to, and each token gets the rows of its own block up to its own position. The pager's row list takes an index into shared tail rows for this.
6. **Attention.** One attention call per head group, each with its own row list.
7. **Window.** The smallest window is one batch plus one block of 128 tokens: a batch reads its first token's block from its start. Only the sparse layers are windowed. Cell `i` of such a layer is in row `i` modulo the window, and the graph passes those rows to the writes of the sparse layers and cell indices to the dense ones.

**Stored blocks are tracked.** The cache remembers which position blocks the pager holds. A sequence that is cut forgets the blocks from the cut onward, and a restored session, a cleared cache or a shifted sequence forgets all of them. A token or a batch then attends over the K/V tensor as the stock code does, while each graph stores a few of the missing blocks, and returns to the pager once none is missing. A block with a hole, left by removing tokens from the middle of a sequence, is never stored and keeps later graphs on the K/V tensor. A window removes this fallback, since the K/V tensor no longer has the rows. The cache then refuses a cut that reaches back over more than half of the window. Removing recent tokens from the middle of the sequence is accepted and stops the next decode with an error, because the block with the hole can be neither stored nor read from the tensor.

**Work outside the graph file**

- **A window for some layers only.** Done. The K/V cache takes a filter that names the windowed layers, and the others keep a row per cell. The three dense layers' K/V stays at 6 GiB for a 1M-token context.
- **Selection temporaries during a prompt.** Done. The stock graph scores every position for every token of a batch and adds a visibility mask of the same shape, so both grew with context × batch size. A paged batch now scores 128 tokens at a time, or a sixteenth of the batch if that is more, and hides whole blocks through the block bias in place of the mask per position. That is the same selection: before a token's own block every position of a block is visible, after it none is, and the own block is forced. See Micro-batch size above. A model that forces no local block, or that attends through a sliding window, keeps the mask per position.
- **Blocks read by one batch.** The read for a batch reserves room for 16 blocks per token and head group, up to every block of the context: 512 MiB per group at a batch of 512. A small batch size bounds this too. `LLAMA_KV_PAGER_VERIFY=1` also copies every picked row of the batch from the K/V tensor. On the real-shape model a verified run with the VRAM cache stopped at a batch of 512 and passed at 128. The cause was not captured, and those copies, about 4 GiB for such a batch, are the likely one.
- **The selection index** is 14 KiB per token, 14 GiB at 1M tokens, and is not paged.

**Expected cost on an SSD**

A generated token reads up to 214 MiB when nothing hits the cache, five times what Qwen4 reads. At the 1.1 GiB/s measured on one PCIe 4.0 x1 drive that is 0.2 s per token before any model computation. Consecutive tokens select many of the same blocks, so the hit rate decides the real figure, and a cache of 64 KiB blocks needs eight times the memory per slot. Several striped drives on wider links are the direct remedy.

**Order of work**

1. Done: decode through the pager without a window, checked with `LLAMA_KV_PAGER_VERIFY=1` on the synthetic model.
2. Done: prompt batches through the pager, checked on the synthetic model.
3. Done: the per-layer window in the K/V cache, and the window with this model, checked on the synthetic model.
4. Measurements on the real model. The smallest published quantization is 120 GiB, of which 9 GiB are not expert weights.

## Adding a model

Record for each new model, in the table above and a section of its own:

- how many layers are sparse, and what the others need from the K/V cache
- the block size, who selects, and how many blocks a token reads
- what a block holds in the store, and its size
- whether blocks follow cells or positions
- which rows are not in a block yet, and where they come from
- what remains sized by the context when a window is set
