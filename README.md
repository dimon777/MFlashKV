# MFlashKV

[![License: MIT](https://img.shields.io/badge/License-MIT-007EC6.svg)](LICENSE)
[![Paper: PDF](https://img.shields.io/badge/Paper-PDF-B45309.svg)](docs/MFlashKV-MiniMax.pdf)
[![C++17](https://img.shields.io/badge/C%2B%2B-17-00599C.svg?logo=cplusplus&logoColor=white)](Makefile)
[![CUDA: SM90+](https://img.shields.io/badge/CUDA-SM90%2B-4C7100.svg?logo=nvidia&logoColor=76B900)](#build)
[![HIP: gfx1201](https://img.shields.io/badge/HIP-gfx1201-ED1C24.svg?logo=amd&logoColor=white)](#amd-hip)
[![Ascend: 950 AIV](https://img.shields.io/badge/Ascend-950_AIV-CF0A2C.svg?logo=huawei&logoColor=white)](#ascend)
[![NVMe: 4 KiB](https://img.shields.io/badge/NVMe-4_KiB-6F42C1.svg)](API_IOLINK.md)

[Read the paper (PDF)](docs/MFlashKV-MiniMax.pdf)

MFlashKV lets accelerator kernels read and write 4 KiB blocks on an NVMe SSD. Each IoLink owns one NVMe I/O queue pair. Applications group requests by link and enqueue two stages on a native stream. The accelerator issues the first wave during submit and drains the batch during finish. The Linux target owns the controller and exports its queues, data slots and doorbells.

| Initiator | Data path | Public headers |
|---|---|---|
| [NVIDIA CUDA](#cuda) | A GPU warp drives a RoCEv2 RC queue pair through DOCA GPUNetIO. | [Batch descriptors](include/mflashkv/batch.hpp), [CUDA API](include/mflashkv/cuda.hpp) |
| [Ascend 950 AIV](#ascend) | An AIV drives a dedicated UDMA queue to segments exported by a local CPU URMA endpoint. | [Batch descriptors](include/mflashkv/batch.hpp), [Ascend API](include/mflashkv/ascend.hpp) |
| [NVIDIA CUDA, same host](#cuda-same-host) | No NIC. A GPU on the SSD's host writes NVMe commands into the queue, rings the SSD's doorbells and receives each block directly. | [Batch descriptors](include/mflashkv/batch.hpp), [CUDA local API](include/mflashkv/cuda_local.hpp) |
| [AMD HIP](#amd-hip) | No NIC. A GPU on the SSD's host writes NVMe commands into the queue and the SSD transfers each block directly to or from GPU memory. | [Batch descriptors](include/mflashkv/batch.hpp), [HIP API](include/mflashkv/hip.hpp) |

The application owns payload memory and chooses the link for each request. Every backend accepts the same descriptor array, device-side request counts and per-request status layout. Shared descriptors live in `mflashkv`. The `mflashkv::cuda`, `mflashkv::cuda_local`, `mflashkv::ascend` and `mflashkv::hip` APIs supply connection setup and kernel launch on their native streams. [API and ownership](API_IOLINK.md) · [Transport design](DESIGN.md)

## SSD access while the target module is active

The `mflashkv_target.ko` kernel module runs on the SSD host. It takes exclusive control of the selected NVMe controller, creates I/O queues for the initiator and exposes its control interface at `/dev/mflashkv_target`. Before takeover, unmount filesystems, disable swap on the controller and stop I/O to all its namespaces. Once the native `nvme` driver is unbound, Linux loses block-device access to those namespaces and their filesystems.

**Taking over the controller preserves the data on the SSD.** Module startup and shutdown reinitialize the controller and its in-memory queues without formatting or erasing the media. After a read-only session, stop the target, unload the module and rebind the native driver. Linux can then rediscover the original partitions and mount any previously intact filesystems.

**A write overwrites the selected block.** The `write` example bypasses the filesystem and counts 4 KiB blocks from the start of namespace 1. A block can hold file contents, a partition table or filesystem metadata. Overwriting metadata can make the entire filesystem unmountable. Rebinding the driver cannot undo a write. Run the write example on a dedicated offline SSD whose contents you can overwrite. [Target configuration](target/README.md)

## Build

Run `make` to list the available targets. Each initiator target builds its library and both block I/O examples using its own SDK.

| Component | Requirements | Command |
|---|---|---|
| CUDA initiator | Linux x86-64, Hopper or newer GPU, RoCEv2 NIC supported by DOCA GPUNetIO verbs, C++17, CUDA Toolkit, DOCA 3.4, libibverbs and libmlx5 development files, and GPUDirect RDMA peer-memory support for GPU buffer registration | `make -j cuda DEPTH=256` |
| CUDA same-host initiator | Linux, any CUDA GPU, C++17, CUDA Toolkit. No NIC, DOCA or OFED. GPU payload memory needs DMA-BUF export, which requires NVIDIA's open kernel modules; host payload memory works without it. | `make -j cuda-local` |
| AMD HIP initiator | Linux x86-64, ROCm with `hipcc` and ROCr (`libhsa-runtime64`), a Radeon GPU that ROCm supports (default `gfx1201`, RDNA4), and a kernel with DMA-BUF export from `amdgpu` | `make -j hip` |
| Ascend initiator | Linux AArch64, Ascend 950 AIV, UDMA, CANN with Bisheng, matching ACLSHMEM source and library, HCCP headers, libRA and liburma | `make -j ascend` |
| SSD target | Kernel build tree matching the running kernel, OFED for verbs or UBCORE for URMA. The local transport needs neither. | `make target TRANSPORT=verbs`, `make target TRANSPORT=urma` or `make target TRANSPORT=local` |
| Protocol test | C++20 host compiler. Runs the same-host device protocol and the stripe mapping against simulated SSDs; no GPU or SSD needed. | `make test` |
| CUDA HBM target | Verbs target requirements plus the CUDA Toolkit | `make target-hbm` |

## Examples

Run commands from the repository root. Each example uses controller index 0, queue ID 1, and a zero-based 4 KiB block number in namespace 1. Before loading either target, confirm that `getconf PAGESIZE` reports 4096 on the SSD host, verify `SSD_BDF` and `SSD_SERIAL`, then unbind the offline controller from its native driver and prevent automatic rebinding. Run `target_ctl` with `CAP_SYS_RAWIO` and access to `/dev/mflashkv_target`. Use a fresh, private directory for endpoint files, which contain access keys. [Target configuration](target/README.md)

### CUDA

The [read](examples/cuda/read.cc) and [write](examples/cuda/write.cc) examples each run a CUDA Graph against a remote verbs target.

1. On the initiator, build the examples. `ARCH` defaults to `sm_90`. The default architecture and `DEPTH=256` put `libmflashkv_cuda.a`, `read` and `write` in `build/cuda/sm_90/d256/`. A space-separated list builds native code for each architecture and PTX for the first. `DEPTH` selects the maximum queue depth (256, 512, 1024 or 2048, default 2048). Build callers with the same `MFLASHKV_IO_DEPTH`.

   ```sh
   make -j cuda DEPTH=256
   ```

2. On the SSD host, load the DRAM-backed target with its local HCA and RoCEv2 GID index. Export the endpoint and copy it to `$RUN_DIRECTORY/target.bin` on the initiator. For an HBM-backed target, follow the [HBM setup](target/README.md#verbs-target-with-hbm).

   ```sh
   make target TRANSPORT=verbs
   sudo insmod target/mflashkv_target.ko bdfs="$SSD_BDF" serials="$SSD_SERIAL" \
       hca="$TARGET_HCA" gid_index="$TARGET_GID_INDEX" queue_count=1 queue_depth=256
   target/target_ctl prepare 0 1 "$RUN_DIRECTORY/target.bin"
   ```

3. On the initiator, use its local GPU, HCA and GID index. Choose one command per connection. A read saves the block to `$RUN_DIRECTORY/block.bin`. A write overwrites the selected block with exactly 4096 bytes from `$INPUT_FILE`.

   ```sh
   build/cuda/sm_90/d256/read "$RUN_DIRECTORY" "$GPU" "$HCA" "$GID_INDEX" "$BLOCK"
   ```

   ```sh
   build/cuda/sm_90/d256/write "$RUN_DIRECTORY" "$GPU" "$HCA" "$GID_INDEX" "$BLOCK" "$INPUT_FILE"
   ```

4. The program creates `$RUN_DIRECTORY/peer.bin` and waits. Copy the file to the SSD host's run directory, connect the target there, then press Enter on the initiator. The program exits after the transfer completes.

   ```sh
   target/target_ctl connect 0 1 "$RUN_DIRECTORY/peer.bin"
   ```

### Ascend

The [read](examples/ascend/read.cc) and [write](examples/ascend/write.cc) examples use AIV/UDMA and a DRAM-backed target on the same host. They run two ACLSHMEM ranks on distinct ACL device ordinals. Rank 0 (`DEVICE`) owns the link. Rank 1 (`PEER_DEVICE`) participates in symmetric allocation and runtime setup and teardown.

1. In Bash, load CANN and build `libmflashkv_ascend.so`, `read` and `write` in `build/ascend/`. Use ACLSHMEM headers from the source revision used to build the installed library. The build has been verified with CANN 9.2.0 and HCCP headers from hcomm 9.2.2.

   ```bash
   source /path/to/cann/set_env.sh
   export SHMEM_SRC=/path/to/matching/shmem-source
   export SHMEM_PREFIX=/path/to/matching/shmem-install
   export HCCP_INCLUDE=/path/to/hccp/inc/network
   export LD_LIBRARY_PATH="$SHMEM_PREFIX/lib:$LD_LIBRARY_PATH"
   make -j ascend
   ```

2. Build the UDMA target and load it with the CPU URMA device (`CPU_UDMA`) and its EID (`CPU_EID`). The backend uses depth 256. Set `ENDPOINT` to a new file path in the private run directory. The initiator needs read access to this file.

   ```sh
   make target TRANSPORT=urma
   sudo insmod target/mflashkv_target.ko bdfs="$SSD_BDF" serials="$SSD_SERIAL" \
       hca="$CPU_UDMA" urma_eid="$CPU_EID" queue_count=1 queue_depth=256
   target/target_ctl prepare-urma 0 1 "$ENDPOINT"
   ```

3. Set `PHYSICAL_DEVICE` to the HCCP device ID for rank 0 and `NPU_EID` to its source EID in IPv6 text form. Set `BLOCK` to the decimal block number. Both ranks use the same free bootstrap port and endpoint.

   ```bash
   export SHMEM_UID_SESSION_ID=127.0.0.1:49001
   run_block() {
       local exe="$1" file="$2" peer rc=0
       local args=("tcp://$SHMEM_UID_SESSION_ID" "$ENDPOINT" "$CPU_UDMA"
                   "$PHYSICAL_DEVICE" "$NPU_EID" "$BLOCK" "$file")
       "$exe" 1 "$PEER_DEVICE" "${args[@]}" &
       peer=$!
       "$exe" 0 "$DEVICE" "${args[@]}" || rc=$?
       wait "$peer" || return $?
       return "$rc"
   }
   ```

4. Choose one command per freshly prepared queue. A read creates or replaces `output.bin` after successful completion. A write overwrites the selected block with the 4096 bytes in `input.bin`. Before reusing the queue, stop and reinitialize the target and prepare a fresh endpoint file. Choose a free port in `SHMEM_UID_SESSION_ID` for each new pair of ranks.

   ```bash
   run_block build/ascend/read output.bin
   ```

   ```bash
   run_block build/ascend/write input.bin
   ```

### CUDA, same host

The [read](examples/cuda-local/read.cc) and [write](examples/cuda-local/write.cc) examples run on one host that holds both the GPU and the SSD. There is no NIC, no endpoint file and no `target_ctl` step: the example opens `/dev/mflashkv_target`, creates the queue and owns the controller until it exits.

> **Status:** verified on an RTX 4080 and one DRAM-less SSD (MAXIO MAP1602) with Linux 6.12, `nvcc` 13.0 and NVIDIA's proprietary driver 580. Reads, writes, the stripe and the KV block store returned correct data with all three fallbacks below: host payload, host queues and relayed doorbells. That driver refused GPU payload, GPU queues and doorbells written by the GPU with `Operation not supported`, so those paths have not run yet. [What to verify first](target/README.md#what-to-verify-first)

1. Build the library and examples in `build/cuda-local/`. Set `CUDA` if the toolkit is not in `/usr/local/cuda`.

   ```sh
   make -j cuda-local
   ```

2. Build and load the local target. It takes the SSD only; `hca` and `gid_index` are rejected.

   ```sh
   make target TRANSPORT=local
   sudo insmod target/mflashkv_target.ko bdfs="$SSD_BDF" serials="$SSD_SERIAL" queue_count=1 queue_depth=256
   ```

3. Run one command with `CAP_SYS_RAWIO`. `CONTROLLER` is the SSD's index in `bdfs` and `QID` is 1. A read saves the block to `$OUTPUT_FILE`. A write overwrites the selected block with exactly 4096 bytes from `$INPUT_FILE`.

   ```sh
   sudo build/cuda-local/read "$GPU" 0 1 "$BLOCK" "$OUTPUT_FILE"
   ```

   ```sh
   sudo build/cuda-local/write "$GPU" 0 1 "$BLOCK" "$INPUT_FILE"
   ```

4. The controller stops when the example exits. Unload and reload the module before the next run.

[scripts/ssd_setup.sh](scripts/ssd_setup.sh) does the takeover in one step and [scripts/ssd_giveback.sh](scripts/ssd_giveback.sh) undoes it. The setup script takes PCI addresses or names such as `/dev/nvme1n1`. It refuses a drive that has a partition, a filesystem or RAID signature, a holder, a mount or active swap, and changes nothing in that case. The giveback script stops the controllers, unloads the module, rebinds the drives and repeats the check.

```sh
sudo scripts/ssd_setup.sh /dev/nvme1n1
sudo MFLASHKV_PAYLOAD=host MFLASHKV_QUEUE_MEMORY=host MFLASHKV_DOORBELL=relay build/cuda-local/read 0 0 1 0 block.bin
sudo scripts/ssd_giveback.sh
```

Three environment variables select fallback paths, one step at a time:

| Variable | Effect |
|---|---|
| `MFLASHKV_PAYLOAD=host` | Payload in pinned host memory. Use when `register_buffer` reports `Operation not supported`, which means the GPU or driver cannot export DMA-BUFs. |
| `MFLASHKV_QUEUE_MEMORY=host` | Queues in pinned host memory. Use with the variable above, or when I/O times out. |
| `MFLASHKV_DOORBELL=relay` | A host thread forwards doorbell values. Use when `open_link` reports `Operation not supported`. |

#### Several SSDs as one block range

[stripe_io](examples/cuda-local/stripe_io.cc) reads or writes consecutive blocks of a stripe over any number of SSDs, up to the module's limit of eight. The library splits each batch on the GPU: logical block `b` is block `b / N` on SSD `b % N`, as in RAID 0 with a 4 KiB stripe unit. The order of the controllers is part of the layout, so use the same order on every run. There is no redundancy. The usable size is `N` times the smallest SSD. [Stripe API](API_IOLINK.md#striping-across-ssds)

> **Status:** the stripe code ran on an RTX 4080 with a stripe of one SSD and returned correct data. Its block mapping over several SSDs passes `make test` against simulated SSDs and has not yet run on more than one drive.

Load the target with every SSD, in matching order, then pass the controller indices. `COUNT` is the number of 4 KiB blocks; a write takes a file of exactly `COUNT * 4096` bytes.

```sh
sudo insmod target/mflashkv_target.ko bdfs="$BDF0,$BDF1,$BDF2,$BDF3" \
    serials="$SERIAL0,$SERIAL1,$SERIAL2,$SERIAL3" queue_count=1 queue_depth=256
sudo build/cuda-local/stripe_io write "$GPU" "$BLOCK" "$COUNT" "$INPUT_FILE" 0 1 2 3
```

```sh
sudo build/cuda-local/stripe_io read "$GPU" "$BLOCK" "$COUNT" "$OUTPUT_FILE" 0 1 2 3
```

The three environment variables above apply. With `MFLASHKV_PAYLOAD=host`, every SSD addresses the same pinned host pages.

### AMD HIP

The [read](examples/hip/read.cc) and [write](examples/hip/write.cc) examples run on one host that holds both the GPU and the SSD. There is no NIC, no endpoint file and no `target_ctl` step: the example opens `/dev/mflashkv_target`, creates the queue and owns the controller until it exits.

> **Status:** the backend has run on a Radeon AI PRO R9700 and one NVMe SSD with Linux 6.12: the read and write examples, and the KV store that llama.cpp uses. Striping over several SSDs has only been compiled. [What the first runs found](FINDINGS.md) · [What to verify first](target/README.md#what-to-verify-first)

1. Build the library and examples in `build/hip/gfx1201/`. Set `ROCM` if ROCm is not in `/opt/rocm`, and `ARCH` for another GPU family.

   ```sh
   make -j hip
   ```

2. Build and load the local target. It takes the SSD only; `hca` and `gid_index` are rejected.

   ```sh
   make target TRANSPORT=local
   sudo insmod target/mflashkv_target.ko bdfs="$SSD_BDF" serials="$SSD_SERIAL" queue_count=1 queue_depth=256
   ```

3. Run one command with `CAP_SYS_RAWIO`. `CONTROLLER` is the SSD's index in `bdfs` and `QID` is 1. A read saves the block to `$OUTPUT_FILE`. A write overwrites the selected block with exactly 4096 bytes from `$INPUT_FILE`.

   ```sh
   sudo build/hip/gfx1201/read "$GPU" 0 1 "$BLOCK" "$OUTPUT_FILE"
   ```

   ```sh
   sudo build/hip/gfx1201/write "$GPU" 0 1 "$BLOCK" "$INPUT_FILE"
   ```

4. The controller stops when the example exits. Unload and reload the module before the next run.

Several SSDs can serve as one block range here as well. [stripe_io](examples/hip/stripe_io.cc) takes the same arguments as the [CUDA stripe example](#several-ssds-as-one-block-range) and follows the same layout and module setup; it compiles for `gfx1201` and has not yet run on a GPU and SSDs. Payload is GPU memory. `MFLASHKV_QUEUE_MEMORY` and `MFLASHKV_DOORBELL` apply as they do to the read and write examples.

```sh
sudo build/hip/gfx1201/stripe_io read "$GPU" "$BLOCK" "$COUNT" "$OUTPUT_FILE" 0 1 2 3
```

### Restore the SSD

After the initiator exits, run `target/target_ctl stop 0` on the SSD host. The local transport stops the controller when its owner exits, so start from the unload step. Once STOP succeeds, wait for any HBM owner to exit, unload `mflashkv_target`, rebind the native NVMe driver and verify the device identity. If STOP fails, keep the module and its active memory in place, resolve the error and retry.
