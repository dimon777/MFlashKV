# SSD target configuration

The `mflashkv_target.ko` module manages the NVMe controller directly and needs exclusive access to an offline device. Before takeover, run `getconf PAGESIZE` on the SSD host and confirm it reports 4096. Verify the PCI bus, device and function (BDF), serial number and all namespaces on the controller. Check for active mounts, swap and other users, and record the native driver binding. Unbinding the native driver removes filesystem access through this controller. For the effects of takeover, writes and driver restoration, see [SSD access while the target module is active](../README.md#ssd-access-while-the-target-module-is-active).

The root README walks through target setup, endpoint exchange, block I/O and shutdown for the [CUDA](../README.md#cuda), [Ascend](../README.md#ascend), [same-host CUDA](../README.md#cuda-same-host) and [AMD HIP](../README.md#amd-hip) examples.

## Shared controller parameters

| Parameter | Behavior |
|---|---|
| `bdfs`, `serials` | Entries at the same index identify one controller. The module accepts up to eight NVMe PCI controllers with vendor ID `0x1e3b`, MAXIO `0x1e4b`, Samsung `0x144d`, Phison `0x1987`, Micron/Crucial `0xc0a9` or Huawei `0x19e5` and uses namespace ID (NSID) 1. |
| `queue_depth`, `queue_depths` | The default depth is 256. Use the per-QID list to override individual depths. `queue_count` selects 1–160 NVMe I/O queue pairs per controller (default 160). The controller must support that count and the maximum configured depth. |

Select the transport when building the SSD target. The verbs and URMA variants use `target_ctl stop INDEX` after the initiator exits; the [local variant](#same-host--local) has its own lifecycle. Endpoint files contain access keys and must stay private.

| | CUDA / verbs | Ascend / URMA |
|---|---|---|
| Build | `make target TRANSPORT=verbs` | `make target TRANSPORT=urma` |
| `hca` | RoCEv2 NIC on the SSD host | CPU URMA device that exports all target segments on the Ascend host |
| Endpoint selector | `gid_index` and `port` on that NIC | `urma_eid` on that CPU device |
| Queues and data slots | DRAM or GPU HBM | DRAM at queue depth 256 for the AIV initiator |
| Connect | `target_ctl prepare`, exchange peer files, `target_ctl connect` | `target_ctl prepare-urma`, open the exported endpoint on the same host |

## CUDA / verbs

The target uses OFED headers by default. Set `OFED=` to build against in-tree verbs headers. `port` defaults to 1. Use `ssd_hcas` to assign a separate HCA per SSD. The initiator selects its own local HCA and GID index.

| Parameter | Behavior |
|---|---|
| `path_mtu`, `traffic_class` | Set an MTU limit of 256, 512, 1024, 2048 or 4096 bytes. The default, 0, uses the local active MTU. The initiator selects the smaller of the two limits and returns it in the peer endpoint so both ends use the same MTU. Traffic class defaults to 0. |
| `rd_atomic` | Number of outstanding RDMA Read or Atomic operations per queue pair, from 1 to 16. Configure the same value on both ends. |
| `hbm` | The default, 0, places queues and data slots in DRAM. With `hbm=1`, import GPU DMA-BUFs on the SSD host for each QID in use. The SSD, NIC and GPU must support PCIe peer DMA on that platform. |

ABI version 6 carries the path MTU in a previously reserved field. Update both ends together and export fresh endpoint files. These files contain RDMA addresses and access keys for the connection. Transfer them over a controlled channel between the two hosts participating in the handshake. [Endpoint format](../include/mflashkv/target_uapi.h)

The verbs DRAM target maps the SSD's coherent queue and slot memory for the RNIC with the Linux single-buffer DMA API. It requires a directly mapped CPU address for those allocations. IOMMU configurations that return remapped (vmalloc-backed) CPU addresses for the SSD are unsupported by this path.

For the verbs target, both `target_ctl prepare` and `target_ctl query` create endpoint files with mode 0600. If the QID was successfully prepared but the file write failed, export its current endpoint with `target_ctl query INDEX QID NEW_FILE`.

### Verbs target with HBM

For GPU-backed queues and slots, build with `make target-hbm` and add `hbm=1` when loading the verbs module. Run `target/target_hbm "$TARGET_GPU" 0 1` and wait for `HBM READY` before preparing the endpoint. If HBM queue creation times out or receives a mismatched admin completion, stop and reinitialize that controller before creating another queue on it.

## Ascend / URMA

Build against the UBCORE and UDMA headers and symbols from the running kernel. Configure `hca=UDMA_DEVICE urma_eid=EID`. Each queue uses the same CPU device and EID. This backend accepts DRAM allocations and rejects `hbm=1` and per-SSD `ssd_hcas`.

Export each QID to a new file with `target/target_ctl prepare-urma INDEX QID endpoint.bin`. The endpoint carries NVMe geometry, SSD DMA addresses and a UDMA segment EID, extent, token ID and token value. If the file write fails after the queue is prepared, stop and reinitialize the target before preparing that QID again. [URMA endpoint format](../include/mflashkv/urma_uapi.h)

The driver registers coherent allocations and `pci_iomap` mappings with UBCORE `non_pin=1` and a kernel context. SQ and payload segments allow reads and writes. CQ allows reads. Each doorbell has a logical extent of four bytes and allows reads and writes. **The hardware grant covers an entire page, including adjacent doorbells.** Give these tokens only to the trusted queue owner. STOP revokes segments before freeing queues or unmapping BAR. If revocation fails, the mappings stay live for recovery.

## Same host / local

Build with `make target TRANSPORT=local`. The module needs no NIC and no OFED. It rejects `hca`, `ssd_hcas` and `gid_index`, and accepts at most 255 queues per controller. The shared controller parameters above apply unchanged.

The initiator process drives the module through `/dev/mflashkv_target` and needs `CAP_SYS_RAWIO`. [Local interface](../include/mflashkv/local_uapi.h)

| Step | Behavior |
|---|---|
| `MFLASHKV_LOCAL_MAP` | Attaches a DMA-BUF range to the SSD, pins it and returns one SSD DMA address per 4 KiB page. A controller holds up to 64 ranges. The first call makes the calling file the controller's owner. |
| `MFLASHKV_LOCAL_QUEUE` | Creates one NVMe queue pair inside a mapped range. The SQ and CQ must each be contiguous in the SSD's address space; a fragmented range fails with `EXDEV`. The caller zeroes the queue memory first. `max_depth`, a power of two, makes the queue shallower than the module's depth for a caller whose memory has only short contiguous runs. The call returns `max_pages`, the most 4 KiB pages the controller takes in one command. |
| `mmap` | Maps the uncached BAR page that holds the queue's two doorbells. **The page also contains adjacent queues' doorbells.** |
| Owner exit or `target_ctl stop INDEX` | Revokes the doorbell mappings, disables the controller, then unpins every range. A revoked mapping raises `SIGBUS` on access. |

A queue serves one link per module load. Unload and reload the module after the owner exits. A module that was loaded and never used keeps itself loaded: run `target_ctl stop INDEX` for each controller before `rmmod`. [scripts/ssd_giveback.sh](../scripts/ssd_giveback.sh) does both.

Queue and payload memory come from the initiator and never from DRAM allocated by the module. With GPU memory, `amdgpu` decides where the pinned pages live: in VRAM when the platform permits peer DMA between the SSD and the GPU, otherwise in system memory. Either way the SSD receives valid addresses and the GPU keeps the same pointer.

### What to verify first

The CUDA initiator has run on an RTX 4080 with NVIDIA's proprietary driver, which needed host payload, host queues and relayed doorbells. The HIP initiator has run on a Radeon AI PRO R9700 with queues in uncached GPU memory, host payload and relayed doorbells; [FINDINGS.md](../FINDINGS.md) records what that took. On the first run on new hardware, check these in order:

1. **Memory export (CUDA).** `register_buffer` or `open_link` failing with `ENOTSUP` means the GPU or driver cannot export DMA-BUFs. Set `MFLASHKV_PAYLOAD=host` and `MFLASHKV_QUEUE_MEMORY=host` to keep both in pinned host memory.
2. **Doorbells.** CUDA writes the registers from the GPU by default; `MFLASHKV_DOORBELL=relay` moves that to a host thread and isolates doorbell problems. HIP uses the host thread by default; `MFLASHKV_DOORBELL=direct` asks the HIP runtime for the direct path and is expected to fail with `ENOTSUP`.
3. **Completion visibility.** The GPU polls CQ entries that the SSD writes by DMA while the kernel runs. If reads time out with `IoCode` 3 although the SSD completed them, the GPU is reading stale data. Try `MFLASHKV_QUEUE_MEMORY=host`, which places the queues in pinned host memory.
4. **Command visibility.** The SSD must see the GPU's SQ stores before the doorbell arrives. A controller that reports invalid opcodes or status 0x0B (Invalid Namespace or Format, the answer to an all-zero command), or times out on the first command, points here. On NVIDIA the host queue option applies. On Radeon it does not help: the HIP backend allocates the queue from uncached GPU memory for this reason, and host queues fail there.
5. **Queue contiguity.** `EXDEV` from `open_link` means the queue allocation was fragmented in the SSD's address space. Host queues use a huge page when one is reserved. The HIP backend places the queues on contiguous runs and asks the module for a shallower queue, down to 64 entries, when the runs are short; `MFLASHKV_DEBUG=1` prints the depth it got.
6. **A CPU-only check.** `make probe` builds `build/test/local_host_probe`, which reads, writes and compares one block with no GPU involved. If it passes and the GPU examples fail, the drive and the module are not the problem.
