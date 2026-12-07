#pragma once
#include "mflashkv/cuda_local.hpp"
#include <cuda_runtime.h>
#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>

namespace example {
using namespace mflashkv;
namespace io = mflashkv::cuda_local;

// One exported GPU allocation. cudaMalloc aligns an allocation of this size
// to a page, which a registration requires.
inline constexpr size_t kPayloadBytes = 2u << 20;

inline void check(int rc, const char* call) {
    if (rc)
        throw std::runtime_error(std::string(call) + ": " + std::strerror(-rc));
}
inline void check(cudaError_t rc) {
    if (rc != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(rc));
}
inline uint64_t number(const char* text, const char* name) {
    uint64_t value = 0;
    const char* end = text + std::strlen(text);
    const auto parsed = std::from_chars(text, end, value);
    if (parsed.ec != std::errc{} || parsed.ptr != end)
        throw std::runtime_error(std::string(name) + " must be an unsigned decimal number");
    return value;
}
inline bool selected(const char* variable, const char* value) {
    const char* text = std::getenv(variable);
    return text && !std::strcmp(text, value);
}

struct Session {
    // Request, count, result and descriptor live in one device allocation.
    struct Input {
        IoRequest request;
        uint32_t count;
        IoStatus result;
        IoBatch batch;
    };
    Input input{};
    Input* device = nullptr;
    void* payload = nullptr; // GPU allocation, unless the payload is host memory
    io::IoContext* context = nullptr;
    io::IoLink link;
    io::IoBuffer buffer;

    // Both commands start with GPU CONTROLLER QID BLOCK_ID. Environment
    // variables select the fallback paths:
    //   MFLASHKV_PAYLOAD=host         payload in pinned host memory
    //   MFLASHKV_QUEUE_MEMORY=host    queues in pinned host memory
    //   MFLASHKV_DOORBELL=relay       a host thread forwards doorbell values
    void open(char** argv) {
        io::ContextOptions options;
        options.gpu = int(number(argv[1], "GPU"));
        options.controller = uint32_t(number(argv[2], "CONTROLLER"));
        if (selected("MFLASHKV_QUEUE_MEMORY", "host"))
            options.queue_memory = io::QueueMemory::Host;
        if (selected("MFLASHKV_DOORBELL", "relay"))
            options.doorbell = io::DoorbellPath::Relay;
        check(io::create_context(options, &context), "create_context");

        io::LinkOptions queue;
        queue.qid = uint32_t(number(argv[3], "QID"));
        check(io::open_link(context, queue, &link), "open_link");

        if (selected("MFLASHKV_PAYLOAD", "host")) {
            check(io::allocate_host_buffer(context, kBlockBytes, &buffer), "allocate_host_buffer");
        } else {
            check(cudaMalloc(&payload, kPayloadBytes));
            check(io::register_buffer(context, payload, kPayloadBytes, &buffer), "register_buffer");
        }
        void* p = nullptr;
        check(cudaMalloc(&p, sizeof(Input)));
        device = static_cast<Input*>(p);
        input.request = {number(argv[4], "BLOCK_ID"), buffer.view.address, buffer.view.lkey};
        input.count = 1;
        input.batch = {link.device, {&device->request, &device->count, 1}, &device->result};
        check(cudaMemcpy(device, &input, sizeof(input), cudaMemcpyHostToDevice));
    }
    // The block's page is the first page of the payload.
    void load(const uint8_t* block) {
        if (buffer.host)
            std::memcpy(buffer.host, block, kBlockBytes);
        else
            check(cudaMemcpy(buffer.view.address, block, kBlockBytes, cudaMemcpyHostToDevice));
    }
    void store(uint8_t* block) {
        if (buffer.host)
            std::memcpy(block, buffer.host, kBlockBytes);
        else
            check(cudaMemcpy(block, buffer.view.address, kBlockBytes, cudaMemcpyDeviceToHost));
    }

    void run(Operation op) {
        check(io::submit_batches(&device->batch, 1, nullptr, op), "submit_batches");
        check(io::finish_batches(&device->batch, 1, nullptr), "finish_batches");
        check(cudaDeviceSynchronize());
        check(cudaMemcpy(&input.result, &device->result, sizeof(IoStatus), cudaMemcpyDeviceToHost));
        const auto& r = input.result;
        if (r.code != IoCode::Success)
            throw std::runtime_error("I/O failed, IoCode=" + std::to_string(unsigned(r.code)) +
                                     " NVMe SCT=" + std::to_string(r.nvme_sct) +
                                     " SC=" + std::to_string(r.nvme_sc));
    }

    int close(int exit_code) {
        // Stops the SSD controller before the caller's memory is freed.
        if (int rc = io::close_context(&context)) {
            std::fprintf(stderr, "close_context: %s\n", std::strerror(-rc));
            return 1;
        }
        if (device && cudaFree(device) != cudaSuccess)
            exit_code = 1;
        if (payload && cudaFree(payload) != cudaSuccess)
            exit_code = 1;
        return exit_code;
    }
};
} // namespace example
