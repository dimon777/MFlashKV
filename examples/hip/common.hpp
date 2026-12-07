#pragma once
#include "mflashkv/hip.hpp"
#include <hip/hip_runtime.h>
#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>

namespace example {
using namespace mflashkv;
namespace io = mflashkv::hip;

inline void check(int rc, const char* call) {
    if (rc)
        throw std::runtime_error(std::string(call) + ": " + std::strerror(-rc));
}
inline void check(hipError_t rc) {
    if (rc != hipSuccess)
        throw std::runtime_error(hipGetErrorString(rc));
}
inline uint64_t number(const char* text, const char* name) {
    uint64_t value = 0;
    const char* end = text + std::strlen(text);
    const auto parsed = std::from_chars(text, end, value);
    if (parsed.ec != std::errc{} || parsed.ptr != end)
        throw std::runtime_error(std::string(name) + " must be an unsigned decimal number");
    return value;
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
    uint8_t* page = nullptr;
    io::IoContext* context = nullptr;
    io::IoLink link;
    io::IoBuffer buffer;

    // Both commands start with GPU CONTROLLER QID BLOCK_ID. Two environment
    // variables select the experimental paths:
    //   MFLASHKV_QUEUE_MEMORY=host    queues in pinned host memory
    //   MFLASHKV_DOORBELL=direct      GPU writes the SSD doorbells itself
    void open(char** argv) {
        io::ContextOptions options;
        options.gpu = int(number(argv[1], "GPU"));
        options.controller = uint32_t(number(argv[2], "CONTROLLER"));
        const char* memory = std::getenv("MFLASHKV_QUEUE_MEMORY");
        const char* doorbell = std::getenv("MFLASHKV_DOORBELL");
        if (memory && !std::strcmp(memory, "host"))
            options.queue_memory = io::QueueMemory::Host;
        if (doorbell && !std::strcmp(doorbell, "direct"))
            options.doorbell = io::DoorbellPath::Direct;
        check(io::create_context(options, &context), "create_context");

        io::LinkOptions queue;
        queue.qid = uint32_t(number(argv[3], "QID"));
        check(io::open_link(context, queue, &link), "open_link");

        void* p = nullptr;
        check(hipMalloc(&p, kBlockBytes));
        page = static_cast<uint8_t*>(p);
        check(io::register_buffer(context, page, kBlockBytes, &buffer), "register_buffer");
        check(hipMalloc(&p, sizeof(Input)));
        device = static_cast<Input*>(p);
        input.request = {number(argv[4], "BLOCK_ID"), buffer.view.address, buffer.view.lkey};
        input.count = 1;
        input.batch = {link.device, {&device->request, &device->count, 1}, &device->result};
        check(hipMemcpy(device, &input, sizeof(input), hipMemcpyHostToDevice));
    }

    void run(Operation op) {
        check(io::submit_batches(&device->batch, 1, nullptr, op), "submit_batches");
        check(io::finish_batches(&device->batch, 1, nullptr), "finish_batches");
        check(hipDeviceSynchronize());
        check(hipMemcpy(&input.result, &device->result, sizeof(IoStatus), hipMemcpyDeviceToHost));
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
        if (device && hipFree(device) != hipSuccess)
            exit_code = 1;
        if (page && hipFree(page) != hipSuccess)
            exit_code = 1;
        return exit_code;
    }
};
} // namespace example
