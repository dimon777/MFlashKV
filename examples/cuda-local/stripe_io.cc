#include "common.hpp"
#include "mflashkv/cuda_local_stripe.hpp"
#include <vector>

using namespace mflashkv;
using example::check;
using example::number;
using example::selected;
namespace io = mflashkv::cuda_local;

// Reads or writes COUNT consecutive logical blocks of a stripe over the
// listed controllers. The environment variables of the read and write
// examples select the same fallback paths here.
int main(int argc, char** argv) {
    const bool write = argc > 1 && !std::strcmp(argv[1], "write");
    if (argc < 7 || (!write && std::strcmp(argv[1], "read"))) {
        std::fprintf(stderr, "Usage: stripe_io read|write GPU BLOCK_ID COUNT FILE CONTROLLER...\n");
        return 2;
    }
    io::Stripe stripe;
    void* payload = nullptr;
    IoRequest* d_requests = nullptr;
    uint32_t* d_count = nullptr;
    IoStatus* d_results = nullptr;
    int exit_code = 0;
    try {
        const uint64_t block = number(argv[3], "BLOCK_ID");
        const uint64_t blocks = number(argv[4], "COUNT");
        if (!blocks || blocks > (1u << 20))
            throw std::runtime_error("COUNT must be between 1 and 1048576");
        const uint32_t count = uint32_t(blocks);
        std::vector<uint8_t> data(size_t(count) * kBlockBytes);
        if (write) {
            // Check the input before taking the SSDs.
            std::ifstream file(argv[5], std::ios::binary);
            if (!file.read(reinterpret_cast<char*>(data.data()), std::streamsize(data.size())) || file.peek() != EOF)
                throw std::runtime_error(std::string(argv[5]) + " must hold exactly COUNT * 4096 bytes");
        }
        std::vector<uint32_t> controllers;
        for (int i = 6; i < argc; ++i)
            controllers.push_back(uint32_t(number(argv[i], "CONTROLLER")));

        io::StripeOptions options;
        options.gpu = int(number(argv[2], "GPU"));
        options.controllers = controllers.data();
        options.drives = uint32_t(controllers.size());
        options.capacity = count;
        if (selected("MFLASHKV_QUEUE_MEMORY", "host"))
            options.queue_memory = io::QueueMemory::Host;
        if (selected("MFLASHKV_DOORBELL", "relay"))
            options.doorbell = io::DoorbellPath::Relay;
        check(io::open_stripe(options, &stripe), "open_stripe");

        // Whole 2 MiB allocations, which cudaMalloc aligns to a page.
        const size_t bytes = (data.size() + example::kPayloadBytes - 1) / example::kPayloadBytes * example::kPayloadBytes;
        io::StripeBuffer buffer;
        if (selected("MFLASHKV_PAYLOAD", "host")) {
            check(io::allocate_stripe_host_buffer(&stripe, bytes, &buffer), "allocate_stripe_host_buffer");
        } else {
            check(cudaMalloc(&payload, bytes));
            check(io::register_stripe_buffer(&stripe, payload, bytes, &buffer), "register_stripe_buffer");
        }
        std::vector<IoRequest> requests(count);
        for (uint32_t i = 0; i < count; ++i)
            requests[i] = {block + i, buffer.view.address + size_t(i) * kBlockBytes, buffer.view.lkey};
        void* p = nullptr;
        check(cudaMalloc(&p, count * sizeof(IoRequest)));
        d_requests = static_cast<IoRequest*>(p);
        check(cudaMalloc(&p, sizeof(uint32_t)));
        d_count = static_cast<uint32_t*>(p);
        check(cudaMalloc(&p, count * sizeof(IoStatus)));
        d_results = static_cast<IoStatus*>(p);
        check(cudaMemcpy(d_requests, requests.data(), count * sizeof(IoRequest), cudaMemcpyHostToDevice));
        check(cudaMemcpy(d_count, &count, sizeof(count), cudaMemcpyHostToDevice));
        if (write && buffer.host)
            std::memcpy(buffer.host, data.data(), data.size());
        else if (write)
            check(cudaMemcpy(buffer.view.address, data.data(), data.size(), cudaMemcpyHostToDevice));

        const io::StripeBatch batch{{d_requests, d_count, count}, d_results};
        check(io::submit_stripe(&stripe, batch, nullptr, write ? Operation::Write : Operation::Read), "submit_stripe");
        check(io::finish_stripe(&stripe, batch, nullptr), "finish_stripe");
        check(cudaDeviceSynchronize());

        std::vector<IoStatus> results(count);
        check(cudaMemcpy(results.data(), d_results, count * sizeof(IoStatus), cudaMemcpyDeviceToHost));
        for (uint32_t i = 0; i < count; ++i)
            if (results[i].code != IoCode::Success)
                throw std::runtime_error("Block " + std::to_string(block + i) + " failed, IoCode=" +
                                         std::to_string(unsigned(results[i].code)) +
                                         " NVMe SCT=" + std::to_string(results[i].nvme_sct) +
                                         " SC=" + std::to_string(results[i].nvme_sc));
        if (!write) {
            if (buffer.host)
                std::memcpy(data.data(), buffer.host, data.size());
            else
                check(cudaMemcpy(data.data(), buffer.view.address, data.size(), cudaMemcpyDeviceToHost));
            std::ofstream file(argv[5], std::ios::binary);
            file.write(reinterpret_cast<const char*>(data.data()), std::streamsize(data.size()));
            file.close();
            if (!file)
                throw std::runtime_error(std::string("Cannot write ") + argv[5]);
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        exit_code = 1;
    }
    // Stops the SSD controllers before the caller's memory is freed.
    if (int rc = io::close_stripe(&stripe)) {
        std::fprintf(stderr, "close_stripe: %s\n", std::strerror(-rc));
        return 1;
    }
    for (void* p : {static_cast<void*>(d_requests), static_cast<void*>(d_count), static_cast<void*>(d_results), payload})
        if (p && cudaFree(p) != cudaSuccess)
            exit_code = 1;
    return exit_code;
}
