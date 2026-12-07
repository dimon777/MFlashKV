#include "common.hpp"
#include "mflashkv/hip_stripe.hpp"
#include <vector>

using namespace mflashkv;
using example::check;
using example::number;
namespace io = mflashkv::hip;

// Reads or writes COUNT consecutive logical blocks of a stripe over the
// listed controllers. The environment variables of the read and write
// examples select the same experimental paths here.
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
        const char* memory = std::getenv("MFLASHKV_QUEUE_MEMORY");
        const char* doorbell = std::getenv("MFLASHKV_DOORBELL");
        if (memory && !std::strcmp(memory, "host"))
            options.queue_memory = io::QueueMemory::Host;
        if (doorbell && !std::strcmp(doorbell, "direct"))
            options.doorbell = io::DoorbellPath::Direct;
        check(io::open_stripe(options, &stripe), "open_stripe");

        io::StripeBuffer buffer;
        check(hipMalloc(&payload, data.size()));
        check(io::register_stripe_buffer(&stripe, payload, data.size(), &buffer), "register_stripe_buffer");
        std::vector<IoRequest> requests(count);
        for (uint32_t i = 0; i < count; ++i)
            requests[i] = {block + i, buffer.view.address + size_t(i) * kBlockBytes, buffer.view.lkey};
        void* p = nullptr;
        check(hipMalloc(&p, count * sizeof(IoRequest)));
        d_requests = static_cast<IoRequest*>(p);
        check(hipMalloc(&p, sizeof(uint32_t)));
        d_count = static_cast<uint32_t*>(p);
        check(hipMalloc(&p, count * sizeof(IoStatus)));
        d_results = static_cast<IoStatus*>(p);
        check(hipMemcpy(d_requests, requests.data(), count * sizeof(IoRequest), hipMemcpyHostToDevice));
        check(hipMemcpy(d_count, &count, sizeof(count), hipMemcpyHostToDevice));
        if (write)
            check(hipMemcpy(buffer.view.address, data.data(), data.size(), hipMemcpyHostToDevice));

        const io::StripeBatch batch{{d_requests, d_count, count}, d_results};
        check(io::submit_stripe(&stripe, batch, nullptr, write ? Operation::Write : Operation::Read), "submit_stripe");
        check(io::finish_stripe(&stripe, batch, nullptr), "finish_stripe");
        check(hipDeviceSynchronize());

        std::vector<IoStatus> results(count);
        check(hipMemcpy(results.data(), d_results, count * sizeof(IoStatus), hipMemcpyDeviceToHost));
        for (uint32_t i = 0; i < count; ++i)
            if (results[i].code != IoCode::Success)
                throw std::runtime_error("Block " + std::to_string(block + i) + " failed, IoCode=" +
                                         std::to_string(unsigned(results[i].code)) +
                                         " NVMe SCT=" + std::to_string(results[i].nvme_sct) +
                                         " SC=" + std::to_string(results[i].nvme_sc));
        if (!write) {
            check(hipMemcpy(data.data(), buffer.view.address, data.size(), hipMemcpyDeviceToHost));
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
        if (p && hipFree(p) != hipSuccess)
            exit_code = 1;
    return exit_code;
}
