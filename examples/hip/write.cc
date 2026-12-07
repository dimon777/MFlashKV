#include "common.hpp"

using namespace mflashkv;

int main(int argc, char** argv) {
    if (argc != 6) {
        std::fprintf(stderr, "Usage: write GPU CONTROLLER QID BLOCK_ID INPUT_FILE\n");
        return 2;
    }
    example::Session session;
    int exit_code = 0;
    try {
        // The input supplies exactly one block; check it before taking the SSD.
        uint8_t block[kBlockBytes];
        std::ifstream file(argv[5], std::ios::binary);
        if (!file.read(reinterpret_cast<char*>(block), sizeof(block)) || file.peek() != EOF)
            throw std::runtime_error(std::string(argv[5]) + " must hold exactly 4096 bytes");
        session.open(argv);
        example::check(hipMemcpy(session.page, block, sizeof(block), hipMemcpyHostToDevice));
        session.run(Operation::Write);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        exit_code = 1;
    }
    return session.close(exit_code);
}
