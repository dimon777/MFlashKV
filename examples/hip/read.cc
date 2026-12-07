#include "common.hpp"

using namespace mflashkv;

int main(int argc, char** argv) {
    if (argc != 6) {
        std::fprintf(stderr, "Usage: read GPU CONTROLLER QID BLOCK_ID OUTPUT_FILE\n");
        return 2;
    }
    example::Session session;
    int exit_code = 0;
    try {
        session.open(argv);
        session.run(Operation::Read);

        uint8_t block[kBlockBytes];
        example::check(hipMemcpy(block, session.page, sizeof(block), hipMemcpyDeviceToHost));
        std::ofstream file(argv[5], std::ios::binary);
        file.write(reinterpret_cast<const char*>(block), sizeof(block));
        file.close();
        if (!file)
            throw std::runtime_error(std::string("Cannot write ") + argv[5]);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        exit_code = 1;
    }
    return session.close(exit_code);
}
