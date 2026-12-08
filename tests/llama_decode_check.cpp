// Checks the llama.cpp K/V pager on prompt batches and single tokens around a restored session and cut
// sequences, which llama.cpp's test-llama-archs does not cover. It writes the logits of every token to OUT.
// Run it without and with LLAMA_KV_PAGER and compare the files.
//
//   L=/path/to/llama.cpp
//   $L/build/bin/test-llama-archs -a '^minimax-m3$' -o models/
//   g++ -std=c++17 -O1 -Wno-deprecated-declarations tests/llama_decode_check.cpp -I$L/include -I$L/ggml/include \
//       -L$L/build/bin -lllama -Wl,-rpath,$L/build/bin -o build/test/llama_decode_check
//   build/test/llama_decode_check models/minimax-m3-moe.gguf 99 ref.bin
//   LLAMA_KV_PAGER=mem LLAMA_KV_PAGER_VERIFY=1 LLAMA_KV_PAGER_SLOTS=24 build/test/llama_decode_check models/minimax-m3-moe.gguf 99 paged.bin
// The two files differ by rounding, so compare the values, not the bytes. With the synthetic MiniMax-M3 model
// the normalized squared error is near 1e-7 on CPU and CUDA: batches round differently from single tokens
// by that much even without the pager. A token that sees one wrong row gives 1e-4 or more.
//
// The synthetic models select every block. To exercise the selection, lower the top-k first:
//   tests/gguf_set_u32.py models/minimax-m3-moe.gguf models/m3-topk3.gguf minimax-m3.attention.indexer.top_k 3
//
// A window cannot save or restore a session. Give both runs a fourth argument, `nostate`, to leave that out:
//   LLAMA_KV_PAGER=mem LLAMA_KV_PAGER_WINDOW=68 LLAMA_KV_PAGER_SLOTS=24 build/test/llama_decode_check models/minimax-m3-moe.gguf 99 win.bin nostate
//
// NGL is the number of layers on the GPU. This file is not built by the Makefile: it needs a llama.cpp build.
#include "llama.h"
#include <cstdio>
#include <cstdlib>
#include <vector>

int main(int argc, char ** argv) {
    if (argc != 4 && argc != 5) { fprintf(stderr, "usage: decode MODEL NGL OUT [nostate]\n"); return 2; }
    const bool restore = argc == 4;
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = atoi(argv[2]);
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 1;
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 512; cp.n_ubatch = 64; cp.n_batch = 64; cp.n_threads = 4; cp.n_threads_batch = 4;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) return 1;
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    llama_memory_t mem = llama_get_memory(ctx);
    FILE * out = fopen(argv[3], "wb");
    unsigned seed = 12345;
    auto tok = [&]() { seed = seed*1103515245u + 12345u; return (llama_token) ((seed >> 8) % n_vocab); };
    std::vector<llama_token> all;
    auto run = [&](int pos, int n) {
        std::vector<llama_token> t(n);
        for (auto & x : t) { x = tok(); }
        llama_batch b = llama_batch_init(n, 0, 1);
        for (int i = 0; i < n; ++i) {
            b.token[i] = t[i]; b.pos[i] = pos + i; b.n_seq_id[i] = 1; b.seq_id[i][0] = 0; b.logits[i] = 1;
        }
        b.n_tokens = n;
        if (llama_decode(ctx, b) != 0) { fprintf(stderr, "decode failed at %d\n", pos); exit(1); }
        for (int i = 0; i < n; ++i) { fwrite(llama_get_logits_ith(ctx, i), sizeof(float), n_vocab, out); }
        llama_batch_free(b);
    };
    int pos = 0;
    run(pos, 50); pos += 50;                          // prompt batch: 12 whole blocks of 4 and a part
    for (int i = 0; i < 40; ++i) { run(pos++, 1); }   // single tokens
    // save, clear and restore: the pager's blocks are no longer known to be current
    if (restore) {
        std::vector<uint8_t> state(llama_state_seq_get_size(ctx, 0));
        llama_state_seq_get_data(ctx, state.data(), state.size(), 0);
        llama_memory_clear(mem, true);
        if (llama_state_seq_set_data(ctx, state.data(), state.size(), 0) == 0) { fprintf(stderr, "restore failed\n"); return 1; }
    }
    for (int i = 0; i < 30; ++i) { run(pos++, 1); }
    // cut the last 21 tokens and continue from there
    pos -= 21;
    if (!llama_memory_seq_rm(mem, 0, pos, -1)) { fprintf(stderr, "cut refused\n"); return 1; }
    for (int i = 0; i < 30; ++i) { run(pos++, 1); }
    run(pos, 37); pos += 37;                          // another batch, then single tokens again
    for (int i = 0; i < 30; ++i) { run(pos++, 1); }
    run(pos, 64); pos += 64;                          // a long prompt: three batches
    run(pos, 64); pos += 64;
    run(pos, 22); pos += 22;
    // cut 9 tokens and go on with batches: the first cannot use the pager, the later ones can
    pos -= 9;
    if (!llama_memory_seq_rm(mem, 0, pos, -1)) { fprintf(stderr, "cut refused\n"); return 1; }
    run(pos, 3); pos += 3;
    run(pos, 2); pos += 2;
    run(pos, 41); pos += 41;
    for (int i = 0; i < 10; ++i) { run(pos++, 1); }
    fclose(out);
    fprintf(stderr, "decoded up to position %d\n", pos);
    llama_free(ctx);
    llama_model_free(model);
    return 0;
}
