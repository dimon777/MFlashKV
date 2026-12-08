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
// A window cannot save or restore a session. Give both runs `nostate` to leave that out:
//   LLAMA_KV_PAGER=mem LLAMA_KV_PAGER_WINDOW=68 LLAMA_KV_PAGER_SLOTS=24 build/test/llama_decode_check models/minimax-m3-moe.gguf 99 win.bin nostate
//
// The token counts suit a block of 4 tokens. For a model with larger blocks give the block size and a batch
// size: the counts grow in proportion. The fork's generator makes a MiniMax-M3 model with the published
// model's attention shape (60 layers, 4 K/V groups, blocks of 128, top-k 16) and a narrow embedding:
//   LLAMA_TEST_M3_REAL=1 $L/build/bin/test-llama-archs -a '^minimax-m3$' -o models/
//   build/test/llama_decode_check models/minimax-m3-moe.gguf 99 ref.bin block=128 batch=512
//
// NGL is the number of layers on the GPU. This file is not built by the Makefile: it needs a llama.cpp build.
#include "llama.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <vector>

int main(int argc, char ** argv) {
    if (argc < 4) { fprintf(stderr, "usage: decode MODEL NGL OUT [nostate] [block=N] [batch=N]\n"); return 2; }
    bool restore = true;
    int  scale   = 1;  // the model's block size over 4
    int  n_batch = 64;
    for (int i = 4; i < argc; ++i) {
        if      (strcmp(argv[i], "nostate") == 0)     { restore = false; }
        else if (strncmp(argv[i], "block=", 6) == 0)  { scale = std::max(1, atoi(argv[i] + 6)/4); }
        else if (strncmp(argv[i], "batch=", 6) == 0)  { n_batch = atoi(argv[i] + 6); }
        else { fprintf(stderr, "unknown argument '%s'\n", argv[i]); return 2; }
    }
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = atoi(argv[2]);
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 1;
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 512*scale; cp.n_ubatch = n_batch; cp.n_batch = n_batch; cp.n_threads = 4; cp.n_threads_batch = 4;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) return 1;
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    llama_memory_t mem = llama_get_memory(ctx);
    FILE * out = fopen(argv[3], "wb");
    unsigned seed = 12345;
    auto tok = [&]() { seed = seed*1103515245u + 12345u; return (llama_token) ((seed >> 8) % n_vocab); };
    int pos = 0;
    auto decode = [&](int n) {
        llama_batch b = llama_batch_init(n, 0, 1);
        for (int i = 0; i < n; ++i) {
            b.token[i] = tok(); b.pos[i] = pos + i; b.n_seq_id[i] = 1; b.seq_id[i][0] = 0; b.logits[i] = 1;
        }
        b.n_tokens = n;
        if (llama_decode(ctx, b) != 0) { fprintf(stderr, "decode failed at %d\n", pos); exit(1); }
        for (int i = 0; i < n; ++i) { fwrite(llama_get_logits_ith(ctx, i), sizeof(float), n_vocab, out); }
        llama_batch_free(b);
        pos += n;
    };
    // n tokens of the unscaled plan, as batches
    auto batch = [&](int n) {
        for (int left = n*scale; left > 0;) { const int m = std::min(left, n_batch); decode(m); left -= m; }
    };
    auto single = [&](int n) {
        for (int i = 0; i < n*scale; ++i) { decode(1); }
    };
    auto cut = [&](int n) {
        pos -= n*scale;
        if (!llama_memory_seq_rm(mem, 0, pos, -1)) { fprintf(stderr, "cut refused\n"); exit(1); }
    };
    batch(50);                 // prompt: 12 whole blocks and a part
    single(40);
    if (restore) {
        // save, clear and restore: the pager's blocks are no longer known to be current
        std::vector<uint8_t> state(llama_state_seq_get_size(ctx, 0));
        llama_state_seq_get_data(ctx, state.data(), state.size(), 0);
        llama_memory_clear(mem, true);
        if (llama_state_seq_set_data(ctx, state.data(), state.size(), 0) == 0) { fprintf(stderr, "restore failed\n"); return 1; }
    }
    single(30);
    cut(21);                   // cut the last tokens and continue from there
    single(30);
    batch(37);                 // another prompt, then single tokens again
    single(30);
    batch(150);                // a long prompt
    cut(9);                    // cut and go on with batches: the first cannot use the pager without a window
    batch(3);
    batch(2);
    batch(41);
    single(10);
    fclose(out);
    fprintf(stderr, "decoded up to position %d\n", pos);
    llama_free(ctx);
    llama_model_free(model);
    return 0;
}
