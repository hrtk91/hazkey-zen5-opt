#include "llama.h"
#include "ggml-backend.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static void batch_add(llama_batch & b, llama_token id, llama_pos pos, bool logits) {
    b.token[b.n_tokens] = id;
    b.pos[b.n_tokens] = pos;
    b.n_seq_id[b.n_tokens] = 1;
    b.seq_id[b.n_tokens][0] = 0;
    b.logits[b.n_tokens] = logits ? 1 : 0;
    b.n_tokens++;
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <model.gguf> [n_threads] [n_iters]\n", argv[0]);
        return 1;
    }
    const char * model_path = argv[1];
    int n_threads = argc >= 3 ? atoi(argv[2]) : 4;
    int n_iters = argc >= 4 ? atoi(argv[3]) : 30;

    llama_backend_init();
    const char * bdir = getenv("GGML_BACKEND_DIR");
    if (bdir && bdir[0]) {
        ggml_backend_load_all_from_path(bdir);
    } else {
        ggml_backend_load_all();
    }

    llama_log_set([](ggml_log_level, const char *, void *) {}, nullptr);

    auto mparams = llama_model_default_params();
    mparams.use_mmap = true;
    mparams.n_gpu_layers = 0;
    auto * model = llama_model_load_from_file(model_path, mparams);
    if (!model) {
        fprintf(stderr, "failed to load model\n");
        return 2;
    }
    auto * vocab = llama_model_get_vocab(model);

    auto cparams = llama_context_default_params();
    cparams.n_ctx = 512;
    cparams.n_batch = 512;
    cparams.n_threads = n_threads;
    cparams.n_threads_batch = n_threads;
    cparams.offload_kqv = false;
    auto * ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        fprintf(stderr, "failed to init ctx\n");
        return 3;
    }

    std::string prompt = "\xEE\x80\x80キョウハイイテンキデスネ\xEE\x80\x81";
    std::string cand = "今日はいい天気ですね";
    std::vector<llama_token> ptoks(128), ctoks(128);
    int np = llama_tokenize(vocab, prompt.c_str(), prompt.size(), ptoks.data(), ptoks.size(), true, false);
    int nc = llama_tokenize(vocab, cand.c_str(), cand.size(), ctoks.data(), ctoks.size(), false, false);
    if (np <= 0 || nc <= 0) {
        fprintf(stderr, "tokenize failed: np=%d nc=%d\n", np, nc);
        return 4;
    }
    ptoks.resize(np);
    ctoks.resize(nc);

    auto batch = llama_batch_init(512, 0, 1);
    if (!batch.token || !batch.pos || !batch.n_seq_id || !batch.seq_id || !batch.logits) {
        fprintf(stderr, "batch init failed\n");
        return 5;
    }

    // Full prompt+cand eval (like Zenzai evaluate_candidate cold KV)
    double total_full_ms = 0.0;
    double total_inc_ms = 0.0;

    // Warmup
    for (int w = 0; w < 5; w++) {
        llama_kv_cache_seq_rm(ctx, -1, 0, -1);
        batch.n_tokens = 0;
        for (int i = 0; i < np; i++) batch_add(batch, ptoks[i], i, i == np - 1);
        for (int i = 0; i < nc; i++) batch_add(batch, ctoks[i], np + i, true);
        llama_decode(ctx, batch);
    }

    for (int it = 0; it < n_iters; it++) {
        llama_kv_cache_seq_rm(ctx, -1, 0, -1);
        batch.n_tokens = 0;
        for (int i = 0; i < np; i++) batch_add(batch, ptoks[i], i, i == np - 1);
        for (int i = 0; i < nc; i++) batch_add(batch, ctoks[i], np + i, true);
        auto t0 = std::chrono::steady_clock::now();
        llama_decode(ctx, batch);
        auto t1 = std::chrono::steady_clock::now();
        total_full_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();

        // Incremental candidate re-eval (KV cache hit for prompt)
        llama_kv_cache_seq_rm(ctx, -1, np - 1, -1);
        batch.n_tokens = 0;
        batch_add(batch, ptoks[np - 1], np - 1, true);
        for (int i = 0; i < nc; i++) batch_add(batch, ctoks[i], np + i, true);
        auto t2 = std::chrono::steady_clock::now();
        llama_decode(ctx, batch);
        auto t3 = std::chrono::steady_clock::now();
        total_inc_ms += std::chrono::duration<double, std::milli>(t3 - t2).count();
    }

    printf("n_threads=%d  np=%d nc=%d  full=%.2fms  inc=%.2fms\n",
           n_threads, np, nc, total_full_ms / n_iters, total_inc_ms / n_iters);

    llama_batch_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
