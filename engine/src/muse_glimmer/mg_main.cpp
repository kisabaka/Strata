// mg_main.cpp - strata-muse-glimmer command line.
//
//   strata-muse-glimmer --model <file.gguf> --info
//   strata-muse-glimmer --model <file.gguf> --tokens 1,2,3 | --tokens-file <int32 file> [--dump-logits out.bin]
//   strata-muse-glimmer --model <file.gguf> --bench [--pp N] [--tg N] [--repeats N]
//   strata-muse-glimmer --serve --model <file.gguf> [--ctx N] [--chunk N]      (the line protocol of mg_serve.hpp)
#include "mg_draft.hpp"
#include "mg_engine.hpp"
#include "mg_serve.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#ifndef MUSE_GLIMMER_VERSION
#define MUSE_GLIMMER_VERSION "dev"
#endif

using strata::muse_glimmer::MgConfig;
using strata::muse_glimmer::MgEngine;

namespace {

double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

int usage() {
    std::fprintf(stderr,
        "strata-muse-glimmer %s\n"
        "  --model <file.gguf>     Muse-Glimmer GGUF\n"
        "  --info                  print the model's shape and exit\n"
        "  --tokens 1,2,3          token ids to run\n"
        "  --tokens-file <file>    token ids as raw little-endian int32\n"
        "  --dump-logits <file>    write the last row's logits as raw float32\n"
        "  --score-prefill         with --score: the text before each stream's first scored row runs as a prompt\n"
        "  --score REQ OUT         score token streams for a quality reference: REQ and OUT in the format of\n"
        "                          Basalt's quality-suite projection (rows teacher-forced 16 at a time, through\n"
        "                          the decode path)\n"
        "  --all-logits            ask for logits of every row (the dump still holds the last one)\n"
        "  --split N               feed the first N tokens as one batch, the rest one at a time (default: all at once)\n"
        "  --serve                 serve the line protocol on stdin / stdout (Strata's server starts this)\n"
        "  --stop-ids 1,2          more ids that end a reply in --serve\n"
        "  --bench                 time a prompt of --pp tokens and --tg generated tokens\n"
        "  --pp N  --tg N  --repeats N\n"
        "  --reference-attention   use the plain attention kernels, not the tensor-core ones (for tests)\n"
        "  --gen N [--gen-out FILE]  with --tokens / --tokens-file: continue the prompt greedily for N tokens\n"
        "  --draft-pack FILE [--draft-max N] [--draft-tree]  with --gen or --serve: speculative decoding with a DFlash2\n"
        "                          drafter pack; --draft-tree checks a tree of candidates per round\n"
        "  --profile               with --bench: one more run that times every stage (itself slower)\n"
        "  --ctx N                 context length (default 4096)\n"
        "  --chunk N               most tokens per batch (default 2048)\n"
        "  --swa-keep N            positions the sliding-window layers keep beyond window + chunk, so a reply\n"
        "                          that long can be rolled back without re-reading the prompt (default 8192)\n"
        "  --device N              CUDA device (default 0)\n",
        MUSE_GLIMMER_VERSION);
    return 2;
}

bool feed(MgEngine& e, const std::vector<int32_t>& toks, size_t from, size_t to, bool want_logits, std::string& err,
          bool all_rows = false) {
    const size_t chunk = (size_t)e.chunk();
    for (size_t i = from; i < to;) {
        const size_t n = std::min(chunk, to - i);
        const bool last = i + n == to;
        if (!e.eval(toks.data() + i, (int)n, all_rows ? (int)n : (last && want_logits ? 1 : 0), err)) return false;
        i += n;
    }
    return true;
}

int argmax(const std::vector<float>& v) {
    return (int)(std::max_element(v.begin(), v.end()) - v.begin());
}

}  // namespace

int main(int argc, char** argv) {
    std::string model, tokens_arg, tokens_file, dump_logits, draft_pack, gen_out, score_req, score_out;
    int gen = 0, draft_max = 7;
    bool draft_tree = false;
    bool score_prefill = false;
    bool info = false, bench = false, all_logits = false, serve = false, profile = false, ref_attn = false;
    std::string stop_ids_arg;
    int ctx = 4096, chunk = 2048, device = 0, pp = 512, tg = 64, repeats = 3, split = -1, swa_keep = 8192;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&](std::string& dst) { if (i + 1 >= argc) return false; dst = argv[++i]; return true; };
        auto nexti = [&](int& dst) { std::string s; if (!next(s)) return false; dst = std::atoi(s.c_str()); return true; };
        bool ok = true;
        if (a == "--model" || a == "-m") ok = next(model);
        else if (a == "--info") info = true;
        else if (a == "--bench") bench = true;
        else if (a == "--serve") serve = true;
        else if (a == "--profile") profile = true;
        else if (a == "--reference-attention") ref_attn = true;
        else if (a == "--stop-ids") ok = next(stop_ids_arg);
        else if (a == "--all-logits") all_logits = true;
        else if (a == "--tokens") ok = next(tokens_arg);
        else if (a == "--tokens-file") ok = next(tokens_file);
        else if (a == "--dump-logits") ok = next(dump_logits);
        else if (a == "--score") ok = next(score_req) && next(score_out);
        else if (a == "--score-prefill") score_prefill = true;
        else if (a == "--split") ok = nexti(split);
        else if (a == "--gen") ok = nexti(gen);
        else if (a == "--gen-out") ok = next(gen_out);
        else if (a == "--draft-pack") ok = next(draft_pack);
        else if (a == "--draft-max") ok = nexti(draft_max);
        else if (a == "--draft-tree") draft_tree = true;
        else if (a == "--ctx") ok = nexti(ctx);
        else if (a == "--chunk") ok = nexti(chunk);
        else if (a == "--swa-keep") ok = nexti(swa_keep);
        else if (a == "--device") ok = nexti(device);
        else if (a == "--pp") ok = nexti(pp);
        else if (a == "--tg") ok = nexti(tg);
        else if (a == "--repeats") ok = nexti(repeats);
        else if (a == "--version") { std::printf("%s\n", MUSE_GLIMMER_VERSION); return 0; }
        else ok = false;
        if (!ok) return usage();
    }
    if (model.empty()) return usage();
    if (bench) ctx = std::max(ctx, pp + tg + 8);

    std::string err;
    MgEngine eng;
    const double t_load = now_s();
    if (!eng.load(model, device, ctx, chunk, swa_keep, err)) {
        std::fprintf(stderr, "strata-muse-glimmer: %s\n", err.c_str());
        return 1;
    }
    eng.set_reference_attention(ref_attn);
    const MgConfig& c = eng.config();
    if (info) {
        int n_swa_layers = 0;
        for (uint8_t s : c.is_swa) n_swa_layers += s;
        std::printf("model            %s\n", c.name.c_str());
        std::printf("layers           %d (%d sliding-window, %d global)\n", c.n_layer, n_swa_layers, c.n_layer - n_swa_layers);
        std::printf("width            %d   ffn %d\n", c.n_embd, c.n_ff);
        std::printf("heads            %d query, %d key/value, size %d\n", c.n_head, c.n_head_kv, c.head_dim);
        std::printf("sliding window   %d\n", c.n_swa);
        std::printf("vocab            %d   bos %d  eos %d  eot %d\n", c.n_vocab, c.bos, c.eos, c.eot);
        std::printf("rope base        %g\n", c.rope_base);
        std::printf("logit scale      %g   softcap %g\n", c.logit_scale, c.softcap);
        std::printf("weights on GPU   %.2f GB   loaded in %.1f s\n", eng.weight_bytes() / 1e9, now_s() - t_load);
        std::printf("KV caches        %.2f GB for %d positions\n", eng.kv_bytes() / 1e9, eng.n_ctx());
        return 0;
    }

    if (!score_req.empty()) {
        // Request: int32 n_seq, then per sequence int32 n, n token ids, int32 n_rows, per row int32 pos, int32 k,
        // k ids. Output per row: float log p of each id over the full vocabulary, float leftover (1 - their
        // probabilities), int32 argmax. Row pos is the distribution after tokens 0 .. pos.
        std::ifstream f(score_req, std::ios::binary);
        std::FILE* o = std::fopen(score_out.c_str(), "wb");
        if (!f || o == nullptr) { std::fprintf(stderr, "strata-muse-glimmer: cannot open %s or %s\n", score_req.c_str(), score_out.c_str()); return 1; }
        auto rd = [&](void* p, size_t n) { f.read(static_cast<char*>(p), (std::streamsize)n); return (bool)f; };
        int32_t ns = 0;
        rd(&ns, 4);
        const int V = c.n_vocab, B = 16;
        size_t rows_done = 0, skipped = 0;
        const double t0 = now_s();
        for (int32_t si = 0; si < ns; ++si) {
            int32_t n = 0, nr = 0;
            rd(&n, 4);
            std::vector<int32_t> st((size_t)n);
            rd(st.data(), 4 * (size_t)n);
            rd(&nr, 4);
            std::vector<int32_t> pos((size_t)nr);
            std::vector<std::vector<int32_t>> ids((size_t)nr);
            for (int32_t r = 0; r < nr; ++r) {
                int32_t k = 0;
                rd(&pos[(size_t)r], 4);
                rd(&k, 4);
                ids[(size_t)r].resize((size_t)k);
                rd(ids[(size_t)r].data(), 4 * (size_t)k);
            }
            if (!f) { std::fprintf(stderr, "strata-muse-glimmer: short read in %s\n", score_req.c_str()); return 1; }
            if (n > eng.n_ctx()) {  // too long for --ctx: the rows still get written, as unscored
                skipped += (size_t)nr;
            }
            eng.truncate(0);
            size_t ri = 0;
            std::vector<double> lp((size_t)V);
            int p0 = 0;
            if (score_prefill && !pos.empty() && n <= eng.n_ctx()) {
                // the text before the first scored row as a prompt (prompt-path products), then the rest as before
                const int pre = pos[0];
                for (int q0 = 0; q0 < pre;) {
                    const int len = std::min(eng.chunk(), pre - q0);
                    if (!eng.eval(st.data() + q0, len, 0, err)) { std::fprintf(stderr, "strata-muse-glimmer: %s\n", err.c_str()); return 1; }
                    q0 += len;
                }
                p0 = pre;
            }
            for (; p0 < n && n <= eng.n_ctx(); p0 += B) {
                const int len = std::min(B, n - p0);
                const bool want = ri < pos.size() && pos[ri] < p0 + len;
                if (!eng.eval(st.data() + p0, len, want ? len : 0, err)) { std::fprintf(stderr, "strata-muse-glimmer: %s\n", err.c_str()); return 1; }
                while (ri < pos.size() && pos[ri] < p0 + len) {
                    const float* lg = eng.logits().data() + (size_t)(pos[ri] - p0) * V;
                    int am = 0;
                    float mx = lg[0];
                    for (int i = 1; i < V; ++i) if (lg[i] > mx) { mx = lg[i]; am = i; }
                    double se = 0.0;
                    for (int i = 0; i < V; ++i) se += std::exp((double)lg[i] - mx);
                    const double lse = mx + std::log(se);
                    double sp = 0.0;
                    std::vector<float> out(ids[ri].size());
                    for (size_t k = 0; k < ids[ri].size(); ++k) {
                        const double l = (double)lg[ids[ri][k]] - lse;
                        out[k] = (float)l;
                        sp += std::exp(l);
                    }
                    const float lo = (float)std::max(0.0, 1.0 - sp);
                    std::fwrite(out.data(), 4, out.size(), o);
                    std::fwrite(&lo, 4, 1, o);
                    std::fwrite(&am, 4, 1, o);
                    ++ri;
                    ++rows_done;
                }
            }
            for (; ri < pos.size(); ++ri) {  // unscored rows keep the file's layout: log p 0, leftover 0, argmax -1
                std::vector<float> out(ids[ri].size(), 0.0f);
                const float lo = 0.0f;
                const int32_t am = -1;
                std::fwrite(out.data(), 4, out.size(), o);
                std::fwrite(&lo, 4, 1, o);
                std::fwrite(&am, 4, 1, o);
            }
            if ((si + 1) % 5 == 0 || si + 1 == ns)
                std::fprintf(stderr, "score: %d / %d sequences, %zu rows, %.0f s\n", si + 1, ns, rows_done, now_s() - t0);
        }
        std::fclose(o);
        if (skipped > 0) std::fprintf(stderr, "score: %zu rows in sequences longer than --ctx were not scored\n", skipped);
        return 0;
    }

    if (serve) {
        strata::muse_glimmer::MgServeOpts so;
        for (size_t p = 0; p < stop_ids_arg.size();) {
            size_t q = stop_ids_arg.find(',', p);
            if (q == std::string::npos) q = stop_ids_arg.size();
            if (q > p) so.extra_stop_ids.push_back((int32_t)std::atoi(stop_ids_arg.substr(p, q - p).c_str()));
            p = q + 1;
        }
        strata::muse_glimmer::MgDrafter drafter;
        if (!draft_pack.empty()) {
            if (!drafter.load(eng, draft_pack, draft_max, draft_tree, err)) { std::fprintf(stderr, "strata-muse-glimmer: %s\n", err.c_str()); return 1; }
            so.drafter = &drafter;
        }
        return strata::muse_glimmer::mg_run_serve(eng, so);
    }

    if (bench) {
        std::vector<int32_t> toks((size_t)pp);
        uint32_t x = 12345;
        for (auto& t : toks) { x = x * 1664525u + 1013904223u; t = (int32_t)((x >> 8) % (uint32_t)std::min(c.n_vocab, 100000)); }
        std::printf("| run | prompt tok | prompt tok/s | decode tok | decode tok/s |\n|---|---:|---:|---:|---:|\n");
        for (int r = 0; r < repeats; ++r) {
            eng.truncate(0);
            const double t0 = now_s();
            if (!feed(eng, toks, 0, toks.size(), true, err)) { std::fprintf(stderr, "strata-muse-glimmer: %s\n", err.c_str()); return 1; }
            const double t1 = now_s();
            int32_t tok = argmax(eng.logits());
            eng.set_best_only(true);
            for (int i = 0; i < tg; ++i) {
                if (!eng.eval(&tok, 1, 1, err)) { std::fprintf(stderr, "strata-muse-glimmer: %s\n", err.c_str()); return 1; }
                tok = eng.best()[0];
            }
            eng.set_best_only(false);
            const double t2 = now_s();
            std::printf("| %d | %d | %.0f | %d | %.1f |\n", r + 1, pp, pp / (t1 - t0), tg, tg / (t2 - t1));
            std::fflush(stdout);
        }
        if (profile) {
            for (int phase = 0; phase < 2; ++phase) {
                if (phase == 0) eng.truncate(0);
                eng.set_profile(true);
                double total = 0.0;
                if (phase == 0) {
                    if (!feed(eng, toks, 0, toks.size(), true, err)) return 1;
                } else {
                    int32_t tok = argmax(eng.logits());
                    eng.set_best_only(true);
                    for (int i = 0; i < tg; ++i) {
                        if (!eng.eval(&tok, 1, 1, err)) return 1;
                        tok = eng.best()[0];
                    }
                    eng.set_best_only(false);
                }
                for (int s = 0; s < MgEngine::kStCount; ++s) total += eng.stage_ms()[s];
                const int units = phase == 0 ? pp : tg;
                std::printf("\n%s: %.2f ms per %s with per-stage waits\n", phase == 0 ? "prompt" : "decode",
                            total / (phase == 0 ? (double)pp / eng.chunk() : (double)tg), phase == 0 ? "chunk" : "token");
                for (int s = 0; s < MgEngine::kStCount; ++s)
                    std::printf("  %-34s %6.1f%%  %9.3f ms per %s\n", MgEngine::stage_name(s), 100.0 * eng.stage_ms()[s] / total,
                                eng.stage_ms()[s] / (phase == 0 ? (double)pp / eng.chunk() : (double)units), phase == 0 ? "chunk" : "token");
                eng.set_profile(false);
            }
        }
        return 0;
    }

    std::vector<int32_t> toks;
    if (!tokens_file.empty()) {
        std::ifstream f(tokens_file, std::ios::binary);
        if (!f) { std::fprintf(stderr, "strata-muse-glimmer: cannot open %s\n", tokens_file.c_str()); return 1; }
        int32_t t;
        while (f.read(reinterpret_cast<char*>(&t), 4)) toks.push_back(t);
    } else {
        for (size_t p = 0; p < tokens_arg.size();) {
            size_t q = tokens_arg.find(',', p);
            if (q == std::string::npos) q = tokens_arg.size();
            if (q > p) toks.push_back((int32_t)std::atoi(tokens_arg.substr(p, q - p).c_str()));
            p = q + 1;
        }
    }
    if (toks.empty()) return usage();

    if (gen > 0) {
        // greedy continuation of the prompt, with or without the drafter: the two must give the same tokens
        strata::muse_glimmer::MgDrafter drafter;
        const bool draft = !draft_pack.empty();
        if (draft && !drafter.load(eng, draft_pack, draft_max, draft_tree, err)) { std::fprintf(stderr, "strata-muse-glimmer: %s\n", err.c_str()); return 1; }
        if (draft) drafter.reset();
        const double t0 = now_s();
        const size_t ck = (size_t)eng.chunk();
        for (size_t i = 0; i < toks.size();) {
            const size_t n = std::min(ck, toks.size() - i);
            const bool last = i + n == toks.size();
            if (!eng.eval(toks.data() + i, (int)n, last ? 1 : 0, err)) { std::fprintf(stderr, "strata-muse-glimmer: %s\n", err.c_str()); return 1; }
            // the drafter looks back 2048 positions: earlier chunks are of no use to it
            if (draft && i + n + 2048 + ck > toks.size() && !drafter.prompt_rows((int)n, (int64_t)i, last, err)) {
                std::fprintf(stderr, "strata-muse-glimmer: %s\n", err.c_str());
                return 1;
            }
            i += n;
        }
        const double t1 = now_s();
        std::vector<int32_t> out;
        out.push_back(argmax(eng.logits()));
        if (profile) eng.set_profile(true);
        while ((int)out.size() < gen) {
            if (draft) {
                const int32_t anchor = out.back();
                if (!drafter.round(anchor, out, err)) { std::fprintf(stderr, "strata-muse-glimmer: %s\n", err.c_str()); return 1; }
            } else {
                const int32_t t = out.back();
                eng.set_best_only(true);  // the best token of the row, found on the device
                if (!eng.eval(&t, 1, 1, err)) { std::fprintf(stderr, "strata-muse-glimmer: %s\n", err.c_str()); return 1; }
                eng.set_best_only(false);
                out.push_back(eng.best()[0]);
            }
        }
        const double t2 = now_s();
        const size_t made = out.size() - 1;  // the first token came with the prompt
        out.resize((size_t)gen);
        std::printf("prompt %zu tokens %.0f tok/s, decode %zu tokens %.1f tok/s\n", toks.size(), toks.size() / (t1 - t0), made, made / (t2 - t1));
        if (draft) {
            const auto& st = drafter.stats();
            std::printf("drafter: %lld rounds, %.2f tokens per round, %lld of %lld drafts kept, %.2f ms draft + %.2f ms verify per round, %.0f MiB\n",
                        (long long)st.rounds, (double)made / std::max<long long>(1, st.rounds), (long long)st.accepted, (long long)st.drafted,
                        st.ms_draft / std::max<long long>(1, st.rounds), st.ms_verify / std::max<long long>(1, st.rounds),
                        drafter.vram_bytes() / 1048576.0);
        }
        if (profile) {
            const double passes = draft ? (double)drafter.stats().rounds : (double)made;
            double total = 0.0;
            for (int st = 0; st < MgEngine::kStCount; ++st) total += eng.stage_ms()[st];
            std::printf("target pass: %.2f ms with per-stage waits\n", total / passes);
            for (int st = 0; st < MgEngine::kStCount; ++st)
                std::printf("  %-34s %6.1f%%  %8.3f ms\n", MgEngine::stage_name(st), 100.0 * eng.stage_ms()[st] / total, eng.stage_ms()[st] / passes);
        }
        if (!gen_out.empty()) {
            std::ofstream f(gen_out, std::ios::binary);
            f.write(reinterpret_cast<const char*>(out.data()), (std::streamsize)(out.size() * sizeof(int32_t)));
        }
        return 0;
    }
    const size_t n_batch = split < 0 ? toks.size() : std::min<size_t>((size_t)split, toks.size());
    bool ok = n_batch == 0 || feed(eng, toks, 0, n_batch, n_batch == toks.size(), err, all_logits);
    for (size_t i = n_batch; ok && i < toks.size(); ++i) ok = eng.eval(&toks[i], 1, i + 1 == toks.size() ? 1 : 0, err);
    if (!ok) { std::fprintf(stderr, "strata-muse-glimmer: %s\n", err.c_str()); return 1; }
    const std::vector<float> lg(eng.logits().end() - c.n_vocab, eng.logits().end());
    const int top = argmax(lg);
    std::printf("tokens %zu  top-1 %d  logit %.6f\n", toks.size(), top, lg[(size_t)top]);
    if (!dump_logits.empty()) {
        std::ofstream f(dump_logits, std::ios::binary);
        f.write(reinterpret_cast<const char*>(lg.data()), (std::streamsize)(lg.size() * sizeof(float)));
    }
    return 0;
}
