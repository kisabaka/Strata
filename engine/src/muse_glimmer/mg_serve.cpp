// mg_serve.cpp - see mg_serve.hpp.
#include "mg_serve.hpp"
#include "mg_sampling.hpp"

#include <atomic>
#include <chrono>
#include <algorithm>
#include <condition_variable>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <iostream>
#include <mutex>
#include <random>
#include <sstream>
#include <string>
#include <thread>

namespace strata::muse_glimmer {

namespace {

double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

bool parse_i64(const std::string& s, long long& out) {
    if (s.empty()) return false;
    char* end = nullptr;
    const long long v = std::strtoll(s.c_str(), &end, 10);
    if (end == s.c_str() || *end != '\0') return false;
    out = v;
    return true;
}

bool parse_f32(const std::string& s, float& out) {
    if (s.empty()) return false;
    char* end = nullptr;
    const float v = std::strtof(s.c_str(), &end);
    if (end == s.c_str() || *end != '\0' || !(v == v)) return false;
    out = v;
    return true;
}

bool parse_ids(const std::string& csv, int n_vocab, std::vector<int32_t>& ids) {
    ids.clear();
    size_t p = 0;
    while (p < csv.size()) {
        size_t q = csv.find(',', p);
        if (q == std::string::npos) q = csv.size();
        long long v = 0;
        if (!parse_i64(csv.substr(p, q - p), v) || v < 0 || v >= n_vocab) return false;
        ids.push_back((int32_t)v);
        p = q + 1;
    }
    return !ids.empty();
}

struct Cmd {
    uint64_t seq = 0;
    std::string line;
};

struct StdinQueue {
    std::mutex mu;
    std::condition_variable cv;
    std::deque<Cmd> cmds;
    bool eof = false;
    std::atomic<uint64_t> gen_seq{0};   ///< GEN lines read so far
    std::atomic<uint64_t> stop_seq{0};  ///< every GEN up to this one is stopped
    std::atomic<bool> quit{false};
};

void say(const char* fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    std::vprintf(fmt, ap);
    va_end(ap);
    std::fflush(stdout);
}

}  // namespace

int mg_run_serve(MgEngine& eng, const MgServeOpts& opts) {
    const MgConfig& cfg = eng.config();
    MgDrafter* const drafter = opts.drafter;
    say("INFO engine=strata-muse-glimmer-serve-0 arch=muse-glimmer backend=cuda gpus=1 blocks=%d vocab=%d chunk=%d dflash=%d images=0\n",
        cfg.n_layer, cfg.n_vocab, eng.chunk(), drafter != nullptr ? 1 : 0);
    say("READY %d stop\n", eng.n_ctx());

    std::vector<int32_t> stop_ids = opts.extra_stop_ids;
    if (cfg.eos >= 0) stop_ids.push_back(cfg.eos);
    if (cfg.eot >= 0) stop_ids.push_back(cfg.eot);
    auto is_stop_id = [&](int32_t id) { return std::find(stop_ids.begin(), stop_ids.end(), id) != stop_ids.end(); };

    StdinQueue sq;
    std::thread reader([&sq]() {
        std::string ln;
        while (std::getline(std::cin, ln)) {
            while (!ln.empty() && (ln.back() == '\r' || ln.back() == '\n')) ln.pop_back();
            if (ln.empty()) continue;
            if (ln == "STOP") {
                sq.stop_seq.store(sq.gen_seq.load());
                continue;
            }
            const bool quit = ln == "QUIT" || ln == "EXIT";
            uint64_t seq = 0;
            if (quit) {
                sq.stop_seq.store(sq.gen_seq.load());
                sq.quit.store(true);
            } else if (ln.rfind("GEN ", 0) == 0) {
                seq = sq.gen_seq.fetch_add(1) + 1;
            }
            {
                std::lock_guard<std::mutex> lk(sq.mu);
                sq.cmds.push_back({seq, std::move(ln)});
            }
            sq.cv.notify_one();
            if (quit) break;
        }
        {
            std::lock_guard<std::mutex> lk(sq.mu);
            sq.eof = true;
        }
        sq.cv.notify_all();
    });

    std::vector<int32_t> history;  ///< the tokens the engine holds, in order
    std::vector<std::pair<float, int>> work;

    for (;;) {
        Cmd cmd;
        {
            std::unique_lock<std::mutex> lk(sq.mu);
            sq.cv.wait(lk, [&]() { return !sq.cmds.empty() || sq.eof; });
            if (sq.cmds.empty()) break;
            cmd = std::move(sq.cmds.front());
            sq.cmds.pop_front();
        }
        const std::string& line = cmd.line;
        if (line == "QUIT" || line == "EXIT") break;
        if (line.rfind("GEN ", 0) != 0) {
            say("ERR unknown_command\n");
            continue;
        }
        const uint64_t my_seq = cmd.seq;
        auto stopped = [&]() { return sq.quit.load() || sq.stop_seq.load() >= my_seq; };

        std::istringstream iss(line.substr(4));
        std::string word;
        long long max_new = 0;
        if (!(iss >> word) || !parse_i64(word, max_new)) {
            say("ERR invalid_max_new\n");
            continue;
        }
        if (max_new < 0) max_new = 0;
        MgSampling sp;
        uint64_t seed = 42;
        bool prefill_only = false;
        std::string csv;
        while (iss >> word) {
            const size_t eq = word.find('=');
            if (eq == std::string::npos) {
                csv = word;
                continue;
            }
            const std::string k = word.substr(0, eq), v = word.substr(eq + 1);
            long long iv = 0;
            if (k == "temperature" || k == "temp") parse_f32(v, sp.temperature);
            else if (k == "top_p") parse_f32(v, sp.top_p);
            else if (k == "min_p") parse_f32(v, sp.min_p);
            else if (k == "top_k") { if (parse_i64(v, iv)) sp.top_k = (int)iv; }
            else if (k == "seed") { if (parse_i64(v, iv)) seed = (uint64_t)iv; }
            else if (k == "prefill") { if (parse_i64(v, iv) && iv != 0) prefill_only = true; }
            // any other key=value: ignored
        }
        if (prefill_only) max_new = 0;

        std::vector<int32_t> ids;
        if (!parse_ids(csv, cfg.n_vocab, ids)) {
            say("ERR empty_prompt\n");
            continue;
        }
        if ((int64_t)ids.size() >= (int64_t)eng.n_ctx()) {
            say("ERR prompt_exceeds_ctx\n");
            continue;
        }
        if (stopped()) {
            say("DONE 0 %zu 0.00 0.00 stopped 0 0 0\n", ids.size());
            continue;
        }

        // Reuse the longest shared prefix, but always run at least the last prompt token: its logits start the reply.
        size_t reused = 0;
        while (reused < history.size() && reused < ids.size() && history[reused] == ids[reused]) ++reused;
        if (reused == ids.size()) --reused;
        if (!eng.can_truncate((int64_t)reused)) reused = 0;  // the windowed layers no longer hold that far back
        eng.truncate((int64_t)reused);
        history.resize(reused);
        // the drafter's cache is kept by position: a reused prefix stays valid, the new rows overwrite the rest
        if (drafter != nullptr && reused == 0) drafter->reset();
        if (reused > 0) say("RESUME %zu\n", reused);

        std::string err;
        bool failed = false, cut = false;
        const double t0 = now_ms();
        for (size_t off = reused; off < ids.size();) {
            if (stopped()) {
                cut = true;
                break;
            }
            const size_t n = std::min((size_t)eng.chunk(), ids.size() - off);
            const bool last = off + n == ids.size();
            if (!eng.eval(ids.data() + off, (int)n, last ? 1 : 0, err)) {
                failed = true;
                break;
            }
            // the drafter looks back 2048 positions: rows further from the prompt's end are of no use to it
            if (drafter != nullptr && off + n + 2048 + (size_t)eng.chunk() > ids.size() &&
                !drafter->prompt_rows((int)n, (int64_t)off, last, err)) {
                failed = true;
                break;
            }
            history.insert(history.end(), ids.begin() + (long)off, ids.begin() + (long)(off + n));
            off += n;
            const double ms = now_ms() - t0;
            say("PP %zu %zu %.2f %.2f\n", off, ids.size(), ms, ms > 0.0 ? (double)(off - reused) * 1000.0 / ms : 0.0);
        }
        const double pp_ms = now_ms() - t0;
        if (failed) {
            say("ERR %s\n", err.c_str());
            eng.truncate(0);
            history.clear();
            continue;
        }
        if (cut) {
            say("DONE 0 %zu %.2f 0.00 stopped 0 0 %zu\n", ids.size(), pp_ms, reused);
            continue;
        }
        if (max_new == 0) {
            say("DONE 0 %zu %.2f 0.00 length 0 0 %zu\n", ids.size(), pp_ms, reused);
            continue;
        }

        std::mt19937_64 rng(seed);
        long long made = 0;
        const char* finish = "length";
        const double t1 = now_ms();
        const bool greedy = sp.temperature <= 0.0f || sp.top_k == 1;
        long long d_acc = 0, d_made = 0;
        if (drafter != nullptr && greedy) {
            // drafting rounds: the anchor is chosen but not evaluated; a round evaluates it with the drafts and
            // returns the tokens the target picks after it, the last of them the next anchor
            const MgDraftStats st0 = drafter->stats();
            int32_t anchor = (int32_t)mg_sample(eng.logits().data(), cfg.n_vocab, sp, rng, work);
            std::vector<int32_t> out;
            bool done = false;
            say("T %d\n", anchor);
            ++made;
            if (is_stop_id(anchor)) {
                finish = "stop";
                done = true;
            } else if (made >= max_new) {
                done = true;
            }
            while (!done) {
                if (stopped()) {
                    finish = "stopped";
                    break;
                }
                const int64_t p0 = eng.n_past();
                if (p0 + 17 >= (int64_t)eng.n_ctx()) break;  // no room for a round's rows
                out.clear();
                if (!drafter->round(anchor, out, err)) {
                    failed = true;
                    break;
                }
                history.push_back(anchor);
                // emit in order; a stop or the length limit inside the round leaves the target holding tokens that
                // were not sent: it is cut back to the anchor and the tokens before the last one sent
                size_t j = 0;
                for (; j < out.size(); ++j) {
                    say("T %d\n", out[j]);
                    ++made;
                    if (is_stop_id(out[j])) {
                        finish = "stop";
                        done = true;
                        break;
                    }
                    if (made >= max_new) {
                        done = true;
                        break;
                    }
                }
                const size_t sent = std::min(j + 1, out.size());
                // the target holds the anchor and out[0 .. out.size() - 2]; keep the anchor and out[0 .. sent - 2]
                if (sent < out.size()) eng.truncate(p0 + (int64_t)sent);
                history.insert(history.end(), out.begin(), out.begin() + (long)(sent - 1));
                anchor = out[sent - 1];
            }
            const MgDraftStats& st1 = drafter->stats();
            d_acc = st1.accepted - st0.accepted;
            d_made = st1.drafted - st0.drafted;
        } else for (;;) {
            if (stopped()) {
                finish = "stopped";
                break;
            }
            const int32_t id = (int32_t)mg_sample(eng.logits().data(), cfg.n_vocab, sp, rng, work);
            say("T %d\n", id);
            ++made;
            if (is_stop_id(id)) {
                finish = "stop";
                break;
            }
            if (made >= max_new || eng.n_past() >= eng.n_ctx()) break;
            if (!eng.eval(&id, 1, 1, err)) {
                failed = true;
                break;
            }
            history.push_back(id);
        }
        if (failed) {
            say("ERR %s\n", err.c_str());
            eng.truncate(0);
            history.clear();
            continue;
        }
        say("DONE %lld %zu %.2f %.2f %s %lld %lld %zu\n", made, ids.size(), pp_ms, now_ms() - t1, finish, d_acc, d_made, reused);
    }

    if (reader.joinable()) {
        // The reader may sit in getline with no more input coming (QUIT after a broken pipe): do not wait for it.
        if (sq.quit.load() || std::cin.eof()) reader.join();
        else reader.detach();
    }
    return 0;
}

}  // namespace strata::muse_glimmer
