// mg_sampling.hpp - next-token choice from one row of logits, on the host.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

namespace strata::muse_glimmer {

struct MgSampling {
    float temperature = 0.0f;  ///< 0 or less: greedy
    float top_p = 1.0f;
    float min_p = 0.0f;        ///< drop tokens whose probability is below min_p times the best one's
    int top_k = 0;             ///< 0: off
};

inline int mg_argmax(const float* logits, int n) {
    return (int)(std::max_element(logits, logits + n) - logits);
}

/// Sample one token. Filters apply in the order top_k, min_p, top_p; the survivors are renormalised.
inline int mg_sample(const float* logits, int n, const MgSampling& sp, std::mt19937_64& rng,
                     std::vector<std::pair<float, int>>& work) {
    if (sp.temperature <= 0.0f) return mg_argmax(logits, n);
    const float inv_t = 1.0f / sp.temperature;
    float mx = logits[0];
    for (int i = 1; i < n; ++i) mx = std::max(mx, logits[i]);
    // A token below this can never be picked by any filter combination that keeps the best one, and with no
    // filter it carries less than e^-30 of the mass: skipping it keeps the candidate list short.
    const float floor_p = sp.min_p > 0.0f ? sp.min_p : 9.3e-14f;
    const float cut = mx + std::log(floor_p) * sp.temperature;
    work.clear();
    for (int i = 0; i < n; ++i) {
        if (logits[i] >= cut) work.emplace_back(std::exp((logits[i] - mx) * inv_t), i);
    }
    const auto better = [](const std::pair<float, int>& a, const std::pair<float, int>& b) {
        return a.first > b.first || (a.first == b.first && a.second < b.second);
    };
    if (sp.top_k > 0 && sp.top_k < (int)work.size()) {
        std::nth_element(work.begin(), work.begin() + sp.top_k, work.end(), better);
        work.resize((size_t)sp.top_k);
    }
    if (sp.top_p < 1.0f) {
        double total = 0.0;
        for (const auto& w : work) total += w.first;
        const double want = (double)sp.top_p * total;
        // Smallest set of the best tokens whose mass reaches top_p, found by selection instead of a full sort:
        // each round halves the range that still holds the boundary, so the work is linear in the candidates.
        size_t lo = 0, hi = work.size();
        double acc = 0.0;
        while (hi - lo > 1) {
            const size_t mid = lo + (hi - lo) / 2;
            std::nth_element(work.begin() + (long)lo, work.begin() + (long)mid, work.begin() + (long)hi, better);
            double m = 0.0;
            for (size_t i = lo; i < mid; ++i) m += work[i].first;
            if (acc + m >= want) {
                hi = mid;
            } else {
                acc += m;
                lo = mid;
            }
        }
        const size_t keep = lo + 1;
        work.resize(keep);
    }
    double total = 0.0;
    for (const auto& w : work) total += w.first;
    const double r = std::uniform_real_distribution<double>(0.0, 1.0)(rng) * total;
    double run = 0.0;
    for (const auto& w : work) {
        run += w.first;
        if (r < run) return w.second;
    }
    return work.back().second;
}

}  // namespace strata::muse_glimmer
