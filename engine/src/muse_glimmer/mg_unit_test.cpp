// mg_unit_test.cpp - Muse-Glimmer unit tests that need no model file.
//
//   sampler: top_p by selection keeps exactly the nucleus a full sort gives; greedy, top_k and min_p pick only
//            the tokens they may.
#include "mg_sampling.hpp"
#include <cstdio>
#include <set>
using namespace strata::muse_glimmer;
static int test_sampler() {
    std::mt19937_64 g(3);
    int bad = 0, cases = 0;
    for (int n : {1, 2, 3, 17, 1000, 50000}) for (float scale : {0.1f, 2.0f, 8.0f}) for (float tp : {0.01f, 0.5f, 0.9f, 0.999f}) for (float t : {0.3f, 1.0f}) {
        std::vector<float> lg((size_t)n); for (auto& v : lg) v = std::normal_distribution<float>(0, scale)(g);
        // reference nucleus
        std::vector<std::pair<double, int>> ref; float mx = *std::max_element(lg.begin(), lg.end());
        for (int i = 0; i < n; ++i) if (lg[i] >= mx + std::log(9.3e-14f) * t) ref.emplace_back((double)std::exp((lg[i] - mx) / t), i);
        std::sort(ref.begin(), ref.end(), [](auto& a, auto& b) { return a.first > b.first || (a.first == b.first && a.second < b.second); });
        double tot = 0; for (auto& r : ref) tot += r.first; double run = 0; std::set<int> nucleus;
        for (auto& r : ref) { nucleus.insert(r.second); run += r.first; if (run >= (double)tp * tot) break; }
        // every draw must land in the nucleus, and with enough draws small nuclei are covered
        MgSampling sp; sp.temperature = t; sp.top_p = tp; std::vector<std::pair<float, int>> work; std::set<int> seen;
        std::mt19937_64 rng(11);
        for (int d = 0; d < 400; ++d) { int id = mg_sample(lg.data(), n, sp, rng, work); seen.insert(id); if (!nucleus.count(id)) { ++bad; break; } }
        if (nucleus.size() <= 3 && seen.size() != nucleus.size() && tp > 0.4f) ++bad;
        ++cases;
    }
    // greedy and top_k
    std::vector<float> lg = {0.1f, 3.0f, 2.9f, -1.0f}; std::vector<std::pair<float, int>> work; std::mt19937_64 rng(1);
    MgSampling sp; if (mg_sample(lg.data(), 4, sp, rng, work) != 1) ++bad;
    sp.temperature = 5.0f; sp.top_k = 2; for (int d = 0; d < 200; ++d) { int id = mg_sample(lg.data(), 4, sp, rng, work); if (id != 1 && id != 2) ++bad; }
    sp.top_k = 0; sp.min_p = 0.9f; for (int d = 0; d < 200; ++d) { int id = mg_sample(lg.data(), 4, sp, rng, work); if (id != 1 && id != 2) ++bad; }
    std::printf("sampler: %d cases, %d failures\n", cases, bad);
    return bad;
}

int main() {
    int bad = 0;
    bad += test_sampler();
    std::printf(bad == 0 ? "mg_unit_test: all passed\n" : "mg_unit_test: FAILED\n");
    return bad != 0;
}
