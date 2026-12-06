// Batched-vs-sequential decode equivalence and speed check.
// Runs K decode steps per sequence twice: once one sequence at a time (StepRunner per slot, the
// sequential reference) and once with every slot decoded in a single batched forward (the
// BatchStepRunner), with the row->slot mapping permuted every step. Reports the first token
// mismatch (if any) and the per-step timings of both paths.

#include "kernels/head/head.h"
#include "model/batch_step.h"
#include "model/runtime.h"
#include "model/step_graph.h"

#include <spdlog/sinks/stdout_color_sinks.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace qwengine;
using namespace qwengine::model;
namespace k = qwengine::kernels;

// Deterministic prompt: 64-bit LCG (Knuth MMIX constants) seeded with slot + 1; ids in [1000, 60000).
std::vector<int32_t> deterministic_prompt(int32_t slot, int32_t length) {
    uint64_t state = uint64_t(slot) + 1;
    std::vector<int32_t> tokens(static_cast<int32_t>(length));
    for (int32_t j = 0; j < length; ++j) {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        tokens[std::size_t(j)] = 1000 + static_cast<int32_t>((state >> 17) % 59001);
    }
    return tokens;
}

k::SamplingConfig make_config(int32_t slot, bool sampled) {
    k::SamplingConfig cfg;
    if (sampled) {
        cfg.temperature       = 0.7f;
        cfg.top_p             = 0.9f;
        cfg.top_k             = 20;
        cfg.seed              = 1000 + uint64_t(slot);
        if (slot == 2) cfg.frequency_penalty = 0.3f;
    } else {
        cfg.temperature = 0.0f;  // greedy
        if (slot == 1) cfg.presence_penalty = 0.5f;
    }
    // StepRunner::set_sampling replaces token_counts with its own device counts (and zeroes them),
    // so nothing is needed here.
    cfg.token_counts = nullptr;
    return cfg;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        auto sink = std::make_shared<spdlog::sinks::stderr_color_sink_mt>();
        spdlog::set_default_logger(std::make_shared<spdlog::logger>("batch_check", std::move(sink)));

        // ---- Arguments ----
        std::string model_dir;
        std::string dflash_dir;
        int32_t slots_n = 4;
        int32_t steps_k = 64;
        int32_t ctx_c   = 16384;
        int32_t chunk_p = 2048;
        bool sampled    = false;
        bool use_graphs = true;
        for (int i = 1; i < argc; ++i) {
            std::string_view a = argv[i];
            if (a == "--model-dir" && i + 1 < argc) model_dir = argv[++i];
            else if (a == "--dflash-dir" && i + 1 < argc) dflash_dir = argv[++i];
            else if (a == "--slots" && i + 1 < argc) slots_n = std::stoi(argv[++i]);
            else if (a == "--steps" && i + 1 < argc) steps_k = std::stoi(argv[++i]);
            else if (a == "--ctx" && i + 1 < argc) ctx_c = std::stoi(argv[++i]);
            else if (a == "--prefill-chunk" && i + 1 < argc) chunk_p = std::stoi(argv[++i]);
            else if (a == "--sampled") sampled = true;
            else if (a == "--no-graphs") use_graphs = false;
            else throw std::invalid_argument("unknown arg: " + std::string(a));
        }
        if (model_dir.empty()) throw std::invalid_argument("--model-dir is required");
        if (slots_n < 2 || slots_n > 8) throw std::invalid_argument("--slots must be in [2, 8]");
        if (slots_n > dims::kMaxGraphWidth) throw std::invalid_argument("--slots exceeds kMaxGraphWidth");
        if (steps_k < 1) throw std::invalid_argument("--steps must be >= 1");

        // Prompts: length cycles through {150, 2600, 700, 4200, 1200, 3100, 300, 5000}; the long
        // ones (> 2051) exercise the sparse indexer path.
        const std::array<int32_t, 8> length_cycle{150, 2600, 700, 4200, 1200, 3100, 300, 5000};
        std::vector<int32_t> lengths(static_cast<int32_t>(slots_n));
        int32_t max_len = 0;
        for (int32_t i = 0; i < slots_n; ++i) {
            lengths[std::size_t(i)] = length_cycle[std::size_t(i) % length_cycle.size()];
            max_len = std::max(max_len, lengths[std::size_t(i)]);
        }
        if (ctx_c < max_len + steps_k + 8) {
            throw std::invalid_argument(
                "--ctx must be >= max prompt length (" + std::to_string(max_len) + ") + steps + 8");
        }

        std::vector<std::vector<int32_t>> prompts(static_cast<int32_t>(slots_n));
        for (int32_t i = 0; i < slots_n; ++i) {
            prompts[std::size_t(i)] = deterministic_prompt(i, lengths[std::size_t(i)]);
        }

        // ---- Runtime, runners ----
        RuntimeOptions opt;
        opt.model_dir      = model_dir;
        opt.max_context    = ctx_c;
        opt.prefill_chunk  = chunk_p;
        opt.mtp            = false;
        opt.slots          = slots_n;
        if (!dflash_dir.empty()) opt.dflash_dir = dflash_dir;

        spdlog::info("loading model from {} (slots={}, ctx={}, chunk={})", model_dir, slots_n, ctx_c,
                     chunk_p);
        ModelRuntime rt(opt);
        const bool dflash = rt.has_dflash();
        spdlog::info("DFlash2 {} (graphs={})", dflash ? "enabled" : "disabled",
                     use_graphs ? "on" : "off");

        // One StepRunner per slot; a runner binds to the slot active at construction.
        std::vector<std::unique_ptr<StepRunner>> runners;
        runners.reserve(std::size_t(slots_n));
        for (int32_t i = 0; i < slots_n; ++i) {
            rt.select_slot(i);
            runners.push_back(
                std::make_unique<StepRunner>(rt, use_graphs, /*mtp=*/false, /*logit_diagnostics=*/false,
                                             dflash));
        }
        BatchStepRunner batch(rt, use_graphs, dflash);

        const int32_t warmup = std::min(4, steps_k - 1);  // steps after the first `warmup` are timed

        // ---- Phase A: sequential reference (one sequence at a time) ----
        std::vector<std::vector<int32_t>> seq_tokens(static_cast<int32_t>(slots_n));
        double seq_seconds = 0.0;
        int32_t seq_measured = 0;
        for (int32_t i = 0; i < slots_n; ++i) {
            rt.select_slot(i);
            rt.reset_sequence();
            runners[std::size_t(i)]->set_sampling(make_config(i, sampled));
            rt.prefill(prompts[std::size_t(i)]);
            std::vector<int32_t>& toks = seq_tokens[std::size_t(i)];
            auto r = runners[std::size_t(i)]->first_token(lengths[std::size_t(i)]);
            int32_t anchor = r.licensed[0];
            toks.push_back(anchor);
            for (int32_t s = 0; s < steps_k; ++s) {
                r = runners[std::size_t(i)]->step(anchor, {});
                if (r.count != 1) throw std::logic_error("expected exactly 1 licensed token without drafts");
                toks.push_back(r.licensed[0]);
                anchor = r.licensed[r.count - 1];
                if (s >= warmup) {
                    seq_seconds += r.seconds;
                    ++seq_measured;
                }
            }
            spdlog::info("phase A: slot {} done ({} tokens)", i, toks.size());
        }

        // ---- Phase B: batched decode ----
        std::vector<std::vector<int32_t>> batch_tokens(static_cast<int32_t>(slots_n));
        for (int32_t i = 0; i < slots_n; ++i) {
            rt.select_slot(i);
            rt.reset_sequence();
            runners[std::size_t(i)]->set_sampling(make_config(i, sampled));
            rt.prefill(prompts[std::size_t(i)]);
            auto r = runners[std::size_t(i)]->first_token(lengths[std::size_t(i)]);
            batch_tokens[std::size_t(i)].push_back(r.licensed[0]);
        }
        batch.warmup_graphs();

        std::vector<int32_t> anchors(static_cast<int32_t>(slots_n));
        for (int32_t i = 0; i < slots_n; ++i) {
            anchors[std::size_t(i)] = batch_tokens[std::size_t(i)].back();
        }
        double batch_seconds = 0.0;
        int32_t batch_measured = 0;
        for (int32_t s = 0; s < steps_k; ++s) {
            // Vary the row -> slot mapping: reversed on odd steps, rotated on every 3rd step.
            std::vector<int32_t> order(static_cast<int32_t>(slots_n));
            std::iota(order.begin(), order.end(), 0);
            if (s % 2 == 1) std::reverse(order.begin(), order.end());
            if (s % 3 == 0) std::rotate(order.begin(), order.begin() + 1, order.end());

            std::vector<BatchRow> rows;
            rows.reserve(std::size_t(slots_n));
            for (int32_t r_i = 0; r_i < slots_n; ++r_i) {
                const int32_t slot = order[std::size_t(r_i)];
                rows.push_back(BatchRow{slot, anchors[std::size_t(slot)],
                                        runners[std::size_t(slot)]->config_device()});
            }
            double secs = 0.0;
            auto out = batch.step(rows, &secs);
            for (int32_t r_i = 0; r_i < slots_n; ++r_i) {
                const int32_t slot = order[std::size_t(r_i)];
                batch_tokens[std::size_t(slot)].push_back(out[std::size_t(r_i)]);
                anchors[std::size_t(slot)] = out[std::size_t(r_i)];
            }
            if (s >= warmup) {
                batch_seconds += secs;
                ++batch_measured;
            }
        }
        for (int32_t i = 0; i < slots_n; ++i) runners[std::size_t(i)]->forget_drafts();

        // ---- Report ----
        bool all_match = true;
        std::cout << std::fixed << std::setprecision(2);
        for (int32_t i = 0; i < slots_n; ++i) {
            const auto& a = seq_tokens[std::size_t(i)];
            const auto& b = batch_tokens[std::size_t(i)];
            int mismatch_step = -1;
            size_t cmp = std::min(a.size(), b.size());
            for (size_t j = 0; j < cmp; ++j) {
                if (a[j] != b[j]) { mismatch_step = static_cast<int>(j); break; }
            }
            if (mismatch_step < 0 && a.size() != b.size()) mismatch_step = -2;  // length mismatch
            if (mismatch_step < 0) {
                std::cout << "slot " << i << " (len " << lengths[std::size_t(i)] << "): match\n";
            } else {
                all_match = false;
                if (mismatch_step == -2) {
                    std::cout << "slot " << i << " (len " << lengths[std::size_t(i)]
                              << "): MISMATCH (length: seq=" << a.size() << " batch=" << b.size() << ")\n";
                } else {
                    std::cout << "slot " << i << " (len " << lengths[std::size_t(i)] << "): MISMATCH at step "
                              << mismatch_step << " (seq=" << a[std::size_t(mismatch_step)] << " batch="
                              << b[std::size_t(mismatch_step)] << ")\n";
                }
            }
            auto first12 = [](const std::vector<int32_t>& v) {
                std::string s;
                for (size_t j = 0; j < std::min<size_t>(12, v.size()); ++j) {
                    if (j) s += " ";
                    s += std::to_string(v[j]);
                }
                return s;
            };
            std::cout << "  seq:   " << first12(a) << "\n  batch: " << first12(b) << "\n";
        }

        if (seq_measured > 0 && batch_measured > 0) {
            const double seq_us_per_step_seq = seq_seconds / seq_measured * 1e6;
            const double seq_tok_per_s       = 1e6 / seq_us_per_step_seq;
            const double batch_us_per_step   = batch_seconds / batch_measured * 1e6;
            const double batch_tok_agg       = slots_n * 1e6 / batch_us_per_step;
            const double batch_tok_per_seq   = batch_tok_agg / slots_n;
            std::cout << "sequential: " << seq_us_per_step_seq << " us/step/sequence -> " << seq_tok_per_s
                      << " tok/s per sequence\n";
            std::cout << "batched (B=" << slots_n << "): " << batch_us_per_step
                      << " us/step -> " << batch_tok_agg << " tok/s aggregate (" << batch_tok_per_seq
                      << " tok/s per sequence)\n";
            std::cout << "speedup vs time-sliced: " << (batch_tok_agg / seq_tok_per_s) << " x\n";
        } else {
            std::cout << "not enough steps to time (increase --steps)\n";
        }

        std::cout << (all_match ? "RESULT: all sequences match" : "RESULT: MISMATCHES found") << "\n";
        return all_match ? 0 : 1;
    } catch (const std::exception& e) {
        spdlog::error("batch check failed: {}", e.what());
        std::cerr << "batch check failed: " << e.what() << "\n";
        return 1;
    }
}