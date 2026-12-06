// Host unit tests for Qwen4 frontend (chat template, tokenizer, reasoning/tool-call output
// session), speculation controller widths, and CLI option parsing.
#include "engine/scheduler.h"
#include "engine/speculation.h"
#include "qwengine/types.h"
#include "serve/cli_common.h"
#include "text/frontend.h"
#include "text/output_session.h"

#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace qwengine;

void require(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << "\n";
        std::exit(1);
    }
}

void test_reasoning_effort_and_cli() {
    require(parse_reasoning_effort("xhigh") == ReasoningEffort::XHigh, "parse xhigh");
    require(parse_reasoning_effort("high") == ReasoningEffort::High, "parse high");
    require(parse_reasoning_effort("low") == ReasoningEffort::Low, "parse low");
    require(parse_reasoning_effort("off") == ReasoningEffort::None, "parse off");
    require(parse_reasoning_effort("none") == ReasoningEffort::None, "parse none");
    require(reasoning_effort_name(ReasoningEffort::None) == "off", "name off");

    EngineOptions opts;
    const char* argv[] = {"--model-dir", "/tmp/fake", "--prefill-chunk", "512", "--ctx", "8192"};
    int i = 0;
    while (i < 6) {
        std::string_view arg = argv[i++];
        auto val = [&](const char*) { return argv[i++]; };
        require(serve::parse_engine_flag(arg, val, opts), "parse_engine_flag");
    }
    serve::validate_engine_options(opts);
    require(opts.model_dir == "/tmp/fake" && opts.prefill_chunk == 512 && opts.max_context == 8192,
            "parsed EngineOptions");
    std::cout << "  reasoning_effort & cli_common ok\n";
}

void test_speculation_controller() {
    static_assert(engine::SpeculationController::kMaxWidth == 8);
    static_assert(engine::SpeculationController::kMaxLookupDrafts == 7);
    engine::SpeculationController ctrl(engine::SpeculationMode::Auto);
    ctrl.record_step(1, 0.0040, 0.0);
    ctrl.record_step(4, 0.0045, 0.0);
    auto d = ctrl.decide(3, 7, 0.2f);
    require(d.width() >= 1 && d.width() <= 8, "speculation width within 1..8");
    require(d.source == engine::SpecSource::Mtp, "expected MTP when lookup prob is low");
    std::cout << "  speculation_controller ok\n";
}

void test_scheduler() {
    using engine::SlotCandidate;
    // Slot sequences: `a` and `b` share a 2-token "template" prefix with every prompt below.
    const std::int32_t a[]    = {1, 2, 3, 4, 5, 6, 7, 8};
    const std::int32_t b[]    = {1, 2, 9, 9, 9, 9};
    const std::int32_t snap_a[] = {3, 6};  // snapshots at positions 3 and 6
    const std::int32_t snap_b[] = {5};

    // Most reusable snapshot tokens wins, even against a less recently used slot.
    {
        const SlotCandidate cands[] = {
            {0, {a, 8}, {snap_a, 2}, 100},
            {1, {b, 6}, {snap_b, 1}, 5},
        };
        const std::int32_t prompt[] = {1, 2, 3, 4, 5, 6, 7, 8, 9};
        require(engine::reusable_tokens(cands[0], prompt) == 6, "reuse = largest snapshot < lcp");
        require(engine::reusable_tokens(cands[1], prompt) == 0, "2-token prefix reuses nothing");
        require(engine::pick_slot(cands, prompt, true) == 0, "most reusable wins");
    }
    // The snapshot must sit strictly below the common prefix and the prompt end.
    {
        const SlotCandidate cand{0, {a, 8}, {snap_a, 2}, 0};
        const std::int32_t short_prompt[] = {1, 2, 3, 4, 5, 6};  // lcp 6, prompt_len 6 -> p <= 5
        require(engine::reusable_tokens(cand, short_prompt) == 3, "p <= min(lcp, len) - 1");
    }
    // Regression: a short prompt that only shares the template prefix must not take the slot
    // holding a long cached prompt when a fresh slot is available (it would discard the cache).
    {
        const SlotCandidate cands[] = {
            {0, {a, 8}, {snap_a, 2}, 1},  // long cached prompt, least recently used
            {1, {}, {}, 2},               // empty slot
        };
        const std::int32_t prompt[] = {1, 2, 42};
        // Neither reuses anything, so LRU decides; slot 0 is LRU here. With equal reuse the cache
        // holder is only chosen by recency, never by a template-length prefix match.
        require(engine::pick_slot(cands, prompt, true) == 0, "no reuse -> LRU");
        const SlotCandidate fresher[] = {
            {0, {a, 8}, {snap_a, 2}, 9},
            {1, {}, {}, 2},
        };
        require(engine::pick_slot(fresher, prompt, true) == 1,
                "template-only prefix does not steal the cached slot");
    }
    // No reuse anywhere: smallest last_used; ties go to the lowest index.
    {
        const SlotCandidate cands[] = {
            {0, {a, 8}, {snap_a, 2}, 7},
            {1, {b, 6}, {snap_b, 1}, 5},
            {2, {}, {}, 3},
        };
        const std::int32_t prompt[] = {5, 6};
        require(engine::pick_slot(cands, prompt, true) == 2, "least recently used wins");
    }
    {
        const SlotCandidate cands[] = {
            {1, {b, 6}, {}, 3},
            {0, {a, 8}, {}, 3},
        };
        const std::int32_t prompt[] = {5, 6};
        require(engine::pick_slot(cands, prompt, true) == 0, "LRU tie -> lowest index");
    }
    // allow_prefix_reuse=false ignores snapshots entirely (pure LRU).
    {
        const SlotCandidate cands[] = {
            {0, {a, 8}, {snap_a, 2}, 100},
            {1, {b, 6}, {snap_b, 1}, 5},
        };
        const std::int32_t prompt[] = {1, 2, 3, 4, 5, 6, 7, 8, 9};
        require(engine::pick_slot(cands, prompt, false) == 1, "no prefix reuse -> LRU");
    }
    // Empty idle span -> nullopt.
    {
        const std::int32_t prompt[] = {1};
        require(!engine::pick_slot({}, prompt, true).has_value(), "empty idle -> nullopt");
    }
    // FairTurnLock: no waiters after a lone acquire; 4 threads x 1000 increments -> 4000.
    {
        engine::FairTurnLock lock;
        lock.acquire();
        require(!lock.has_waiters(), "lone acquire has no waiters");
        lock.release();
        int counter = 0;
        std::thread workers[4];
        for (std::thread& t : workers) {
            t = std::thread([&lock, &counter] {
                for (int i = 0; i < 1000; ++i) {
                    lock.acquire();
                    ++counter;
                    lock.release();
                }
            });
        }
        for (std::thread& t : workers) t.join();
        require(counter == 4000, "FairTurnLock mutual exclusion");
    }
    // CLI: --parallel splits --ctx across slots.
    {
        EngineOptions opts;
        const char* argv[] = {"--model-dir", "/tmp/fake", "--parallel", "4", "--ctx", "65536"};
        int i = 0;
        while (i < 6) {
            std::string_view arg = argv[i++];
            auto val = [&](const char*) { return argv[i++]; };
            require(serve::parse_engine_flag(arg, val, opts), "parse --parallel");
        }
        serve::validate_engine_options(opts);
        require(opts.parallel == 4 && slot_context(opts) == 16384, "parallel 4 x ctx 65536");
        require(opts.batch_min == -1, "batch-min defaults to auto");
    }
    // CLI: --batch-min must be 0 (off) or 2..8; the default stays -1 (auto).
    {
        for (const char* text : {"0", "2", "8"}) {
            EngineOptions opts;
            opts.model_dir = "/tmp/fake";
            std::string flag = "--batch-min";
            auto val = [&](const char*) { return text; };
            require(serve::parse_engine_flag(flag, val, opts), "parse --batch-min");
            serve::validate_engine_options(opts);
            require(opts.batch_min == std::atoi(text), ("--batch-min " + std::string(text)).c_str());
        }
        for (const char* text : {"1", "9", "-2"}) {
            EngineOptions opts;
            std::string flag = "--batch-min";
            auto val = [&](const char*) { return text; };
            bool threw = false;
            try { serve::parse_engine_flag(flag, val, opts); } catch (const std::invalid_argument&) {
                threw = true;
            }
            require(threw, ("--batch-min " + std::string(text) + " must be rejected").c_str());
        }
        EngineOptions bad;
        bad.model_dir = "/tmp/fake";
        bad.batch_min = 3;
        bool threw = false;
        try { serve::validate_engine_options(bad); } catch (const std::invalid_argument&) {
            threw = true;
        }
        require(!threw, "batch-min 3 validates");
        bad.batch_min = 1;
        threw         = false;
        try { serve::validate_engine_options(bad); } catch (const std::invalid_argument&) {
            threw = true;
        }
        require(threw, "batch-min 1 must fail validation");
    }
    {
        EngineOptions opts;
        opts.model_dir = "/tmp/fake";
        opts.parallel  = 4;
        opts.max_context = 8192;
        bool threw = false;
        try { serve::validate_engine_options(opts); } catch (const std::invalid_argument&) { threw = true; }
        require(threw, "ctx too small per slot must fail validation");
    }
    {
        EngineOptions opts;
        opts.model_dir = "/tmp/fake";
        opts.parallel  = 17;
        bool threw = false;
        try { serve::validate_engine_options(opts); } catch (const std::invalid_argument&) { threw = true; }
        require(threw, "parallel 17 must fail validation");
    }
    std::cout << "  scheduler ok\n";
}

void test_qwen4_frontend_if_present() {
    const std::filesystem::path tok_dir = "/mnt/data/qwen4/nvfp4/tokenizer-compat";
    if (!std::filesystem::exists(tok_dir / "tokenizer.json")) {
        std::cout << "  qwen4 frontend skipped (model dir not present)\n";
        return;
    }
    auto fe = text::Frontend::load(tok_dir, text::FrontendOptions{{}, 8192});

    // 1. Default (high) reasoning starts in reasoning.
    PromptInput in_high;
    in_high.messages.push_back({ChatRole::User, "Hello!"});
    auto p_high = fe.prepare(in_high);
    require(p_high.starts_in_reasoning, "default reasoning_effort=high should start in reasoning");
    require(p_high.rendered.find("Reasoning effort is set to high.") != std::string::npos,
            "default system prompt should state effort=high");

    // 2. reasoning_effort=off disables thinking.
    PromptInput in_off;
    in_off.messages.push_back({ChatRole::User, "Hello!"});
    in_off.options.reasoning_effort = ReasoningEffort::None;
    auto p_off = fe.prepare(in_off);
    require(!p_off.starts_in_reasoning, "effort=off should not start in reasoning");
    require(p_off.rendered.find("Reasoning effort is set to off.") != std::string::npos,
            "effort=off system prompt mismatch");

    // 3. OutputSession splits </think> and parses <tool_call> even though both are special=true.
    PromptInput in_tool;
    in_tool.messages.push_back({ChatRole::User, "What is the weather in NYC?"});
    in_tool.options.tool_jsons.push_back(
        R"({"type":"function","function":{"name":"get_weather","description":"Get weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}})");
    auto p_tool = fe.prepare(in_tool);
    require(p_tool.starts_in_reasoning, "tool prompt starts in reasoning");

    auto sess = fe.make_output_session(p_tool, StopPolicy{}, OutputOptions{}, ThinkingControlOptions{});
    const std::string sim =
        "Let me check.</think><tool_call>\n<function=get_weather>\n<parameter=city>\nNYC\n</parameter>\n</function>\n</tool_call><|im_end|>";
    auto ids = fe.tokenize_text(sim);
    std::string reasoning, content;
    for (TokenId id : ids) {
        auto dec = sess.preview_model(std::span<const TokenId>(&id, 1), 64, FinishReason::OutputLimit);
        for (const auto& delta : sess.commit_preview()) {
            (delta.channel == OutputChannel::Reasoning ? reasoning : content) += delta.text;
        }
        if (dec.finished()) break;
    }
    auto calls = sess.take_tool_calls();
    require(reasoning == "Let me check.", "reasoning channel mismatch");
    require(calls.size() == 1 && calls[0].name == "get_weather", "tool call parse failed");
    require(calls[0].arguments_json.find("NYC") != std::string::npos, "tool call args mismatch");

    // 4. Explicit temperature=0 clears default non-thinking presence_penalty unless explicitly set.
    {
        SamplingOverrides ov_def{};
        auto r_def = fe.resolve_sampling(ov_def, /*thinking=*/false, 1);
        require(r_def.temperature == 0.7F && r_def.presence_penalty == 1.5F,
                "default non-thinking preset mismatch");
        SamplingOverrides ov_g{};
        ov_g.temperature = 0.0F;
        auto r_g = fe.resolve_sampling(ov_g, /*thinking=*/false, 1);
        require(r_g.temperature == 0.0F && r_g.presence_penalty == 0.0F,
                "explicit temperature=0 should not inherit default presence_penalty");
        SamplingOverrides ov_gp{};
        ov_gp.temperature      = 0.0F;
        ov_gp.presence_penalty = 1.5F;
        auto r_gp = fe.resolve_sampling(ov_gp, /*thinking=*/false, 1);
        require(r_gp.temperature == 0.0F && r_gp.presence_penalty == 1.5F,
                "explicit presence_penalty with temperature=0 must be respected");
    }
    std::cout << "  qwen4 frontend + reasoning + tool-call parsing ok\n";
}

}  // namespace

int main() {
    std::cout << "[test_text_and_spec]\n";
    test_reasoning_effort_and_cli();
    test_speculation_controller();
    test_scheduler();
    test_qwen4_frontend_if_present();
    std::cout << "PASS\n";
    return 0;
}
