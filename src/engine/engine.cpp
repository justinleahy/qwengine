// qwengine::Engine: public API over ModelRuntime + StepRunner + text::Frontend.
//
// Threading: one owner thread constructs and owns the runtime; one worker thread per sequence
// slot (EngineOptions::parallel). A FIFO turn lock serializes all runtime use and is handed over
// after each decode step and between prompt chunks whenever another slot is waiting. submit()
// enqueues into a FIFO (max_pending_requests waiting, up to parallel active); dispatching picks an
// idle slot by longest prefix reuse, then LRU. GenerationHandle::wait() pumps the request's events
// (start, progress, timing, deltas) to the caller's OutputSink on the caller thread. Cancellation
// (handle destruction, CancellationView, sink failure) is honoured between prefill chunks and decode
// steps. Prompt rendering/tokenization runs on the caller thread (the frontend is immutable).
#include "qwengine/engine.h"

#include "core/model_dims.h"
#include "engine/scheduler.h"
#include "engine/session.h"
#include "engine/speculation.h"
#include "model/batch_step.h"
#include "model/runtime.h"
#include "model/step_graph.h"
#include "text/frontend.h"
#include "text/output_session.h"
#include "text/prompt_lookup.h"

#include <cuda_runtime.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <deque>
#include <exception>
#include <filesystem>
#include <future>
#include <limits>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <utility>

namespace qwengine {
namespace {

using Clock = std::chrono::steady_clock;

double seconds_between(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double>(b - a).count();
}

std::uint64_t ns_between(Clock::time_point a, Clock::time_point b) {
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(b - a).count());
}

constexpr int kMaxLookupDrafts  = engine::SpeculationController::kMaxLookupDrafts;
constexpr int kMaxPositionStats = kMaxLookupDrafts;

struct Event {
    enum class Kind : std::uint8_t { Start, Progress, Timing, Delta } kind = Kind::Delta;
    GenerationStart start;
    PromptProgress progress;
    GenerationTimingObservation timing;
    OutputDelta delta;
};

// Thrown from the prefill hook to abort a cancelled prompt at a chunk boundary.
struct PrefillCancelled {
    std::int32_t position = 0;
};

engine::SpeculationMode to_mode(SpeculativeBackend backend) {
    switch (backend) {
    case SpeculativeBackend::None:
        return engine::SpeculationMode::None;
    case SpeculativeBackend::Mtp:
        return engine::SpeculationMode::Mtp;
    case SpeculativeBackend::DFlash:
        return engine::SpeculationMode::DFlash;
    case SpeculativeBackend::Lookup:
        return engine::SpeculationMode::Lookup;
    case SpeculativeBackend::Auto:
        return engine::SpeculationMode::Auto;
    }
    return engine::SpeculationMode::Auto;
}

std::filesystem::path resolve_tokenizer_dir(const std::filesystem::path& model_dir) {
    if (std::filesystem::exists(model_dir / "tokenizer-compat" / "tokenizer.json")) {
        return model_dir / "tokenizer-compat";
    }
    if (std::filesystem::exists(model_dir / "tokenizer" / "tokenizer.json")) {
        return model_dir / "tokenizer";
    }
    return model_dir;
}

}  // namespace

// ---------------------------------------------------------------------------------------------
// Request state shared by the engine thread and the handle.

struct RequestState {
    text::PreparedText prompt;
    PromptSummary summary;
    PromptPreparationStats preparation;
    RequestOptions options;
    ResolvedSamplingParameters sampling;
    OutputConsumerMode mode = OutputConsumerMode::Aggregate;
    GenerationObservationOptions observation;
    Clock::time_point submitted;
    Clock::time_point deadline = Clock::time_point::max();
    std::atomic<bool> cancelled{false};

    std::mutex mu;
    std::condition_variable cv;
    std::deque<Event> events;
    bool done = false;
    GenerationResult result;
    std::exception_ptr error;

    [[nodiscard]] bool streaming() const noexcept { return mode == OutputConsumerMode::Streaming; }

    void push(Event event) {
        {
            std::lock_guard lock(mu);
            events.push_back(std::move(event));
        }
        cv.notify_all();
    }

    void finish(GenerationResult value) {
        {
            std::lock_guard lock(mu);
            result = std::move(value);
            done   = true;
        }
        cv.notify_all();
    }

    void fail(std::exception_ptr exception) {
        {
            std::lock_guard lock(mu);
            error = std::move(exception);
            done  = true;
        }
        cv.notify_all();
    }
};

// ---------------------------------------------------------------------------------------------
// PreparedPrompt

class PreparedPrompt::Impl {
public:
    text::PreparedText text;
    PromptSummary summary;
};

PreparedPrompt::PreparedPrompt() noexcept = default;
PreparedPrompt::~PreparedPrompt()         = default;
PreparedPrompt::PreparedPrompt(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}
PreparedPrompt::PreparedPrompt(PreparedPrompt&&) noexcept            = default;
PreparedPrompt& PreparedPrompt::operator=(PreparedPrompt&&) noexcept = default;

const PromptSummary& PreparedPrompt::summary() const noexcept {
    static const PromptSummary empty{};
    return impl_ ? impl_->summary : empty;
}

const PromptPreparationStats& PreparedPrompt::preparation_stats() const noexcept {
    static const PromptPreparationStats empty{};
    return impl_ ? impl_->text.stats : empty;
}

PreparedPrompt::operator bool() const noexcept { return impl_ != nullptr; }

// ---------------------------------------------------------------------------------------------
// Engine::Impl

class Engine::Impl {
public:
    explicit Impl(EngineOptions engine_options);
    ~Impl();

    Impl(const Impl&)            = delete;
    Impl& operator=(const Impl&) = delete;

    void enqueue(const std::shared_ptr<RequestState>& request);

    EngineOptions options;
    text::Frontend frontend;

    std::mutex mu;
    std::condition_variable cv;
    std::deque<std::shared_ptr<RequestState>> queue;
    bool stopping  = false;
    bool available = false;
    RuntimeStats stats;
    LoadSummary load;
    MemorySummary memory;
    std::mt19937_64 seed_rng{std::random_device{}()};

    // One slot = one worker thread with its own StepRunner, speculation controller, session store
    // and prompt-lookup model. All slots share rt_; only the turn holder may use it.
    struct Slot {
        std::size_t index = 0;
        std::unique_ptr<model::StepRunner> runner;
        std::unique_ptr<engine::SpeculationController> controller;
        std::unique_ptr<engine::SessionStore> sessions;
        text::PromptLookup lookup;
        std::vector<std::int32_t> seq;
        std::thread worker;
        std::shared_ptr<RequestState> assigned;  // guarded by mu
        bool busy = false;                       // guarded by mu
        std::uint64_t last_used = 0;             // guarded by mu
        // Batched-decode handoff (Phase 2). A slot that reaches a decode boundary while another
        // slot is waiting marks itself ready and gives up the turn; the turn holder then runs ONE
        // batched decode step for up to 8 ready slots. Everything here is guarded by bmu_ and is
        // only ever read/written by this slot's own worker thread or by the current turn holder.
        bool batch_ready      = false;  // waiting for a leader to batch this slot
        std::int32_t batch_anchor = 0;  // its last generated, not yet committed token
        std::uint64_t ready_seq   = 0;  // mark order; lowest ready_seq is batched first
        bool batch_has_token      = false;  // a leader decoded this slot's next token
        std::int32_t batch_token  = 0;
        std::exception_ptr batch_error;     // the leader's batched step failed
    };
    std::vector<std::unique_ptr<Slot>> slots_;
    engine::FairTurnLock turn_;
    std::uint64_t use_clock_ = 0;
    // Batched decode. bmu_ guards the per-slot handoff fields above. Lock order: turn_ (outer) ->
    // bmu_; bmu_ is never held across a GPU call or across a turn_ operation, and is never nested
    // with mu (the dispatch mutex). batch_min_ is the effective threshold, fixed at start_runtime.
    std::mutex bmu_;
    std::uint64_t ready_clock_ = 0;
    std::uint32_t batch_min_   = 0;
    std::unique_ptr<model::BatchStepRunner> batch_;

private:
    // Holds the turn (and selects its slot) for the lifetime of the object. Always constructed
    // with mu unlocked: turn_ is the outer lock, mu the inner one.
    struct TurnGuard {
        explicit TurnGuard(Engine::Impl& impl, const Slot& slot) : impl_(impl), slot_(slot) {
            try {
                impl_.turn_.acquire();
                impl_.rt_->select_slot(static_cast<std::int32_t>(slot_.index));
            } catch (...) {
                impl_.turn_.release();
                throw;
            }
        }
        ~TurnGuard() { impl_.turn_.release(); }
        TurnGuard(const TurnGuard&)            = delete;
        TurnGuard& operator=(const TurnGuard&) = delete;

        Engine::Impl& impl_;
        const Slot& slot_;
    };

    void run(std::promise<void>* ready);
    void start_runtime();
    void slot_loop(Slot& slot);
    void dispatch_locked();  // caller holds mu; never touches turn_
    void yield_turn(Slot& slot);
    void process(Slot& slot, RequestState& request);
    void publish_stats();  // caller holds the turn

    std::thread worker_;

    // Shared across slots (only the turn holder touches rt_).
    std::unique_ptr<model::ModelRuntime> rt_;
    RuntimeStats local_;
};

Engine::Impl::Impl(EngineOptions engine_options)
    : options(std::move(engine_options)),
      frontend([&] {
          if (options.model_dir.empty()) {
              throw std::invalid_argument("EngineOptions.model_dir is empty");
          }
          if (options.max_context == 0) throw std::invalid_argument("max_context must be positive");
          if (options.max_context >
              std::uint32_t(std::numeric_limits<std::int32_t>::max() -
                            (kernels::kQsaKvPageTokens - 1))) {
              throw std::invalid_argument("max_context exceeds the page-aligned position range");
          }
          if (options.parallel == 0 || options.parallel > 16) {
              throw std::invalid_argument("parallel must be in [1, 16]");
          }
          if (options.batch_min != -1 && options.batch_min != 0 &&
              (options.batch_min < 2 || options.batch_min > 8)) {
              throw std::invalid_argument("batch_min must be -1, 0 or in [2, 8]");
          }
          if (slot_context(options) < 4096) {
              throw std::invalid_argument("per-slot context max_context / parallel is smaller than "
                                          "4096");
          }
          try {
              return text::Frontend::load(
                  resolve_tokenizer_dir(options.model_dir),
                  text::FrontendOptions{options.chat_template_path, slot_context(options)});
          } catch (const std::exception& error) {
              throw StartupError(std::string("cannot load the model tokenizer: ") + error.what());
          }
      }()) {
    std::promise<void> ready;
    auto started = ready.get_future();
    worker_      = std::thread([this, &ready] { run(&ready); });
    try {
        started.get();
    } catch (...) {
        worker_.join();
        throw;
    }
}

Engine::Impl::~Impl() {
    {
        std::lock_guard lock(mu);
        stopping = true;
        for (auto& slot : slots_) {
            if (slot->assigned) slot->assigned->cancelled.store(true);
        }
    }
    cv.notify_all();
    // The owner thread joins the slot workers; its join releases everything else.
    if (worker_.joinable()) worker_.join();
}

void Engine::Impl::enqueue(const std::shared_ptr<RequestState>& request) {
    {
        std::lock_guard lock(mu);
        if (!available || stopping) {
            throw RequestError(RequestErrorKind::Unavailable, "engine is not available");
        }
        if (queue.size() >= options.max_pending_requests) {
            throw RequestError(RequestErrorKind::Overloaded, "inference request queue is full");
        }
        queue.push_back(request);
        dispatch_locked();
    }
    cv.notify_all();
}

// Caller holds mu. Assigns as many queued requests as there are idle slots, best slot first.
// Never touches turn_ (lock order: turn_ outer, mu inner).
void Engine::Impl::dispatch_locked() {
    while (!queue.empty()) {
        // Idle slots' seq and sessions are not touched by their workers, so reading them under mu
        // is safe.
        std::vector<std::vector<std::int32_t>> snapshots;
        snapshots.reserve(slots_.size());
        std::vector<engine::SlotCandidate> idle;
        for (const auto& s : slots_) {
            if (s->busy) continue;
            snapshots.push_back(s->sessions->positions());
            idle.push_back(
                engine::SlotCandidate{s->index, s->seq, snapshots.back(), s->last_used});
        }
        if (idle.empty()) return;
        const auto& rq = queue.front();
        const auto pick = engine::pick_slot(idle, rq->prompt.token_ids,
                                            rq->prompt.allow_prefix_reuse &&
                                                rq->options.execution.allow_prefix_reuse);
        if (!pick) return;
        Slot& s = *slots_[*pick];
        s.assigned = std::move(queue.front());
        queue.pop_front();
        s.busy = true;
    }
    cv.notify_all();
}

void Engine::Impl::start_runtime() {
    const auto t0 = Clock::now();
    if (cudaSetDevice(options.device) != cudaSuccess) {
        throw StartupError("cannot select CUDA device " + std::to_string(options.device));
    }
    std::size_t free_before = 0, total = 0;
    cudaMemGetInfo(&free_before, &total);

    std::filesystem::path dflash_dir = options.dflash_dir;
    if (dflash_dir.empty() && options.speculative.backend == SpeculativeBackend::DFlash) {
        if (std::filesystem::exists(options.model_dir / "dflash2" / "config.json")) {
            dflash_dir = options.model_dir / "dflash2";
        } else {
            throw StartupError("--spec dflash requires --dflash-dir PATH");
        }
    }
    const bool dflash = !dflash_dir.empty() &&
                        (options.speculative.backend == SpeculativeBackend::Auto ||
                         options.speculative.backend == SpeculativeBackend::DFlash);
    const bool mtp = !dflash && (options.speculative.backend == SpeculativeBackend::Auto ||
                                 options.speculative.backend == SpeculativeBackend::Mtp);
    model::RuntimeOptions ro;
    ro.model_dir             = options.model_dir;
    ro.dflash_dir            = dflash ? dflash_dir : std::filesystem::path{};
    ro.dflash_use_draft_head = options.dflash_use_draft_head;
    ro.max_context           = static_cast<std::int32_t>(slot_context(options));
    ro.slots                 = static_cast<std::int32_t>(options.parallel);
    ro.prefill_chunk         = static_cast<std::int32_t>(options.prefill_chunk);
    switch (options.kv_cache) {
    case KvCacheStorage::K8V8:
        ro.kv = kernels::QsaKvFormat::K8V8;
        break;
    case KvCacheStorage::K8V4:
        ro.kv = kernels::QsaKvFormat::K8V4;
        break;
    case KvCacheStorage::BF16:
        ro.kv = kernels::QsaKvFormat::BF16;
        break;
    }
    ro.dense_bf16   = options.dense_bf16;
    ro.mtp          = mtp;
    ro.read_threads = options.read_threads;

    rt_ = std::make_unique<model::ModelRuntime>(ro);

    const int source_cap = dflash ? engine::SpeculationController::kMaxDflashDrafts
                                  : engine::SpeculationController::kMaxMtpDrafts;
    const int max_mtp = options.speculative.max_mtp_drafts == 0
                            ? source_cap
                            : static_cast<int>(std::min<std::uint32_t>(
                                  options.speculative.max_mtp_drafts,
                                  static_cast<std::uint32_t>(source_cap)));
    const int max_look = options.speculative.max_lookup_drafts == 0
                             ? engine::SpeculationController::kMaxLookupDrafts
                             : static_cast<int>(std::min<std::uint32_t>(
                                   options.speculative.max_lookup_drafts,
                                   engine::SpeculationController::kMaxLookupDrafts));
    // Every slot gets the full snapshot count: a long prompt needs its 4096-token checkpoints to
    // survive the prompt-end and generation-end snapshots, or a repeated prompt reuses nothing.
    // Pinned buffers are allocated lazily, so idle slots cost nothing.
    const std::uint32_t slot_snapshots = options.snapshots;

    slots_.reserve(options.parallel);
    for (std::uint32_t i = 0; i < options.parallel; ++i) {
        auto slot            = std::make_unique<Slot>();
        slot->index          = i;
        rt_->select_slot(static_cast<std::int32_t>(i));
        slot->runner         = std::make_unique<model::StepRunner>(*rt_, options.use_cuda_graph,
                                                                  mtp, /*logit_diagnostics=*/false,
                                                                  dflash);
        slot->runner->warmup_graphs();
        slot->controller     = std::make_unique<engine::SpeculationController>(
            to_mode(options.speculative.backend), max_mtp, max_look);
        slot->sessions       = std::make_unique<engine::SessionStore>(slot_snapshots);
        slots_.push_back(std::move(slot));
    }
    rt_->select_slot(0);

    // Batched decode (Phase 2). Off for a single slot (nothing to batch with) and whenever MTP
    // drafting is active (also --spec auto without DFlash: batched steps skip the MTP layer); otherwise at least two slots must be decode-ready for one batched step, and the
    // threshold can never exceed the graph width or the number of slots.
    if (options.parallel > 1 && !mtp) {
        std::uint32_t batch_min = options.batch_min < 0
                                      ? (options.speculative.backend == SpeculativeBackend::None ? 2U
                                                                                                 : 4U)
                                      : static_cast<std::uint32_t>(options.batch_min);
        batch_min = std::min(batch_min, 8U);
        batch_min = std::min(batch_min, options.parallel);
        if (batch_min > 0) {
            batch_min_ = batch_min;
            batch_     = std::make_unique<model::BatchStepRunner>(*rt_, options.use_cuda_graph,
                                                                  dflash);
            batch_->warmup_graphs();
            spdlog::info("batched decode enabled: min {} slots per batched step", batch_min_);
        }
    }

    const auto& ws = rt_->weights().stats();
    std::lock_guard lock(mu);
    load.architecture         = "qwen4_moe";
    load.model_name           = "Qwen4-35B-A3B";
    load.model_dir            = options.model_dir;
    load.load_seconds         = seconds_between(t0, Clock::now());
    load.bytes_read           = ws.bytes_read;
    load.host_to_device_bytes = ws.h2d_bytes;

    memory.device               = options.device;
    memory.max_context          = slot_context(options);
    memory.kv_cache             = options.kv_cache;
    memory.device_total_bytes   = total;
    memory.device_free_at_start = free_before;
    memory.dense_weight_bytes   =
        rt_->weights().dense_vram_bytes() + rt_->dflash_weights().vram_bytes() + rt_->ple_vram_bytes();
    memory.expert_weight_bytes  = rt_->weights().experts_vram_bytes();
    memory.state_bytes          = rt_->state().bytes() * options.parallel;
    memory.workspace_bytes      = rt_->workspace_buffer().bytes();
    memory.host_embed_bytes     = rt_->weights().host_bytes();
    memory.ple_table_bytes      = rt_->ple_store().table_bytes();
    memory.host_pinned_bytes    = rt_->host_pinned_bytes();
    {
        std::uint32_t snapshot_slots = 0;
        for (const auto& s : slots_) snapshot_slots += s->sessions->slots();
        memory.snapshot_slots = snapshot_slots;
    }
    available                   = true;
}

void Engine::Impl::run(std::promise<void>* ready) {
    try {
        start_runtime();
    } catch (...) {
        slots_.clear();
        rt_.reset();
        ready->set_exception(std::current_exception());
        return;
    }
    for (auto& slot : slots_) {
        slot->worker = std::thread([this, s = slot.get()] { slot_loop(*s); });
    }
    ready->set_value();

    {
        std::unique_lock lock(mu);
        cv.wait(lock, [this] { return stopping; });
    }
    for (auto& slot : slots_) {
        if (slot->worker.joinable()) slot->worker.join();
    }

    std::deque<std::shared_ptr<RequestState>> abandoned;
    {
        std::lock_guard lock(mu);
        available = false;
        abandoned.swap(queue);
    }
    for (auto& request : abandoned) {
        request->fail(std::make_exception_ptr(
            RequestError(RequestErrorKind::Unavailable, "engine is shutting down")));
    }
    slots_.clear();
    rt_.reset();
}

// One slot worker. The runtime is touched only inside TurnGuard; mu is never held across a turn.
void Engine::Impl::slot_loop(Slot& slot) {
    cudaSetDevice(options.device);
    for (;;) {
        std::shared_ptr<RequestState> request;
        {
            std::unique_lock lock(mu);
            cv.wait(lock, [&] { return stopping || slot.assigned != nullptr; });
            if (stopping) {
                // Anything still queued is failed by the owner thread; an assigned-but-unstarted
                // request must be failed here because the owner will not see it.
                if (slot.assigned) {
                    auto r = std::move(slot.assigned);
                    lock.unlock();
                    r->fail(std::make_exception_ptr(
                        RequestError(RequestErrorKind::Unavailable, "engine is shutting down")));
                }
                break;
            }
            request = slot.assigned;
        }
        {
            TurnGuard guard(*this, slot);
            try {
                process(slot, *request);
            } catch (...) {
                request->fail(std::current_exception());
            }
            publish_stats();
        }
        {
            std::lock_guard lock(mu);
            slot.assigned.reset();
            slot.busy      = false;
            slot.last_used = ++use_clock_;
            if (!stopping) dispatch_locked();
        }
        cv.notify_all();
    }
}

// Gives up the turn and takes the next one (FIFO), re-selecting this slot. Called between decode
// steps and between prompt chunks, only when another slot is waiting.
void Engine::Impl::yield_turn(Slot& slot) {
    if (!turn_.has_waiters()) return;
    turn_.release();
    turn_.acquire();
    rt_->select_slot(static_cast<std::int32_t>(slot.index));
}

void Engine::Impl::publish_stats() {
    local_.ple_lookups = rt_->ple_store().lookups();
    local_.accepted_tokens_per_round_mtp =
        local_.mtp_rounds ? static_cast<double>(local_.mtp_accepted_tokens) /
                                static_cast<double>(local_.mtp_rounds)
                          : 0.0;
    local_.accepted_tokens_per_round_lookup =
        local_.lookup_rounds ? static_cast<double>(local_.lookup_accepted_tokens) /
                                   static_cast<double>(local_.lookup_rounds)
                             : 0.0;
    std::lock_guard lock(mu);
    const std::uint32_t waiting = stats.waiting_requests;
    const bool is_active        = stats.active_request;
    stats                       = local_;
    stats.waiting_requests      = waiting;
    stats.active_request        = is_active;
    std::uint32_t occupied      = 0;
    std::size_t pinned          = 0;
    for (const auto& s : slots_) {
        occupied += s->sessions->occupied();
        pinned += s->sessions->pinned_bytes();
    }
    memory.snapshot_occupied    = occupied;
    memory.host_pinned_bytes    = rt_->host_pinned_bytes() + pinned;
}

void Engine::Impl::process(Slot& slot, RequestState& rq) {
    const auto t_begin = Clock::now();
    GenerationResult result;
    result.prompt                     = rq.summary;
    result.thinking.configured_budget = rq.options.execution.thinking.budget;
    result.speculative.backend        = options.speculative.backend;
    result.timings.prepare_seconds    = rq.preparation.seconds;

    if (rq.cancelled.load()) {
        result.finish_reason = FinishReason::Cancelled;
        rq.finish(std::move(result));
        return;
    }
    if (t_begin > rq.deadline) {
        throw RequestError(RequestErrorKind::QueueTimeout,
                           "inference request expired while waiting in the queue");
    }

    const std::vector<std::int32_t>& prompt = rq.prompt.token_ids;
    const auto n                            = static_cast<std::int32_t>(prompt.size());
    const std::int32_t capacity             = rt_->options().max_context;
    if (n == 0) throw RequestError(RequestErrorKind::InvalidRequest, "prompt is empty");
    if (n >= capacity) {
        throw RequestError(RequestErrorKind::ContextLengthExceeded,
                           "prompt of " + std::to_string(n) + " tokens leaves no room in context " +
                               std::to_string(capacity));
    }
    const std::uint32_t requested   = rq.options.execution.requested_output_tokens;
    const auto room                 = static_cast<std::uint32_t>(capacity - n);
    const std::uint32_t effective   = std::min(requested, room);
    const FinishReason limit_reason =
        requested <= room ? FinishReason::OutputLimit : FinishReason::ContextCapacity;

    text::OutputSession session = frontend.make_output_session(
        rq.prompt, rq.options.stop, rq.options.output, rq.options.execution.thinking);
    try {
        session.validate_generation_capacity(effective);
    } catch (const std::invalid_argument& error) {
        throw RequestError(RequestErrorKind::ThinkingBudgetCapacityInsufficient, error.what());
    }

    kernels::SamplingConfig sampling;
    sampling.temperature       = rq.sampling.temperature;
    sampling.top_k             = rq.sampling.top_k;
    sampling.top_p             = rq.sampling.top_p;
    sampling.min_p             = rq.sampling.min_p;
    sampling.presence_penalty  = rq.sampling.presence_penalty;
    sampling.frequency_penalty = rq.sampling.frequency_penalty;
    sampling.seed              = rq.sampling.seed;
    slot.runner->set_sampling(sampling);

    // Session reuse.
    std::int32_t reused = 0;
    try {
        if (rq.prompt.allow_prefix_reuse && rq.options.execution.allow_prefix_reuse) {
            const std::size_t lcp = engine::common_prefix(slot.seq, prompt);
            reused                = slot.sessions->restore_best(*rt_, lcp, prompt.size());
        }
        if (reused == 0) {
            rt_->reset_sequence();
            slot.sessions->clear();
        } else {
            ++local_.snapshot_restores;
            slot.sessions->drop_above(reused);
            rt_->reset_dflash_supplement(
                std::span<const std::int32_t>(prompt).subspan(0, std::size_t(reused)));
            spdlog::info("reused {} tokens", reused);
        }
    } catch (...) {
        slot.seq.clear();
        slot.sessions->clear();
        throw;
    }
    slot.seq.assign(prompt.begin(), prompt.end());
    result.reused_prompt_tokens = static_cast<std::uint32_t>(reused);
    ++local_.requests;
    local_.reused_prompt_tokens += static_cast<std::uint64_t>(reused);

    if (rq.streaming()) {
        Event start;
        start.kind  = Event::Kind::Start;
        start.start = GenerationStart{rq.summary, static_cast<std::uint32_t>(reused)};
        rq.push(std::move(start));
    }
    const auto push_progress = [&](std::int32_t position) {
        if (!rq.streaming() || !rq.observation.prompt_progress) return;
        Event e;
        e.kind     = Event::Kind::Progress;
        e.progress = PromptProgress{static_cast<std::uint32_t>(n),
                                    static_cast<std::uint32_t>(reused),
                                    static_cast<std::uint32_t>(position),
                                    ns_between(t_begin, Clock::now())};
        rq.push(std::move(e));
    };
    push_progress(reused);

    std::vector<TokenId> generated;
    const auto publish = [&](text::PublishedOutput output) {
        for (OutputDelta& delta : output) {
            if (delta.text.empty()) continue;
            (delta.channel == OutputChannel::Reasoning ? result.reasoning : result.content) +=
                delta.text;
            if (rq.streaming()) {
                Event e;
                e.kind  = Event::Kind::Delta;
                e.delta = std::move(delta);
                rq.push(std::move(e));
            }
        }
    };
    Clock::time_point t_first{};
    const auto push_timing = [&] {
        if (!rq.streaming() || !rq.observation.live_timings) return;
        Event e;
        e.kind   = Event::Kind::Timing;
        e.timing = GenerationTimingObservation{static_cast<std::uint32_t>(generated.size()),
                                               ns_between(t_begin, t_first),
                                               ns_between(t_first, Clock::now())};
        rq.push(std::move(e));
    };
    const auto feed = [&](std::span<const TokenId> tokens) {
        const auto remaining = static_cast<std::uint32_t>(effective - generated.size());
        text::OutputDecision decision = session.preview_model(tokens, remaining, limit_reason);
        publish(session.commit_preview());
        generated.insert(generated.end(), tokens.begin(),
                         tokens.begin() + static_cast<std::ptrdiff_t>(decision.accepted_tokens));
        push_timing();
        return decision;
    };

    text::OutputDecision decision;
    try {
        // Prefill.
        const auto t_prefill = Clock::now();
        model::PrefillHooks hooks;
        hooks.after_chunk = [&](std::int32_t position) {
            if (position < n && position % engine::kSnapshotInterval == 0) {
                slot.sessions->take(*rt_);
            }
            push_progress(position);
            if (rq.cancelled.load() && position < n) throw PrefillCancelled{position};
            // Never after the final chunk: first_token reads logits the shared workspace holds only
            // until another slot runs.
            if (position < n) yield_turn(slot);
        };
        try {
            rt_->prefill(std::span<const std::int32_t>(prompt).subspan(std::size_t(reused)),
                         &hooks);
        } catch (const PrefillCancelled& cancelled) {
            slot.seq.resize(std::size_t(cancelled.position) + 1);
            slot.sessions->drop_above(cancelled.position);
            local_.computed_prefill_tokens += std::uint64_t(cancelled.position - reused);
            result.finish_reason           = FinishReason::Cancelled;
            result.timings.prefill_seconds = seconds_between(t_prefill, Clock::now());
            result.timings.total_seconds =
                rq.preparation.seconds + seconds_between(rq.submitted, Clock::now());
            rq.finish(std::move(result));
            return;
        }
        local_.computed_prefill_tokens += std::uint64_t(n - reused);
        slot.sessions->take(*rt_);  // prompt end

        model::StepResult step         = slot.runner->first_token(n);
        t_first                        = Clock::now();
        result.timings.prefill_seconds = seconds_between(t_prefill, t_first);
        result.timings.prompt_wall_seconds = seconds_between(t_begin, t_first);
        result.timings.first_token_seconds =
            rq.preparation.seconds + seconds_between(rq.submitted, t_first);
        local_.prefill_seconds += result.timings.prefill_seconds;

        TokenId anchor = step.licensed[0];
        slot.seq.push_back(anchor);
        std::array<std::int32_t, model::kStepMaxTokens> mtp_drafts{};
        std::copy(std::begin(step.mtp_drafts), std::end(step.mtp_drafts), mtp_drafts.begin());
        int mtp_available = step.mtp_count;
        decision          = feed(std::span<const TokenId>(&anchor, 1));

        const bool lookup_enabled = options.speculative.backend == SpeculativeBackend::Auto ||
                                    options.speculative.backend == SpeculativeBackend::Lookup;
        result.speculative.accepted_per_position.assign(kMaxPositionStats, 0);
        const auto t_decode = Clock::now();
        struct {
            int width      = 0;
            double seconds = 0.0;
        } timed;
        const auto record_timed = [&] {
            if (timed.width > 0) {
                slot.controller->record_step(timed.width, timed.seconds, 0.0);
            }
            timed.width = 0;
        };

        // ---- Batched decode boundary (Phase 2) ---------------------------------------------
        // batch_min_ == 0 keeps the pre-Phase-2 path exactly: yield_turn() plus one single-sequence
        // step per turn. Otherwise a slot that reaches a decode boundary hands the GPU to the slots
        // that are waiting and, when enough of them are ready, decodes all of them in ONE batched
        // forward pass instead of its own single step.
        const std::uint32_t batch_min = batch_min_;
        // May this request take part in a batched step right now? Computed from exactly the
        // conditions the single-step path checks immediately below (target control, cancellation,
        // model budget, context capacity), so a slot that is about to leave the loop never joins a
        // batch and a batched token is never produced for a slot that has stopped decoding.
        const auto batch_eligible = [&]() {
            if (decision.continuation == text::ContinuationAction::ApplyTargetControl) return false;
            if (rq.cancelled.load()) return false;
            const std::int32_t pos       = rt_->position();
            const auto remaining         = static_cast<std::uint32_t>(effective - generated.size());
            if (session.model_token_budget_remaining(remaining) == 0) return false;
            return pos + 1 <= capacity;
        };
        // Takes the token a leader produced for this slot and commits it exactly like a single step
        // with licensed = {tok}, accepted = 0 would. Rethrows the leader's error when its batched
        // step failed, so this request fails instead of decoding on a stale state.
        const auto consume_batch_token = [&]() -> bool {
            std::int32_t token            = 0;
            std::exception_ptr error;
            {
                std::lock_guard lock(bmu_);
                if (!slot.batch_has_token && !slot.batch_error) return false;
                error               = std::move(slot.batch_error);
                token               = slot.batch_token;
                slot.batch_has_token = false;
                slot.batch_error     = nullptr;
            }
            if (error) std::rethrow_exception(error);
            // Flush (and clear) any measurement the last single step left pending, so the speculation
            // controller never sees a width that was not used.
            record_timed();
            const TokenId tok = static_cast<TokenId>(token);
            slot.seq.push_back(tok);
            anchor        = tok;
            mtp_available = 0;  // the batched step offered no drafts; the runner's are stale
            local_.committed_decode_tokens += 1;
            ++local_.batched_tokens;
            decision = feed(std::span<const TokenId>(&tok, 1));
            slot.runner->forget_drafts();
            return true;
        };
        // Runs ONE batched decode step for this slot and up to 7 other ready slots.
        const auto lead_batch = [&]() {
            std::array<model::BatchRow, dims::kMaxGraphWidth> rows{};
            std::size_t n = 0;
            {
                // Taking and clearing happen under ONE bmu_ hold: a slot is never taken twice, and a
                // slot whose own thread already cleared its ready flag is never taken. config_device()
                // is a plain device-pointer getter, so reading it here holds no GPU or turn resource.
                std::lock_guard lock(bmu_);
                rows[n++] = model::BatchRow{static_cast<std::int32_t>(slot.index), anchor,
                                            slot.runner->config_device()};
                while (n < rows.size()) {
                    Slot* best = nullptr;
                    for (auto& other : slots_) {
                        if (other.get() == &slot || !other->batch_ready) continue;
                        if (best == nullptr || other->ready_seq < best->ready_seq) best = other.get();
                    }
                    if (best == nullptr) break;
                    best->batch_ready = false;
                    rows[n++] = model::BatchRow{static_cast<std::int32_t>(best->index),
                                                best->batch_anchor, best->runner->config_device()};
                }
            }
            double secs                                       = 0.0;
            std::array<std::int32_t, dims::kMaxGraphWidth> out{};
            try {
                out = batch_->step(std::span<const model::BatchRow>(rows.data(), n), &secs);
            } catch (...) {
                const std::exception_ptr error = std::current_exception();
                {
                    std::lock_guard lock(bmu_);
                    for (std::size_t r = 1; r < n; ++r) {
                        slots_[static_cast<std::size_t>(rows[r].slot)]->batch_error = error;
                    }
                }
                throw;
            }
            {
                // Row 0 is this slot: its anchor was committed by the batched step too, so its
                // token is handed over the same way and consumed at the top of the decode loop.
                std::lock_guard lock(bmu_);
                for (std::size_t r = 0; r < n; ++r) {
                    auto* row_slot             = slots_[static_cast<std::size_t>(rows[r].slot)].get();
                    row_slot->batch_token      = out[r];
                    row_slot->batch_has_token  = true;
                }
            }
            ++local_.batched_steps;
            if (local_.batched_steps % 32 == 0) publish_stats();
        };
        // Leads a batch when this slot is eligible and enough others are ready. Never yields: the
        // caller either got its batch or falls through to the single-step path.
        const auto try_lead_batch = [&]() -> bool {
            if (!batch_eligible()) return false;
            std::size_t ready_others = 0;
            {
                std::lock_guard lock(bmu_);
                for (const auto& other : slots_) {
                    if (other.get() == &slot) continue;
                    // A slot still holding a token from the previous batch is queued for the turn
                    // and will be ready again right after consuming it: wait for it instead of
                    // splitting the streams into small batches. The last consumer leads.
                    if (other->batch_has_token) return false;
                    if (other->batch_ready) ++ready_others;
                }
            }
            if (ready_others + 1 < batch_min) return false;
            lead_batch();
            return true;
        };
        // Clears this slot's ready flag on every way out of the wait below, including an exception
        // from the turn handover: a slot that stopped waiting must never be picked up by a later
        // batch with a stale anchor.
        struct ReadyGuard {
            explicit ReadyGuard(Engine::Impl& impl, Slot& slot) : impl_(impl), slot_(slot) {}
            ~ReadyGuard() {
                std::lock_guard lock(impl_.bmu_);
                slot_.batch_ready = false;
            }
            ReadyGuard(const ReadyGuard&)            = delete;
            ReadyGuard& operator=(const ReadyGuard&) = delete;

            Engine::Impl& impl_;
            Slot& slot_;
        };
        // The decode-step boundary. Returns true when the loop must restart because a batched token
        // was consumed or a batch was led; false means "yield if anyone is waiting, then fall
        // through to the single-step path below" (so the loop always makes progress).
        const auto batch_boundary = [&]() -> bool {
            if (consume_batch_token()) return true;
            if (try_lead_batch()) return true;
            if (!turn_.has_waiters()) return false;
            {
                ReadyGuard guard(*this, slot);
                if (batch_eligible()) {
                    std::lock_guard lock(bmu_);
                    slot.batch_anchor = anchor;
                    slot.batch_ready  = true;
                    slot.ready_seq    = ++ready_clock_;
                }
                yield_turn(slot);  // bmu_ is NOT held here
            }
            if (consume_batch_token()) return true;
            return try_lead_batch();
        };

        while (!decision.finished()) {
            if (batch_min > 0) {
                if (batch_boundary()) continue;
            } else {
                yield_turn(slot);
            }
            if (decision.continuation == text::ContinuationAction::ApplyTargetControl) {
                record_timed();
                const auto control_span = session.pending_control_tokens();
                const std::vector<TokenId> control(control_span.begin(), control_span.end());
                std::vector<TokenId> forced{anchor};
                forced.insert(forced.end(), control.begin(), control.end() - 1);
                for (const TokenId token : forced) {
                    if (rt_->position() + 1 > capacity) break;
                    const model::StepResult r = slot.runner->step(token, {});
                    ++local_.decode_steps;
                    slot.controller->record_step(1, r.seconds, 0.0);
                }
                slot.seq.insert(slot.seq.end(), control.begin(), control.end());
                const auto remaining = static_cast<std::uint32_t>(effective - generated.size());
                decision             = session.preview_control(control, remaining);
                publish(session.commit_preview());
                generated.insert(generated.end(), control.begin(), control.end());
                push_timing();
                anchor        = control.back();
                mtp_available = 0;
                continue;
            }
            if (rq.cancelled.load()) {
                decision = session.preview_terminal(FinishReason::Cancelled);
                publish(session.commit_preview());
                break;
            }
            const std::int32_t pos = rt_->position();
            const auto remaining   = static_cast<std::uint32_t>(effective - generated.size());
            const std::uint32_t model_remaining = session.model_token_budget_remaining(remaining);
            if (model_remaining == 0 || pos + 1 > capacity) {
                decision = session.preview_terminal(FinishReason::ContextCapacity);
                publish(session.commit_preview());
                break;
            }
            const int kmax = std::max(
                0, std::min({kMaxLookupDrafts, static_cast<int>(model_remaining) - 1,
                             capacity - pos - 1}));

            std::array<TokenId, kMaxLookupDrafts> look{};
            int look_n   = 0;
            float look_p = 0.0F;
            if (lookup_enabled && kmax > 0) {
                look_n = static_cast<int>(slot.lookup.propose(
                    slot.seq, std::span<TokenId>(look.data(), std::size_t(kmax))));
                if (look_n > 0) look_p = std::exp(slot.lookup.log_probability());
            }
            const engine::SpecDecision choice =
                slot.controller->decide(std::min(mtp_available, kmax), look_n, look_p);
            record_timed();
            std::span<const std::int32_t> drafts;
            if (choice.source == engine::SpecSource::Mtp) {
                drafts = std::span<const std::int32_t>(mtp_drafts.data(), std::size_t(choice.k));
            } else if (choice.source == engine::SpecSource::Lookup) {
                drafts = std::span<const std::int32_t>(look.data(), std::size_t(choice.k));
            }

            const model::StepResult r =
                slot.runner->step(anchor, drafts, choice.source == engine::SpecSource::Mtp);
            const int width = 1 + choice.k;
            ++local_.decode_steps;
            local_.committed_decode_tokens += static_cast<std::uint64_t>(r.count);
            timed = {width, r.seconds};
            if (look_n > 0) slot.lookup.observe(r.tokens());
            ++result.speculative.rounds;
            switch (choice.source) {
            case engine::SpecSource::Mtp:
                slot.controller->record_mtp_outcome(choice.k, r.accepted);
                ++result.speculative.mtp_rounds;
                result.speculative.mtp_drafted += std::uint64_t(choice.k);
                result.speculative.mtp_accepted += std::uint64_t(r.accepted);
                ++local_.mtp_rounds;
                local_.mtp_drafted_tokens += std::uint64_t(choice.k);
                local_.mtp_accepted_tokens += std::uint64_t(r.accepted);
                break;
            case engine::SpecSource::Lookup:
                slot.controller->record_lookup_outcome(0, choice.k, r.accepted);
                ++result.speculative.lookup_rounds;
                result.speculative.lookup_drafted += std::uint64_t(choice.k);
                result.speculative.lookup_accepted += std::uint64_t(r.accepted);
                ++local_.lookup_rounds;
                local_.lookup_drafted_tokens += std::uint64_t(choice.k);
                local_.lookup_accepted_tokens += std::uint64_t(r.accepted);
                break;
            case engine::SpecSource::None:
                slot.controller->record_plain_round();
                ++result.speculative.plain_steps;
                break;
            }
            result.speculative.drafted_tokens += std::uint64_t(choice.k);
            result.speculative.accepted_tokens += std::uint64_t(r.accepted);
            for (int i = 0; i < std::min(r.accepted, kMaxPositionStats); ++i) {
                ++result.speculative.accepted_per_position[std::size_t(i)];
            }

            const auto licensed = r.tokens();
            slot.seq.insert(slot.seq.end(), licensed.begin(), licensed.end());
            anchor = licensed.back();
            std::copy(std::begin(r.mtp_drafts), std::end(r.mtp_drafts), mtp_drafts.begin());
            mtp_available = r.mtp_count;
            decision      = feed(licensed);
            if (local_.decode_steps % 32 == 0) publish_stats();
        }
        record_timed();
        const auto t_end                       = Clock::now();
        result.timings.decode_seconds          = seconds_between(t_decode, t_end);
        result.timings.generation_wall_seconds = seconds_between(t_first, t_end);
        local_.decode_seconds += result.timings.decode_seconds;
        slot.sessions->take(*rt_);  // generation end
    } catch (...) {
        slot.seq.clear();
        slot.sessions->clear();
        throw;
    }

    result.generated_token_ids = std::move(generated);
    result.finish_reason       = decision.finish_reason;
    result.matched_stop_string = session.matched_stop_string();
    result.tool_calls          = session.take_tool_calls();
    result.tool_call_parse     = session.tool_call_parse_diagnostics();
    result.reasoning_tokens    = session.reasoning_tokens();
    result.thinking            = session.thinking_stats();
    result.timings.total_seconds =
        rq.preparation.seconds + seconds_between(rq.submitted, Clock::now());
    publish_stats();
    rq.finish(std::move(result));
}

// ---------------------------------------------------------------------------------------------
// GenerationHandle

class GenerationHandle::Impl {
public:
    Impl(std::shared_ptr<const void> engine_impl, std::shared_ptr<RequestState> request_state)
        : engine(std::move(engine_impl)), state(std::move(request_state)) {}

    ~Impl() {
        if (!consumed) state->cancelled.store(true);
    }

    Impl(const Impl&)            = delete;
    Impl& operator=(const Impl&) = delete;

    std::shared_ptr<const void> engine;
    std::shared_ptr<RequestState> state;
    bool consumed = false;
};

GenerationHandle::GenerationHandle() noexcept = default;
GenerationHandle::~GenerationHandle()         = default;
GenerationHandle::GenerationHandle(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}
GenerationHandle::GenerationHandle(GenerationHandle&&) noexcept            = default;
GenerationHandle& GenerationHandle::operator=(GenerationHandle&&) noexcept = default;

GenerationHandle::operator bool() const noexcept { return impl_ != nullptr && !impl_->consumed; }

const ResolvedSamplingParameters& GenerationHandle::resolved_sampling() const noexcept {
    static const ResolvedSamplingParameters empty{};
    return impl_ ? impl_->state->sampling : empty;
}

GenerationResult GenerationHandle::wait(OutputSink* sink, const CancellationView& cancellation) {
    if (!impl_ || impl_->consumed) throw std::logic_error("generation handle is empty or consumed");
    RequestState& st = *impl_->state;
    if (st.streaming() != (sink != nullptr)) {
        throw std::invalid_argument("GenerationHandle wait sink does not match its consumer mode");
    }
    impl_->consumed = true;
    try {
        std::unique_lock lock(st.mu);
        for (;;) {
            while (!st.events.empty()) {
                Event event = std::move(st.events.front());
                st.events.pop_front();
                lock.unlock();
                switch (event.kind) {
                case Event::Kind::Start:
                    sink->start(event.start);
                    break;
                case Event::Kind::Progress:
                    sink->progress(event.progress);
                    break;
                case Event::Kind::Timing:
                    sink->timing(event.timing);
                    break;
                case Event::Kind::Delta:
                    sink->publish(std::move(event.delta));
                    break;
                }
                lock.lock();
            }
            if (st.done) break;
            st.cv.wait_for(lock, std::chrono::milliseconds(20));
            if (!st.done && st.events.empty()) {
                lock.unlock();
                if (cancellation.requested()) st.cancelled.store(true);
                lock.lock();
            }
        }
        if (st.error) std::rethrow_exception(st.error);
        return std::move(st.result);
    } catch (...) {
        st.cancelled.store(true);
        throw;
    }
}

// ---------------------------------------------------------------------------------------------
// Engine

Engine::Engine(EngineOptions options) : impl_(std::make_shared<Impl>(std::move(options))) {}
Engine::~Engine()                            = default;
Engine::Engine(Engine&&) noexcept            = default;
Engine& Engine::operator=(Engine&&) noexcept = default;

PreparedPrompt Engine::prepare(PromptInput input, const PreparationControl& control) const {
    auto impl     = std::make_unique<PreparedPrompt::Impl>();
    impl->text    = impl_->frontend.prepare(std::move(input), control);
    impl->summary = PromptSummary{impl->text.starts_in_reasoning,
                                  static_cast<std::uint32_t>(impl->text.token_ids.size())};
    return PreparedPrompt(std::move(impl));
}

PreparedPrompt Engine::prepare_tokens(std::vector<TokenId> token_ids,
                                      bool allow_prefix_reuse) const {
    auto impl     = std::make_unique<PreparedPrompt::Impl>();
    impl->text    = impl_->frontend.prepare_tokens(std::move(token_ids), allow_prefix_reuse);
    impl->summary = PromptSummary{false, static_cast<std::uint32_t>(impl->text.token_ids.size())};
    return PreparedPrompt(std::move(impl));
}

std::vector<TokenId> Engine::tokenize_text(std::string_view text) const {
    return impl_->frontend.tokenize_text(text);
}

std::uint32_t Engine::count_tokens(PromptInput input, const PreparationControl& control) const {
    return impl_->frontend.count_tokens(std::move(input), control);
}

ModelSamplingDefaults Engine::sampling_defaults() const {
    return impl_->frontend.sampling_defaults();
}

GenerationHandle Engine::submit(PreparedPrompt prompt, RequestOptions options,
                                OutputConsumerMode consumer_mode,
                                GenerationObservationOptions observation,
                                std::chrono::steady_clock::time_point pending_deadline) {
    if (!prompt) throw std::invalid_argument("prepared prompt is empty");
    auto state         = std::make_shared<RequestState>();
    state->submitted   = Clock::now();
    state->prompt      = std::move(prompt.impl_->text);
    state->summary     = prompt.impl_->summary;
    state->preparation = state->prompt.stats;
    state->mode        = consumer_mode;
    state->observation = observation;
    state->deadline =
        pending_deadline != std::chrono::steady_clock::time_point{}
            ? pending_deadline
            : state->submitted + std::chrono::milliseconds(impl_->options.pending_timeout_ms);
    std::uint64_t seed = 0;
    if (impl_->options.seed) {
        seed = *impl_->options.seed;
    } else {
        std::lock_guard lock(impl_->mu);
        seed = impl_->seed_rng();
    }
    state->sampling = impl_->frontend.resolve_sampling(options.execution.sampling,
                                                       state->summary.starts_in_reasoning, seed);
    state->options  = std::move(options);
    prompt.impl_.reset();

    if (state->options.execution.requested_output_tokens == 0) {
        GenerationResult result;
        result.prompt                     = state->summary;
        result.finish_reason              = FinishReason::OutputLimit;
        result.thinking.configured_budget = state->options.execution.thinking.budget;
        result.timings.prepare_seconds    = state->preparation.seconds;
        result.timings.total_seconds      = state->preparation.seconds;
        if (state->streaming()) {
            Event start;
            start.kind  = Event::Kind::Start;
            start.start = GenerationStart{state->summary, 0};
            state->push(std::move(start));
        }
        state->finish(std::move(result));
    } else {
        impl_->enqueue(state);
    }
    return GenerationHandle(std::make_unique<GenerationHandle::Impl>(impl_, std::move(state)));
}

GenerationResult Engine::generate(PreparedPrompt prompt, RequestOptions options, OutputSink* sink,
                                  const CancellationView& cancellation) {
    GenerationHandle handle =
        submit(std::move(prompt), std::move(options),
               sink != nullptr ? OutputConsumerMode::Streaming : OutputConsumerMode::Aggregate);
    return handle.wait(sink, cancellation);
}

const EngineOptions& Engine::options() const { return impl_->options; }

LoadSummary Engine::load_summary() const {
    std::lock_guard lock(impl_->mu);
    return impl_->load;
}

MemorySummary Engine::memory_summary() const {
    std::lock_guard lock(impl_->mu);
    return impl_->memory;
}

RuntimeStats Engine::runtime_stats() const {
    std::lock_guard lock(impl_->mu);
    RuntimeStats stats     = impl_->stats;
    stats.waiting_requests = static_cast<std::uint32_t>(impl_->queue.size());
    std::uint32_t active   = 0;
    for (const auto& slot : impl_->slots_) {
        if (slot->busy) ++active;
    }
    stats.active_requests = active;
    stats.active_request  = active > 0;
    return stats;
}

bool Engine::is_available() const {
    std::lock_guard lock(impl_->mu);
    return impl_->available;
}

void Engine::reset_memory_peaks() noexcept {}

}  // namespace qwengine
