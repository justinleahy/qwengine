#include "model/runtime.h"

#include "core/device.h"
#include "core/model_dims.h"
#include "core/safetensors.h"
#include "qwengine/types.h"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace qwengine::model {
namespace {

constexpr int32_t kDefaultDraftVocab = 32768;

// Rounds `n` up to the next multiple of 4096 (the per-slot state stride alignment).
constexpr std::size_t round_up_4k(std::size_t n) { return (n + 4095) & ~std::size_t(4095); }

}  // namespace

ModelRuntime::ModelRuntime(const RuntimeOptions& options) : options_(options) {
    if (options_.prefill_chunk < dims::kMaxStepTokens ||
        options_.prefill_chunk % dims::kMaxStepTokens != 0) {
        throw std::invalid_argument("prefill_chunk must be a positive multiple of " +
                                    std::to_string(dims::kMaxStepTokens));
    }
    if (options_.logit_rows < dims::kMaxStepTokens) options_.logit_rows = dims::kMaxStepTokens;
    if (options_.slots < 1 || options_.slots > 16) {
        throw std::invalid_argument("slots must be between 1 and 16");
    }
    slots_.resize(std::size_t(options_.slots));

    const auto t0 = std::chrono::steady_clock::now();
    config_       = ModelConfig::from_model_dir(options_.model_dir);
    if (options_.max_context > config_.max_positions) {
        throw std::invalid_argument("max_context exceeds model max_position_embeddings (" +
                                    std::to_string(config_.max_positions) + ")");
    }

    CUDA_CHECK(cudaSetDeviceFlags(cudaDeviceScheduleSpin | cudaDeviceMapHost));
    int least_prio = 0, greatest_prio = 0;
    CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&least_prio, &greatest_prio));
    CUDA_CHECK(cudaStreamCreateWithPriority(&stream_, cudaStreamNonBlocking, greatest_prio));
    CUDA_CHECK(cudaStreamCreateWithPriority(&bg_stream_, cudaStreamNonBlocking, least_prio));
    const int aux_prio = std::min(least_prio, greatest_prio + 1);
    CUDA_CHECK(cudaStreamCreateWithPriority(&aux_stream_, cudaStreamNonBlocking, aux_prio));

    const bool has_dflash = !options_.dflash_dir.empty();
    if (has_dflash) options_.mtp = false;

    try {
        SafetensorsModel sf(options_.model_dir);
        WeightsOptions wopt;
        wopt.dense_bf16       = options_.dense_bf16;
        wopt.load_mtp_experts = options_.mtp;
        wopt.read_threads     = options_.read_threads;
        weights_              = ModelWeights::load(sf, stream_, wopt);

        if (has_dflash) {
            dflash_weights_ =
                DFlashWeights::load(options_.dflash_dir, stream_, options_.dense_bf16);
        }

        if (options_.mtp || (has_dflash && options_.dflash_use_draft_head)) {
            const std::filesystem::path vocab_path = options_.model_dir / "draft-vocab.bin";
            std::error_code ec;
            const auto bytes = std::filesystem::file_size(vocab_path, ec);
            std::vector<int32_t> vocab;
            if (!ec && (bytes == 32768 * sizeof(int32_t) || bytes == 49152 * sizeof(int32_t))) {
                vocab.resize(bytes / sizeof(int32_t));
                std::ifstream in(vocab_path, std::ios::binary);
                if (!in.read(reinterpret_cast<char*>(vocab.data()), std::streamsize(bytes))) {
                    throw StartupError("cannot read " + vocab_path.string());
                }
            } else {
                // Qwen4 BPE IDs 0..N-33 are ordered by merge frequency rank; append the 32 core
                // control/special tokens (248044..248075: <|endoftext|>, <|im_end|>, </think>,
                // <tool_call>, etc.). 32,768 rows (64 MiB) or 49,152 rows (96 MiB) stay L2-resident
                // on RTX 5090 while target verification always uses the full 248,320-row lm_head.
                int32_t draft_vocab_size = kDefaultDraftVocab;
                if (has_dflash) {
                    if (const char* env = std::getenv("QWENGINE_DFLASH_DRAFT_VOCAB")) {
                        const int v = std::atoi(env);
                        if (v == 32768 || v == 49152) draft_vocab_size = v;
                    }
                }
                constexpr int32_t kSpecialBase  = 248044;
                constexpr int32_t kSpecialCount = 32;
                const int32_t bpe_count         = draft_vocab_size - kSpecialCount;
                vocab.resize(std::size_t(draft_vocab_size));
                for (int32_t i = 0; i < bpe_count; ++i) vocab[std::size_t(i)] = i;
                for (int32_t i = 0; i < kSpecialCount; ++i) {
                    vocab[std::size_t(bpe_count + i)] = kSpecialBase + i;
                }
            }
            weights_.build_draft_head(vocab, stream_);
            if (has_dflash) {
                dflash_in_draft_vocab_.assign(dims::kVocab, 0);
                for (int32_t id : vocab) {
                    if (id >= 0 && id < dims::kVocab) dflash_in_draft_vocab_[std::size_t(id)] = 1;
                }
                for (SequenceSlot& slot : slots_) {
                    slot.dflash_supp_stamp.assign(dims::kVocab, 0);
                    slot.dflash_supp_epoch = 1;
                }
                dflash_supp_stage_ = std::make_unique<PinnedHostBuffer>(
                    sizeof(int32_t) * (kernels::kDflashMaxSupplement + 4));
            }
            spdlog::info("Draft head: {} draft-vocabulary rows ({:.1f} MiB){}", vocab.size(),
                         double(vocab.size()) * dims::kHidden / double(1 << 20),
                         has_dflash ? " + 512-token per-sequence supplement" : "");
        }

        const int32_t eos =
            config_.eos_token_ids.empty() ? dims::kEosToken : config_.eos_token_ids.front();
        ple_store_ = std::make_unique<io::PleStore>(sf, eos);

        StateOptions sopt;
        sopt.max_context = options_.max_context;
        sopt.kv_format   = options_.kv;
        sopt.has_mtp     = options_.mtp;
        sopt.has_dflash  = has_dflash;
        // All slots' ModelStates are carved from ONE zero-filled device allocation at a fixed
        // stride, so every per-sequence device pointer of slot s equals slot 0's + s * stride.
        slot_stride_ = static_cast<std::int64_t>(round_up_4k(ModelState::device_bytes(sopt)));
        slot_states_ = DeviceBuffer(static_cast<std::size_t>(slot_stride_) * slots_.size());
        slot_states_.fill(0);
        for (std::size_t i = 0; i < slots_.size(); ++i) {
            slots_[i].state = std::make_unique<ModelState>(
                sopt, static_cast<unsigned char*>(slot_states_.p) + i * std::size_t(slot_stride_));
        }
        if (slots_.size() > 1) {
            // Startup-only invariant: slot 1's per-sequence objects sit exactly one stride away
            // from slot 0's, which is what batched kernels (P2-2..) rely on.
            const ModelState& a = *slots_[0].state;
            const ModelState& b = *slots_[1].state;
            const std::int64_t stride = slot_stride_;
            const auto check = [&](void* p0, void* p1, const char* field) {
                if (static_cast<std::int64_t>(reinterpret_cast<std::uintptr_t>(p1)) -
                    static_cast<std::int64_t>(reinterpret_cast<std::uintptr_t>(p0)) != stride) {
                    throw std::logic_error(std::string("slot stride invariant broken: ") + field);
                }
            };
            check(a.gdn_recurrent(0), b.gdn_recurrent(0), "gdn_recurrent(0)");
            check(a.qsa(0).kv.k, b.qsa(0).kv.k, "qsa(0).kv.k");
            check(a.qsa(0).ring, b.qsa(0).ring, "qsa(0).ring");
            check(a.ple_conv_state(), b.ple_conv_state(), "ple_conv_state()");
            if (a.has_dflash()) {
                check(a.dflash_k_ring(0), b.dflash_k_ring(0), "dflash_k_ring(0)");
            }
        }

        WorkspaceOptions wsopt;
        wsopt.max_tokens = options_.prefill_chunk;
        wsopt.logit_rows = options_.logit_rows;
        wsopt.max_blocks = (slots_[0].state->capacity() + 3) / 4;
        wsopt.dense_bf16 = options_.dense_bf16;
        wsopt.has_dflash = has_dflash;
        workspace_       = std::make_unique<WorkspaceBuffer>(wsopt);

        cublas_ = std::make_unique<kernels::CublasLtContext>();

        // Keep the 19.07 GiB PLE table directly in VRAM on 48-96+ GB GPUs (zero page faults,
        // zero host gather, zero PCIe traffic). On 32 GB GPUs, stay on mmap + parallel gather +
        // background sequential page-cache pre-warming.
        int force_ple_vram = -1;
        if (const char* env = std::getenv("QWENGINE_PLE_VRAM")) {
            if (std::strcmp(env, "0") == 0) force_ple_vram = 0;
            else if (std::strcmp(env, "1") == 0) force_ple_vram = 1;
        }
        std::size_t free_vram = 0, total_vram = 0;
        CUDA_CHECK(cudaMemGetInfo(&free_vram, &total_vram));
        const std::uint64_t ple_total_bytes = ple_store_->table_bytes();
        const bool load_ple_vram =
            (force_ple_vram == 1) ||
            (force_ple_vram != 0 && free_vram >= ple_total_bytes + (2ULL << 30));

        if (load_ple_vram) {
            const auto t_ple = std::chrono::steady_clock::now();
            ple_vram_        = DeviceBuffer(static_cast<std::size_t>(ple_total_bytes));
            const std::size_t sbytes = static_cast<std::size_t>(ple_store_->shard_bytes());
            PinnedHostBuffer stage[2] = {PinnedHostBuffer(sbytes), PinnedHostBuffer(sbytes)};
            cudaEvent_t copy_done[2]  = {nullptr, nullptr};
            CUDA_CHECK(cudaEventCreateWithFlags(&copy_done[0], cudaEventDisableTiming));
            CUDA_CHECK(cudaEventCreateWithFlags(&copy_done[1], cudaEventDisableTiming));
            try {
                auto* dst_base = static_cast<std::uint8_t*>(ple_vram_.p);
                for (int s = 0; s < io::kNgramShards; ++s) {
                    const int slot = s & 1;
                    if (s >= 2) CUDA_CHECK(cudaEventSynchronize(copy_done[slot]));
                    ple_store_->read_shard(s, stage[slot].data());
                    CUDA_CHECK(cudaMemcpyAsync(dst_base + std::size_t(s) * sbytes,
                                               stage[slot].data(), sbytes, cudaMemcpyHostToDevice,
                                               stream_));
                    CUDA_CHECK(cudaEventRecord(copy_done[slot], stream_));
                }
                CUDA_CHECK(cudaStreamSynchronize(stream_));
            } catch (...) {
                cudaEventDestroy(copy_done[0]);
                cudaEventDestroy(copy_done[1]);
                throw;
            }
            cudaEventDestroy(copy_done[0]);
            cudaEventDestroy(copy_done[1]);

            const io::PleParams& pp    = ple_store_->params();
            ple_device_table_.data     = static_cast<const std::uint8_t*>(ple_vram_.p);
            ple_device_table_.eos      = pp.eos;
            ple_device_table_.weight_scale = pp.weight_scale;
            std::copy_n(pp.multipliers, 3, ple_device_table_.multipliers);
            std::copy_n(pp.head_sizes, io::kNgramHeads, ple_device_table_.head_sizes);
            std::copy_n(pp.head_offsets, io::kNgramHeads, ple_device_table_.head_offsets);
            ple_store_->release_host_mappings();

            const double ple_secs =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t_ple).count();
            spdlog::info("loaded PLE table into VRAM ({:.2f} GiB in {:.2f} s)",
                         double(ple_total_bytes) / double(1ULL << 30), ple_secs);
        } else {
            const std::size_t ple_bytes =
                std::size_t(options_.prefill_chunk) * dims::kPleHeads * dims::kPleRowBytes;
            ple_buf_ = MappedHostBuffer(ple_bytes);
            ple_store_->start_background_prewarm();
        }
        input_staging_ = std::make_unique<PinnedHostBuffer>(
            sizeof(int32_t) * (2 * std::size_t(options_.prefill_chunk) + 64));
    } catch (const std::exception& e) {
        const std::string what = e.what();
        if (what.find("out of memory") != std::string::npos ||
            what.find("cudaMalloc") != std::string::npos) {
            throw StartupError("not enough GPU memory for qwengine (" + what +
                               "); stop other GPU processes or lower --ctx / --prefill-chunk");
        }
        throw;
    }

    ForwardContext ctx;
    ctx.weights          = &weights_;
    ctx.state            = slots_[0].state.get();
    ctx.ws               = &workspace_->get();
    ctx.ple_rows         = ple_in_vram() ? nullptr : ple_staging_device();
    ctx.ple_weight_scale = ple_store_->weight_scale();
    ctx.ple_device_table = ple_device_table_;
    ctx.dense_bf16       = options_.dense_bf16;
    ctx.fp8_path         = options_.fp8_path;
    ctx.cublas           = cublas_.get();
    ctx.bg_stream        = bg_stream_;
    ctx.aux_stream       = aux_stream_;
    ctx.dflash           = has_dflash ? &dflash_weights_ : nullptr;
    forward_             = std::make_unique<Forward>(ctx);

    for (std::size_t i = 0; i < slots_.size(); ++i) {
        active_ = int32_t(i);
        reset_sequence();
    }
    active_ = 0;
    const double secs =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    spdlog::info("runtime ready in {:.1f} s: {}", secs, summary());
}

ModelRuntime::~ModelRuntime() {
    if (stream_) {
        cudaStreamSynchronize(stream_);
        forward_.reset();
        if (bg_stream_) {
            cudaStreamSynchronize(bg_stream_);
            cudaStreamDestroy(bg_stream_);
        }
        if (aux_stream_) {
            cudaStreamSynchronize(aux_stream_);
            cudaStreamDestroy(aux_stream_);
        }
        cudaStreamDestroy(stream_);
    }
}

void ModelRuntime::reset_sequence() {
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    cur().state->reset(stream_);
    const int32_t eos =
        config_.eos_token_ids.empty() ? dims::kEosToken : config_.eos_token_ids.front();
    cur().history   = io::NgramHistory::start(eos);
    cur().position  = 0;
    cur().last_rows = 0;
    reset_dflash_supplement();
}

void ModelRuntime::reset_dflash_supplement(std::span<const int32_t> seed_tokens) {
    if (dflash_in_draft_vocab_.empty()) return;
    SequenceSlot& s = cur();
    if (++s.dflash_supp_epoch == 0) {
        std::fill(s.dflash_supp_stamp.begin(), s.dflash_supp_stamp.end(), 0u);
        s.dflash_supp_epoch = 1;
    }
    s.dflash_supp_count     = 0;
    s.dflash_supp_write_pos = 0;
    s.dflash_supp_dirty     = true;
    if (!seed_tokens.empty()) note_dflash_tokens(seed_tokens);
}

void ModelRuntime::note_dflash_tokens(std::span<const int32_t> tokens) {
    note_dflash_tokens(cur(), tokens);
}

void ModelRuntime::note_dflash_tokens(SequenceSlot& s, std::span<const int32_t> tokens) {
    if (dflash_in_draft_vocab_.empty()) return;
    const uint32_t ep = s.dflash_supp_epoch;
    for (const int32_t tok : tokens) {
        if (tok < 0 || tok >= dims::kVocab) continue;
        if (dflash_in_draft_vocab_[std::size_t(tok)]) continue;
        if (s.dflash_supp_stamp[std::size_t(tok)] == ep) continue;
        if (s.dflash_supp_count < kernels::kDflashMaxSupplement) {
            s.dflash_supp_ids[std::size_t(s.dflash_supp_count++)] = tok;
        } else {
            const int32_t old_tok = s.dflash_supp_ids[std::size_t(s.dflash_supp_write_pos)];
            s.dflash_supp_stamp[std::size_t(old_tok)]             = 0u;
            s.dflash_supp_ids[std::size_t(s.dflash_supp_write_pos)] = tok;
            s.dflash_supp_write_pos = (s.dflash_supp_write_pos + 1) % kernels::kDflashMaxSupplement;
        }
        s.dflash_supp_stamp[std::size_t(tok)] = ep;
        s.dflash_supp_dirty                   = true;
    }
}

void ModelRuntime::sync_dflash_supplement(cudaStream_t s) {
    SequenceSlot& slot = cur();
    if (!slot.dflash_supp_dirty || dflash_in_draft_vocab_.empty() || !dflash_supp_stage_) return;
    auto* stage = static_cast<int32_t*>(dflash_supp_stage_->data());
    stage[0]    = slot.dflash_supp_count;
    if (slot.dflash_supp_count > 0) {
        std::memcpy(stage + 4, slot.dflash_supp_ids.data(),
                    sizeof(int32_t) * std::size_t(slot.dflash_supp_count));
        CUDA_CHECK(cudaMemcpyAsync(ws().dflash_supp_ids, stage + 4,
                                   sizeof(int32_t) * std::size_t(slot.dflash_supp_count),
                                   cudaMemcpyHostToDevice, s));
    }
    CUDA_CHECK(cudaMemcpyAsync(ws().dflash_supp_count, stage, sizeof(int32_t),
                               cudaMemcpyHostToDevice, s));
    slot.dflash_supp_dirty = false;
}

uint32_t ModelRuntime::next_seq() {
    ++cur().seq;
    if (cur().seq == 0) cur().seq = 1;
    return cur().seq;
}

void ModelRuntime::commit(std::span<const int32_t> tokens) {
    const int32_t eos =
        config_.eos_token_ids.empty() ? dims::kEosToken : config_.eos_token_ids.front();
    cur().history = cur().history.advanced(tokens.data(), int(tokens.size()), eos);
    cur().position += int32_t(tokens.size());
    note_dflash_tokens(tokens);
}

SequenceSlot& ModelRuntime::slot(int32_t i) {
    if (i < 0 || i >= int32_t(slots_.size())) throw std::out_of_range("slot index");
    return slots_[std::size_t(i)];
}

const SequenceSlot& ModelRuntime::slot(int32_t i) const {
    if (i < 0 || i >= int32_t(slots_.size())) throw std::out_of_range("slot index");
    return slots_[std::size_t(i)];
}

ModelState& ModelRuntime::slot_state(int32_t i) { return *slot(i).state; }

int32_t ModelRuntime::slot_position(int32_t i) const { return slot(i).position; }

const io::NgramHistory& ModelRuntime::slot_history(int32_t i) const { return slot(i).history; }

void ModelRuntime::commit_slot(int32_t i, std::span<const int32_t> tokens) {
    SequenceSlot& s = slot(i);
    const int32_t eos =
        config_.eos_token_ids.empty() ? dims::kEosToken : config_.eos_token_ids.front();
    s.history = s.history.advanced(tokens.data(), int(tokens.size()), eos);
    s.position += int32_t(tokens.size());
    note_dflash_tokens(s, tokens);
}

void ModelRuntime::prefill(std::span<const int32_t> tokens, const PrefillHooks* hooks,
                           std::optional<int32_t> next_token) {
    if (tokens.empty()) return;
    if (cur().position + int64_t(tokens.size()) > options_.max_context) {
        throw std::length_error("prompt exceeds the context capacity");
    }
    note_dflash_tokens(tokens);
    std::size_t done = 0;
    while (done < tokens.size()) {
        int32_t T =
            int32_t(std::min<std::size_t>(std::size_t(options_.prefill_chunk), tokens.size() - done));
        // Snapshot hooks see exact 4096-token boundaries even with nondivisor chunk sizes.
        if (hooks && hooks->after_chunk) T = std::min(T, 4096 - cur().position % 4096);
        const bool last     = done + std::size_t(T) == tokens.size();
        const bool has_next = !last || next_token.has_value();
        const int32_t next  = last ? next_token.value_or(0) : tokens[done + std::size_t(T)];
        prefill_chunk(tokens.data() + done, T, has_next, next, hooks);
        done += std::size_t(T);
    }
}

void ModelRuntime::prefill_chunk(const int32_t* tokens, int32_t T, bool has_next, int32_t next,
                                 const PrefillHooks* hooks) {
    Workspace& w     = ws();
    const int32_t p0 = cur().position;

    auto* stage = static_cast<int32_t*>(input_staging_->data());
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    std::memcpy(stage, tokens, sizeof(int32_t) * std::size_t(T));
    stage[T]     = has_next ? next : 0;
    int32_t* pos = stage + T + 1;
    for (int32_t t = 0; t < T; ++t) pos[t] = p0 + t;
    CUDA_CHECK(cudaMemcpyAsync(w.tokens, stage, sizeof(int32_t) * std::size_t(T + 1),
                               cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(w.positions, pos, sizeof(int32_t) * std::size_t(T),
                               cudaMemcpyHostToDevice, stream_));

    // Gather FP8 PLE rows from host RAM/mmap into host-mapped pinned staging before layer 1
    // (skipped completely when the PLE table is VRAM-resident).
    if (ple_in_vram()) {
        ple_store_->note_lookups(static_cast<std::uint64_t>(T) * io::kNgramHeads);
    } else {
        ple_store_->gather_tokens(tokens, T, cur().history, ple_staging_host());
    }

    StepIo io;
    io.T             = T;
    io.tokens        = w.tokens;
    io.positions     = w.positions;
    io.pass          = Pass::Prefill;
    io.last_position = p0 + T - 1;
    io.ple_prev1     = cur().history.prev1;
    io.ple_prev2     = cur().history.prev2;

    forward_->embed(io, stream_);
    if (hooks && hooks->after_layer) {
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        hooks->after_layer(-1, p0, T);
    }
    for (int32_t l = 0; l < dims::kLayers; ++l) {
        forward_->layer(l, io, stream_);
        if (hooks && hooks->after_layer) {
            CUDA_CHECK(cudaStreamSynchronize(stream_));
            hooks->after_layer(l, p0, T);
        }
    }
    if (hooks && hooks->on_logits) {
        forward_->final_mixer(weights_.mixer(), w.X, T, w.mix, stream_);
        for (int32_t r0 = 0; r0 < T; r0 += options_.logit_rows) {
            const int32_t rows = std::min(options_.logit_rows, T - r0);
            forward_->lm_head(w.mix + std::size_t(r0) * dims::kHidden, rows, w.logits, stream_);
            CUDA_CHECK(cudaStreamSynchronize(stream_));
            hooks->on_logits(p0 + r0, rows, w.logits);
        }
    }
    if (options_.mtp) {
        const int32_t cols = has_next ? T : T - 1;
        if (cols > 0) {
            StepIo mio        = io;
            mio.T             = cols;
            mio.tokens        = w.tokens + 1;
            mio.last_position = p0 + cols - 1;
            forward_->mtp_layer_prefill(w.X, mio, stream_);
        }
    }
    if (dflash_weights_.loaded()) {
        forward_->dflash_context_materialize(T, nullptr, nullptr, p0, stream_);
    }
    CUDA_CHECK(cudaStreamSynchronize(stream_));

    const int32_t eos =
        config_.eos_token_ids.empty() ? dims::kEosToken : config_.eos_token_ids.front();
    // Re-read through cur() for every per-slot field: a PrefillHooks::after_chunk callback may
    // temporarily switch to another slot and switch back, so no per-slot reference survives a
    // hook call.
    cur().history   = cur().history.advanced(tokens, T, eos);
    cur().position += T;
    cur().last_rows = T;
    if (hooks && hooks->after_chunk) hooks->after_chunk(cur().position);
}

std::size_t ModelRuntime::snapshot_bytes() const {
    std::size_t total = 0;
    for (const auto& r : cur().state->snapshot_regions()) total += (r.bytes + 255) / 256 * 256;
    return total;
}

void ModelRuntime::snapshot_to(void* host) const {
    auto* dst = static_cast<unsigned char*>(host);
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    for (const auto& r : cur().state->snapshot_regions()) {
        CUDA_CHECK(cudaMemcpyAsync(dst, r.data, r.bytes, cudaMemcpyDeviceToHost, stream_));
        dst += (r.bytes + 255) / 256 * 256;
    }
    CUDA_CHECK(cudaStreamSynchronize(stream_));
}

void ModelRuntime::restore_from(const void* host, int32_t position,
                                const io::NgramHistory& history) {
    if (position < 0 || position > options_.max_context) {
        throw std::out_of_range("snapshot position");
    }
    const auto* src = static_cast<const unsigned char*>(host);
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    for (const auto& r : cur().state->snapshot_regions()) {
        CUDA_CHECK(cudaMemcpyAsync(r.data, src, r.bytes, cudaMemcpyHostToDevice, stream_));
        src += (r.bytes + 255) / 256 * 256;
    }
    const kernels::GdnStepControl control{0, 0, 0, 0};
    CUDA_CHECK(cudaMemcpyAsync(cur().state->gdn_control(), &control, sizeof(control),
                               cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    cur().position  = position;
    cur().history   = history;
    cur().last_rows = 0;
}

std::string ModelRuntime::summary() const {
    constexpr double kGiB = double(1ull << 30);
    std::ostringstream o;
    o << std::fixed << std::setprecision(2)
      << "dense " << double(weights_.dense_vram_bytes()) / kGiB << " GiB, "
      << "NVFP4 experts " << double(weights_.experts_vram_bytes()) / kGiB << " GiB, "
      << "state " << double(state_bytes_total()) / kGiB << " GiB"
      << (slots_.size() > 1 ? " (all slots)" : "") << ", "
      << "workspace " << double(workspace_->bytes()) / kGiB << " GiB, "
      << "PLE " << (ple_in_vram() ? "vram " : "mmap ")
      << double(ple_store_->table_bytes()) / kGiB << " GiB, "
      << "ctx " << options_.max_context << (slots_.size() > 1 ? "/slot" : "") << ", chunk " << options_.prefill_chunk << ", kv "
      << (options_.kv == kernels::QsaKvFormat::K8V4   ? "k8v4"
          : options_.kv == kernels::QsaKvFormat::K8V8 ? "k8v8"
                                                      : "bf16")
      << ", dense " << (options_.dense_bf16 ? "bf16" : "fp8")
      << ", mtp " << (options_.mtp ? "on" : "off")
      << ", slots " << options_.slots;
    if (dflash_weights_.loaded()) {
        o << ", dflash2 " << double(dflash_weights_.vram_bytes()) / kGiB << " GiB";
    }
    return o.str();
}

}  // namespace qwengine::model
