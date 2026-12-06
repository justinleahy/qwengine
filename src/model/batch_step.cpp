#include "model/batch_step.h"

#include "core/device.h"
#include "core/model_dims.h"
#include "io/ple_store.h"
#include "kernels/head/head.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <set>
#include <stdexcept>

namespace qwengine::model {
namespace k = qwengine::kernels;

namespace {

constexpr std::size_t kAlign = 256;
constexpr std::size_t align_up(std::size_t v) { return (v + kAlign - 1) / kAlign * kAlign; }

// PLE staging stride: PleStore::gather_tokens lays T tokens out as T contiguous [kNgramHeads]
// groups of kNgramRowBytes FP8 bytes (src/io/ple_store.h: "[T][16][128], T * 2048 bytes"), so one
// token occupies kNgramHeads * kNgramRowBytes = 2048 bytes and one row of a batch = one token.
constexpr std::size_t kPleTokenBytes =
    std::size_t(io::kNgramHeads) * std::size_t(io::kNgramRowBytes);

struct DevLayout {
    std::size_t in, out, total;
};

DevLayout dev_layout() {
    DevLayout l{};
    std::size_t off = 0;
    l.in    = off; off = align_up(off + sizeof(BatchInDev));
    l.out   = off; off = align_up(off + sizeof(BatchOutDev));
    l.total = off;
    return l;
}

static_assert(sizeof(BatchInDev) % 16 == 0, "BatchInDev must be a multiple of 16 bytes");
static_assert(sizeof(BatchOutDev) % 16 == 0, "BatchOutDev must be a multiple of 16 bytes");

}  // namespace

BatchStepRunner::BatchStepRunner(ModelRuntime& rt, bool use_graphs, bool dflash)
    : rt_(rt), use_graphs_(use_graphs), dflash_(dflash) {
    if (dflash_ && !rt_.has_dflash()) {
        throw std::invalid_argument("BatchStepRunner: DFlash2 requires runtime DFlash2");
    }
    const DevLayout l = dev_layout();
    dev_              = DeviceBuffer(l.total);
    dev_.fill(0);
    auto* b            = static_cast<unsigned char*>(dev_.p);
    in_dev_            = reinterpret_cast<BatchInDev*>(b + l.in);
    out_dev_           = reinterpret_cast<BatchOutDev*>(b + l.out);
    host_              = MappedHostBuffer(align_up(sizeof(BatchInDev)) + align_up(sizeof(BatchOutDev)));
    in_host_           = static_cast<BatchInDev*>(host_.data());
    out_host_          = reinterpret_cast<BatchOutDev*>(
        static_cast<unsigned char*>(host_.data()) + align_up(sizeof(BatchInDev)));
    in_mapped_         = static_cast<const BatchInDev*>(host_.device_ptr());
    out_mapped_        = reinterpret_cast<BatchOutDev*>(
        static_cast<unsigned char*>(host_.device_ptr()) + align_up(sizeof(BatchInDev)));
}

void BatchStepRunner::reset_graphs() {
    for (auto& g : graphs_) g.reset();
}

void BatchStepRunner::enqueue(int32_t rows, cudaStream_t s) {
    Forward& fwd  = rt_.forward();
    Workspace& ws = rt_.ws();
    // A plain (non-PDL) kernel: everything it writes (tokens, positions, row_slot, ple_history,
    // configs) is settled for every later kernel of the step. The batched kernels read row_slot /
    // positions before their pdl_wait, so this ordering is what makes them safe.
    step_copy(in_dev_, in_mapped_, sizeof(BatchInDev), s);

    StepIo io;
    io.T               = rows;
    io.tokens          = in_dev_->tokens;
    io.positions       = in_dev_->positions;
    io.pass            = Pass::Batch;
    io.ple_history_dev = &in_dev_->ple_history[0][0];
    io.row_slot        = in_dev_->row_slot;
    io.slot_stride     = rt_.slot_stride();
    io.batch_state0    = &rt_.slot_state(0);
    fwd.embed(io, s);
    for (int32_t l = 0; l < dims::kLayers; ++l) fwd.layer(l, io, s);
    fwd.final_mixer(rt_.weights().mixer(), ws.X, rows, ws.mix, s);
    fwd.lm_head(ws.mix, rows, ws.logits, s);
    k::sample_batched(ws.logits, rows, dims::kVocab, in_dev_->configs, in_dev_->positions,
                      k::kSamplePurposeDecode, out_dev_->tokens, ws.sample_ws, ws.sample_ws_bytes, s);
    if (dflash_) {
        fwd.dflash_context_materialize_batched(rows, in_dev_->positions, in_dev_->row_slot,
                                               rt_.slot_stride(), rt_.slot_state(0), s);
    }
    fwd.join_background(s);
    step_copy(out_mapped_, out_dev_, sizeof(BatchOutDev), s);
}

void BatchStepRunner::launch_or_capture(int32_t rows, cudaStream_t s) {
    auto& graph = graphs_[std::size_t(rows)];
    if (use_graphs_ && !graph) {
        DecodeGraphDefinition def;
        def.capture(s, [&] { enqueue(rows, s); });
        graph = std::make_unique<DecodeGraphExecutable>();
        graph->instantiate(def);
        graph->upload(s);
        CUDA_CHECK(cudaStreamSynchronize(s));
    }
    if (graph) {
        graph->launch(s);
    } else {
        enqueue(rows, s);
    }
}

void BatchStepRunner::warmup_graphs() {
    if (!use_graphs_) return;
    cudaStream_t s = rt_.stream();
    std::memset(in_host_, 0, sizeof(BatchInDev));
    std::memset(out_host_, 0, sizeof(BatchOutDev));
    try {
        for (int32_t rows = 2; rows <= dims::kMaxGraphWidth; ++rows) {
            auto& graph = graphs_[std::size_t(rows)];
            if (graph) continue;
            DecodeGraphDefinition def;
            def.capture(s, [&] { enqueue(rows, s); });
            auto g = std::make_unique<DecodeGraphExecutable>();
            g->instantiate(def);
            g->upload(s);
            graph = std::move(g);
        }
        CUDA_CHECK(cudaStreamSynchronize(s));
    } catch (...) {
        reset_graphs();
        throw;
    }
}

std::array<int32_t, dims::kMaxGraphWidth> BatchStepRunner::step(std::span<const BatchRow> rows,
                                                               double* seconds) {
    const int32_t n = int32_t(rows.size());
    if (n < 1 || n > dims::kMaxGraphWidth) {
        throw std::invalid_argument("BatchStepRunner::step: rows must be in [1, 8]");
    }
    const int32_t max_context = rt_.options().max_context;
    cudaStream_t s            = rt_.stream();
    // The batch never goes through select_slot (which syncs on a slot switch), so drain earlier
    // work first: a prefill chunk may still be reading the shared PLE staging buffer.
    CUDA_CHECK(cudaStreamSynchronize(s));
    std::memset(in_host_, 0, sizeof(BatchInDev));
    std::set<int32_t> seen;
    for (int32_t r = 0; r < n; ++r) {
        const BatchRow& row = rows[std::size_t(r)];
        if (!seen.insert(row.slot).second) {
            throw std::invalid_argument("BatchStepRunner::step: duplicate slot");
        }
        const int32_t pos = rt_.slot_position(row.slot);  // bounds-checked
        if (pos + 1 > max_context) {
            throw std::length_error("batched step exceeds the context capacity");
        }
        if (row.config == nullptr) {
            throw std::invalid_argument("BatchStepRunner::step: null sampling config");
        }
        in_host_->tokens[r]         = row.anchor;
        in_host_->positions[r]      = pos;
        in_host_->row_slot[r]       = row.slot;
        const io::NgramHistory& h   = rt_.slot_history(row.slot);
        in_host_->ple_history[r][0] = h.prev1;
        in_host_->ple_history[r][1] = h.prev2;
        in_host_->configs[r]        = row.config;
    }

    const auto t0 = std::chrono::steady_clock::now();
    // Gather n * 2048 B of FP8 PLE rows from mmap/RAM into device-mapped host memory before launch
    // (skipped completely when the PLE table is VRAM-resident). One batch row = one token.
    if (rt_.ple_in_vram()) {
        rt_.ple_store().note_lookups(static_cast<std::uint64_t>(n) * io::kNgramHeads);
    } else {
        for (int32_t r = 0; r < n; ++r) {
            const int32_t tok        = in_host_->tokens[r];
            const io::NgramHistory& h = rt_.slot_history(rows[std::size_t(r)].slot);
            rt_.ple_store().gather_tokens(&tok, 1, h,
                                          rt_.ple_staging_host() + std::size_t(r) * kPleTokenBytes);
        }
    }

    launch_or_capture(n, s);
    CUDA_CHECK(cudaStreamSynchronize(s));
    const double secs =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (seconds != nullptr) *seconds = secs;

    std::array<int32_t, dims::kMaxGraphWidth> out{};
    for (int32_t r = 0; r < n; ++r) {
        out[std::size_t(r)] = out_host_->tokens[r];
        const int32_t anchor = in_host_->tokens[r];
        rt_.commit_slot(rows[std::size_t(r)].slot, {&anchor, 1});
    }
    return out;
}

}  // namespace qwengine::model