// Unit tests for the Phase 2 batched decode kernels: every batched launch must be bit-exact per
// row against the existing single-sequence T = 1 kernels run on that row's slot alone.
#include "core/device.h"
#include "core/model_dims.h"
#include "kernels/dflash/dflash.h"
#include "kernels/gdn/gdn.h"
#include "kernels/head/head.h"
#include "kernels/ple/ple.h"
#include "kernels/qsa/qsa.h"
#include "kernels/qsa/qsa_common.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace qwengine;
using namespace qwengine::kernels;

namespace {

constexpr std::int32_t kSlots = 3;
constexpr std::int32_t kLayer = 5;

std::size_t round_up(std::size_t value, std::size_t alignment) {
    return ((value + alignment - 1) / alignment) * alignment;
}

// Deterministic pseudo-random stream (same values on every run and every machine).
std::uint32_t next_rand(std::uint32_t& state) {
    state = state * 1664525u + 1013904223u;
    return state;
}

float uniform_pm_half(std::uint32_t& state) {
    return static_cast<float>(next_rand(state)) / 4294967296.0f - 0.5f;
}

void check_bit_exact(const char* name, const void* got_dev, const void* ref_dev,
                     std::size_t bytes) {
    std::vector<unsigned char> got(bytes);
    std::vector<unsigned char> ref(bytes);
    CUDA_CHECK(cudaMemcpy(got.data(), got_dev, bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(ref.data(), ref_dev, bytes, cudaMemcpyDeviceToHost));
    if (got != ref) {
        const std::size_t i = std::memcmp(got.data(), ref.data(), bytes);
        std::fprintf(stderr, "FAIL %s: mismatch at byte %zu (got 0x%02x, ref 0x%02x)\n", name, i,
                     static_cast<unsigned>(got[i]), static_cast<unsigned>(ref[i]));
        std::exit(1);
    }
}

void test_gdn_batched() {
    constexpr std::int32_t kMaxRows = 3;
    const std::size_t pool_bytes = gdn_state_pool_bytes(1);
    const std::size_t rec_bytes  = gdn_state_slot_recurrent_bytes();
    const std::size_t conv_bytes = gdn_state_slot_conv_bytes();
    const std::size_t ctrl_off   = round_up(pool_bytes, 256);
    const std::size_t stride     = round_up(pool_bytes + 256, 4096);
    const std::size_t buf_bytes  = static_cast<std::size_t>(kSlots) * stride;

    void* base_dev = nullptr;
    void* ref_dev  = nullptr;
    CUDA_CHECK(cudaMalloc(&base_dev, buf_bytes));
    CUDA_CHECK(cudaMalloc(&ref_dev, buf_bytes));

    // Initial slot images on the host: every slot's recurrent FP32 and conv BF16 state is
    // deterministic noise in [-0.5, 0.5]; the region between is padding and every
    // GdnStepControl is {0, 0, 0, 0} (zero fill).
    std::vector<std::uint16_t> host(buf_bytes / 2, 0);
    std::uint32_t rng = 0x1234567u;
    // Recurrent region offset inside a slot's pool image (pool layout puts conv after recurrent,
    // both 256-aligned; derive from a probe bind on the host-side layout via the device bind).
    const GdnStatePool probe = gdn_state_pool_bind(base_dev, pool_bytes, 1);
    const std::size_t rec_off =
        reinterpret_cast<const char*>(probe.recurrent) - reinterpret_cast<const char*>(base_dev);
    const std::size_t conv_off =
        reinterpret_cast<const char*>(probe.conv) - reinterpret_cast<const char*>(base_dev);
    float* host_f = reinterpret_cast<float*>(host.data());
    for (std::int32_t s = 0; s < kSlots; ++s) {
        const std::size_t base = static_cast<std::size_t>(s) * stride;
        for (std::size_t i = 0; i < rec_bytes / 4; ++i) {
            host_f[(base + rec_off + i * 4) / 4] = uniform_pm_half(rng);
        }
        for (std::size_t i = 0; i < conv_bytes / 2; ++i) {
            const __nv_bfloat16 v = __float2bfloat16(uniform_pm_half(rng));
            host[(base + conv_off + i * 2) / 2] =
                *reinterpret_cast<const std::uint16_t*>(&v);
        }
    }
    CUDA_CHECK(cudaMemcpy(base_dev, host.data(), buf_bytes, cudaMemcpyHostToDevice));

    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));

    // Shared inputs (state is reset before every case, inputs stay fixed).
    constexpr std::int32_t kRows = kMaxRows;
    std::vector<__nv_bfloat16> h_qkvz(static_cast<std::size_t>(kRows) * gdn_dims::kQkvzLd);
    std::vector<float> h_conv_w(static_cast<std::size_t>(gdn_dims::kConvChannels) * 4);
    std::vector<float> h_g(static_cast<std::size_t>(kRows) * gdn_dims::kValueHeads);
    std::vector<float> h_beta(static_cast<std::size_t>(kRows) * gdn_dims::kValueHeads);
    for (auto& v : h_qkvz) v = __float2bfloat16(uniform_pm_half(rng));
    for (auto& v : h_conv_w) v = uniform_pm_half(rng);
    for (std::int32_t r = 0; r < kRows; ++r) {
        for (std::int32_t h = 0; h < gdn_dims::kValueHeads; ++h) {
            const std::size_t i = static_cast<std::size_t>(r) * gdn_dims::kValueHeads + h;
            h_g[i]    = -0.01f - 0.09f * (static_cast<float>(next_rand(rng)) / 4294967296.0f);
            h_beta[i] = 0.01f + 0.98f * (static_cast<float>(next_rand(rng)) / 4294967296.0f);
        }
    }
    __nv_bfloat16* d_qkvz = nullptr;
    float* d_conv_w       = nullptr;
    float* d_g            = nullptr;
    float* d_beta         = nullptr;
    CUDA_CHECK(cudaMalloc(&d_qkvz, h_qkvz.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_conv_w, h_conv_w.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_g, h_g.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_beta, h_beta.size() * sizeof(float)));
    CUDA_CHECK(
        cudaMemcpy(d_qkvz, h_qkvz.data(), h_qkvz.size() * sizeof(__nv_bfloat16),
                   cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_conv_w, h_conv_w.data(), h_conv_w.size() * sizeof(float),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(
        cudaMemcpy(d_g, h_g.data(), h_g.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(
        cudaMemcpy(d_beta, h_beta.data(), h_beta.size() * sizeof(float), cudaMemcpyHostToDevice));

    std::int32_t* d_row_slot = nullptr;
    CUDA_CHECK(cudaMalloc(&d_row_slot, sizeof(std::int32_t) * 8));

    __nv_bfloat16* got_conv = nullptr;
    __nv_bfloat16* got_core = nullptr;
    __nv_bfloat16* ref_conv = nullptr;
    __nv_bfloat16* ref_core = nullptr;
    CUDA_CHECK(cudaMalloc(&got_conv,
                          static_cast<std::size_t>(kRows) * gdn_dims::kConvChannels *
                              sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&got_core,
                          static_cast<std::size_t>(kRows) * gdn_dims::kValueDim *
                              sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&ref_conv,
                          static_cast<std::size_t>(kRows) * gdn_dims::kConvChannels *
                              sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&ref_core,
                          static_cast<std::size_t>(kRows) * gdn_dims::kValueDim *
                              sizeof(__nv_bfloat16)));

    auto slot_pool = [&](void* buf, std::int32_t slot) {
        return gdn_state_pool_bind(static_cast<char*>(buf) + static_cast<std::size_t>(slot) * stride,
                                   pool_bytes, 1);
    };
    auto slot_control = [&](void* buf, std::int32_t slot) {
        return reinterpret_cast<GdnStepControl*>(
            static_cast<char*>(buf) + static_cast<std::size_t>(slot) * stride + ctrl_off);
    };

    auto run_case = [&](const char* name, std::int32_t rows, const std::int32_t* slots) {
        // Reset both buffers to the initial image so every case starts identically.
        CUDA_CHECK(cudaMemcpy(base_dev, host.data(), buf_bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(ref_dev, host.data(), buf_bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_row_slot, slots, sizeof(std::int32_t) * static_cast<std::size_t>(rows),
                              cudaMemcpyHostToDevice));

        // Reference: one single-sequence launch per row on the reference buffer. Rows use
        // distinct slots, so the per-row order is irrelevant.
        for (std::int32_t r = 0; r < rows; ++r) {
            const GdnStatePool pool      = slot_pool(ref_dev, slots[r]);
            const GdnStepControl* control = slot_control(ref_dev, slots[r]);
            __nv_bfloat16* conv_row = ref_conv + static_cast<std::size_t>(r) *
                                                       gdn_dims::kConvChannels;
            gdn_conv_decode(d_qkvz + static_cast<std::size_t>(r) * gdn_dims::kQkvzLd, d_conv_w,
                            pool, kLayer, control, conv_row, stream);
            gdn_recurrent_decode(conv_row,
                                 d_g + static_cast<std::size_t>(r) * gdn_dims::kValueHeads,
                                 d_beta + static_cast<std::size_t>(r) * gdn_dims::kValueHeads,
                                 pool, kLayer, control,
                                 ref_core + static_cast<std::size_t>(r) * gdn_dims::kValueDim,
                                 stream);
        }

        // Batched: both kernels on the original buffer.
        const GdnStatePool pool0       = slot_pool(base_dev, 0);
        const GdnStepControl* control0 = slot_control(base_dev, 0);
        gdn_conv_decode_batched(d_qkvz, d_conv_w, pool0, kLayer, control0, d_row_slot,
                                static_cast<std::int64_t>(stride), rows, got_conv, stream);
        gdn_recurrent_decode_batched(got_conv, d_g, d_beta, pool0, kLayer, control0, d_row_slot,
                                     static_cast<std::int64_t>(stride), rows, got_core, stream);

        CUDA_CHECK(cudaStreamSynchronize(stream));

        const std::size_t conv_out_bytes =
            static_cast<std::size_t>(rows) * gdn_dims::kConvChannels * sizeof(__nv_bfloat16);
        const std::size_t core_bytes =
            static_cast<std::size_t>(rows) * gdn_dims::kValueDim * sizeof(__nv_bfloat16);
        check_bit_exact((std::string(name) + " conv_out").c_str(), got_conv, ref_conv,
                        conv_out_bytes);
        check_bit_exact((std::string(name) + " core").c_str(), got_core, ref_core, core_bytes);
        // Full state buffers: every slot must end bit-identical, and untouched data untouched.
        check_bit_exact((std::string(name) + " state").c_str(), base_dev, ref_dev, buf_bytes);
    };

    const std::int32_t slots3[kRows] = {2, 0, 1};
    run_case("rows=3", kRows, slots3);
    const std::int32_t slots1[1] = {1};
    run_case("rows=1", 1, slots1);

    CUDA_CHECK(cudaStreamDestroy(stream));
    CUDA_CHECK(cudaFree(d_row_slot));
    CUDA_CHECK(cudaFree(got_conv));
    CUDA_CHECK(cudaFree(got_core));
    CUDA_CHECK(cudaFree(ref_conv));
    CUDA_CHECK(cudaFree(ref_core));
    CUDA_CHECK(cudaFree(d_qkvz));
    CUDA_CHECK(cudaFree(d_conv_w));
    CUDA_CHECK(cudaFree(d_g));
    CUDA_CHECK(cudaFree(d_beta));
    CUDA_CHECK(cudaFree(base_dev));
    CUDA_CHECK(cudaFree(ref_dev));
    std::printf("  gdn batched ok\n");
}

void test_ple_batched() {
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));
    std::uint32_t rng = 0x5eed1234u;

    // ---- ple_mix_batched ----
    // One slot's PLE conv state: BF16 [9][8192]; every slot region shares the fixed stride.
    constexpr std::int64_t kStateElems =
        static_cast<std::int64_t>(dims::kPleConvState) * dims::kStreamHidden;
    const std::size_t stride    =
        round_up(static_cast<std::size_t>(kStateElems) * sizeof(__nv_bfloat16), 4096);
    const std::size_t buf_bytes = static_cast<std::size_t>(kSlots) * stride;

    void* base_dev = nullptr;
    void* ref_dev  = nullptr;
    CUDA_CHECK(cudaMalloc(&base_dev, buf_bytes));
    CUDA_CHECK(cudaMalloc(&ref_dev, buf_bytes));

    // Initial slot images: distinct pseudo-random BF16 in [-1, 1] per slot; padding stays zero.
    std::vector<std::uint16_t> host(buf_bytes / 2, 0);
    for (std::int32_t s = 0; s < kSlots; ++s) {
        const std::size_t base = static_cast<std::size_t>(s) * stride;
        for (std::int64_t i = 0; i < kStateElems; ++i) {
            const __nv_bfloat16 v = __float2bfloat16(2.0f * uniform_pm_half(rng));
            host[(base + static_cast<std::size_t>(i) * 2) / 2] =
                *reinterpret_cast<const std::uint16_t*>(&v);
        }
    }

    constexpr std::int32_t kRowsMax = 3;
    std::vector<float> h_X(static_cast<std::size_t>(kRowsMax) * dims::kStreamHidden);
    std::vector<__nv_bfloat16> h_K(static_cast<std::size_t>(kRowsMax) * dims::kStreamHidden);
    std::vector<__nv_bfloat16> h_V(static_cast<std::size_t>(kRowsMax) * dims::kHidden);
    for (auto& v : h_X) v = 2.0f * uniform_pm_half(rng);
    for (auto& v : h_K) v = __float2bfloat16(2.0f * uniform_pm_half(rng));
    for (auto& v : h_V) v = __float2bfloat16(2.0f * uniform_pm_half(rng));
    std::vector<float> h_nk(dims::kStreamHidden), h_nq(dims::kStreamHidden),
        h_nc(dims::kStreamHidden);
    for (std::size_t i = 0; i < h_nk.size(); ++i) {
        h_nk[i] = 1.0f + 0.2f * uniform_pm_half(rng);
        h_nq[i] = 1.0f + 0.2f * uniform_pm_half(rng);
        h_nc[i] = 1.0f + 0.2f * uniform_pm_half(rng);
    }
    std::vector<float> h_cw(static_cast<std::size_t>(dims::kStreamHidden) * 4);
    for (auto& v : h_cw) v = 0.25f * uniform_pm_half(rng);

    float* d_X_ref    = nullptr;
    float* d_X_got    = nullptr;
    float* d_nk       = nullptr;
    float* d_nq       = nullptr;
    float* d_nc       = nullptr;
    float* d_cw       = nullptr;
    float* d_ws       = nullptr;
    __nv_bfloat16* d_K         = nullptr;
    __nv_bfloat16* d_V         = nullptr;
    __nv_bfloat16* d_crec_ref  = nullptr;
    __nv_bfloat16* d_crec_got  = nullptr;
    std::int32_t* d_row_slot   = nullptr;
    const std::size_t ws_bytes = ple_mix_workspace_bytes(kRowsMax);
    CUDA_CHECK(cudaMalloc(&d_X_ref, h_X.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_X_got, h_X.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_K, h_K.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_V, h_V.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_crec_ref, h_K.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_crec_got, h_K.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_nk, h_nk.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_nq, h_nq.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_nc, h_nc.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_cw, h_cw.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ws, ws_bytes));
    CUDA_CHECK(cudaMalloc(&d_row_slot, sizeof(std::int32_t) * 8));
    CUDA_CHECK(cudaMemcpy(d_K, h_K.data(), h_K.size() * sizeof(__nv_bfloat16),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_V, h_V.data(), h_V.size() * sizeof(__nv_bfloat16),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_nk, h_nk.data(), h_nk.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_nq, h_nq.data(), h_nq.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_nc, h_nc.data(), h_nc.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cw, h_cw.data(), h_cw.size() * sizeof(float), cudaMemcpyHostToDevice));

    PleMixWeights w{};
    w.norm_key    = d_nk;
    w.norm_query  = d_nq;
    w.norm_conv   = d_nc;
    w.conv_weight = d_cw;

    auto run_mix_case = [&](const char* name, std::int32_t rows, const std::int32_t* slots) {
        CUDA_CHECK(cudaMemcpy(base_dev, host.data(), buf_bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(ref_dev, host.data(), buf_bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_X_ref, h_X.data(), h_X.size() * sizeof(float),
                              cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_X_got, h_X.data(), h_X.size() * sizeof(float),
                              cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_row_slot, slots, sizeof(std::int32_t) * static_cast<std::size_t>(rows),
                              cudaMemcpyHostToDevice));

        // Reference: one single-sequence ple_mix(T = 1, commit) per row on the reference buffer.
        // Rows use distinct slots, so the per-row order is irrelevant.
        for (std::int32_t r = 0; r < rows; ++r) {
            __nv_bfloat16* slot_state = reinterpret_cast<__nv_bfloat16*>(
                static_cast<char*>(ref_dev) + static_cast<std::size_t>(slots[r]) * stride);
            ple_mix(d_X_ref + static_cast<std::size_t>(r) * dims::kStreamHidden,
                    d_K + static_cast<std::size_t>(r) * dims::kStreamHidden,
                    d_V + static_cast<std::size_t>(r) * dims::kHidden, w, slot_state,
                    d_crec_ref + static_cast<std::size_t>(r) * dims::kStreamHidden, 1, true, d_ws,
                    ws_bytes, stream);
        }
        ple_mix_batched(d_X_got, d_K, d_V, w,
                        reinterpret_cast<__nv_bfloat16*>(base_dev), d_row_slot,
                        static_cast<std::int64_t>(stride), rows, d_crec_got, d_ws, ws_bytes,
                        stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        const std::size_t x_bytes =
            static_cast<std::size_t>(rows) * dims::kStreamHidden * sizeof(float);
        const std::size_t c_bytes =
            static_cast<std::size_t>(rows) * dims::kStreamHidden * sizeof(__nv_bfloat16);
        check_bit_exact((std::string(name) + " X").c_str(), d_X_got, d_X_ref, x_bytes);
        check_bit_exact((std::string(name) + " c_record").c_str(), d_crec_got, d_crec_ref,
                        c_bytes);
        // Full state buffers: every slot must end bit-identical, and untouched data untouched.
        check_bit_exact((std::string(name) + " state").c_str(), base_dev, ref_dev, buf_bytes);
    };

    const std::int32_t slots3[kRowsMax] = {2, 0, 1};
    run_mix_case("mix rows=3", kRowsMax, slots3);
    const std::int32_t slots1[1] = {1};
    run_mix_case("mix rows=1", 1, slots1);

    // ---- ple_gather_dequant_batched ----
    // Fake table: 16 heads of distinct small primes, random FP8 bytes, odd 64-bit multipliers.
    const std::int64_t head_sizes[16] = {101, 103, 107, 109, 113, 127, 131, 137,
                                         139, 149, 151, 157, 163, 167, 173, 179};
    PleDeviceTable dt{};
    dt.eos          = 248044;
    dt.weight_scale = 0.5f;
    dt.multipliers[0] = 0x9E3779B97F4A7C15LL;
    dt.multipliers[1] = 0xBF58476D1CE4E5B9LL;
    dt.multipliers[2] = 0x94D049BB133111EBLL;
    std::int64_t total_rows = 0;
    for (int h = 0; h < 16; ++h) {
        dt.head_sizes[h]   = head_sizes[h];
        dt.head_offsets[h] = total_rows;
        total_rows += head_sizes[h];
    }
    std::vector<std::uint8_t> h_table(static_cast<std::size_t>(total_rows) *
                                      dims::kPleRowBytes);
    for (auto& b : h_table) b = static_cast<std::uint8_t>(next_rand(rng));
    void* d_table = nullptr;
    CUDA_CHECK(cudaMalloc(&d_table, h_table.size()));
    CUDA_CHECK(cudaMemcpy(d_table, h_table.data(), h_table.size(), cudaMemcpyHostToDevice));
    dt.data = static_cast<const std::uint8_t*>(d_table);

    const std::int32_t h_tokens[3] = {11, 22, 33};
    // Row 1's prev1 is eos: its h2 must clamp to eos exactly as the single-sequence kernel does.
    const std::int32_t h_hist[6] = {5, 6, 248044, 7, 9, 10};
    std::int32_t* d_tokens = nullptr;
    std::int32_t* d_hist   = nullptr;
    __nv_bfloat16* d_E_ref = nullptr;
    __nv_bfloat16* d_E_got = nullptr;
    CUDA_CHECK(cudaMalloc(&d_tokens, sizeof(h_tokens)));
    CUDA_CHECK(cudaMalloc(&d_hist, sizeof(h_hist)));
    CUDA_CHECK(cudaMalloc(&d_E_ref, 3 * dims::kHidden * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_E_got, 3 * dims::kHidden * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMemcpy(d_tokens, h_tokens, sizeof(h_tokens), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_hist, h_hist, sizeof(h_hist), cudaMemcpyHostToDevice));

    for (std::int32_t r = 0; r < 3; ++r) {
        ple_gather_dequant(dt, d_tokens + r, 1, d_hist + 2 * r, 0, 0,
                           d_E_ref + static_cast<std::size_t>(r) * dims::kHidden, stream);
    }
    ple_gather_dequant_batched(dt, d_tokens, 3, d_hist, d_E_got, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    check_bit_exact("gather E", d_E_got, d_E_ref,
                    3 * dims::kHidden * sizeof(__nv_bfloat16));

    CUDA_CHECK(cudaStreamDestroy(stream));
    CUDA_CHECK(cudaFree(d_table));
    CUDA_CHECK(cudaFree(d_tokens));
    CUDA_CHECK(cudaFree(d_hist));
    CUDA_CHECK(cudaFree(d_E_ref));
    CUDA_CHECK(cudaFree(d_E_got));
    CUDA_CHECK(cudaFree(d_row_slot));
    CUDA_CHECK(cudaFree(d_ws));
    CUDA_CHECK(cudaFree(d_cw));
    CUDA_CHECK(cudaFree(d_nc));
    CUDA_CHECK(cudaFree(d_nq));
    CUDA_CHECK(cudaFree(d_nk));
    CUDA_CHECK(cudaFree(d_crec_got));
    CUDA_CHECK(cudaFree(d_crec_ref));
    CUDA_CHECK(cudaFree(d_V));
    CUDA_CHECK(cudaFree(d_K));
    CUDA_CHECK(cudaFree(d_X_got));
    CUDA_CHECK(cudaFree(d_X_ref));
    CUDA_CHECK(cudaFree(base_dev));
    CUDA_CHECK(cudaFree(ref_dev));
    std::printf("  ple batched ok\n");
}

const char* qsa_format_name(QsaKvFormat fmt) {
    switch (fmt) {
    case QsaKvFormat::K8V4: return "k8v4";
    case QsaKvFormat::BF16: return "bf16";
    case QsaKvFormat::K8V8: return "k8v8";
    }
    return "?";
}

void test_qsa_batched() {
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));
    std::uint32_t rng = 0x51534123u;

    // One slot's image: one QSA layer's KV planes (small capacity) + the indexer ring and block
    // keys. Every slot region shares one fixed 4096-multiple stride; the BF16 format (largest)
    // sizes the buffers, and the same random initial image serves all three formats (each
    // format's used region is a prefix of the slot region).
    constexpr std::int32_t kCapacity = 256;
    constexpr std::int32_t kRowsMax  = 3;
    const std::size_t idx_bytes = indexer_state_bytes(kCapacity);
    const std::size_t kv_max    = qsa_kv_layer_bytes(QsaKvFormat::BF16, kCapacity);
    const std::size_t stride    = round_up(kv_max + idx_bytes, 4096);
    const std::size_t buf_bytes = static_cast<std::size_t>(kSlots) * stride;

    void* base_dev = nullptr;
    void* ref_dev  = nullptr;
    CUDA_CHECK(cudaMalloc(&base_dev, buf_bytes));
    CUDA_CHECK(cudaMalloc(&ref_dev, buf_bytes));

    std::vector<unsigned char> host(buf_bytes, 0);
    for (std::int32_t s = 0; s < kSlots; ++s) {
        const std::size_t base = static_cast<std::size_t>(s) * stride;
        for (std::size_t i = 0; i < kv_max + idx_bytes; ++i) {
            host[base + i] = static_cast<unsigned char>(next_rand(rng));
        }
    }

    // Shared dense inputs: qkv rows, indexer rows, and the standalone K/V rows for the direct
    // qsa_kv_append_batched check.
    std::vector<__nv_bfloat16> h_qkv(static_cast<std::size_t>(kRowsMax) * qsa::kQkvLd);
    std::vector<__nv_bfloat16> h_idx(static_cast<std::size_t>(kRowsMax) * qsa::kIdxLd);
    std::vector<__nv_bfloat16> h_k(static_cast<std::size_t>(kRowsMax) * 2 * qsa::kHeadDim);
    std::vector<__nv_bfloat16> h_v(static_cast<std::size_t>(kRowsMax) * 2 * qsa::kHeadDim);
    for (auto& v : h_qkv) v = __float2bfloat16(uniform_pm_half(rng));
    for (auto& v : h_idx) v = __float2bfloat16(uniform_pm_half(rng));
    for (auto& v : h_k)   v = __float2bfloat16(uniform_pm_half(rng));
    for (auto& v : h_v)   v = __float2bfloat16(uniform_pm_half(rng));
    std::vector<float> h_q_norm(qsa::kHeadDim), h_k_norm(qsa::kHeadDim);
    std::vector<float> h_qn(qsa::kIdxDim), h_kn(qsa::kIdxDim);
    for (std::size_t i = 0; i < h_q_norm.size(); ++i) {
        h_q_norm[i] = 1.0f + 0.2f * uniform_pm_half(rng);
        h_k_norm[i] = 1.0f + 0.2f * uniform_pm_half(rng);
    }
    for (std::size_t i = 0; i < h_qn.size(); ++i) {
        h_qn[i] = 1.0f + 0.2f * uniform_pm_half(rng);
        h_kn[i] = 1.0f + 0.2f * uniform_pm_half(rng);
    }

    __nv_bfloat16* d_qkv      = nullptr;
    __nv_bfloat16* d_idx      = nullptr;
    __nv_bfloat16* d_k        = nullptr;
    __nv_bfloat16* d_v        = nullptr;
    float* d_q_norm           = nullptr;
    float* d_k_norm           = nullptr;
    float* d_qn               = nullptr;
    float* d_kn               = nullptr;
    __nv_bfloat16* d_q_got    = nullptr;
    __nv_bfloat16* d_q_ref    = nullptr;
    __nv_bfloat16* d_ks       = nullptr;  // K scratch; K8V8 leaves it unused, never compared
    __nv_bfloat16* d_qi_got   = nullptr;
    __nv_bfloat16* d_qi_ref   = nullptr;
    std::int32_t* d_positions = nullptr;
    std::int32_t* d_row_slot  = nullptr;
    const std::size_t q_bytes = static_cast<std::size_t>(kRowsMax) * qsa::kHeads *
                                qsa::kHeadDim * sizeof(__nv_bfloat16);
    const std::size_t qi_bytes = static_cast<std::size_t>(kRowsMax) * qsa::kIdxHeads *
                                 qsa::kIdxDim * sizeof(__nv_bfloat16);
    CUDA_CHECK(cudaMalloc(&d_qkv, h_qkv.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_idx, h_idx.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_k, h_k.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_v, h_v.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_q_norm, h_q_norm.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_k_norm, h_k_norm.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_qn, h_qn.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_kn, h_kn.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_q_got, q_bytes));
    CUDA_CHECK(cudaMalloc(&d_q_ref, q_bytes));
    CUDA_CHECK(cudaMalloc(&d_ks, static_cast<std::size_t>(kRowsMax) * 2 * qsa::kHeadDim *
                                     sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_qi_got, qi_bytes));
    CUDA_CHECK(cudaMalloc(&d_qi_ref, qi_bytes));
    CUDA_CHECK(cudaMalloc(&d_positions, sizeof(std::int32_t) * 8));
    CUDA_CHECK(cudaMalloc(&d_row_slot, sizeof(std::int32_t) * 8));
    CUDA_CHECK(cudaMemcpy(d_qkv, h_qkv.data(), h_qkv.size() * sizeof(__nv_bfloat16),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_idx, h_idx.data(), h_idx.size() * sizeof(__nv_bfloat16),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(__nv_bfloat16),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(__nv_bfloat16),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_q_norm, h_q_norm.data(), h_q_norm.size() * sizeof(float),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_k_norm, h_k_norm.data(), h_k_norm.size() * sizeof(float),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_qn, h_qn.data(), h_qn.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_kn, h_kn.data(), h_kn.size() * sizeof(float), cudaMemcpyHostToDevice));

    // Distinct positions per row: p % 4 == 3 (a block-key write) and ring slots that exercise
    // reads of earlier positions from the (randomly initialized) ring.
    const std::int32_t slots3[kRowsMax] = {2, 0, 1};
    const std::int32_t pos3[kRowsMax]   = {3, 18, 131};
    const std::int32_t slots1[1]        = {1};
    const std::int32_t pos1[1]          = {7};

    for (QsaKvFormat fmt : {QsaKvFormat::K8V4, QsaKvFormat::K8V8, QsaKvFormat::BF16}) {
        const std::size_t kv_bytes = qsa_kv_layer_bytes(fmt, kCapacity);
        const std::int64_t stride_i64 = static_cast<std::int64_t>(stride);

        auto reset = [&]() {
            CUDA_CHECK(cudaMemcpy(base_dev, host.data(), buf_bytes, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(ref_dev, host.data(), buf_bytes, cudaMemcpyHostToDevice));
        };
        auto set_case = [&](std::int32_t rows, const std::int32_t* slots,
                            const std::int32_t* positions) {
            CUDA_CHECK(cudaMemcpy(d_positions, positions, sizeof(std::int32_t) * static_cast<std::size_t>(rows),
                                  cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_row_slot, slots, sizeof(std::int32_t) * static_cast<std::size_t>(rows),
                                  cudaMemcpyHostToDevice));
        };

        // Fused norm+rope+append and indexer prepare: batched on one copy vs single-sequence
        // (tokens = 1) per row on the other.
        auto run_case = [&](const char* name, std::int32_t rows, const std::int32_t* slots,
                            const std::int32_t* positions) {
            reset();
            set_case(rows, slots, positions);
            for (std::int32_t r = 0; r < rows; ++r) {
                void* slot = static_cast<char*>(ref_dev) + static_cast<std::size_t>(slots[r]) * stride;
                const QsaKvCache rc = qsa_kv_cache_view(fmt, slot, kCapacity);
                __nv_bfloat16* ring_r = reinterpret_cast<__nv_bfloat16*>(
                    static_cast<char*>(slot) + kv_bytes);
                qsa_qk_norm_rope_kv_append(rc, d_qkv + static_cast<std::size_t>(r) * qsa::kQkvLd,
                                           d_q_norm, d_k_norm, d_positions + r, 1,
                                           d_q_ref + static_cast<std::size_t>(r) * qsa::kHeads *
                                                         qsa::kHeadDim,
                                           d_ks, stream);
                indexer_prepare(d_idx + static_cast<std::size_t>(r) * qsa::kIdxLd,
                                d_positions + r, 1, d_qn, d_kn, ring_r,
                                ring_r + qsa::kRing * qsa::kIdxDim,
                                d_qi_ref + static_cast<std::size_t>(r) * qsa::kIdxHeads *
                                               qsa::kIdxDim,
                                stream);
            }
            const QsaKvCache cache0 = qsa_kv_cache_view(fmt, base_dev, kCapacity);
            __nv_bfloat16* ring0 =
                reinterpret_cast<__nv_bfloat16*>(static_cast<char*>(base_dev) + kv_bytes);
            qsa_qk_norm_rope_kv_append_batched(cache0, d_qkv, d_q_norm, d_k_norm, d_positions,
                                               d_row_slot, stride_i64, rows, d_q_got, d_ks,
                                               stream);
            indexer_prepare_batched(d_idx, d_positions, d_row_slot, stride_i64, rows, d_qn, d_kn,
                                    ring0, ring0 + qsa::kRing * qsa::kIdxDim, d_qi_got, stream);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            const std::size_t q_case = static_cast<std::size_t>(rows) * qsa::kHeads *
                                       qsa::kHeadDim * sizeof(__nv_bfloat16);
            const std::size_t qi_case = static_cast<std::size_t>(rows) * qsa::kIdxHeads *
                                        qsa::kIdxDim * sizeof(__nv_bfloat16);
            check_bit_exact((std::string(name) + " q").c_str(), d_q_got, d_q_ref, q_case);
            check_bit_exact((std::string(name) + " q_idx").c_str(), d_qi_got, d_qi_ref, qi_case);
            // Full state buffers: every slot must end bit-identical, and untouched data untouched.
            check_bit_exact((std::string(name) + " state").c_str(), base_dev, ref_dev, buf_bytes);
        };
        run_case((std::string("qsa ") + qsa_format_name(fmt) + " rows=3").c_str(), kRowsMax,
                 slots3, pos3);
        run_case((std::string("qsa ") + qsa_format_name(fmt) + " rows=1").c_str(), 1, slots1,
                 pos1);

        // Direct qsa_kv_append_batched vs per-row qsa_kv_append (tokens = 1).
        auto run_kv_case = [&](const char* name, std::int32_t rows, const std::int32_t* slots,
                               const std::int32_t* positions) {
            reset();
            set_case(rows, slots, positions);
            for (std::int32_t r = 0; r < rows; ++r) {
                void* slot = static_cast<char*>(ref_dev) + static_cast<std::size_t>(slots[r]) * stride;
                const QsaKvCache rc = qsa_kv_cache_view(fmt, slot, kCapacity);
                qsa_kv_append(rc,
                              d_k + static_cast<std::size_t>(r) * 2 * qsa::kHeadDim,
                              d_v + static_cast<std::size_t>(r) * 2 * qsa::kHeadDim, 512,
                              d_positions + r, 1, stream);
            }
            const QsaKvCache cache0 = qsa_kv_cache_view(fmt, base_dev, kCapacity);
            qsa_kv_append_batched(cache0, d_k, d_v, 512, d_positions, d_row_slot, stride_i64,
                                  rows, stream);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            check_bit_exact((std::string(name) + " state").c_str(), base_dev, ref_dev,
                            buf_bytes);
        };
        run_kv_case((std::string("qsa kv ") + qsa_format_name(fmt) + " rows=3").c_str(),
                    kRowsMax, slots3, pos3);
        run_kv_case((std::string("qsa kv ") + qsa_format_name(fmt) + " rows=1").c_str(), 1,
                    slots1, pos1);
    }

    CUDA_CHECK(cudaStreamDestroy(stream));
    CUDA_CHECK(cudaFree(d_positions));
    CUDA_CHECK(cudaFree(d_row_slot));
    CUDA_CHECK(cudaFree(d_qi_got));
    CUDA_CHECK(cudaFree(d_qi_ref));
    CUDA_CHECK(cudaFree(d_ks));
    CUDA_CHECK(cudaFree(d_q_got));
    CUDA_CHECK(cudaFree(d_q_ref));
    CUDA_CHECK(cudaFree(d_kn));
    CUDA_CHECK(cudaFree(d_qn));
    CUDA_CHECK(cudaFree(d_k_norm));
    CUDA_CHECK(cudaFree(d_q_norm));
    CUDA_CHECK(cudaFree(d_v));
    CUDA_CHECK(cudaFree(d_k));
    CUDA_CHECK(cudaFree(d_idx));
    CUDA_CHECK(cudaFree(d_qkv));
    CUDA_CHECK(cudaFree(base_dev));
    CUDA_CHECK(cudaFree(ref_dev));
    std::printf("  qsa prepare batched ok\n");
}

// indexer_score_topk_batched vs per-row indexer_score_topk (tokens = 1) on the row's own slot:
// selected / counts must be bit-identical. One dense row (position 40 -> nb = 10 <= 512) plus
// sparse rows (positions 3000 / 4095 / 2600 -> nb > 512), 3 slots of 1024 block keys each.
static void test_indexer_score_batched() {
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));
    std::uint32_t rng = 0x15A51DEu;

    constexpr std::int32_t kCapacity  = 4096;
    constexpr std::int32_t kMaxBlocks = kCapacity / 4;  // 1024 blocks per slot
    constexpr std::int32_t kRowsMax   = 3;
    const std::size_t slot_bytes =
        static_cast<std::size_t>(kMaxBlocks) * qsa::kIdxDim * sizeof(__nv_bfloat16);
    const std::size_t stride    = round_up(slot_bytes, 4096);
    const std::size_t buf_bytes = static_cast<std::size_t>(kSlots) * stride;

    // Random block keys in [-1, 1) for every slot; random query rows.
    std::vector<__nv_bfloat16> h_keys(buf_bytes / sizeof(__nv_bfloat16));
    for (auto& v : h_keys) {
        v = __float2bfloat16(static_cast<float>(next_rand(rng)) / 2147483648.0f - 1.0f);
    }
    std::vector<__nv_bfloat16> h_qi(static_cast<std::size_t>(kRowsMax) * qsa::kIdxHeads *
                                    qsa::kIdxDim);
    for (auto& v : h_qi) v = __float2bfloat16(uniform_pm_half(rng));

    void* keys_dev = nullptr;
    void* d_qi     = nullptr;
    void* ws       = nullptr;
    std::int32_t* d_pos   = nullptr;
    std::int32_t* d_slots = nullptr;
    std::int32_t* sel_got = nullptr;
    std::int32_t* sel_ref = nullptr;
    std::int32_t* cnt_got = nullptr;
    std::int32_t* cnt_ref = nullptr;
    const std::size_t ws_bytes  = indexer_score_workspace_bytes(kRowsMax, kMaxBlocks);
    const std::size_t sel_bytes = static_cast<std::size_t>(kRowsMax) * qsa::kTopBlocks *
                                  sizeof(std::int32_t);
    const std::size_t cnt_bytes = static_cast<std::size_t>(kRowsMax) * sizeof(std::int32_t);
    CUDA_CHECK(cudaMalloc(&keys_dev, buf_bytes));
    CUDA_CHECK(cudaMalloc(&d_qi, h_qi.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&ws, ws_bytes));
    CUDA_CHECK(cudaMalloc(&d_pos, cnt_bytes));
    CUDA_CHECK(cudaMalloc(&d_slots, cnt_bytes));
    CUDA_CHECK(cudaMalloc(&sel_got, sel_bytes));
    CUDA_CHECK(cudaMalloc(&sel_ref, sel_bytes));
    CUDA_CHECK(cudaMalloc(&cnt_got, cnt_bytes));
    CUDA_CHECK(cudaMalloc(&cnt_ref, cnt_bytes));
    CUDA_CHECK(cudaMemcpy(keys_dev, h_keys.data(), buf_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_qi, h_qi.data(), h_qi.size() * sizeof(__nv_bfloat16),
                          cudaMemcpyHostToDevice));

    struct Case {
        std::int32_t rows;
        std::int32_t slots[3];
        std::int32_t pos[3];
    };
    const Case cases[] = {
        {3, {2, 0, 1}, {40, 3000, 4095}},  // row 0 dense (nb = 10), rows 1-2 sparse
        {1, {1}, {2600}},                  // sparse
    };
    for (const Case& c : cases) {
        CUDA_CHECK(cudaMemcpy(d_pos, c.pos, sizeof(std::int32_t) * static_cast<std::size_t>(c.rows),
                              cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_slots,
                              c.slots,
                              sizeof(std::int32_t) * static_cast<std::size_t>(c.rows),
                              cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(sel_got, 0xFF, sel_bytes));
        CUDA_CHECK(cudaMemset(sel_ref, 0xFF, sel_bytes));
        for (std::int32_t r = 0; r < c.rows; ++r) {
            const __nv_bfloat16* slot_keys = reinterpret_cast<const __nv_bfloat16*>(
                static_cast<const char*>(keys_dev) +
                static_cast<std::size_t>(c.slots[r]) * stride);
            indexer_score_topk(
                reinterpret_cast<const __nv_bfloat16*>(d_qi) +
                    static_cast<std::size_t>(r) * qsa::kIdxHeads * qsa::kIdxDim,
                slot_keys, d_pos + r, 1, kMaxBlocks, ws, ws_bytes,
                sel_ref + static_cast<std::size_t>(r) * qsa::kTopBlocks, cnt_ref + r, stream);
        }
        indexer_score_topk_batched(reinterpret_cast<const __nv_bfloat16*>(d_qi),
                                   static_cast<const __nv_bfloat16*>(keys_dev), d_pos, d_slots,
                                   static_cast<std::int64_t>(stride), c.rows, kMaxBlocks, ws,
                                   ws_bytes, sel_got, cnt_got, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        check_bit_exact("indexer score selected",
                        sel_got, sel_ref,
                        static_cast<std::size_t>(c.rows) * qsa::kTopBlocks *
                            sizeof(std::int32_t));
        check_bit_exact("indexer score counts", cnt_got, cnt_ref,
                        static_cast<std::size_t>(c.rows) * sizeof(std::int32_t));
    }

    CUDA_CHECK(cudaStreamDestroy(stream));
    CUDA_CHECK(cudaFree(keys_dev));
    CUDA_CHECK(cudaFree(d_qi));
    CUDA_CHECK(cudaFree(ws));
    CUDA_CHECK(cudaFree(d_pos));
    CUDA_CHECK(cudaFree(d_slots));
    CUDA_CHECK(cudaFree(sel_got));
    CUDA_CHECK(cudaFree(sel_ref));
    CUDA_CHECK(cudaFree(cnt_got));
    CUDA_CHECK(cudaFree(cnt_ref));
    std::printf("  indexer score batched ok\n");
}

// qsa_attention_batched: every row must match a tokens = 1 qsa_attention on that row's own slot.
static void test_qsa_attention_batched() {
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));
    std::uint32_t rng = 0x41774113u;

    constexpr std::int32_t kCapacity = 4096;  // one slot's cache: <= 8 MB for the BF16 format
    constexpr std::int32_t kRowsMax  = 3;
    constexpr std::int32_t kChunk    = 256;   // qsa_kv_append tokens per launch while filling

    struct Case {
        std::int32_t rows;
        std::int32_t positions[3];
        std::int32_t slots[3];
    };
    // Three rows (one dense, two sparse, out-of-order slots) and a single row.
    const Case kCases[2] = {
        {3, {40, 3000, 4095}, {2, 0, 1}},
        {1, {2600, 0, 0}, {1, 0, 0}},
    };

    // Dense rows select every block; sparse rows take 512 distinct ascending blocks below nb.
    std::vector<std::int32_t> h_sel(static_cast<std::size_t>(kRowsMax) * qsa::kTopBlocks, 0);
    std::vector<std::int32_t> h_cnt(kRowsMax, 0);
    for (const Case& c : kCases) {
        for (std::int32_t r = 0; r < c.rows; ++r) {
            const std::int32_t nb = (c.positions[r] + 1) / qsa::kBlock;
            std::int32_t* sel = h_sel.data() + static_cast<std::size_t>(r) * qsa::kTopBlocks;
            if (nb <= qsa::kTopBlocks) {
                h_cnt[r] = nb;
                for (std::int32_t b = 0; b < nb; ++b) sel[b] = b;
            } else {
                const std::int32_t step = nb / qsa::kTopBlocks;  // >= 1: ids stay below nb
                h_cnt[r] = qsa::kTopBlocks;
                for (std::int32_t i = 0; i < qsa::kTopBlocks; ++i) sel[i] = i * step;
            }
        }
    }

    // Random BF16 query / qkv rows (qkv supplies the gate columns).
    std::vector<__nv_bfloat16> h_q(
        static_cast<std::size_t>(kRowsMax) * qsa::kHeads * qsa::kHeadDim);
    std::vector<__nv_bfloat16> h_qkv(static_cast<std::size_t>(kRowsMax) * qsa::kQkvLd);
    for (auto& v : h_q) v = __float2bfloat16(uniform_pm_half(rng));
    for (auto& v : h_qkv) v = __float2bfloat16(uniform_pm_half(rng));

    // Random K / V rows in [-1, 1] (never NaN or Inf) for every position, one seed per slot.
    std::vector<__nv_bfloat16> h_k(static_cast<std::size_t>(kCapacity) * 2 * qsa::kHeadDim);
    std::vector<__nv_bfloat16> h_v(h_k.size());
    std::vector<std::int32_t> h_fill_pos(kCapacity);
    for (std::int32_t t = 0; t < kCapacity; ++t) h_fill_pos[t] = t;
    void* d_fill_pos = nullptr;
    CUDA_CHECK(cudaMalloc(&d_fill_pos, static_cast<std::size_t>(kCapacity) * sizeof(std::int32_t)));
    CUDA_CHECK(cudaMemcpy(d_fill_pos, h_fill_pos.data(),
                          static_cast<std::size_t>(kCapacity) * sizeof(std::int32_t),
                          cudaMemcpyHostToDevice));
    std::int32_t* fill_pos = static_cast<std::int32_t*>(d_fill_pos);

    const std::size_t q_bytes = h_q.size() * sizeof(__nv_bfloat16);
    const std::size_t qkv_bytes = h_qkv.size() * sizeof(__nv_bfloat16);
    const std::size_t out_row_bytes = qsa::kOutLd * sizeof(__nv_bfloat16);
    const std::size_t sel_bytes =
        static_cast<std::size_t>(kRowsMax) * qsa::kTopBlocks * sizeof(std::int32_t);
    const std::size_t row_bytes = static_cast<std::size_t>(kRowsMax) * sizeof(std::int32_t);
    const std::size_t ws_bytes = std::max(qsa_attention_workspace_bytes(1),
                                          qsa_attention_batched_workspace_bytes(kRowsMax));

    void* d_q = nullptr;
    void* d_qkv = nullptr;
    void* d_pos = nullptr;
    void* d_slots = nullptr;
    void* d_sel = nullptr;
    void* d_cnt = nullptr;
    void* d_ws = nullptr;
    void* d_out_got = nullptr;
    void* d_out_ref = nullptr;
    CUDA_CHECK(cudaMalloc(&d_q, q_bytes));
    CUDA_CHECK(cudaMalloc(&d_qkv, qkv_bytes));
    CUDA_CHECK(cudaMalloc(&d_pos, row_bytes));
    CUDA_CHECK(cudaMalloc(&d_slots, row_bytes));
    CUDA_CHECK(cudaMalloc(&d_sel, sel_bytes));
    CUDA_CHECK(cudaMalloc(&d_cnt, row_bytes));
    CUDA_CHECK(cudaMalloc(&d_ws, ws_bytes));
    CUDA_CHECK(cudaMalloc(&d_out_got, out_row_bytes * kRowsMax));
    CUDA_CHECK(cudaMalloc(&d_out_ref, out_row_bytes * kRowsMax));
    CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), q_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_qkv, h_qkv.data(), qkv_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sel, h_sel.data(), sel_bytes, cudaMemcpyHostToDevice));

    __nv_bfloat16* q = static_cast<__nv_bfloat16*>(d_q);
    __nv_bfloat16* qkv = static_cast<__nv_bfloat16*>(d_qkv);
    std::int32_t* pos = static_cast<std::int32_t*>(d_pos);
    std::int32_t* slots = static_cast<std::int32_t*>(d_slots);
    std::int32_t* sel = static_cast<std::int32_t*>(d_sel);
    std::int32_t* cnt = static_cast<std::int32_t*>(d_cnt);
    __nv_bfloat16* out_got = static_cast<__nv_bfloat16*>(d_out_got);
    __nv_bfloat16* out_ref = static_cast<__nv_bfloat16*>(d_out_ref);

    for (const QsaKvFormat fmt : {QsaKvFormat::K8V4, QsaKvFormat::K8V8, QsaKvFormat::BF16}) {
        // Three slots of one buffer; each slot's cache view is built from its own base.
        const std::size_t stride = round_up(qsa_kv_layer_bytes(fmt, kCapacity), 4096);
        const std::size_t buf_bytes = static_cast<std::size_t>(kSlots) * stride;
        void* kv_dev = nullptr;
        CUDA_CHECK(cudaMalloc(&kv_dev, buf_bytes));
        for (std::int32_t s = 0; s < kSlots; ++s) {
            std::uint32_t slot_rng = 0x9E3779B9u * static_cast<std::uint32_t>(s + 1) + 0x1234567u;
            for (auto& v : h_k) {
                v = __float2bfloat16(static_cast<float>(next_rand(slot_rng)) / 2147483648.0f -
                                     1.0f);
            }
            for (auto& v : h_v) {
                v = __float2bfloat16(static_cast<float>(next_rand(slot_rng)) / 2147483648.0f -
                                     1.0f);
            }
            void* slot_dev = static_cast<char*>(kv_dev) + static_cast<std::size_t>(s) * stride;
            const QsaKvCache slot = qsa_kv_cache_view(fmt, slot_dev, kCapacity);
            for (std::int32_t base = 0; base < kCapacity; base += kChunk) {
                qsa_kv_append(slot, h_k.data() + static_cast<std::size_t>(base) * 2 * qsa::kHeadDim,
                              h_v.data() + static_cast<std::size_t>(base) * 2 * qsa::kHeadDim,
                              2 * qsa::kHeadDim, fill_pos + base, kChunk, stream);
            }
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));

        for (const Case& c : kCases) {
            CUDA_CHECK(cudaMemcpy(d_pos, c.positions,
                                  static_cast<std::size_t>(c.rows) * sizeof(std::int32_t),
                                  cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_slots, c.slots,
                                  static_cast<std::size_t>(c.rows) * sizeof(std::int32_t),
                                  cudaMemcpyHostToDevice));
            for (std::int32_t r = 0; r < c.rows; ++r) {
                const QsaKvCache slot = qsa_kv_cache_view(
                    fmt, static_cast<char*>(kv_dev) + static_cast<std::size_t>(c.slots[r]) * stride,
                    kCapacity);
                qsa_attention(slot, q + static_cast<std::size_t>(r) * qsa::kHeads * qsa::kHeadDim,
                              qkv + static_cast<std::size_t>(r) * qsa::kQkvLd, pos + r,
                              sel + static_cast<std::size_t>(r) * qsa::kTopBlocks, cnt + r, 1,
                              d_ws, ws_bytes,
                              out_ref + static_cast<std::size_t>(r) * qsa::kOutLd, stream);
            }
            qsa_attention_batched(qsa_kv_cache_view(fmt, kv_dev, kCapacity), q, qkv, pos, sel, cnt,
                                  slots, static_cast<std::int64_t>(stride), c.rows, d_ws, ws_bytes,
                                  out_got, stream);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            check_bit_exact("qsa attention out",
                            out_got,
                            out_ref,
                            static_cast<std::size_t>(c.rows) * out_row_bytes);
        }

        CUDA_CHECK(cudaFree(kv_dev));
    }

    CUDA_CHECK(cudaStreamDestroy(stream));
    CUDA_CHECK(cudaFree(d_fill_pos));
    CUDA_CHECK(cudaFree(d_q));
    CUDA_CHECK(cudaFree(d_qkv));
    CUDA_CHECK(cudaFree(d_pos));
    CUDA_CHECK(cudaFree(d_slots));
    CUDA_CHECK(cudaFree(d_sel));
    CUDA_CHECK(cudaFree(d_cnt));
    CUDA_CHECK(cudaFree(d_ws));
    CUDA_CHECK(cudaFree(d_out_got));
    CUDA_CHECK(cudaFree(d_out_ref));
    std::printf("  qsa attention batched ok\n");
}

void test_sample_batched() {
    constexpr std::int32_t kRows = 4;
    const std::int32_t pos_host[kRows] = {5, 77, 1000, 4096};
    std::uint32_t rng                  = 0xC0FFEEu;

    std::vector<float> h_logits(static_cast<std::size_t>(kRows) * dims::kVocab);
    for (float& x : h_logits) { x = 9.0f * uniform_pm_half(rng); } // [-4.5, 4.5]
    // Plant a few clear maxima.
    h_logits[0 * dims::kVocab + 200]  = 10.0f;
    h_logits[1 * dims::kVocab + 5]    = 10.0f;
    h_logits[2 * dims::kVocab + 1000] = 10.0f;
    h_logits[3 * dims::kVocab + 42]   = 10.0f;

    std::vector<std::int32_t> h_counts_b(dims::kVocab, 0);
    std::vector<std::int32_t> h_counts_d(dims::kVocab, 0);
    h_counts_b[5]    = 3; // on row 1's planted max: presence penalty must bite
    h_counts_b[200]  = 1;
    h_counts_b[77]   = 2;
    h_counts_d[42]   = 4; // on row 3's planted max: frequency penalty must bite
    h_counts_d[1000] = 2;
    h_counts_d[3]    = 1;

    // Four distinct configs, one per row.
    SamplingConfig h_cfg[kRows];
    h_cfg[0].temperature        = 0.0f; // (a) greedy
    h_cfg[1].temperature        = 0.0f; // (b) greedy + presence penalty, own token_counts
    h_cfg[1].presence_penalty   = 1.5f;
    h_cfg[2].temperature        = 0.8f; // (c) temp / top_k / top_p / seed
    h_cfg[2].top_k              = 20;
    h_cfg[2].top_p              = 0.9f;
    h_cfg[2].seed               = 1234;
    h_cfg[3].temperature        = 1.0f; // (d) temp / min_p / frequency penalty / seed, own counts
    h_cfg[3].min_p              = 0.05f;
    h_cfg[3].frequency_penalty  = 0.5f;
    h_cfg[3].seed               = 99;

    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));
    float* d_logits           = nullptr;
    std::int32_t* d_pos        = nullptr;
    std::int32_t* d_counts_b   = nullptr;
    std::int32_t* d_counts_d   = nullptr;
    SamplingConfig* d_cfg      = nullptr;
    const SamplingConfig** d_ptrs = nullptr;
    std::int32_t* d_out        = nullptr;
    void* d_ws                  = nullptr;
    CUDA_CHECK(cudaMalloc(&d_logits, sizeof(float) * kRows * dims::kVocab));
    CUDA_CHECK(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&d_pos, sizeof(std::int32_t) * kRows));
    CUDA_CHECK(cudaMemcpy(d_pos, pos_host, sizeof(pos_host), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&d_counts_b, sizeof(std::int32_t) * dims::kVocab));
    CUDA_CHECK(cudaMemset(d_counts_b, 0, sizeof(std::int32_t) * dims::kVocab));
    CUDA_CHECK(cudaMemcpy(d_counts_b, h_counts_b.data(), h_counts_b.size() * sizeof(std::int32_t),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&d_counts_d, sizeof(std::int32_t) * dims::kVocab));
    CUDA_CHECK(cudaMemset(d_counts_d, 0, sizeof(std::int32_t) * dims::kVocab));
    CUDA_CHECK(cudaMemcpy(d_counts_d, h_counts_d.data(), h_counts_d.size() * sizeof(std::int32_t),
                          cudaMemcpyHostToDevice));
    h_cfg[1].token_counts = d_counts_b;
    h_cfg[3].token_counts = d_counts_d;
    CUDA_CHECK(cudaMalloc(&d_cfg, sizeof(SamplingConfig) * kRows));
    CUDA_CHECK(cudaMemcpy(d_cfg, h_cfg, sizeof(h_cfg), cudaMemcpyHostToDevice));
    std::vector<const SamplingConfig*> h_ptrs(kRows);
    for (std::int32_t r = 0; r < kRows; ++r) {
        h_ptrs[r] = d_cfg + r;
    }
    CUDA_CHECK(cudaMalloc(&d_ptrs, sizeof(h_ptrs[0]) * kRows));
    CUDA_CHECK(cudaMemcpy(d_ptrs, h_ptrs.data(), h_ptrs.size() * sizeof(h_ptrs[0]),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&d_out, sizeof(std::int32_t) * kRows));
    const std::size_t ws_bytes = sampling_workspace_bytes(dims::kVocab, kRows);
    CUDA_CHECK(cudaMalloc(&d_ws, ws_bytes));

    // Reference: per row, sample() with T = 1 on a fresh copy of that row's config/counts.
    auto reference_row = [&](std::int32_t r, const SamplingConfig& host_cfg,
                             std::int32_t position, std::int32_t* got_out,
                             std::int32_t* got_counts,
                             const std::vector<std::int32_t>* host_counts,
                             const char* name) {
        std::int32_t* d_ref_counts = nullptr;
        if (host_counts != nullptr) {
            CUDA_CHECK(cudaMalloc(&d_ref_counts, sizeof(std::int32_t) * dims::kVocab));
            CUDA_CHECK(cudaMemset(d_ref_counts, 0, sizeof(std::int32_t) * dims::kVocab));
            CUDA_CHECK(cudaMemcpy(d_ref_counts, host_counts->data(),
                                  host_counts->size() * sizeof(std::int32_t),
                                  cudaMemcpyHostToDevice));
        }
        SamplingConfig ref_cfg    = host_cfg;
        ref_cfg.token_counts      = d_ref_counts;
        SamplingConfig* d_ref_cfg = nullptr;
        CUDA_CHECK(cudaMalloc(&d_ref_cfg, sizeof(SamplingConfig)));
        CUDA_CHECK(cudaMemcpy(d_ref_cfg, &ref_cfg, sizeof(SamplingConfig), cudaMemcpyHostToDevice));
        std::int32_t* d_ref_pos = nullptr;
        CUDA_CHECK(cudaMalloc(&d_ref_pos, sizeof(std::int32_t)));
        CUDA_CHECK(cudaMemcpy(d_ref_pos, &position, sizeof(std::int32_t), cudaMemcpyHostToDevice));
        std::int32_t* d_ref_out = nullptr;
        CUDA_CHECK(cudaMalloc(&d_ref_out, sizeof(std::int32_t)));
        const std::size_t ws1 = sampling_workspace_bytes(dims::kVocab, 1);
        void* d_ref_ws        = nullptr;
        CUDA_CHECK(cudaMalloc(&d_ref_ws, ws1));
        sample(d_logits + static_cast<std::size_t>(r) * dims::kVocab, 1, dims::kVocab, d_ref_cfg,
               d_ref_pos, kSamplePurposeDecode, d_ref_out, d_ref_ws, ws1, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        check_bit_exact((std::string(name) + " token").c_str(), got_out, d_ref_out,
                        sizeof(std::int32_t));
        if (d_ref_counts != nullptr) {
            check_bit_exact((std::string(name) + " token_counts").c_str(), got_counts, d_ref_counts,
                            sizeof(std::int32_t) * dims::kVocab);
        }
        CUDA_CHECK(cudaFree(d_ref_counts));
        CUDA_CHECK(cudaFree(d_ref_cfg));
        CUDA_CHECK(cudaFree(d_ref_pos));
        CUDA_CHECK(cudaFree(d_ref_out));
        CUDA_CHECK(cudaFree(d_ref_ws));
    };

    sample_batched(d_logits, kRows, dims::kVocab, d_ptrs, d_pos, kSamplePurposeDecode, d_out, d_ws,
                   ws_bytes, stream);
    reference_row(0, h_cfg[0], pos_host[0], d_out + 0, nullptr, nullptr, "sample batched row 0");
    reference_row(1, h_cfg[1], pos_host[1], d_out + 1, d_counts_b, &h_counts_b,
                  "sample batched row 1");
    reference_row(2, h_cfg[2], pos_host[2], d_out + 2, nullptr, nullptr, "sample batched row 2");
    reference_row(3, h_cfg[3], pos_host[3], d_out + 3, d_counts_d, &h_counts_d,
                  "sample batched row 3");

    // Repeat with rows = 1 (row 2's config and logits).
    const SamplingConfig** d_ptrs1 = nullptr;
    CUDA_CHECK(cudaMalloc(&d_ptrs1, sizeof(d_ptrs1)));
    const SamplingConfig* h_ptr1 = d_cfg + 2;
    CUDA_CHECK(cudaMemcpy(d_ptrs1, &h_ptr1, sizeof(h_ptr1), cudaMemcpyHostToDevice));
    std::int32_t* d_out1_dev = nullptr;
    CUDA_CHECK(cudaMalloc(&d_out1_dev, sizeof(std::int32_t)));
    const std::size_t ws1 = sampling_workspace_bytes(dims::kVocab, 1);
    void* d_ws1           = nullptr;
    CUDA_CHECK(cudaMalloc(&d_ws1, ws1));
    sample_batched(d_logits + 2 * static_cast<std::size_t>(dims::kVocab), 1, dims::kVocab, d_ptrs1,
                   d_pos + 2, kSamplePurposeDecode, d_out1_dev, d_ws1, ws1, stream);
    reference_row(2, h_cfg[2], pos_host[2], d_out1_dev, nullptr, nullptr,
                  "sample batched rows=1");

    CUDA_CHECK(cudaStreamDestroy(stream));
    CUDA_CHECK(cudaFree(d_logits));
    CUDA_CHECK(cudaFree(d_pos));
    CUDA_CHECK(cudaFree(d_counts_b));
    CUDA_CHECK(cudaFree(d_counts_d));
    CUDA_CHECK(cudaFree(d_cfg));
    CUDA_CHECK(cudaFree(d_ptrs));
    CUDA_CHECK(cudaFree(d_ptrs1));
    CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree(d_out1_dev));
    CUDA_CHECK(cudaFree(d_ws));
    CUDA_CHECK(cudaFree(d_ws1));
    std::printf("  sample batched ok\n");
}

void test_dflash_ctx_batched() {
    constexpr std::int32_t kRows = 3;
    const std::int32_t row_slot_host[kRows] = {2, 0, 1};
    const std::int32_t pos_host[kRows]      = {0, 37, 4100}; // 4100 wraps: 4100 & 2047 = 4
    const float eps                         = 1e-5f;
    std::uint32_t rng                       = 0xDFA11A5u;

    const std::size_t ring_elems =
        static_cast<std::size_t>(kDflashRingCapacity) * kDflashKvDim;
    const std::size_t ring_bytes = ring_elems * sizeof(__nv_bfloat16);
    const std::int64_t slot_stride = 2 * static_cast<std::int64_t>(ring_bytes);
    const std::int64_t slot_stride_elems = 2 * static_cast<std::int64_t>(ring_elems);

    // Random bf16 kv_raw [rows][512] in [-1, 1] and k_norm_w [kDflashHeadDim] in [0.5, 1.5].
    std::vector<__nv_bfloat16> h_kv(static_cast<std::size_t>(kRows) * 2 * kDflashKvDim);
    for (__nv_bfloat16& x : h_kv) { x = __float2bfloat16(2.0f * uniform_pm_half(rng)); }
    std::vector<__nv_bfloat16> h_w(kDflashHeadDim);
    for (__nv_bfloat16& x : h_w) { x = __float2bfloat16(1.0f + uniform_pm_half(rng)); }

    // Identical random initial ring bytes for both copies (3 slots, k_ring then v_ring each).
    std::vector<__nv_bfloat16> h_init(
        static_cast<std::size_t>(kSlots) * slot_stride / sizeof(__nv_bfloat16));
    for (__nv_bfloat16& x : h_init) { x = __float2bfloat16(uniform_pm_half(rng)); }

    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));
    __nv_bfloat16* d_kv          = nullptr;
    __nv_bfloat16* d_w            = nullptr;
    std::int32_t* d_pos           = nullptr;
    std::int32_t* d_slot          = nullptr;
    std::int32_t* d_one           = nullptr;
    __nv_bfloat16* d_got          = nullptr;
    __nv_bfloat16* d_ref          = nullptr;
    CUDA_CHECK(cudaMalloc(&d_kv, h_kv.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMemcpy(d_kv, h_kv.data(), h_kv.size() * sizeof(__nv_bfloat16),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&d_w, h_w.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(__nv_bfloat16),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&d_pos, sizeof(pos_host)));
    CUDA_CHECK(cudaMemcpy(d_pos, pos_host, sizeof(pos_host), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&d_slot, sizeof(row_slot_host)));
    CUDA_CHECK(cudaMemcpy(d_slot, row_slot_host, sizeof(row_slot_host), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&d_one, sizeof(std::int32_t)));
    const std::int32_t one_host = 1;
    CUDA_CHECK(cudaMemcpy(d_one, &one_host, sizeof(std::int32_t), cudaMemcpyHostToDevice));
    const std::size_t buf_bytes = static_cast<std::size_t>(kSlots) * slot_stride;
    CUDA_CHECK(cudaMalloc(&d_got, buf_bytes));
    CUDA_CHECK(cudaMalloc(&d_ref, buf_bytes));
    CUDA_CHECK(cudaMemcpy(d_got, h_init.data(), h_init.size() * sizeof(__nv_bfloat16),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ref, h_init.data(), h_init.size() * sizeof(__nv_bfloat16),
                          cudaMemcpyHostToDevice));

    // Per-row reference: T = 1 decode write into that row's slot of the reference buffer.
    for (std::int32_t r = 0; r < kRows; ++r) {
        const std::int64_t off = static_cast<std::int64_t>(row_slot_host[r]) * slot_stride_elems;
        dflash_context_kv_write(
            d_kv + static_cast<std::size_t>(r) * 2 * kDflashKvDim, d_w, d_pos + r, d_one, 1, 0,
            kDflashRingCapacity, eps, d_ref + static_cast<std::size_t>(off),
            d_ref + ring_elems + static_cast<std::size_t>(off), stream);
    }

    dflash_context_kv_write_batched(d_kv, d_w, d_pos, d_slot, slot_stride, kRows,
                                    kDflashRingCapacity, eps, d_got, d_got + ring_elems, stream);
    check_bit_exact("dflash ctx buffers", d_got, d_ref, buf_bytes);

    CUDA_CHECK(cudaStreamDestroy(stream));
    CUDA_CHECK(cudaFree(d_kv));
    CUDA_CHECK(cudaFree(d_w));
    CUDA_CHECK(cudaFree(d_pos));
    CUDA_CHECK(cudaFree(d_slot));
    CUDA_CHECK(cudaFree(d_one));
    CUDA_CHECK(cudaFree(d_got));
    CUDA_CHECK(cudaFree(d_ref));
    std::printf("  dflash ctx batched ok\n");
}

} // namespace

int main() {
    std::printf("batched kernel tests\n");
    test_gdn_batched();
    test_ple_batched();
    test_qsa_batched();
    test_indexer_score_batched();
    test_qsa_attention_batched();
    test_sample_batched();
    test_dflash_ctx_batched();
    std::printf("PASS\n");
    return 0;
}