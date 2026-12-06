#pragma once

// Phase 2 batched decode: ONE forward pass decodes `rows` (1..8) independent sequences, one token
// per row. Every row brings its own slot's last generated (not yet committed) token, its own
// position, its own device-resident sampling config, and its own PLE n-gram history; the Batch
// forward pass derives every per-sequence state pointer from slot 0's ModelState offset by
// row_slot * slot_stride, so nothing here depends on the runtime's active slot.
//
// Layout of the exchange buffers follows StepRunner (model/step_graph.cpp): host copies live in
// device-mapped host memory, device copies in a DeviceBuffer, and a plain (non-PDL) `step_copy`
// kernel moves input in at graph start and output out at graph end. Because that kernel is not
// PDL, everything it writes is settled for every later kernel of the step.
#include "core/decode_graph.h"
#include "core/host_memory.h"
#include "kernels/head/head.h"
#include "model/runtime.h"
#include "model/step_kernels.h"

#include <array>
#include <cstdint>
#include <memory>
#include <span>

namespace qwengine::model {

// Device-resident batched-decode inputs, refreshed from device-mapped host memory at the start of
// every graph. sizeof is a multiple of 16 bytes (step_copy moves 16-byte multiples).
struct alignas(16) BatchInDev {
  int32_t tokens[dims::kMaxGraphWidth];                     // row r's anchor token
  int32_t positions[dims::kMaxGraphWidth];                  // row r's position (NOT consecutive)
  int32_t row_slot[dims::kMaxGraphWidth];                   // row r's runtime slot
  int32_t ple_history[dims::kMaxGraphWidth][2];             // per row {prev1, prev2}
  const kernels::SamplingConfig* configs[dims::kMaxGraphWidth];  // per row, device pointers
  int32_t pad[4];                                          // keep sizeof a multiple of 16 bytes
};

// Device-resident batched-decode outputs, stored to device-mapped host memory at the end of every
// graph. sizeof is a multiple of 16 bytes.
struct alignas(16) BatchOutDev {
  int32_t tokens[dims::kMaxGraphWidth];  // row r's sampled token
  int32_t pad[4];                        // reserved; keeps sizeof a multiple of 16 bytes
};

struct BatchRow {
  int32_t slot;                            // runtime slot to decode
  int32_t anchor;                          // its last generated, not yet committed token
  const kernels::SamplingConfig* config;   // its StepRunner::config_device()
};

class BatchStepRunner {
 public:
  BatchStepRunner(ModelRuntime& rt, bool use_graphs, bool dflash);
  BatchStepRunner(const BatchStepRunner&) = delete;
  BatchStepRunner& operator=(const BatchStepRunner&) = delete;

  // One batched decode step: row r feeds `anchor` (the slot's last generated, not yet committed
  // token) at position rt.slot_position(slot). Returns the next token of each row (out[r]), and
  // commits each anchor into its slot via rt.commit_slot. rows: 1..kMaxGraphWidth, distinct slots,
  // each with slot_position + 1 <= max_context. `config` is the slot's device SamplingConfig
  // (StepRunner::config_device()).
  std::array<int32_t, dims::kMaxGraphWidth> step(std::span<const BatchRow> rows,
                                                 double* seconds = nullptr);

  // Pre-captures the batched decode CUDA graphs for widths 2..kMaxGraphWidth (width 1 is captured
  // on first use).
  void warmup_graphs();

  // Drops captured graphs (e.g. after the KV/state buffers were reallocated).
  void reset_graphs();

 private:
  void enqueue(int32_t rows, cudaStream_t s);
  void launch_or_capture(int32_t rows, cudaStream_t s);

  ModelRuntime& rt_;
  bool use_graphs_;
  bool dflash_;
  DeviceBuffer dev_;
  MappedHostBuffer host_;  // BatchInDev, then BatchOutDev
  BatchInDev* in_dev_ = nullptr;
  BatchOutDev* out_dev_ = nullptr;
  BatchInDev* in_host_ = nullptr;
  BatchOutDev* out_host_ = nullptr;
  const BatchInDev* in_mapped_ = nullptr;  // device aliases of in_host_ / out_host_
  BatchOutDev* out_mapped_ = nullptr;
  // One graph bank: every width always runs kernels::sample_batched, so raw-greedy rows need no
  // separate topology.
  std::array<std::unique_ptr<DecodeGraphExecutable>, dims::kMaxGraphWidth + 1> graphs_{};
};

}  // namespace qwengine::model