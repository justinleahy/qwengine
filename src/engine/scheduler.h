#pragma once
// Scheduling helpers for concurrent sequence slots (std-only so host tests can use them).
#include <algorithm>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <optional>
#include <span>

namespace qwengine::engine {

// FIFO ticket lock: waiters acquire in arrival order.
class FairTurnLock {
public:
    void acquire() {
        std::unique_lock lock(mu_);
        const std::uint64_t ticket = next_++;
        cv_.wait(lock, [&] { return serving_ == ticket; });
    }
    void release() {
        { std::lock_guard lock(mu_); ++serving_; }
        cv_.notify_all();
    }
    // True when a caller other than the current holder is waiting for a turn.
    [[nodiscard]] bool has_waiters() const {
        std::lock_guard lock(mu_);
        return next_ > serving_ + 1;
    }
private:
    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::uint64_t next_ = 0;
    std::uint64_t serving_ = 0;
};

struct SlotCandidate {
    std::size_t index = 0;
    std::span<const std::int32_t> seq;        // tokens the slot's state currently holds
    std::span<const std::int32_t> snapshots;  // positions of the slot's session snapshots
    std::uint64_t last_used = 0;              // larger = more recently used
};

// Prompt tokens a slot could restore instead of prefilling: the largest snapshot position p with
// 0 < p <= min(lcp - 1, prompt_len - 1), where lcp is the common prefix of the slot's sequence and
// the prompt (the SessionStore reuse rule). A shared chat-template prefix alone reuses nothing.
[[nodiscard]] inline std::size_t reusable_tokens(const SlotCandidate& c,
                                                 std::span<const std::int32_t> prompt) {
    std::size_t lcp     = 0;
    const std::size_t n = std::min(c.seq.size(), prompt.size());
    while (lcp < n && c.seq[lcp] == prompt[lcp]) ++lcp;
    if (lcp == 0 || prompt.empty()) return 0;
    const std::size_t limit = std::min(lcp - 1, prompt.size() - 1);
    std::size_t best        = 0;
    for (const std::int32_t p : c.snapshots) {
        if (p > 0 && static_cast<std::size_t>(p) <= limit) best = std::max(best, std::size_t(p));
    }
    return best;
}

// Best idle slot for a prompt: most reusable snapshot tokens (only when allow_prefix_reuse), then
// least recently used, then lowest index. Ranking by reusable tokens rather than raw prefix length
// keeps short prompts that only share the chat template from evicting a slot's long-prompt cache.
// nullopt when `idle` is empty.
[[nodiscard]] inline std::optional<std::size_t> pick_slot(std::span<const SlotCandidate> idle,
                                                          std::span<const std::int32_t> prompt,
                                                          bool allow_prefix_reuse) {
    std::size_t best             = 0;
    std::size_t best_reuse       = 0;
    std::uint64_t best_last_used = 0;
    bool found                   = false;
    for (const SlotCandidate& c : idle) {
        const std::size_t reuse = allow_prefix_reuse ? reusable_tokens(c, prompt) : 0;
        if (!found || reuse > best_reuse ||
            (reuse == best_reuse && (c.last_used < best_last_used ||
                                     (c.last_used == best_last_used && c.index < best)))) {
            best           = c.index;
            best_reuse     = reuse;
            best_last_used = c.last_used;
            found          = true;
        }
    }
    if (!found) return std::nullopt;
    return best;
}

}  // namespace qwengine::engine