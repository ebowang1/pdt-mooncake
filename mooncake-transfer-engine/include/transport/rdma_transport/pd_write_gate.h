// Per-engine PD admission. The READ budget and PD budget never share counters.
#pragma once
#include "transport/rdma_transport/l3_read_gate.h"
#include <algorithm>
#include <map>
#include <string>

namespace mooncake {

// Shared by every queued prefix slice and the final send of ONE bootstrap
// room. Promotion is monotonic and is visible even during a synchronous call.
struct PdFlow {
    std::atomic<bool> urgent{false};
    // The synchronous sender is preventing another room from running.
    std::atomic<bool> inherited{false};
    void inherit(bool value) { inherited.store(value, std::memory_order_release); }
    void promote() { urgent.store(true, std::memory_order_release); }
    bool isUrgent() const { return urgent.load(std::memory_order_acquire); }
};

struct PdQuantum {
    std::shared_ptr<PdFlow> flow;
    uint64_t max_block_us;
    // Zero means this work has not stalled since its last accepted post.
    std::atomic<uint64_t> stalled_since_us{0};
    std::atomic<bool> rescue{false};
    PdQuantum(std::shared_ptr<PdFlow> f, uint64_t timeout)
        : flow(std::move(f)), max_block_us(timeout) {
        if (!flow || !timeout || timeout > 1000000)
            throw std::invalid_argument("Invalid PD scheduling quantum");
    }
};

struct PdTarget {
    using Range = std::pair<uint64_t, uint64_t>;  // base, byte count
    std::vector<Range> ranges;
    std::shared_ptr<const uint64_t> signal;  // aliases the owning RC link
    std::mutex mutex;
    uint64_t last = 0, since = 0;
    std::atomic<uint64_t> expired{0}, observations{0};
    // The direct PD sender serializes synchronous writes to a destination.
    // Only main KV writes within the registered extents consult this slot.
    std::shared_ptr<PdQuantum> active;
    std::atomic<uint64_t> urgent_checks{0}, escapes{0}, quanta{0};
    std::atomic<uint64_t> inherited_checks{0};

    void begin(std::shared_ptr<PdFlow> flow, uint64_t max_block_us) {
        auto next = std::make_shared<PdQuantum>(std::move(flow), max_block_us);
        std::shared_ptr<PdQuantum> empty;
        if (!std::atomic_compare_exchange_strong(&active, &empty, next))
            throw std::logic_error("Concurrent PD sends on one destination");
        ++quanta;
    }
    void finish(const std::shared_ptr<PdFlow>& flow) {
        auto q = std::atomic_load(&active);
        if (!q || q->flow != flow ||
            !std::atomic_compare_exchange_strong(
                &active, &q, std::shared_ptr<PdQuantum>{}))
            throw std::logic_error("Mismatched PD send completion");
    }

    // Re-arm on actual send progress, never on a speculative budget check.
    // One rescue lets the worker reach the next successful doorbell only.
    void progress() {
        auto q = std::atomic_load(&active);
        if (!q) return;
        q->stalled_since_us.store(0, std::memory_order_release);
        q->rescue.store(false, std::memory_order_release);
    }

    bool exempt(uint64_t now_us) {
        auto q = std::atomic_load(&active);
        if (!q) return false;
        if (q->flow->isUrgent()) {
            ++urgent_checks;
            return true;
        }
        if (q->flow->inherited.load(std::memory_order_acquire)) {
            ++inherited_checks;
            return true;
        }
        uint64_t first = 0;
        if (q->stalled_since_us.compare_exchange_strong(first, now_us))
            return false;
        if (now_us < first || now_us - first < q->max_block_us) return false;
        if (!q->rescue.exchange(true)) ++escapes;
        return true;
    }

    PdTarget(std::vector<Range> buffers, std::shared_ptr<const uint64_t> word)
        : ranges(std::move(buffers)), signal(std::move(word)) {
        if (ranges.empty() || reinterpret_cast<uintptr_t>(signal.get()) % 8)
            throw std::invalid_argument("Invalid PD registration");
        std::sort(ranges.begin(), ranges.end());
        uint64_t end = 0;
        for (auto [base, n] : ranges) {
            if (!base || !n || n > UINT64_MAX - base || base < end)
                throw std::invalid_argument("Invalid or overlapping PD ranges");
            end = base + n;
        }
    }

    bool contains(uint64_t addr, uint64_t n) const {
        auto it = std::upper_bound(ranges.begin(), ranges.end(),
                                   Range{addr, UINT64_MAX});
        if (it == ranges.begin()) return false;
        const auto &r = *--it;
        return n && n <= r.second && addr - r.first <= r.second - n;
    }

    bool paused(uint64_t ms) {
        if (!signal) return false;  // matched limit-only baseline
        std::lock_guard<std::mutex> guard(mutex);
        const auto word = __atomic_load_n(signal.get(), __ATOMIC_ACQUIRE);
        if (word > last) {
            last = word;
            since = ms;
            ++observations;
        }
        if (!(last & 1) || since == UINT64_MAX) return false;
        if (ms >= since && ms - since >= 5000) {
            ++expired;
            since = UINT64_MAX;
            return false;
        }
        return true;
    }
};

class PdWriteGate {
    using Table = std::map<uint64_t, std::shared_ptr<PdTarget>>;
    std::shared_ptr<const Table> table_;
    std::mutex update_;
    std::atomic<unsigned> limit_{0};

   public:
    // Reuse the atomic accounting primitive (including forced QP cleanup).
    L3ReadGate budget;
    std::atomic<uint64_t> local_blocks{0}, remote_blocks{0}, posted{0};

    unsigned limit() const { return limit_.load(std::memory_order_acquire); }
    void bind(uint64_t segment, unsigned n, std::shared_ptr<PdTarget> target) {
        std::lock_guard<std::mutex> guard(update_);
        if (!target || n == 0 || n > 65535 || (limit() && n != limit()))
            throw std::invalid_argument("Invalid PD WRITE limit");
        auto old = std::atomic_load(&table_);
        auto next = old ? std::make_shared<Table>(*old) : std::make_shared<Table>();
        // A new registration must use a fresh session. Never silently replace
        // the gate while an old session is still submitting.
        if (!next->emplace(segment, target).second)
            throw std::logic_error("Duplicate PD target");
        std::atomic_store(&table_, std::shared_ptr<const Table>(next));
        limit_.store(n, std::memory_order_release);
    }
    std::shared_ptr<PdTarget> find(uint64_t segment) const {
        if (!limit()) return {};
        auto t = std::atomic_load(&table_);
        auto it = t->find(segment);
        return it == t->end() ? nullptr : it->second;
    }
    bool blocked(PdTarget &target, const std::shared_ptr<L3ReadGroup> &local) {
        if (!target.signal) return false;
        using namespace std::chrono;
        const bool local_pause = local && local->paused();
        const auto now = steady_clock::now().time_since_epoch();
        if (!local_pause && !target.paused(duration_cast<milliseconds>(now).count()))
            return false;
        if (target.exempt(duration_cast<microseconds>(now).count())) return false;
        if (local_pause) ++local_blocks;
        else ++remote_blocks;
        return true;
    }
    std::map<std::string, uint64_t> stats() {
        auto t = std::atomic_load(&table_);
        uint64_t timeouts = 0, observed = 0, active = 0;
        uint64_t urgent = 0, inherited = 0, escapes = 0, quanta = 0;
        if (t) for (auto &item : *t) {
            auto &target = *item.second;
            urgent += target.urgent_checks.load();
            inherited += target.inherited_checks.load();
            escapes += target.escapes.load();
            quanta += target.quanta.load();
            timeouts += target.expired.load();
            observed += target.observations.load();
            if (target.signal && __atomic_load_n(target.signal.get(), __ATOMIC_ACQUIRE))
                ++active;
        }
        return {{"sessions", t ? t->size() : 0}, {"signaled", active},
                {"limit", limit()}, {"peak", budget.peak()},
                {"outstanding", budget.outstanding()}, {"posted", posted.load()},
                {"local_blocks", local_blocks.load()}, {"remote_blocks", remote_blocks.load()},
                {"observations", observed}, {"timeouts", timeouts},
                {"urgent_checks", urgent}, {"inherited_checks", inherited},
                {"stall_rescues", escapes}, {"quantum_escapes", escapes},
                {"pd_quanta", quanta}};
    }
};
}  // namespace mooncake
