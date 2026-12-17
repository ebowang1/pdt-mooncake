// Per-engine PD admission. The READ budget and PD budget never share counters.
#pragma once
#include "transport/rdma_transport/l3_read_gate.h"
#include <algorithm>
#include <map>
#include <string>

namespace mooncake {

struct PdTarget {
    using Range = std::pair<uint64_t, uint64_t>;  // base, byte count
    std::vector<Range> ranges;
    std::shared_ptr<const uint64_t> signal;  // aliases the owning RC link
    std::mutex mutex;
    uint64_t last = 0, since = 0;
    std::atomic<uint64_t> expired{0}, observations{0};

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
        if (local && local->paused()) {
            ++local_blocks;
            return true;
        }
        using namespace std::chrono;
        if (target.paused(duration_cast<milliseconds>(
                               steady_clock::now().time_since_epoch()).count())) {
            ++remote_blocks;
            return true;
        }
        return false;
    }
    std::map<std::string, uint64_t> stats() {
        auto t = std::atomic_load(&table_);
        uint64_t timeouts = 0, observed = 0, active = 0;
        if (t) for (auto &item : *t) {
            auto &target = *item.second;
            timeouts += target.expired.load();
            observed += target.observations.load();
            if (target.signal && __atomic_load_n(target.signal.get(), __ATOMIC_ACQUIRE))
                ++active;
        }
        return {{"sessions", t ? t->size() : 0}, {"signaled", active},
                {"limit", limit()}, {"peak", budget.peak()},
                {"outstanding", budget.outstanding()}, {"posted", posted.load()},
                {"local_blocks", local_blocks.load()}, {"remote_blocks", remote_blocks.load()},
                {"observations", observed}, {"timeouts", timeouts}};
    }
};
}  // namespace mooncake
