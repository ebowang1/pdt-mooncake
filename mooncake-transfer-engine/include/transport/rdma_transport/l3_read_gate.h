// One admission budget per rank's TransferEngine, shared across all L3 QPs.
#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <utility>
#include <vector>

namespace mooncake {

class L3ReadGroup {
    struct Slot {
        uint32_t epoch = 0;
        uint64_t since = 0;
    };

    std::shared_ptr<const uint32_t> words_;
    std::vector<Slot> slots_;
    std::vector<uint64_t> targets_;
    std::mutex lock_;
    std::atomic<uint64_t> timeouts_{0};

   public:
    const unsigned limit;
    // This engine has one synchronous L3 GET producer. Its current batch
    // may bypass READ pause only. PD and PUT still see the raw EP marker.
    std::atomic<bool> read_urgent{false};
    std::atomic<uint64_t> urgent_admissions{0};
    bool readPaused() {
        return !read_urgent.load(std::memory_order_acquire) && paused();
    }
    L3ReadGroup(std::shared_ptr<const uint32_t> words, unsigned ranks,
                unsigned max_outstanding_wqe, std::vector<uint64_t> targets)
        : words_(std::move(words)), slots_(ranks), targets_(std::move(targets)),
          limit(max_outstanding_wqe) {
        if (!words_ || !ranks || ranks > 64 || !limit || limit > 65535 ||
            targets_.empty())
            throw std::invalid_argument("Invalid L3 READ group");
    }

    bool matches(uint64_t segment) const {
        for (auto id : targets_)
            if (id == segment) return true;
        return false;
    }

    uint64_t timeouts() const { return timeouts_.load(); }

    // System-scope GPU stores use one aligned uint32 per cache line. Never
    // wait here: a blocked sender must keep polling CQ and serving writes.
    bool paused(uint64_t now_ms) {
        std::lock_guard<std::mutex> guard(lock_);
        bool any = false;
        for (size_t i = 0; i < slots_.size(); ++i) {
            const uint32_t epoch =
                __atomic_load_n(words_.get() + i * 16, __ATOMIC_ACQUIRE);
            auto &slot = slots_[i];
            if (slot.epoch != epoch) slot = {epoch, now_ms};
            if (!epoch) continue;
            // Fail open only for this stale generation. Another rank can
            // still require protection, as can this rank's next window.
            if (slot.since == UINT64_MAX) continue;
            if (now_ms >= slot.since && now_ms - slot.since >= 5000) {
                slot.since = UINT64_MAX;
                timeouts_.fetch_add(1, std::memory_order_relaxed);
                continue;
            }
            any = true;
        }
        return any;
    }

    bool paused() {
        using namespace std::chrono;
        return paused(duration_cast<milliseconds>(
                          steady_clock::now().time_since_epoch()).count());
    }
};

class L3ReadGate {
    std::shared_ptr<L3ReadGroup> group_;
    std::atomic<bool> enabled_{false};
    std::atomic<unsigned> used_{0};
    std::atomic<unsigned> peak_{0};

   public:
    void configure(std::shared_ptr<L3ReadGroup> group) {
        std::atomic_store(&group_, std::move(group));
        enabled_.store(true, std::memory_order_release);
    }

    std::shared_ptr<L3ReadGroup> group() const {
        if (!enabled_.load(std::memory_order_acquire)) return nullptr;
        return std::atomic_load(&group_);
    }

    unsigned outstanding() const { return used_.load(std::memory_order_relaxed); }

    unsigned peak() const { return peak_.load(std::memory_order_relaxed); }

    // Charge before doorbell: a CQE can beat the return of ibv_post_send.
    bool reserve(unsigned count, unsigned limit, std::atomic<unsigned> &local) {
        unsigned n = outstanding();
        while (n <= limit && count <= limit - n) {
            if (used_.compare_exchange_weak(n, n + count,
                                           std::memory_order_relaxed)) {
                local.fetch_add(count, std::memory_order_relaxed);
                unsigned high = peak();
                while (high < n + count &&
                       !peak_.compare_exchange_weak(high, n + count,
                                                    std::memory_order_relaxed)) {}
                return true;
            }
        }
        return false;
    }

    void release(bool &charged, std::atomic<unsigned> &local) {
        if (!charged) return;
        charged = false;
        unsigned n = local.load(std::memory_order_relaxed);
        while (n) {
            if (local.compare_exchange_weak(n, n - 1, std::memory_order_relaxed)) {
                used_.fetch_sub(1, std::memory_order_relaxed);
                return;
            }
        }
    }

    // A forced QP teardown can discard outstanding CQEs. Race the CQ path
    // for the same local credits, never subtract another endpoint's share.
    void abandon(std::atomic<unsigned> &local) {
        const auto left = local.exchange(0, std::memory_order_relaxed);
        if (left) used_.fetch_sub(left, std::memory_order_relaxed);
    }
};

}  // namespace mooncake
