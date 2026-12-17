// Experimental PD gate, one registered P->D session per isolated process.
// Bind and reconfigure only while idle. A fresh control MR is needed on reconnect.
#pragma once
#include <stdint.h>
#include <stddef.h>
#include <time.h>
#include <atomic>
#include <algorithm>

namespace pds {
using U = uint64_t;
inline U now() {
    timespec t;
    clock_gettime(CLOCK_MONOTONIC_RAW, &t);
    return U(t.tv_sec) * 1000000000ull + t.tv_nsec;
}

struct alignas(64) Gate {
    // The only remotely writable object is the aligned 8-byte word. One RC
    // writer, increasing epochs, odd PAUSE / even RESUME. Requires coherent DMA.
    alignas(64) U signal = 0;
    alignas(64) std::atomic<U> epoch{0}, blocked_at{0}, expired{0}, timeouts{0};
    std::atomic<unsigned> used{0}, peak{0};
    unsigned limit = 0;
    U src = 0, dst = 0, length = 0;
    std::atomic<U> target{UINT64_MAX};
    alignas(64) std::atomic<U> done{0}, first_stop{0}, errors{0};
    std::atomic<U> posts{0}, first_post{0}, last_post{0}, last_cq{0};
    std::atomic<U> resume_post{0}, post_after_stop{0};
    std::atomic<bool> local{false};

    static void maximum(std::atomic<U>& v, U n) {
        U old = v.load();
        while (old < n && !v.compare_exchange_weak(old, n)) {}
    }
    U read() const { return __atomic_load_n(&signal, __ATOMIC_ACQUIRE); }
    bool paused() {
        if (local.load(std::memory_order_acquire)) return true;
        U word = read(), old = epoch.load();
        if (word > old) {
            maximum(epoch, word);
            if (word & 1) blocked_at.store(now());
        }
        word = epoch.load();
        if (!(word & 1) || expired.load() >= word) return false;
        const auto t = now();
        U start = blocked_at.load();
        if (start && t >= start && t - start >= 5000000000ull) {
            maximum(expired, word);
            ++timeouts;
            return false;
        }
        U zero = 0;
        first_stop.compare_exchange_strong(zero, t);
        return true;
    }
    bool match(U a, U b, size_t n, U segment) {
        if (!limit || a < src || b < dst || n > length ||
            a-src > length-n || b-dst > length-n) return false;
        // The isolated engine's initial warm-up binds the registered buffer pair.
        U empty = UINT64_MAX;
        if (target.load() == empty) target.compare_exchange_strong(empty, segment);
        return target.load() == segment;
    }
    unsigned available() const {
        unsigned n = used.load();
        return n >= limit ? 0 : limit-n;
    }
    bool reserve(unsigned n) {
        unsigned u = used.load();
        do {
            if (u > limit || n > limit-u || paused()) return false;
        } while (!used.compare_exchange_weak(u, u+n));
        unsigned old = peak.load();
        while (old < u+n && !peak.compare_exchange_weak(old, u+n)) {}
        return true;
    }
    void release(unsigned n) {
        if (n && used.fetch_sub(n) < n) ++errors;
    }
    void posted(U t, unsigned n) {
        if (!n) return;
        U zero = 0;
        first_post.compare_exchange_strong(zero, t);
        maximum(last_post, t);
        posts += n;
        U cut = first_stop.load();
        if (cut && t >= cut && read() & 1) post_after_stop += n;
        if (cut && !(read() & 1)) {
            zero = 0;
            resume_post.compare_exchange_strong(zero, t);
        }
    }
    void completed(U t) {
        maximum(last_cq, t);
        release(1);
        ++done;
    }
};
extern Gate gate;
} // namespace pds
