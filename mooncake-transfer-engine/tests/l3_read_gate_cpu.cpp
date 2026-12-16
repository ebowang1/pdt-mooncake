// Standalone CPU test. No verbs, CUDA or Mooncake service required.
#include "transport/rdma_transport/l3_read_gate.h"
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <cassert>
#include <thread>
#include <vector>

int main() {
    using namespace mooncake;
    alignas(64) uint32_t flags[8 * 16]{};
    auto words = std::shared_ptr<const uint32_t>(flags, [](const uint32_t *) {});
    auto group = std::make_shared<L3ReadGroup>(
        words, 8, 24, std::vector<uint64_t>{10, 20});
    L3ReadGate gate;
    assert(!gate.group());
    gate.configure(group);
    assert(group->matches(10) && group->matches(20) && !group->matches(30));
    assert(!group->paused(0));
    flags[0] = flags[7 * 16] = 1;
    assert(group->paused(1));
    flags[0] = 0;
    assert(group->paused(4));  // peer is still in Combine
    flags[7 * 16] = 0;
    assert(!group->paused(5));
    flags[16] = 1;
    assert(group->paused(10));
    flags[32] = 2;
    assert(group->paused(5010) && group->timeouts() == 1);
    flags[32] = 0;
    assert(!group->paused(5011));
    flags[16] = 2;
    assert(group->paused(5012));  // same rank, new epoch
    flags[16] = 0;
    assert(!group->paused(5013));

    // Eight concurrent endpoint senders, no CQEs until they have all stopped.
    std::atomic<unsigned> local{0}, other{0};
    std::vector<std::thread> workers;
    for (unsigned i = 0; i < 8; ++i)
        workers.emplace_back([&] {
            while (gate.reserve(1, gate.group()->limit, local))
                assert(gate.outstanding() <= 24);
        });
    for (auto &worker : workers) worker.join();
    assert(gate.outstanding() == 24 && !gate.reserve(1, 24, local));
    bool charged[24];
    for (bool &c : charged) c = true;
    // First 7 posted, suffix rejected. Five successful CQEs and two errors.
    for (int i = 7; i < 24; ++i) gate.release(charged[i], local);
    assert(gate.outstanding() == 7);
    for (bool &c : charged) gate.release(c, local);
    assert(!gate.outstanding());
    assert(gate.reserve(24, 24, local));
    for (bool &c : charged) {
        c = true;
        gate.release(c, local);
    }
    assert(!gate.outstanding() && !local && gate.peak() == 24);
    assert(gate.reserve(11, 24, local) && gate.reserve(13, 24, other));
    bool pending = true;
    std::thread cq([&] { gate.release(pending, local); });
    gate.abandon(local);
    cq.join();
    assert(gate.outstanding() == 13 && !local);
    gate.abandon(other);
    assert(!gate.outstanding());
}
