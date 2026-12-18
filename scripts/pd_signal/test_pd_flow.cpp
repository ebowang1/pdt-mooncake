// Standalone CPU test, no verbs or CUDA required.
#include "transport/rdma_transport/pd_write_gate.h"
#include <cassert>
#include <iostream>
#include <thread>
using namespace mooncake;

int main() {
    PdWriteGate gate;
    auto word = std::make_shared<uint64_t>(1);
    auto target = std::make_shared<PdTarget>(
        std::vector<PdTarget::Range>{{4096, 8192}}, word);
    gate.bind(7, 16, target);
    auto flow = std::make_shared<PdFlow>();
    auto next = std::make_shared<PdFlow>();
    auto local = std::make_shared<L3ReadGroup>(
        std::make_shared<uint32_t>(1), 1, 16, std::vector<uint64_t>{9});
    assert(gate.blocked(*target, nullptr));
    target->begin(flow, 1000000);
    assert(gate.blocked(*target, nullptr));
    assert(gate.blocked(*target, local));
    assert(local->readPaused());
    local->read_urgent.store(true);
    assert(!local->readPaused());
    assert(local->paused());
    assert(gate.blocked(*target, local));
    local->read_urgent.store(false);
    assert(local->readPaused());
    try { target->begin(next, 5); assert(false); }
    catch (const std::logic_error&) {}
    try { target->finish(next); assert(false); }
    catch (const std::logic_error&) {}
    std::thread promote([&] { flow->promote(); });
    promote.join();
    assert(!gate.blocked(*target, local));
    assert(!gate.blocked(*target, nullptr));
    std::atomic<unsigned> used{0};
    assert(gate.budget.reserve(16, gate.limit(), used));
    assert(!gate.budget.reserve(1, gate.limit(), used));
    gate.budget.abandon(used);
    // Two endpoints, two QPs each, same transport. The local counters
    // account for cleanup only. They are not independent budgets.
    std::atomic<unsigned> a{0}, b{0};
    assert(gate.budget.reserve(6, gate.limit(), a));
    assert(gate.budget.reserve(4, gate.limit(), a));
    assert(gate.budget.reserve(4, gate.limit(), b));
    assert(gate.budget.reserve(2, gate.limit(), b));
    assert(a == 10 && b == 6 && gate.budget.outstanding() == 16);
    assert(!gate.budget.reserve(1, gate.limit(), b));
    L3ReadGate reads;
    std::atomic<unsigned> host{0};
    assert(reads.reserve(16, 16, host));
    bool charged = true;
    gate.budget.release(charged, a);
    gate.budget.release(charged, a);  // duplicate completion cannot free twice
    assert(gate.budget.outstanding() == 15);
    assert(gate.budget.reserve(1, gate.limit(), b));
    gate.budget.abandon(a);
    assert(gate.budget.outstanding() == 7 && reads.outstanding() == 16);
    gate.budget.abandon(b);
    reads.abandon(host);
    target->finish(flow);
    assert(gate.blocked(*target, nullptr));
    target->begin(next, 5);
    assert(!target->exempt(100));
    assert(!target->exempt(104));
    assert(target->exempt(105));
    assert(target->exempt(106));
    target->progress();
    assert(!target->exempt(107));
    next->inherit(true);
    assert(target->exempt(108));
    next->inherit(false);
    assert(!target->exempt(109));
    for (uint64_t now = 110; now < 1000; now += 4) {
        // The total lifetime can be arbitrarily long. There is always
        // progress before five microseconds elapse.
        target->progress();
        assert(!target->exempt(now));
        assert(!target->exempt(now+3));
    }
    target->finish(next);
    target->begin(next, 5);
    assert(!target->exempt(110));
    target->finish(next);
    assert(gate.stats().at("quantum_escapes") == 1);
    assert(gate.stats().at("stall_rescues") == 1);
    assert(gate.stats().at("inherited_checks") == 1);
    assert(gate.stats().at("urgent_checks") == 2);
    assert(gate.stats().at("pd_quanta") == 3);
    assert(gate.stats().at("peak") == 16);
    PdTarget bounded({{4096, 8192}}, nullptr);
    bounded.begin(next, 5);
    assert(!gate.blocked(bounded, local));
    bounded.finish(next);
    std::cout << "PD flow tests passed\n";
}
