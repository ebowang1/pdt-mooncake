// Dedicated single-writer RC doorbells. Bootstrap is handled by the existing
// P/D control plane. No data WR or control-plane socket is used for markers.
#pragma once
#include <infiniband/verbs.h>
#include <array>
#include <atomic>
#include <chrono>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace mooncake {

class PdSignalLink {
    ibv_context *ctx_ = nullptr;
    ibv_pd *pd_ = nullptr;
    ibv_cq *cq_ = nullptr;
    ibv_qp *qp_ = nullptr;
    ibv_mr *mr_ = nullptr;
    int gid_;
    uint64_t addr_ = 0;
    uint32_t key_ = 0;
    bool connected_ = false;
    bool pending_ = false;
    uint64_t last_ = 0;
    bool initial_ = true;
    std::chrono::steady_clock::time_point submitted_;
    alignas(64) uint64_t word_ = 0;

    static void check(bool ok, const char *what) {
        if (!ok) throw std::runtime_error(what);
    }

    void cleanup() {
        if (qp_) ibv_destroy_qp(qp_);
        if (mr_) ibv_dereg_mr(mr_);
        if (cq_) ibv_destroy_cq(cq_);
        if (pd_) ibv_dealloc_pd(pd_);
        if (ctx_) ibv_close_device(ctx_);
    }

   public:
    using Descriptor = std::array<uint64_t, 5>;
    PdSignalLink(const PdSignalLink &) = delete;
    PdSignalLink &operator=(const PdSignalLink &) = delete;
    ~PdSignalLink() { cleanup(); }

    PdSignalLink(std::string device, int gid, bool receive) : gid_(gid) {
        check(gid >= 0 && gid <= 255, "Invalid PD GID");
        int count = 0;
        auto devices = ibv_get_device_list(&count);
        check(devices, "PD verbs devices unavailable");
        for (int i = 0; i < count; ++i)
            if (device == ibv_get_device_name(devices[i])) {
                ctx_ = ibv_open_device(devices[i]);
                break;
            }
        ibv_free_device_list(devices);
        check(ctx_, "Cannot open PD control HCA");
        try {
            pd_ = ibv_alloc_pd(ctx_);
            check(pd_, "PD control protection domain");
            cq_ = ibv_create_cq(ctx_, 32, nullptr, nullptr, 0);
            check(cq_, "PD control CQ");
            if (receive) {
                mr_ = ibv_reg_mr(pd_, &word_, sizeof(word_),
                                 IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE);
                check(mr_, "PD control inbox registration");
            }
            ibv_qp_init_attr a{};
            a.send_cq = a.recv_cq = cq_;
            a.qp_type = IBV_QPT_RC;
            a.cap.max_send_wr = 8;
            a.cap.max_recv_wr = 1;
            a.cap.max_send_sge = a.cap.max_recv_sge = 1;
            a.cap.max_inline_data = 8;
            qp_ = ibv_create_qp(pd_, &a);
            check(qp_, "PD control QP");
            ibv_qp_attr q{};
            q.qp_state = IBV_QPS_INIT;
            q.port_num = 1;
            q.qp_access_flags = receive ? IBV_ACCESS_REMOTE_WRITE : 0;
            check(!ibv_modify_qp(qp_, &q, IBV_QP_STATE | IBV_QP_PORT |
                                IBV_QP_PKEY_INDEX | IBV_QP_ACCESS_FLAGS), "PD QP INIT");
        } catch (...) {
            cleanup();
            throw;
        }
    }

    Descriptor descriptor() const {
        Descriptor d{};
        ibv_gid gid{};
        check(!ibv_query_gid(ctx_, 1, gid_, &gid), "PD control GID");
        std::memcpy(d.data(), gid.raw, 16);
        d[2] = qp_->qp_num;
        if (mr_) {
            d[3] = reinterpret_cast<uintptr_t>(&word_);
            d[4] = mr_->rkey;
        }
        return d;
    }

    void connect(const Descriptor &d) {
        check(!connected_ && d[2] && d[2] <= 0xffffff && d[4] <= UINT32_MAX &&
              (mr_ ? (!d[3] && !d[4]) : (d[3] && !(d[3] % 8))),
              "Invalid PD control handshake");
        ibv_qp_attr q{};
        q.qp_state = IBV_QPS_RTR;
        q.dest_qp_num = d[2];
        q.path_mtu = IBV_MTU_1024;
        q.max_dest_rd_atomic = 1;
        q.min_rnr_timer = 12;
        q.ah_attr.port_num = 1;
        q.ah_attr.is_global = 1;
        std::memcpy(q.ah_attr.grh.dgid.raw, d.data(), 16);
        q.ah_attr.grh.sgid_index = gid_;
        q.ah_attr.grh.hop_limit = 64;
        q.ah_attr.grh.traffic_class = 160;
        check(!ibv_modify_qp(qp_, &q, IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU |
                            IBV_QP_DEST_QPN | IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC |
                            IBV_QP_MIN_RNR_TIMER), "PD QP RTR");
        q.qp_state = IBV_QPS_RTS;
        q.timeout = 14;
        q.retry_cnt = 6;
        q.rnr_retry = 6;
        q.max_rd_atomic = 1;
        check(!ibv_modify_qp(qp_, &q, IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT |
                            IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC),
              "PD QP RTS");
        addr_ = d[3];
        key_ = d[4];
        connected_ = true;
    }
    bool sender() const { return connected_ && !mr_; }
    const uint64_t *inbox() const {
        check(connected_ && mr_, "PD control inbox not ready");
        return &word_;
    }
    // One outstanding inline WR per peer. A slow peer cannot stall fan-out.
    bool progress(uint64_t word) {
        if (pending_) {
            ibv_wc wc{};
            int n = ibv_poll_cq(cq_, 1, &wc);
            check(n >= 0, "PD control CQ error");
            if (!n) {
                check(std::chrono::steady_clock::now() - submitted_ <
                      std::chrono::seconds(1), "PD control timeout");
                return false;
            }
            check(wc.status == IBV_WC_SUCCESS, "PD control completion error");
            pending_ = false;
        }
        if (!initial_ && word == last_) return false;
        if (!initial_ && (word >> 1) > (last_ >> 1) + 1)
            skipped += (word >> 1) - (last_ >> 1) - 1;
        ibv_sge sg{};
        sg.addr = reinterpret_cast<uintptr_t>(&word);
        sg.length = sizeof(word);
        ibv_send_wr wr{}, *bad = nullptr;
        wr.sg_list = &sg;
        wr.num_sge = 1;
        wr.opcode = IBV_WR_RDMA_WRITE;
        wr.send_flags = IBV_SEND_INLINE | IBV_SEND_SIGNALED;
        wr.wr.rdma.remote_addr = addr_;
        wr.wr.rdma.rkey = key_;
        check(!ibv_post_send(qp_, &wr, &bad), "PD control post error");
        submitted_ = std::chrono::steady_clock::now();
        last_ = word;
        initial_ = false;
        pending_ = true;
        return true;
    }
    std::atomic<uint64_t> skipped{0};
    std::atomic<bool> failed{false};
    std::atomic<bool> attached{false};
};

class PdSignalPublisher {
    const uint64_t *marker_;
    using Link = std::shared_ptr<PdSignalLink>;
    std::vector<Link> peers_;
    std::mutex lock_;
    std::atomic<uint64_t> sent_{0}, errors_{0};
    std::atomic<bool> stop_{false};
    std::thread worker_;

    void run() {
        while (!stop_.load(std::memory_order_acquire)) {
            std::lock_guard<std::mutex> guard(lock_);
            uint64_t state = __atomic_load_n(marker_, __ATOMIC_ACQUIRE);
            for (auto &link : peers_) {
                if (link->failed.load()) continue;
                try {
                    if (link->progress(state)) ++sent_;
                } catch (...) {
                    link->failed = true;
                    ++errors_;
                }
            }
        }
    }

   public:
    explicit PdSignalPublisher(uintptr_t address)
        : marker_(reinterpret_cast<const uint64_t *>(address)) {
        if (!address || address % 8) throw std::invalid_argument("Invalid PD marker");
    }
    void add(Link link) {
        std::lock_guard<std::mutex> guard(lock_);
        if (!link || !link->sender() || stop_ || link->attached.exchange(true))
            throw std::invalid_argument("Invalid PD sender");
        peers_.push_back(std::move(link));
        if (!worker_.joinable()) worker_ = std::thread([this] { run(); });
    }
    std::map<std::string, uint64_t> stats() {
        std::lock_guard<std::mutex> guard(lock_);
        uint64_t missed = 0;
        for (auto &link : peers_) missed += link->skipped.load();
        return {{"targets", peers_.size()}, {"sent", sent_.load()},
                {"errors", errors_.load()}, {"skipped", missed},
                {"marker", __atomic_load_n(marker_, __ATOMIC_ACQUIRE)}};
    }
    void close() {
        stop_ = true;
        if (worker_.joinable()) worker_.join();
    }
    ~PdSignalPublisher() { close(); }
};
}  // namespace mooncake
