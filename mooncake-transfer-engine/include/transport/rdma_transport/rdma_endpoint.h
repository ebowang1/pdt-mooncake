// Copyright 2024 KVCache.AI
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#ifndef RDMA_ENDPOINT_H
#define RDMA_ENDPOINT_H

#include <atomic>
#include <queue>
#include <mutex>

#include "config.h"
#include "rdma_context.h"

namespace mooncake {

class RdmaEndPointTestPeer;

// RdmaEndPoint represents all QP connections between the local NIC1 (identified
// by its RdmaContext) and the remote NIC2 (identified by peer_nic_path).
// 1. After construct, resources are allocated without specifying the peers.
// 2. Handshake information needs to be exchanged with remote RdmaEndPoint.
//    - Local side calls the setupConnectionsByActive() function, passing in the
//    peer_nic_path of the remote side
//      peer_nic_path := peer_server_name@nic_name, e.g. 192.168.3.76@mlx5_3,
//      which can be obtained from RdmaContext::nicPath() on the remote side
//    - Remote side calls the setupConnectionsByPassive() function in its RPC
//    service.
//   After above steps, the RdmaEndPoint state is set to CONNECTED. With RDMA
//   ready ACK enabled, QPs first enter CONNECTED_WAIT_READY_ACK after reaching
//   RTS and become CONNECTED only after the ready-ACK phase completes.
//
// If the user initiates a disconnect() call or an error is detected internally,
// the connection is closed and the RdmaEndPoint state is set to UNCONNECTED.
// The handshake can be restarted at this point.
class RdmaEndPoint {
   public:
    enum Status {
        INITIALIZING,
        UNCONNECTED,
        CONNECTING,
        CONNECTED_WAIT_READY_ACK,
        CONNECTED,
        DESTROYING,
        DESTROYED,
    };

    friend class RdmaEndPointTestPeer;

   public:
    RdmaEndPoint(RdmaContext &context);

    ~RdmaEndPoint();

    int construct(ibv_cq *cq, size_t num_qp_list = 2, size_t max_sge = 4,
                  size_t max_wr = 256, size_t max_inline = 64);

   private:
    int reconstruct();
    int deconstruct();
    int deconstructLocked();
    void beginDestroyLocked();

   public:
    void setPeerNicPath(const std::string &peer_nic_path);

    int setupConnectionsByActive();

    int setupConnectionsByActive(const std::string &peer_nic_path) {
        setPeerNicPath(peer_nic_path);
        return setupConnectionsByActive();
    }

    using HandShakeDesc = TransferMetadata::HandShakeDesc;
    int setupConnectionsByPassive(const HandShakeDesc &peer_desc,
                                  HandShakeDesc &local_desc);

    bool active() const { return active_.load(std::memory_order_acquire); }

    void set_active(bool flag) {
        RWSpinlock::WriteGuard guard(lock_);
        if (!flag)
            inactive_time_.store(getCurrentTimeInNano(),
                                 std::memory_order_relaxed);
        active_.store(flag, std::memory_order_release);
    }

    double inactiveTime() {
        if (active_.load(std::memory_order_acquire)) return 0.0;
        return (getCurrentTimeInNano() -
                inactive_time_.load(std::memory_order_relaxed)) /
               1000000000.0;
    }

   public:
    bool connected() const { return isConnectedStatus(status()); }

    // CONNECTED_WAIT_READY_ACK means local QPs have reached RTS but the RDMA
    // ready-ACK phase has not completed yet. Only CONNECTED can post WRs.
    bool readyToSend() const { return status() == CONNECTED; }

    bool readyAckTimedOut() const;

    bool retired() const {
        auto status = status_.load(std::memory_order_relaxed);
        return status == DESTROYING || status == DESTROYED;
    }

    // Interrupts the connection, which can be triggered by user or by internal
    // error. Use setupConnectionsByActive or setupConnectionsByPassive to
    // reconnect
    void disconnect();

    // Destroy QPs before CQs (in RDMA Context)
    int destroyQP();

    // Two-phase QP destruction to avoid use-after-free in concurrent
    // submitPostSend. Phase 1 (beginDestroy): sets active_=false and
    // status_=DESTROYING, transitions QPs to ERR state so hardware flushes
    // inflight WRs to CQ. Does not block. Phase 2 (finishDestroy): called
    // after all outstanding WRs have been drained (wr_depth_list_ all zero),
    // actually destroys QPs and frees resources. Returns true if destruction
    // is complete, false if outstanding WRs remain.
    void beginDestroy();
    bool finishDestroy();

   private:
    int disconnectUnlocked();

    // Resets only pre-connected handshake attempts. Once an endpoint has ever
    // reached CONNECTED, it is retired instead of being reused.
    int resetConnection(const std::string &reason);
    int sendReadyAck(const std::string &peer_server_name,
                     const HandShakeDesc &local_desc);

   public:
    const std::string toString() const;

   public:
    // Submit some work requests to HW
    // Submitted tasks (success/failed) are removed in slice_list
    // Failed tasks (which must be submitted) are inserted in failed_slice_list
    int submitPostSend(std::vector<Transport::Slice *> &slice_list,
                       std::vector<Transport::Slice *> &failed_slice_list);

    // Get the number of QPs in this endpoint
    size_t getQPNumber() const;

    // pause_ 原子地打包介质类型和 Transport::PauseDirectionMask；0 表示未暂停。
    // 未暂停时方向查询返回默认 PAUSE_READ，旧 setPause 重载也保持 READ-only。
    // ratio 仍只表示开关，不改变现有比例语义。

    void releaseL3Read(bool &charged) {
        context_.engine().l3_reads.release(charged, l3_inflight_);
    }
    void releasePdWrite(bool &charged) {
        context_.engine().pd_writes.budget.release(charged, pd_inflight_);
    }

    int getPause() const {
        return pauseType(pause_.load(std::memory_order_relaxed));
    }

    uint8_t getPauseDirectionMask() const {
        return pauseDirectionMask(pause_.load(std::memory_order_relaxed));
    }

    bool shouldTrackPauseCqe(const Transport::Slice& slice) const {
        const uint32_t state = pause_.load(std::memory_order_relaxed);
        const int paused_type = pauseType(state);
        if (paused_type == 0 || slice.memory_type != paused_type) return false;
        const uint8_t direction_mask = pauseDirectionMask(state);
        return (slice.opcode == Transport::TransferRequest::READ &&
                (direction_mask & Transport::PAUSE_READ) != 0) ||
               (slice.opcode == Transport::TransferRequest::WRITE &&
                (direction_mask & Transport::PAUSE_WRITE) != 0);
    }

    // 兼容新旧 API：mem_type == 0 或 ratio <= 0 → resume；其他 → 存 mem_type。
    // ratio 参数仅做"是否启用"判断，具体数值不进内部状态。
    //
    // T_down 诊断：当 globalConfig().log_pause_timing 启用时，setPause 会
    //   - 在进入 pause 时记录 pause_set_ns_（nanosecond 墙时间）；
    //   - 在 pause 期间由 WorkerPool 的 CQE polling 更新
    //     last_cqe_after_pause_ns_（仅当被完成的 slice 的 memory_type
    //     等于当前 pause_ 时更新，避免 HBM 等非目标介质干扰）；
    //   - 在 resume（本函数的 pause -> 0 分支）里一次性输出
    //     T_down = last_cqe_after_pause_ns_ - pause_set_ns_ 的日志。
    // 开关关闭时所有相关字段仍然每次 setPause 读写一次，但不打印日志，
    // 开销可忽略（三次 relaxed atomic 操作）。
    void setPause(int mem_type, double ratio, uint8_t direction_mask) {
        std::lock_guard<std::mutex> post_guard(post_mutex_);
        if (mem_type == 0 || ratio <= 0.0) {
            uint32_t prev_state = pause_.exchange(0, std::memory_order_relaxed);
            if (prev_state != 0 && globalConfig().log_pause_timing) {
                uint64_t set_ns =
                    pause_set_ns_.load(std::memory_order_relaxed);
                uint64_t last_cqe =
                    last_cqe_after_pause_ns_.load(
                        std::memory_order_relaxed);
                if (set_ns != 0 && last_cqe != 0 && last_cqe >= set_ns) {
                    LOG(INFO) << "[PAUSE-TIMING] ep=" << peer_nic_path_
                              << " paused_type=" << pauseType(prev_state)
                              << " set_ns=" << set_ns
                              << " drained_ns=" << last_cqe
                              << " T_down_us="
                              << (last_cqe - set_ns) / 1000.0;
                }
            }
            pause_set_ns_.store(0, std::memory_order_relaxed);
            last_cqe_after_pause_ns_.store(0, std::memory_order_relaxed);
            return;
        }
        const uint32_t new_state =
            static_cast<uint32_t>(mem_type) |
            (static_cast<uint32_t>(direction_mask) << kPauseDirectionShift);
        // The watcher replays the same pause every 10 ms. Preserve the original
        // edge and the matching CQE history instead of timing only the last replay.
        if (pause_.load(std::memory_order_relaxed) == new_state) return;
        pause_set_ns_.store(static_cast<uint64_t>(getCurrentTimeInNano()),
                            std::memory_order_relaxed);
        last_cqe_after_pause_ns_.store(0, std::memory_order_relaxed);
        pause_.store(new_state, std::memory_order_relaxed);
    }

    void setPause(int mem_type, double ratio) {
        setPause(mem_type, ratio, Transport::PAUSE_READ);
    }

    // 旧的单参 setPause(int) 保留兼容：等价于 setPause(v, 1.0)。
    void setPause(int v) { setPause(v, 1.0); }

    // T_down 诊断用：由 WorkerPool 的 CQE polling 在 slice->markSuccess()
    // 之后调用，仅当 slice->memory_type == getPause() 时更新。调用方自己
    // 做条件检查，这个 setter 本身是无条件的 relaxed store。
    void setLastCqeAfterPauseNs(uint64_t ns) {
        last_cqe_after_pause_ns_.store(ns, std::memory_order_relaxed);
    }

   private:
    static constexpr uint32_t kPauseDirectionShift = 16;
    static constexpr uint32_t kPauseMemoryTypeMask =
        (1U << kPauseDirectionShift) - 1;

    static int pauseType(uint32_t state) {
        return static_cast<int>(state & kPauseMemoryTypeMask);
    }

    static uint8_t pauseDirectionMask(uint32_t state) {
        return state == 0 ? Transport::PAUSE_READ
                          : static_cast<uint8_t>(state >> kPauseDirectionShift);
    }

    static size_t prepareSlicesForPause(
        std::vector<Transport::Slice *> &slice_list, int paused_type,
        uint8_t direction_mask);

    enum class SetupConnectionFailureStage {
        kNone,
        kPeerValidation,
        kReset,
        kInit,
        kRtr,
        kRts,
    };

    struct SetupConnectionFailureInfo {
        SetupConnectionFailureStage stage = SetupConnectionFailureStage::kNone;
        int sys_errno = 0;
    };

    Status status() const { return status_.load(std::memory_order_relaxed); }

    static bool isConnectedStatus(Status status) {
        return status == CONNECTED_WAIT_READY_ACK || status == CONNECTED;
    }

    std::vector<uint32_t> qpNum() const;

    int doSetupConnection(const std::string &peer_gid, uint16_t peer_lid,
                          std::vector<uint32_t> peer_qp_num_list,
                          Status connected_status = CONNECTED,
                          std::string *reply_msg = nullptr,
                          SetupConnectionFailureInfo *failure_info = nullptr);

    int doSetupConnection(int qp_index, const ibv_gid &peer_gid,
                          uint16_t peer_lid, uint32_t peer_qp_num,
                          int local_gid_index, std::string *reply_msg = nullptr,
                          SetupConnectionFailureInfo *failure_info = nullptr);

   private:
    static constexpr uint64_t kWaitExistingHandshakeTimeoutNano =
        10 * 1000000000ull;  // 10 seconds
    static constexpr uint64_t kReadyAckTimeoutNano =
        10 * 1000000000ull;  // 10 seconds
    static constexpr uint32_t kWaitExistingHandshakeSpinCount = 500;
    static constexpr uint32_t kWaitExistingHandshakeInitialSleepUs = 50;
    static constexpr uint32_t kWaitExistingHandshakeMaxSleepUs = 2000;

    // Maximum time (in seconds) to wait for outstanding WRs to drain in
    // finishDestroy before forcing QP destruction. This guards against
    // ibv_modify_qp-to-ERR failures that prevent WR flushing.
    static constexpr double kFinishDestroyTimeoutSec = 30.0;

    // Maximum number of deconstructLocked retries in finishDestroy before
    // giving up and marking the endpoint as DESTROYED. Prevents infinite
    // retry loops and log flooding when ibv_destroy_qp fails permanently.
    static constexpr int kFinishDestroyMaxRetries = 3;

    RdmaContext &context_;
    std::atomic<Status> status_;

    RWSpinlock lock_;
    std::vector<ibv_qp *> qp_list_;

    std::string peer_nic_path_;
    std::vector<uint32_t> peer_qp_num_list_;
    bool has_connected_;
    std::atomic<uint64_t> ready_wait_start_ts_;

    // Serialize setPause against only the final validation and doorbell.
    std::mutex post_mutex_;
    std::atomic<unsigned> l3_inflight_{0};
    std::atomic<unsigned> pd_inflight_{0};
    std::atomic<int> *wr_depth_list_;
    int max_wr_depth_;
    size_t max_sge_per_wr_;
    size_t max_inline_bytes_;

    std::atomic<bool> active_;
    std::atomic<int> *cq_outstanding_;
    std::atomic<uint64_t> inactive_time_;
    int finish_destroy_retries_ = 0;

    // 低 16 位为 MemoryType，高 16 位为方向掩码；0 表示未暂停。
    std::atomic<uint32_t> pause_{0};

    // T_down 诊断（仅在 globalConfig().log_pause_timing 启用时有意义）：
    // pause_set_ns_ 是最近一次 setPause(非 0) 的墙时间戳；
    // last_cqe_after_pause_ns_ 在 pause 期间由 WorkerPool CQE 代码更新，
    // 存"被限介质的 slice 的最新 CQE 时间戳"。resume (setPause(0)) 时
    // 用这两个字段算出 T_down 并打一行日志。
    // 两个字段 pause 关闭时读写各一次（relaxed），开销可忽略。
    std::atomic<uint64_t> pause_set_ns_{0};
    std::atomic<uint64_t> last_cqe_after_pause_ns_{0};
};

}  // namespace mooncake

#endif  // RDMA_ENDPOINT_H
