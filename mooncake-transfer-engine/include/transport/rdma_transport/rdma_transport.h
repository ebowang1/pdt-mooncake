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

#ifndef RDMA_TRANSPORT_H_
#define RDMA_TRANSPORT_H_

#include <infiniband/verbs.h>

#include <atomic>
#include <cstddef>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "topology.h"
#include "transfer_metadata.h"
#include "transport/transport.h"
#include "transport/rdma_transport/l3_read_gate.h"
#include "transport/rdma_transport/pd_write_gate.h"

namespace mooncake {

class RdmaContext;
class RdmaEndPoint;
class TransferMetadata;
class RdmaTransportTestPeer;
class WorkerPool;

class RdmaTransport : public Transport {
    friend class RdmaContext;
    friend class RdmaEndPoint;
    friend class RdmaTransportTestPeer;
    friend class WorkerPool;

   public:
    using BufferDesc = TransferMetadata::BufferDesc;
    using SegmentDesc = TransferMetadata::SegmentDesc;
    using HandShakeDesc = TransferMetadata::HandShakeDesc;

   public:
    L3ReadGate l3_reads;
    PdWriteGate pd_writes;
    std::atomic<uint64_t> pause_local_fallbacks{0};
    RdmaTransport();

    ~RdmaTransport();

    int install(std::string &local_server_name,
                std::shared_ptr<TransferMetadata> meta,
                std::shared_ptr<Topology> topo) override;

    const char *getName() const override { return "rdma"; }

    int registerLocalMemory(void *addr, size_t length,
                            const std::string &location, bool remote_accessible,
                            bool update_metadata) override;

    int unregisterLocalMemory(void *addr, bool update_metadata = true) override;

    int registerLocalMemoryBatch(const std::vector<BufferEntry> &buffer_list,
                                 const std::string &location) override;

    int unregisterLocalMemoryBatch(
        const std::vector<void *> &addr_list) override;

   private:
    // Internal version with force_sequential option to avoid nested parallelism
    int registerLocalMemoryInternal(void *addr, size_t length,
                                    const std::string &location,
                                    bool remote_accessible,
                                    bool update_metadata,
                                    bool force_sequential);

    int unregisterLocalMemoryInternal(void *addr, bool update_metadata,
                                      bool force_sequential);

   public:
    // TRANSFER
    Status submitTransfer(BatchID batch_id,
                          const std::vector<TransferRequest> &entries) override;

    Status submitTransferTask(
        const std::vector<TransferTask *> &task_list) override;

    Status getTransferStatus(BatchID batch_id,
                             std::vector<TransferStatus> &status);

    Status getTransferStatus(BatchID batch_id, size_t task_id,
                             TransferStatus &status) override;

    SegmentID getSegmentID(const std::string &segment_name);

   private:
    int allocateLocalSegmentID();

    int refreshLocalDeviceDesc(const std::string &device_name, uint16_t lid,
                               const std::string &gid);

    int preTouchMemory(void *addr, size_t length);

   public:
    int onSetupRdmaConnections(const HandShakeDesc &peer_desc,
                               HandShakeDesc &local_desc);

    int sendHandshake(const std::string &peer_server_name,
                      const HandShakeDesc &local_desc,
                      HandShakeDesc &peer_desc) {
        return metadata_->sendHandshake(peer_server_name, local_desc,
                                        peer_desc);
    }

   private:
    int initializeRdmaResources();

    int startHandshakeDaemon(std::string &local_server_name);

   public:
    static int selectDevice(SegmentDesc *desc, uint64_t offset, size_t length,
                            int &buffer_id, int &device_id, int retry_cnt = 0);
    static int selectDevice(SegmentDesc *desc, uint64_t offset, size_t length,
                            std::string_view hint, int &buffer_id,
                            int &device_id, int retry_cnt = 0);
    static int selectDeviceByLocalHca(SegmentDesc *desc, uint64_t offset,
                                      size_t length, std::string_view local_hca,
                                      int &buffer_id, int &device_id,
                                      int retry_cnt = 0);

    const std::vector<std::shared_ptr<RdmaContext>> &getContextList() const {
        return context_list_;
    }

    // ============================================================
    // Host-network QoS 控制面接口（无状态 EP pause，两档开关）
    //
    // pauseTransfer:
    //   对 (local_dev, remote_segment, remote_dev) 这条拓扑路径发起节流请求。
    //   内部动作：解析 (local_dev → preferred_hca) 和 (remote_dev → preferred_hca)
    //            得到 (local_nic_names, peer_nic_paths)，对每个
    //            (local_nic × peer_nic_path) 组合查当前存在的 endpoint，
    //            对命中的 endpoint 调 setPause(paused_type, ratio, direction_mask)。
    //   语义（两档开关）：
    //     - ratio ∈ [0.0, 1.0]，但内部只区分 "0 vs 非 0"：
    //         ratio == 0.0 → 等价 resumeTransfer（不限任何 slice）。
    //         ratio  > 0.0 → 命中介质和方向的 slice 全部暂停。
    //     - 旧四参数接口固定暂停 READ；五参数接口接受 PAUSE_READ /
    //       PAUSE_WRITE / PAUSE_ALL 位掩码。
    //     - 保留 ratio 浮点入参仅为对外 API 兼容；内部实现回退为两档后，
    //       中间档位的"按比例限流"由上层调度实现（例如时间分片 pause/resume）
    //       或未来通过 token bucket 机制接入。详见设计文档 §9.5A。
    //     - 无中间持久状态：active_throttles_ / 规则表完全不存在，EP 的
    //       pause_ 字段即事实唯一真相。
    //     - 多规则命中同一 EP 的叠加语义：Last-Writer-Wins（后一次 pauseTransfer
    //       调用会整体覆盖前一次写入的 memory_type）。
    //     - EP 重建一律从 0 开始（不继承）。
    //
    // resumeTransfer:
    //   和 pauseTransfer(ratio=0) 对称，对命中的 EP setPause(0, 0)。幂等。
    //
    // resumeAllForSegment:
    //   语义上清理指定 segment 的所有 pause。本版实现为 noop：segment
    //   invalidate / disconnect 时相关 EP 会被 Mooncake 的生命周期管理
    //   清理掉，死 EP 的 pause 字段读了也不会影响行为（submitPostSend
    //   在 status_ != CONNECTED 时直接走 failed_slice_list 返回）。
    //
    // 返回码（负 errno 风格）：
    //   0        成功（含幂等成功）
    //   -EINVAL  ratio 越界 / local_dev 不在 topology
    //   -ENOENT  remote segment 未找到（仅 pause；resume 幂等成功）
    //   -ENODEV  本地或远端均无 preferred HCA
    // ============================================================
    int pauseTransfer(const std::string &local_dev, SegmentID remote_segment,
                       const std::string &remote_dev, double ratio);
    int pauseTransfer(const std::string &local_dev, SegmentID remote_segment,
                       const std::string &remote_dev, double ratio,
                       uint8_t direction_mask);
    int resumeTransfer(const std::string &local_dev, SegmentID remote_segment,
                        const std::string &remote_dev);
    int resumeAllForSegment(SegmentID remote_segment);

   private:
    // Host-network QoS: pauseTransfer / resumeTransfer 共享的核心实现。
    //   paused_type: Transport::Slice::MemoryType 编码
    //     0 (MEMORY_UNKNOWN) = resume（忽略 ratio，EP 的 pause 字段整体清零）
    //     >0 (MEMORY_DRAM / MEMORY_HBM / ...) = pause 指定介质
    //   ratio: 0.0 → 等价 resume；(0.0, 1.0] → 暂停命中 slice。
    //   direction_mask: Transport::PauseDirectionMask 位掩码。
    int applyPause(const std::string &local_dev, SegmentID remote_segment,
                   const std::string &remote_dev, int paused_type,
                   double ratio, uint8_t direction_mask);

   private:
    std::vector<std::shared_ptr<RdmaContext>> context_list_;
    std::shared_ptr<Topology> local_topology_;
    // When MC_RDMA_BIND_ADDRESS is set in a dual-NIC environment,
    // rdma_server_name_ holds the RDMA-reachable address (e.g.
    // "192.168.0.y:port") for NIC path construction, while
    // local_server_name_ keeps the TCP-reachable address for P2P routing.
    std::string rdma_server_name_;
    std::mutex local_desc_lock_;
};

using TransferRequest = Transport::TransferRequest;
using TransferStatus = Transport::TransferStatus;
using TransferStatusEnum = Transport::TransferStatusEnum;
using SegmentID = Transport::SegmentID;
using BatchID = Transport::BatchID;

}  // namespace mooncake

#endif  // RDMA_TRANSPORT_H_
