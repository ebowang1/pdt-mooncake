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

#ifndef CONFIG_H
#define CONFIG_H

#include <glog/logging.h>
#include <infiniband/verbs.h>

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace mooncake {

enum class EndpointStoreType {
    FIFO = 0,
    SIEVE = 1,
};

struct GlobalConfig {
    size_t num_cq_per_ctx = 1;
    size_t num_comp_channels_per_ctx = 1;
    uint8_t port = 1;
    int gid_index = -1;       // -1 for auto-selection, >=0 for user-specified
    uint16_t pkey_index = 0;  // QP attr.pkey_index; override via MC_PKEY_INDEX
    uint64_t max_mr_size = 0x10000000000;
    size_t max_cqe = 4096;
    int max_ep_per_ctx = 65536;
    size_t num_qp_per_ep = 2;
    size_t max_sge = 4;
    size_t max_wr = 256;
    size_t max_inline = 64;
    ibv_mtu mtu_length = IBV_MTU_4096;
    uint16_t handshake_port = 12001;
    int workers_per_ctx = 2;
    size_t slice_size = 65536;
    int retry_cnt = 9;
    int auto_gid_max_retries = 2;
    int handshake_listen_backlog = 128;
    // Connect timeout (seconds) for outbound handshake-port RPCs (QP
    // handshake, probe, notify, metadata exchange). A plain blocking
    // connect() has no deadline: to an unroutable address (e.g. a
    // torn-down pod IP) it stalls for the kernel's full SYN-retry cycle,
    // which is minutes. Override via MC_HANDSHAKE_CONNECT_TIMEOUT.
    int handshake_connect_timeout = 5;
    // Cooldown before retrying a failed RDMA peer rail. Override via
    // MC_RDMA_RAIL_PAUSE_SECONDS.
    uint64_t rdma_rail_pause_seconds = 30;
    bool metacache = true;
    // Periodically refresh Transfer Engine metadata-derived local caches. 0
    // disables the background poller and preserves the manual
    // syncSegmentCache() behavior. Currently refreshes cached remote segment
    // descriptors. Override via MC_TE_METADATA_REFRESH_INTERVAL_SECONDS.
    uint64_t te_metadata_refresh_interval_seconds = 0;
    int log_level = google::INFO;
    bool trace = false;
    int64_t slice_timeout = -1;
    // Active-connect circuit-breaker. After an endpoint to a peer is torn down
    // (path failure / QP fatal), pause active reconnection to that peer's
    // address for this many milliseconds, so the posting worker is not
    // blocked re-handshaking a likely-gone peer (a k8s rolling restart brings
    // the pod back at a different podIP:port, so the old address is dead). The
    // not-yet-posted slices fail/redispatch instead of hanging. 0 disables.
    // Override via MC_CONN_PAUSE_TTL_MS.
    int conn_pause_ttl_ms = 0;
    uint16_t rpc_min_port = 15000;
    uint16_t rpc_max_port = 17000;
    bool use_ipv6 = false;
    size_t fragment_limit = 16384;
    bool enable_dest_device_affinity = false;
    bool enable_hca_peer_affinity = false;
    std::unordered_map<std::string, std::vector<std::string>> nic_peer_affinity;
    bool log_rdma_slice_affinity = false;
    // Diagnostic: when true, each pause -> resume cycle on an endpoint
    // emits one line "[PAUSE-TIMING] ep=... set_ns=... drained_ns=...
    // T_down_us=..." measuring how long the last in-flight paused-media
    // CQE took to arrive after setPause. Kept behind a flag so the extra
    // atomic uint64 store on every success CQE under pause is opt-in.
    // Enable via env var MC_LOG_PAUSE_TIMING=1.
    bool log_pause_timing = false;
    // Diagnostic: emit one line for every RDMA READ post and successful CQE,
    // including peer, post/CQE timestamps, bytes and memory type. This is
    // independent from pause diagnostics and disabled by default.
    // Enable via env var MC_LOG_RDMA_READ_TIMING=1.
    bool log_rdma_read_timing = false;
    // (Host-network QoS, v4 控制面) 独立开关：是否打印 pauseTransfer /
    // resumeTransfer 的 INFO 审计日志（"local_dev=... touched_endpoints=N"）。
    // 这条日志每次 pause/resume 调用都会打一行 LOG(INFO)，实测格式化 +
    // stderr I/O 开销约 60-70 μs（见 APPLY-PAUSE-TIMING 的 log_us 字段）。
    // 和 log_pause_timing 独立：
    //   log_pause_timing=1 + log_pause_audit=0 → 性能测试
    //       （看 T_down / applyPause 拆解，不被审计日志拉高 total_us）
    //   log_pause_audit=1 → QoS 决策审计（看 pause 历史）
    // Enable via env var MC_LOG_PAUSE_AUDIT=1. 默认关闭。
    bool log_pause_audit = false;
    bool track_rdma_posted_slices = false;
    int parallel_reg_mr = -1;
    size_t eic_max_block_size = 64UL * 1024 * 1024;
    EndpointStoreType endpoint_store_type = EndpointStoreType::SIEVE;
    int ib_traffic_class = -1;
    // InfiniBand Service Level (SL), 0-15. -1 = use default (0).
    // Maps to a Virtual Lane on the switch for QoS isolation, e.g. to
    // steer KV-cache traffic into a different VL than EP all-to-all.
    int ib_service_level = -1;
    // mlx5/bnxt QP UDP source ports for ECMP path diversification.
    // QP at index i uses mlx5_qp_udp_sports[i % size]. Requires mlx5/bnxt
    // device + RoCEv2, and the binary must be built with USE_MLX5DV or
    // USE_BNXT.
    // Defaults to a fixed 4-port list so a default multi-path is used even
    // when MC_MLX5_QP_UDP_SPORTS is not set; the env var overrides it, and
    // setting MC_MLX5_QP_UDP_SPORTS to empty/"0" disables the override.
    std::vector<uint16_t> mlx5_qp_udp_sports{60000, 60051, 57663, 57804};
    // mlx5 QP LAG port balancing. When enabled, QPs are distributed across
    // physical LAG ports: QP at index i is pinned to port (i % num_lag_ports)
    // + 1. num_lag_ports is queried from hardware; if the device is not in LAG
    // mode the setting is a no-op. Requires USE_MLX5DV.
    bool mlx5_qp_lag_port_balance = false;
    // ib_pci_relaxed_ordering_mode: 0: off, 1: on if supported, 2: auto
    int ib_pci_relaxed_ordering_mode = 0;
    bool ascend_use_fabric_mem = false;
    bool ascend_agent_mode = false;
    bool sunrise_use_device_mem = false;
    // Transient flag scoped to a single TE init: set true by the Store entry
    // (Client::InitTransferEngine) before installing the ascend transport, and
    // reset to false right after. Lets ascend_direct distinguish a Store-init
    // TE from a normal/P2P TE so each can resolve its own
    // ASCEND_GLOBAL_RESOURCE_CONFIG (e.g. Store=RoCE, P2P=HCCS). Assumes TE
    // inits are serialized within the process.
    bool ascend_store_te_init = false;
    // ub config parameters
    size_t num_jfc_per_ctx = 2;
    size_t num_jfce_per_ctx = 2;
    int eid_index = 0;
    uint64_t max_seg_size = 0x10000000000;
    size_t max_jfc_e = 4096;  // urma is temporarily using this default value.
    size_t num_jetty_per_ep = 1;
};

struct RpcCommunicatorConfig {
    std::string listen_address;
    size_t thread_count = 0;
    size_t timeout_seconds = 30;
    size_t pool_size = 10;
};

void loadGlobalConfig(GlobalConfig& config);

void dumpGlobalConfig();

void updateGlobalConfig(ibv_device_attr& device_attr);

GlobalConfig& globalConfig();

uint16_t getDefaultHandshakePort();

// Validates a port range. Returns {default_min, default_max} on invalid input.
// Rejects: min > max, well-known ports (0-1023), ephemeral ports (32768-60999).
std::pair<int, int> ValidatePortRange(int min_port, int max_port,
                                      int default_min, int default_max);

}  // namespace mooncake

#endif  // CONFIG_H
