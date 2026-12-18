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

#include "transport/rdma_transport/rdma_transport.h"

#include <glog/logging.h>
#include <sys/mman.h>
#include <sys/time.h>

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cstddef>
#include <cstdlib>
#include <future>
#include <set>
#include <sstream>
#include <string_view>
#include <thread>

#include <dlfcn.h>

#include "common.h"
#include "config.h"
#include "environ.h"
#include "memory_location.h"
#include "topology.h"
#include "transport/rdma_transport/rdma_context.h"
#include "transport/rdma_transport/rdma_endpoint.h"

namespace mooncake {

static bool MCIbRelaxedOrderingEnabled = false;
static int MCIbRelaxedOrderingMode = 2;

static std::string resolveBufferLocation(
    const TransferMetadata::BufferDesc &buffer, uint64_t offset) {
    std::string location = buffer.name;
    SegmentsLocationInfo seg_info;
    if (parseSegmentsLocation(buffer.name, seg_info)) {
        location = resolveSegmentsLocation(seg_info, buffer.length,
                                           offset - buffer.addr);
    }
    return location;
}

// +++ Host-network QoS (v4): 根据 location 前缀分类 slice 的介质类型。
// 保守选择：未知前缀返回 MEMORY_UNKNOWN；UNKNOWN 不会被 pause 过滤，
// 避免未来扩展介质时意外被限流。
static int classifyMemoryType(const std::string &location) {
    static constexpr std::string_view kDramPrefixes[] = {"cpu:", "numa:"};
    static constexpr std::string_view kHbmPrefixes[] = {"cuda:", "rocm:",
                                                         "hip:"};
    for (auto p : kDramPrefixes) {
        if (location.compare(0, p.size(), p.data(), p.size()) == 0) {
            return Transport::Slice::MEMORY_DRAM;
        }
    }
    for (auto p : kHbmPrefixes) {
        if (location.compare(0, p.size(), p.data(), p.size()) == 0) {
            return Transport::Slice::MEMORY_HBM;
        }
    }
    return Transport::Slice::MEMORY_UNKNOWN;
}

// Mode definition for MC_IB_PCI_RELAXED_ORDERING env.
// 0 - disabled, 1 - enabled if supported, 2 - auto (default, same as 1 today).
static int getIbRelaxedOrderingMode() {
    int val = globalConfig().ib_pci_relaxed_ordering_mode;
    if (val < 0 || val > 2) {
        return 2;
    }
    return val;
}

// Determine whether RELAXED_ORDERING is enabled and possible
// This function checks for ibv_reg_mr_iova2 symbol which is available
// in IBVERBS_1.8 and above. The feature is only supported in IBVERBS_1.8+.
bool has_ibv_reg_mr_iova2(void) {
    void *sym = dlsym(RTLD_DEFAULT, "ibv_reg_mr_iova2");
    return sym != NULL;
}

RdmaTransport::RdmaTransport() {
    MCIbRelaxedOrderingMode = getIbRelaxedOrderingMode();
    if (MCIbRelaxedOrderingMode == 0) {
        LOG(INFO) << "[RDMA] Relaxed ordering disabled via "
                  << "MC_IB_PCI_RELAXED_ORDERING=0. "
                  << "Falling back to strict ordering.";
        MCIbRelaxedOrderingEnabled = false;
        return;
    }

    MCIbRelaxedOrderingEnabled = has_ibv_reg_mr_iova2();
    if (MCIbRelaxedOrderingEnabled) {
        LOG(INFO) << "[RDMA] Relaxed ordering is supported on this host; "
                     "IBV_ACCESS_RELAXED_ORDERING will be requested for "
                     "registered memory regions.";
    } else {
        LOG(INFO) << "[RDMA] Relaxed ordering is NOT supported ("
                  << "ibv_reg_mr_iova2 missing or unavailable). "
                  << "Falling back to strict ordering.";
    }
}

RdmaTransport::~RdmaTransport() {
#ifdef CONFIG_USE_BATCH_DESC_SET
    for (auto &entry : batch_desc_set_) delete entry.second;
    batch_desc_set_.clear();
#endif
    metadata_->removeSegmentDesc(local_server_name_);
    batch_desc_set_.clear();
    context_list_.clear();
}

int RdmaTransport::install(std::string &local_server_name,
                           std::shared_ptr<TransferMetadata> meta,
                           std::shared_ptr<Topology> topo) {
    if (topo == nullptr) {
        LOG(ERROR) << "RdmaTransport: missing topology";
        return ERR_INVALID_ARGUMENT;
    }

    metadata_ = meta;
    local_server_name_ = local_server_name;
    local_topology_ = topo;

    // In dual-NIC environments (e.g. separate TCP and RDMA interfaces),
    // MC_RDMA_BIND_ADDRESS allows NIC paths to use an RDMA-reachable IP
    // while local_server_name_ keeps the TCP-reachable address for P2P.
    const char *rdma_bind_addr = std::getenv("MC_RDMA_BIND_ADDRESS");
    if (rdma_bind_addr && rdma_bind_addr[0] != '\0') {
        auto [host_name, port] = parseHostNameWithPort(local_server_name);
        rdma_server_name_ =
            std::string(rdma_bind_addr) + ":" + std::to_string(port);
        LOG(INFO) << "RdmaTransport: using RDMA bind address "
                  << rdma_server_name_
                  << " (TCP address: " << local_server_name_ << ")";
    } else {
        rdma_server_name_ = local_server_name_;
    }

    auto ret = initializeRdmaResources();
    if (ret) {
        LOG(ERROR) << "RdmaTransport: cannot initialize RDMA resources";
        return ret;
    }

    ret = allocateLocalSegmentID();
    if (ret) {
        LOG(ERROR) << "Transfer engine cannot be initialized: cannot "
                      "allocate local segment";
        return ret;
    }

    ret = startHandshakeDaemon(local_server_name);
    if (ret) {
        LOG(ERROR) << "RdmaTransport: cannot start handshake daemon";
        return ret;
    }

    ret = metadata_->updateLocalSegmentDesc();
    if (ret) {
        LOG(ERROR) << "RdmaTransport: cannot publish segments";
        return ret;
    }

    return 0;
}

int RdmaTransport::preTouchMemory(void *addr, size_t length) {
    if (context_list_.size() == 0) {
        // At least one context is required for pre-touch.
        return 0;
    }

    auto hwc = std::thread::hardware_concurrency();
    auto num_threads = hwc > 64 ? 16 : std::min(hwc, 8u);
    if (length > (size_t)globalConfig().max_mr_size) {
        length = (size_t)globalConfig().max_mr_size;
    }
    size_t block_size = length / num_threads;
    if (block_size == 0) {
        return 0;
    }

    std::vector<std::thread> threads;
    threads.reserve(num_threads);
    std::vector<int> thread_results(num_threads, 0);

    for (size_t thread_i = 0; thread_i < num_threads; ++thread_i) {
        void *block_addr = static_cast<char *>(addr) + thread_i * block_size;
        threads.emplace_back([this, thread_i, block_addr, block_size,
                              &thread_results]() {
            int ret = context_list_[0]->preTouchMemory(block_addr, block_size);
            thread_results[thread_i] = ret;
        });
    }

    for (auto &thread : threads) {
        thread.join();
    }

    for (size_t i = 0; i < num_threads; ++i) {
        if (thread_results[i] != 0) {
            return thread_results[i];
        }
    }

    return 0;
}

int RdmaTransport::registerLocalMemory(void *addr, size_t length,
                                       const std::string &name,
                                       bool remote_accessible,
                                       bool update_metadata) {
    // [注册阶段] 打印这次注册的 location（即参数 name）在拓扑里允许选用的网卡集合，
    // 与传输阶段 [RDMA][TRANSFER][NIC-PICK] 的 nic= 对照即可确认 device 是否走了应该走的网卡
    if (local_topology_) {
        auto matrix = local_topology_->getMatrix();
        auto it = matrix.find(name);
        if (it == matrix.end()) {
            LOG(WARNING) << "[RDMA][REGISTER][NIC-PICK-PLAN] location='" << name
                         << "' addr=" << addr << " length=" << length
                         << " has NO entry in topology matrix,"
                            " will fallback to wildcard '*'";
        } else {
            std::ostringstream pref, avail;
            for (auto &h : it->second.preferred_hca) pref << h << ",";
            for (auto &h : it->second.avail_hca) avail << h << ",";
            LOG(INFO) << "[RDMA][REGISTER][NIC-PICK-PLAN] location='" << name
                      << "' addr=" << addr << " length=" << length
                      << " preferred=[" << pref.str() << "] avail=["
                      << avail.str() << "]";
        }
    }
    return registerLocalMemoryInternal(addr, length, name, remote_accessible,
                                       update_metadata, false);
}

int RdmaTransport::registerLocalMemoryInternal(void *addr, size_t length,
                                               const std::string &name,
                                               bool remote_accessible,
                                               bool update_metadata,
                                               bool force_sequential) {
    (void)remote_accessible;
    BufferDesc buffer_desc;
    const int kBaseAccessRights = IBV_ACCESS_LOCAL_WRITE |
                                  IBV_ACCESS_REMOTE_WRITE |
                                  IBV_ACCESS_REMOTE_READ;

    int access_rights = kBaseAccessRights;
    if (MCIbRelaxedOrderingEnabled) {
        access_rights |= IBV_ACCESS_RELAXED_ORDERING;
    }
    bool do_pre_touch = context_list_.size() > 0 &&
                        std::thread::hardware_concurrency() >= 4 &&
                        length >= (size_t)4 * 1024 * 1024 * 1024;
    if (do_pre_touch) {
        // Parallel Pre-touch the memory to speedup the registration process.
        int ret = preTouchMemory(addr, length);
        if (ret != 0) {
            return ret;
        }
    }

    /* Parallel register when:
    1. parallel_reg_mr is enabled via MC_ENABLE_PARALLEL_REG_MR;
    2. parallel_reg_mr not set and multiple contexts exist and memory has been
    pre-touched
    Note: If memory hasn't been touched, parallel register can be
    slower. Details in: https://github.com/kvcache-ai/Mooncake/issues/848
    Note: force_sequential is used by batch operations to avoid nested
    parallelism.
    */
    int use_parallel_reg = 0;
    if (!force_sequential) {
        use_parallel_reg = globalConfig().parallel_reg_mr;
        if (use_parallel_reg == -1) {
            use_parallel_reg = context_list_.size() > 1 && do_pre_touch;
        }
    }

    // Export a single dma_buf fd for the buffer and import it into every NIC's
    // PD below, closing it once after all registrations. One dma_buf object
    // shared across NICs lets the GPU driver reserve a single BAR1 window for
    // the buffer instead of one per NIC. Host memory yields an empty export and
    // takes the plain ibv_reg_mr path. The fd must stay open across all
    // registrations (each MR takes its own reference); see exportDmabuf().
    DmabufExport dmabuf_exp;
    if (!context_list_.empty()) {
        int eret = RdmaContext::exportDmabuf(addr, dmabuf_exp);
        if (eret != 0) {
            LOG(ERROR) << "Failed to export dma_buf for addr=" << addr;
            return eret;
        }
    }

    auto reg_start = std::chrono::steady_clock::now();

    int reg_error = 0;
    if (use_parallel_reg) {
        std::vector<std::thread> reg_threads;
        reg_threads.reserve(context_list_.size());
        std::vector<int> ret_codes(context_list_.size(), 0);
        const int ar = access_rights;  // Local copy for lambda capture

        for (size_t i = 0; i < context_list_.size(); ++i) {
            reg_threads.emplace_back(
                [this, &ret_codes, &dmabuf_exp, i, addr, length, ar]() {
                    ret_codes[i] = context_list_[i]->registerMemoryRegion(
                        addr, length, ar, dmabuf_exp);
                });
        }

        for (auto &thread : reg_threads) {
            thread.join();
        }

        for (size_t i = 0; i < ret_codes.size(); ++i) {
            if (ret_codes[i] != 0) {
                LOG(ERROR) << "Failed to register memory region with context "
                           << i;
                reg_error = ret_codes[i];
                break;
            }
        }
    } else {
        for (size_t i = 0; i < context_list_.size(); ++i) {
            int ret = context_list_[i]->registerMemoryRegion(
                addr, length, access_rights, dmabuf_exp);
            if (ret) {
                LOG(ERROR) << "Failed to register memory region with context "
                           << i;
                reg_error = ret;
                break;
            }
        }
    }

    // Close the single dma_buf fd now that all NIC registrations are done.
    // Each successful MR holds its own reference, so the underlying dma_buf
    // (and its BAR1 window) stays alive until those MRs are deregistered.
    RdmaContext::closeDmabufExport(dmabuf_exp);

    if (reg_error != 0) {
        return reg_error;
    }

    auto reg_end = std::chrono::steady_clock::now();
    auto reg_duration_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(reg_end -
                                                              reg_start)
            .count();

    if (globalConfig().trace) {
        LOG(INFO) << "registerMemoryRegion: addr=" << addr
                  << ", length=" << length
                  << ", contexts=" << context_list_.size()
                  << ", parallel=" << (use_parallel_reg ? "true" : "false")
                  << ", duration=" << reg_duration_ms << "ms";
    }

    // Collect keys from all contexts
    for (auto &context : context_list_) {
        buffer_desc.lkey.push_back(context->lkey(addr));
        buffer_desc.rkey.push_back(context->rkey(addr));
    }

    // Get the memory location automatically after registered MR(pinned),
    // when the name is kWildcardLocation("*").
    if (name == kWildcardLocation) {
        bool only_first_page = true;
        const std::vector<MemoryLocationEntry> entries =
            getMemoryLocation(addr, length, only_first_page);
        if (entries.empty()) return -1;
        buffer_desc.name = entries[0].location;
    } else {
        buffer_desc.name = name;
    }

    LOG(INFO) << "[RDMA][REGISTER] registerMemoryRegion done: location='"
              << buffer_desc.name << "' addr=" << addr << " length=" << length;

    buffer_desc.addr = (uint64_t)addr;
    buffer_desc.length = length;
#ifdef ENABLE_MULTI_PROTOCOL
    buffer_desc.protocol = "rdma";
#endif
    int rc = metadata_->addLocalMemoryBuffer(buffer_desc, update_metadata);
    if (rc) return rc;
    return 0;
}

int RdmaTransport::unregisterLocalMemory(void *addr, bool update_metadata) {
    return unregisterLocalMemoryInternal(addr, update_metadata, false);
}

int RdmaTransport::unregisterLocalMemoryInternal(void *addr,
                                                 bool update_metadata,
                                                 bool force_sequential) {
    int rc = metadata_->removeLocalMemoryBuffer(addr, update_metadata);
    if (rc) return rc;

    // force_sequential is used by batch operations to avoid nested parallelism
    int use_parallel_unreg = 0;
    if (!force_sequential) {
        use_parallel_unreg = globalConfig().parallel_reg_mr;
        if (use_parallel_unreg == -1) {
            use_parallel_unreg = context_list_.size() > 1;
        }
    }

    if (use_parallel_unreg) {
        std::vector<std::thread> unreg_threads;
        unreg_threads.reserve(context_list_.size());
        std::vector<int> ret_codes(context_list_.size(), 0);

        for (size_t i = 0; i < context_list_.size(); ++i) {
            unreg_threads.emplace_back([this, &ret_codes, i, addr]() {
                ret_codes[i] = context_list_[i]->unregisterMemoryRegion(addr);
            });
        }

        for (auto &thread : unreg_threads) {
            thread.join();
        }

        for (size_t i = 0; i < ret_codes.size(); ++i) {
            if (ret_codes[i] != 0) {
                LOG(ERROR) << "Failed to unregister memory region with context "
                           << i;
                return ret_codes[i];
            }
        }
    } else {
        for (size_t i = 0; i < context_list_.size(); ++i) {
            int ret = context_list_[i]->unregisterMemoryRegion(addr);
            if (ret) {
                LOG(ERROR) << "Failed to unregister memory region with context "
                           << i;
                return ret;
            }
        }
    }

    return 0;
}

int RdmaTransport::allocateLocalSegmentID() {
    auto desc = metadata_->getSegmentDescByID(LOCAL_SEGMENT_ID);
    if (!desc) desc = std::make_shared<SegmentDesc>();
    desc->name = local_server_name_;
    // Store RDMA server name for dual-NIC setups; when it differs from
    // local_server_name_ the peer will use it for NIC path construction.
    if (rdma_server_name_ != local_server_name_) {
        desc->rdma_server_name = rdma_server_name_;
    }
#ifdef ENABLE_MULTI_PROTOCOL
    if (!desc->protocol.empty()) desc->protocol += ",";
    desc->protocol += "rdma";
#else
    desc->protocol = "rdma";
#endif
    for (auto &entry : context_list_) {
        TransferMetadata::DeviceDesc device_desc;
        device_desc.name = entry->deviceName();
        device_desc.lid = entry->lid();
        device_desc.gid = entry->gid();
        desc->devices.push_back(device_desc);
    }
    desc->topology = *(local_topology_.get());
    metadata_->addLocalSegment(LOCAL_SEGMENT_ID, local_server_name_,
                               std::move(desc));
    return 0;
}

int RdmaTransport::refreshLocalDeviceDesc(const std::string &device_name,
                                          uint16_t lid,
                                          const std::string &gid) {
    std::lock_guard<std::mutex> guard(local_desc_lock_);
    auto original_desc = metadata_->getSegmentDescByID(LOCAL_SEGMENT_ID);
    if (!original_desc) {
        return ERR_ADDRESS_NOT_REGISTERED;
    }

    auto updated_desc = std::make_shared<SegmentDesc>(*original_desc);
    for (auto &device : updated_desc->devices) {
        if (device.name != device_name) continue;
        device.lid = lid;
        device.gid = gid;
        metadata_->addLocalSegment(LOCAL_SEGMENT_ID, local_server_name_,
                                   std::move(updated_desc));
        int ret = metadata_->updateLocalSegmentDesc();
        if (ret) {
            auto rollback_desc = original_desc;
            metadata_->addLocalSegment(LOCAL_SEGMENT_ID, local_server_name_,
                                       std::move(rollback_desc));
        }
        return ret;
    }

    return ERR_DEVICE_NOT_FOUND;
}

int RdmaTransport::registerLocalMemoryBatch(
    const std::vector<RdmaTransport::BufferEntry> &buffer_list,
    const std::string &location) {
#if defined(USE_CUDA)
    if (!Environ::Get().GetWithNvidiaPeermem()) {
        for (auto &buffer : buffer_list) {
            int ret = registerLocalMemory(buffer.addr, buffer.length, location,
                                          true, false);
            if (ret) {
                LOG(WARNING)
                    << "RdmaTransport: Failed to register memory: addr "
                    << buffer.addr << " length " << buffer.length;
                return ret;
            }
        }
    } else {
#endif
        std::vector<std::future<int>> results;
        for (auto &buffer : buffer_list) {
            results.emplace_back(std::async(
                std::launch::async, [this, buffer, location]() -> int {
                    // Use force_sequential=true to avoid nested parallelism
                    return registerLocalMemoryInternal(buffer.addr,
                                                       buffer.length, location,
                                                       true, false, true);
                }));
        }

        int first_error = 0;
        for (size_t i = 0; i < buffer_list.size(); ++i) {
            int ret = results[i].get();
            if (ret) {
                LOG(WARNING)
                    << "RdmaTransport: Failed to register memory: addr "
                    << buffer_list[i].addr << " length "
                    << buffer_list[i].length;
                if (!first_error) first_error = ret;
            }
        }
        if (first_error) return first_error;
#if defined(USE_CUDA)
    }  // Environ::Get().GetWithNvidiaPeermem()
#endif

    return metadata_->updateLocalSegmentDesc();
}

int RdmaTransport::unregisterLocalMemoryBatch(
    const std::vector<void *> &addr_list) {
    std::vector<std::future<int>> results;
    for (auto &addr : addr_list) {
        results.emplace_back(
            std::async(std::launch::async, [this, addr]() -> int {
                // Use force_sequential=true to avoid nested parallelism
                return unregisterLocalMemoryInternal(addr, false, true);
            }));
    }

    int first_error = 0;
    for (size_t i = 0; i < addr_list.size(); ++i) {
        int ret = results[i].get();
        if (ret) {
            LOG(WARNING) << "RdmaTransport: Failed to unregister memory: addr "
                         << addr_list[i];
            if (!first_error) first_error = ret;
        }
    }
    int metadata_ret = metadata_->updateLocalSegmentDesc();
    return first_error ? first_error : metadata_ret;
}

Status RdmaTransport::submitTransfer(
    BatchID batch_id, const std::vector<TransferRequest> &entries) {
    auto &batch_desc = *((BatchDesc *)(batch_id));
    if (batch_desc.task_list.size() + entries.size() > batch_desc.batch_size) {
        LOG(ERROR) << "RdmaTransport: Exceed the limitation of current batch's "
                      "capacity";
        return Status::InvalidArgument(
            "RdmaTransport: Exceed the limitation of capacity, batch id: " +
            std::to_string(batch_id));
    }

    size_t task_id = batch_desc.task_list.size();
    batch_desc.task_list.resize(task_id + entries.size());
    std::vector<TransferTask *> task_list;
    for (auto &request : entries) {
        auto &task = batch_desc.task_list[task_id];
        ++task_id;
        task.batch_id = batch_id;
#ifdef USE_ASCEND_HETEROGENEOUS
        task.request = const_cast<TransferRequest *>(&request);
#else
        task.request = &request;
#endif
        task_list.push_back(&task);
    }
    return submitTransferTask(task_list);
}

Status RdmaTransport::submitTransferTask(
    const std::vector<TransferTask *> &task_list) {
    std::unordered_map<std::shared_ptr<RdmaContext>, std::vector<Slice *>>
        slices_to_post;
    auto local_segment_desc = metadata_->getSegmentDescByID(LOCAL_SEGMENT_ID);
    assert(local_segment_desc.get());
    const size_t kBlockSize = globalConfig().slice_size;
    const int kMaxRetryCount = globalConfig().retry_cnt;
    const size_t kFragmentSize = globalConfig().fragment_limit;
    const size_t kSubmitWatermark =
        globalConfig().max_wr * globalConfig().num_qp_per_ep;
    uint64_t nr_slices;
    for (size_t index = 0; index < task_list.size(); ++index) {
        assert(task_list[index]);
        auto &task = *task_list[index];
        nr_slices = 0;
        assert(task.request);
        auto &request = *task.request;

        auto request_buffer_id = -1, request_device_id = -1;
        if (selectDevice(local_segment_desc.get(), (uint64_t)request.source,
                         request.length, request_buffer_id,
                         request_device_id)) {
            request_buffer_id = -1;
            request_device_id = -1;
        }

        for (uint64_t offset = 0; offset < request.length;
             offset += kBlockSize) {
            Slice *slice = getSliceCache().allocate();
            assert(slice);
            if (!slice->from_cache) {
                nr_slices++;
            }

            bool merge_final_slice =
                request.length - offset <= kBlockSize + kFragmentSize;

            slice->source_addr = (char *)request.source + offset;
            slice->length =
                merge_final_slice ? request.length - offset : kBlockSize;
            slice->source_location.clear();
            slice->opcode = request.opcode;
            slice->rdma.dest_addr = request.target_offset + offset;
            slice->rdma.retry_cnt = request.advise_retry_cnt;
            slice->rdma.max_retry_cnt = kMaxRetryCount;
            slice->task = &task;
            slice->target_id = request.target_id;
            slice->status = Slice::PENDING;
            slice->ts = 0;
            // +++ Host-network QoS (v4): ThreadLocalSliceCache 可能复用对象，
            // 清零 memory_type；真实值在下面本地 buffer 选定后根据 location 填入。
            slice->memory_type = Slice::MEMORY_UNKNOWN;
            task.slice_list.push_back(slice);

            int buffer_id = -1, device_id = -1,
                retry_cnt = request.advise_retry_cnt;
            bool found_device = false;
            if (request_buffer_id >= 0 && request_device_id >= 0) {
                auto &request_context = context_list_[request_device_id];
                if (request_context && request_context->active()) {
                    found_device = true;
                    buffer_id = request_buffer_id;
                    device_id = request_device_id;
                }
            }
            while (retry_cnt < kMaxRetryCount && !found_device) {
                if (selectDevice(local_segment_desc.get(),
                                 (uint64_t)slice->source_addr, slice->length,
                                 buffer_id, device_id, retry_cnt++))
                    continue;
                assert(device_id >= 0 &&
                       static_cast<size_t>(device_id) < context_list_.size());
                auto &context = context_list_[device_id];
                assert(context.get());
                if (!context->active()) continue;
                assert(buffer_id >= 0 &&
                       static_cast<size_t>(buffer_id) <
                           local_segment_desc->buffers.size());
                assert(local_segment_desc->buffers[buffer_id].lkey.size() ==
                       context_list_.size());
                found_device = true;
                break;
            }
            if (!found_device) {
                auto source_addr = slice->source_addr;
                for (auto &entry : slices_to_post)
                    for (auto s : entry.second) getSliceCache().deallocate(s);
                LOG(ERROR)
                    << "Memory region not registered by any active device(s): "
                    << source_addr;
                return Status::AddressNotRegistered(
                    "Memory region not registered by any active device(s): " +
                    std::to_string(reinterpret_cast<uintptr_t>(source_addr)));
            } else {
                auto &context = context_list_[device_id];
                if (!context->active()) {
                    LOG(ERROR) << "Device " << device_id << " is not active";
                    return Status::InvalidArgument("Device " +
                                                   std::to_string(device_id) +
                                                   " is not active");
                }
                slice->rdma.source_lkey =
                    local_segment_desc->buffers[buffer_id].lkey[device_id];
                // +++ Host-network QoS (v4): 分类 slice 的源介质类型。
                //
                // 快路径（NIXL / vLLM 常规用法）：buffer.name 就是
                //   "cpu:N" / "cuda:N" / "numa:N" 这种 storage-type 直名。
                //   直接对 buffer.name 做前缀比较即可，零 std::string 拷贝、
                //   零 heap allocation、也不必解析偏移。
                //
                // 慢路径：仅当快路径返回 MEMORY_UNKNOWN（例如 buffer.name 是
                //   "segments:cpu:0,cpu:1,..." 这种 NUMA 分段复合名）才走
                //   resolveBufferLocation 把 (buffer, offset) 解析成具体
                //   location，再分类一次。这条路径有 string 复制，但出现频率低，
                //   允许多付一点代价。
                //
                // 旧实现在热路径上无条件调 resolveBufferLocation，每个 slice
                // 都要一次 std::string 复制 + 字符串前缀检查，是单卡 ~7%
                // benchmark 回归的主因；此处快路径化解。
                const auto &bname =
                    local_segment_desc->buffers[buffer_id].name;
                int mt = classifyMemoryType(bname);
                if (__builtin_expect(mt == Transport::Slice::MEMORY_UNKNOWN,
                                      0)) {
                    const auto location = resolveBufferLocation(
                        local_segment_desc->buffers[buffer_id],
                        reinterpret_cast<uint64_t>(slice->source_addr));
                    mt = classifyMemoryType(location);
                    if (globalConfig().log_rdma_slice_affinity) {
                        slice->source_location = location;
                    }
                } else if (globalConfig().log_rdma_slice_affinity) {
                    // 快路径下 source_location 直接取 buffer.name 即可，
                    // 唯一的 string 复制只在 log 开关启用时发生。
                    slice->source_location = bname;
                }
                slice->memory_type = mt;
                slices_to_post[context].push_back(slice);
                task.total_bytes += slice->length;
                __sync_fetch_and_add(&task.slice_count, 1);

                VLOG(2) << "[RDMA][TRANSFER][NIC-PICK] src=" << slice->source_addr
                        << " len=" << slice->length << " location='"
                        << local_segment_desc->buffers[buffer_id].name << "'"
                        << " buffer_id=" << buffer_id
                        << " device_id=" << device_id
                        << " nic=" << context->deviceName()
                        << " target_id=" << slice->target_id << " opcode="
                        << (slice->opcode == TransferRequest::READ ? "READ"
                                                                    : "WRITE");
            }

            if (nr_slices >= kSubmitWatermark) {
                for (auto &entry : slices_to_post)
                    entry.first->submitPostSend(entry.second);
                slices_to_post.clear();
                nr_slices = 0;
            }

            if (merge_final_slice) {
                break;
            }
        }
    }

    for (auto &entry : slices_to_post)
        if (!entry.second.empty()) entry.first->submitPostSend(entry.second);
    return Status::OK();
}

Status RdmaTransport::getTransferStatus(BatchID batch_id,
                                        std::vector<TransferStatus> &status) {
    auto &batch_desc = *((BatchDesc *)(batch_id));
    const size_t task_count = batch_desc.task_list.size();
    status.resize(task_count);
    for (size_t task_id = 0; task_id < task_count; task_id++) {
        auto &task = batch_desc.task_list[task_id];
        status[task_id].transferred_bytes = task.transferred_bytes;
        uint64_t success_slice_count = task.success_slice_count;
        uint64_t failed_slice_count = task.failed_slice_count;
        if (success_slice_count + failed_slice_count == task.slice_count) {
            if (failed_slice_count)
                status[task_id].s = TransferStatusEnum::FAILED;
            else
                status[task_id].s = TransferStatusEnum::COMPLETED;
            task.is_finished = true;
        } else {
            status[task_id].s = TransferStatusEnum::WAITING;
        }
    }
    return Status::OK();
}

Status RdmaTransport::getTransferStatus(BatchID batch_id, size_t task_id,
                                        TransferStatus &status) {
    auto &batch_desc = *((BatchDesc *)(batch_id));
    const size_t task_count = batch_desc.task_list.size();
    if (task_id >= task_count) {
        return Status::InvalidArgument(
            "RdmaTransport::getTransportStatus invalid argument, batch id: " +
            std::to_string(batch_id));
    }
    auto &task = batch_desc.task_list[task_id];
    status.transferred_bytes = task.transferred_bytes;
    uint64_t success_slice_count = task.success_slice_count;
    uint64_t failed_slice_count = task.failed_slice_count;
    if (success_slice_count + failed_slice_count == task.slice_count) {
        if (failed_slice_count)
            status.s = TransferStatusEnum::FAILED;
        else
            status.s = TransferStatusEnum::COMPLETED;
        task.is_finished = true;
    } else {
        status.s = TransferStatusEnum::WAITING;
    }
    return Status::OK();
}

RdmaTransport::SegmentID RdmaTransport::getSegmentID(
    const std::string &segment_name) {
    return metadata_->getSegmentID(segment_name);
}

int RdmaTransport::onSetupRdmaConnections(const HandShakeDesc &peer_desc,
                                          HandShakeDesc &local_desc) {
    auto local_nic_name = getNicNameFromNicPath(peer_desc.peer_nic_path);
    if (local_nic_name.empty()) {
        local_desc.reply_msg =
            "Invalid peer_nic_path in handshake: " + peer_desc.peer_nic_path;
        return ERR_INVALID_ARGUMENT;
    }

    std::shared_ptr<RdmaContext> context;
    int index = 0;
    for (auto &entry : local_topology_->getHcaList()) {
        if (entry == local_nic_name) {
            context = context_list_[index];
            break;
        }
        index++;
    }
    if (!context) {
        local_desc.reply_msg =
            "Local RDMA context not found for handshake NIC: " + local_nic_name;
        return ERR_INVALID_ARGUMENT;
    }

    // Use existing endpoint or create new one.
    auto endpoint = context->endpoint(peer_desc.local_nic_path);
    if (!endpoint) {
        local_desc.reply_msg = "Local RDMA endpoint unavailable for " +
                               local_nic_name + " <- " +
                               peer_desc.local_nic_path;
        return ERR_ENDPOINT;
    }
    int ret = endpoint->setupConnectionsByPassive(peer_desc, local_desc);
    if (endpoint->retired()) {
        context->deleteEndpointByPtr(endpoint.get());
        if (ret == ERR_ENDPOINT) {
            // setupConnectionsByPassive() can retire a stale endpoint before
            // creating a usable passive connection for this incoming handshake.
            // That is a local endpoint-store race, not necessarily a peer
            // handshake failure, so absorb it once with a fresh endpoint.
            local_desc = HandShakeDesc();
            endpoint = context->endpoint(peer_desc.local_nic_path);
            if (!endpoint) {
                local_desc.reply_msg =
                    "Fresh local RDMA endpoint unavailable after retiring "
                    "stale endpoint for " +
                    local_nic_name + " <- " + peer_desc.local_nic_path;
                return ERR_ENDPOINT;
            }
            ret = endpoint->setupConnectionsByPassive(peer_desc, local_desc);
            if (endpoint->retired())
                context->deleteEndpointByPtr(endpoint.get());
        }
    }
    return ret;
}

int RdmaTransport::initializeRdmaResources() {
    auto hca_list = local_topology_->getHcaList();
    for (auto &device_name : hca_list) {
        auto context = std::make_shared<RdmaContext>(*this, device_name);
        auto &config = globalConfig();
        int ret = context->construct(config.num_cq_per_ctx,
                                     config.num_comp_channels_per_ctx,
                                     config.port, config.gid_index,
                                     config.max_cqe, config.max_ep_per_ctx);
        if (ret) {
            local_topology_->disableDevice(device_name);
            LOG(WARNING) << "Disable device " << device_name;
        } else {
            context_list_.push_back(context);
        }
    }
    if (local_topology_->empty()) {
        LOG(ERROR) << "RdmaTransport: No available RNIC";
        return ERR_DEVICE_NOT_FOUND;
    }
    return 0;
}

int RdmaTransport::startHandshakeDaemon(std::string &local_server_name) {
    return metadata_->startHandshakeDaemon(
        std::bind(&RdmaTransport::onSetupRdmaConnections, this,
                  std::placeholders::_1, std::placeholders::_2),
        metadata_->localRpcMeta().rpc_port, metadata_->localRpcMeta().sockfd);
}

// According to the request desc, offset and length information, find proper
// buffer_id and device_id as output.
// Return 0 if successful, ERR_ADDRESS_NOT_REGISTERED otherwise.
int RdmaTransport::selectDevice(SegmentDesc *desc, uint64_t offset,
                                size_t length, std::string_view hint,
                                int &buffer_id, int &device_id,
                                int retry_count) {
    if (desc == nullptr) return ERR_ADDRESS_NOT_REGISTERED;
    const auto &buffers = desc->buffers;
    for (buffer_id = 0; buffer_id < static_cast<int>(buffers.size());
         ++buffer_id) {
        const auto &buffer = buffers[buffer_id];

#ifdef ENABLE_MULTI_PROTOCOL
        // The RDMA transport must only bind buffers registered under the rdma
        // protocol. Device (hip) buffers alias the same GPU addresses but carry
        // no lkey/rkey, so picking one yields an empty-lkey out-of-bounds read
        // in the submit path. The !empty() guard leaves legacy single-protocol
        // descriptors (empty protocol field) unaffected.
        if (!buffer.protocol.empty() && buffer.protocol != "rdma") {
            continue;
        }
#endif

        // Check if offset is within buffer range
        if (offset < buffer.addr || length > buffer.length ||
            offset - buffer.addr > buffer.length - length) {
            continue;
        }

        // Resolve NUMA-aware location for segmented buffers
        std::string location = buffer.name;
        SegmentsLocationInfo seg_info;
        if (parseSegmentsLocation(buffer.name, seg_info)) {
            location = resolveSegmentsLocation(seg_info, buffer.length,
                                               offset - buffer.addr);
        }

        device_id =
            hint.empty()
                ? desc->topology.selectDevice(location, retry_count)
                : desc->topology.selectDevice(location, hint, retry_count);
        if (device_id >= 0) return 0;
        device_id = hint.empty() ? desc->topology.selectDevice(
                                       kWildcardLocation, retry_count)
                                 : desc->topology.selectDevice(
                                       kWildcardLocation, hint, retry_count);
        if (device_id >= 0) return 0;
    }
    return ERR_ADDRESS_NOT_REGISTERED;
}

int RdmaTransport::selectDeviceByLocalHca(SegmentDesc *desc, uint64_t offset,
                                          size_t length,
                                          std::string_view local_hca,
                                          int &buffer_id, int &device_id,
                                          int retry_count) {
    if (desc == nullptr) return ERR_ADDRESS_NOT_REGISTERED;
    const auto &buffers = desc->buffers;
    for (buffer_id = 0; buffer_id < static_cast<int>(buffers.size());
         ++buffer_id) {
        const auto &buffer = buffers[buffer_id];

#ifdef ENABLE_MULTI_PROTOCOL
        if (!buffer.protocol.empty() && buffer.protocol != "rdma") {
            continue;
        }
#endif

        if (offset < buffer.addr || length > buffer.length ||
            offset - buffer.addr > buffer.length - length) {
            continue;
        }

        const auto location = resolveBufferLocation(buffer, offset);
        device_id = desc->topology.selectDeviceByLocalHca(location, local_hca,
                                                          retry_count);
        if (device_id >= 0) return 0;
        device_id = desc->topology.selectDeviceByLocalHca(
            kWildcardLocation, local_hca, retry_count);
        if (device_id >= 0) return 0;
    }
    return ERR_ADDRESS_NOT_REGISTERED;
}

int RdmaTransport::selectDevice(SegmentDesc *desc, uint64_t offset,
                                size_t length, int &buffer_id, int &device_id,
                                int retry_count) {
    return selectDevice(desc, offset, length, "", buffer_id, device_id,
                        retry_count);
}

// ============================================================
// Host-network QoS 控制面实现（无状态 EP pause）
//
// 设计要点：
//   - 不维护任何中间规则表（无 active_throttles_、无 mutex）
//   - pauseTransfer / resumeTransfer 共用 applyPause，并下发介质和方向掩码
//   - 对每个 (local_nic × peer_nic_path) 组合查当前已存在的 endpoint
//     （peekEndpoint 只查不创建），对命中的 ep 原子写 pause_
//   - 新建 endpoint 一律从 0 开始，不继承历史
//   - 多规则命中同一 EP 的叠加语义：Last-Writer-Wins
//
// Ratio 参数说明：
//   当前内部实现是两档开关 —— 任何 ratio > 0 都被 setPause 当作启用；
//   具体 ratio 数值不影响行为。保留浮点 ratio 入参是为了对外 API 兼容
//   以及给未来的连续限流机制（如 token bucket）留口子。详见
//   rdma_endpoint.h 中 pause_ 字段注释和设计文档 §9.5A。
//     ratio == 0.0 → resume
//     ratio  > 0.0 → 100% 暂停命中介质和方向的 slice
// ============================================================

int RdmaTransport::pauseTransfer(const std::string &local_dev,
                                   SegmentID remote_segment,
                                   const std::string &remote_dev,
                                   double ratio) {
    return pauseTransfer(local_dev, remote_segment, remote_dev, ratio,
                         Transport::PAUSE_READ);
}

int RdmaTransport::pauseTransfer(const std::string &local_dev,
                                   SegmentID remote_segment,
                                   const std::string &remote_dev, double ratio,
                                   uint8_t direction_mask) {
    if (!(ratio >= 0.0 && ratio <= 1.0)) {
        LOG(WARNING) << "pauseTransfer: invalid ratio " << ratio
                     << ", must be in [0.0, 1.0]";
        return -EINVAL;
    }
    if (direction_mask == 0 ||
        (direction_mask & ~Transport::PAUSE_ALL) != 0) {
        LOG(WARNING) << "pauseTransfer: invalid direction mask "
                     << static_cast<unsigned>(direction_mask);
        return -EINVAL;
    }
    // ratio == 0.0 等价于 resume（"不限 = 全放"）；复用 resumeTransfer 的
    // 日志与错误码路径，避免走 applyPause 时还要特殊处理 ratio=0。
    if (ratio == 0.0) {
        return resumeTransfer(local_dev, remote_segment, remote_dev);
    }
    // 根据 local_dev 前缀确定要限的 memory_type：
    //   "cpu:*" / "numa:*" → MEMORY_DRAM
    //   "cuda:*" / "rocm:*" / "hip:*" → MEMORY_HBM
    //   未知前缀 → 拒绝（避免 "pause 了但 slice 永远不匹配" 的静默失效）
    const int paused_type = classifyMemoryType(local_dev);
    if (paused_type == Slice::MEMORY_UNKNOWN) {
        LOG(WARNING) << "pauseTransfer: local_dev '" << local_dev
                     << "' has unknown memory type prefix; cannot determine "
                        "which slice media to pause";
        return -EINVAL;
    }
    return applyPause(local_dev, remote_segment, remote_dev,
                      /*paused_type=*/paused_type,
                      /*ratio=*/ratio, direction_mask);
}

int RdmaTransport::resumeTransfer(const std::string &local_dev,
                                    SegmentID remote_segment,
                                    const std::string &remote_dev) {
    return applyPause(local_dev, remote_segment, remote_dev,
                      /*paused_type=*/Slice::MEMORY_UNKNOWN,
                      /*ratio=*/0.0, Transport::PAUSE_READ);
}

int RdmaTransport::resumeAllForSegment(SegmentID /*remote_segment*/) {
    // v5 无状态设计：segment invalidate / disconnect 时相关 endpoint 会被
    // Mooncake 的生命周期管理清理掉，死 EP 的 pause 字段读了也不会影响
    // submitPostSend 的行为（status_ != CONNECTED 直接走 failed_slice_list
    // 返回，根本到不了 partition）。因此本函数 noop。
    return 0;
}

int RdmaTransport::applyPause(const std::string &local_dev,
                                SegmentID remote_segment,
                                const std::string &remote_dev,
                                int paused, double ratio,
                                uint8_t direction_mask) {
    // --- [APPLY-PAUSE-TIMING] 诊断时间戳 ---
    // 入口时间戳：用来和 Python 侧的 t_api_enter_pause_ns 对比，就能知道
    // "Python → pybind → nixl → mooncake plugin → applyPause 入口" 这一段
    // 调用链的开销（即纯 Python/C++ 边界耗时）。
    // 开关：MC_LOG_PAUSE_TIMING=1。
    const bool log_timing = globalConfig().log_pause_timing;
    const uint64_t t_entry_ns =
        log_timing ? static_cast<uint64_t>(getCurrentTimeInNano()) : 0;
    uint64_t t_after_topo_ns = 0;      // topology 解析完
    uint64_t t_after_setpause_ns = 0;  // setPause 循环结束
    // paused 使用 Slice::MemoryType 编码：
    //   0 (MEMORY_UNKNOWN) = resume（忽略 ratio，EP 的 pause 字段整体清零）
    //   >0 (MEMORY_DRAM / MEMORY_HBM / 未来扩展) = 按 direction_mask 暂停指定介质
    //
    // 为什么 pause 可以对 "topology 里没写 cpu:X/cuda:X" 的 location 也工作：
    //   真正过滤 slice 的 predicate 在 submitPostSend 里（memory_type ==
    //   paused_type），只依赖 slice 自己的介质标签，不依赖 EP 走哪张 NIC。
    //   所以 local_dev / remote_dev 的 topology 条目只用来"缩小下发范围"，
    //   找不到时降级到 kWildcardLocation 条目、再找不到就对所有 NIC
    //   context 下发：被下发到无 DRAM 流量的 EP 也只是 no-op，不会误伤
    //   HBM slice。此行为对齐 selectDevice() 的 wildcard fallback 逻辑。
    //
    // --- 1. 解析本地 NIC 集合（带 wildcard fallback） ---
    if (!local_topology_) {
        LOG(WARNING) << "applyPause: local topology not initialized";
        return -EINVAL;
    }
    const auto &local_matrix = local_topology_->matrixView();
    std::vector<std::string> local_nics;
    bool local_used_fallback = false;
    auto lit = local_matrix.find(local_dev);
    if (lit != local_matrix.end()) {
        local_nics = lit->second.preferred_hca;
    }
    // Fallback 1: 没找到 local_dev 条目，或条目的 preferred_hca 为空
    //             → 查 wildcard "*" 条目
    if (local_nics.empty()) {
        auto wit = local_matrix.find(kWildcardLocation);
        if (wit != local_matrix.end() && !wit->second.preferred_hca.empty()) {
            local_nics = wit->second.preferred_hca;
            local_used_fallback = true;
        }
    }
    // Fallback 2: wildcard 也没有，用所有本地 NIC context 兜底
    if (local_nics.empty()) {
        for (const auto &ctx : context_list_) {
            if (ctx) local_nics.push_back(ctx->deviceName());
        }
        local_used_fallback = true;
    }
    if (local_nics.empty()) {
        // 真的一个 NIC 都没有
        if (paused == Slice::MEMORY_UNKNOWN) return 0;
        LOG(WARNING) << "applyPause: no local NIC available for local_dev '"
                     << local_dev << "'";
        return -ENODEV;
    }
    if (local_used_fallback) {
        pause_local_fallbacks.fetch_add(1, std::memory_order_relaxed);
        LOG_FIRST_N(WARNING, 1) << "applyPause: local_dev '" << local_dev
                     << "' has no explicit topology entry; "
                     << "falling back to " << local_nics.size()
                     << " NIC context(s). Real slice filtering is done by "
                        "memory_type match inside submitPostSend, so this is "
                        "safe (non-matching slices are untouched).";
    }

    // --- 2. 解析远端 NIC 集合（带 wildcard fallback） ---
    auto peer_desc = metadata_->getSegmentDescByID(remote_segment);
    if (!peer_desc) {
        // resume 对已失效 segment 幂等成功（避免调用方因 metadata 失效
        // 而无法撤销）；pause 则报错
        if (paused == Slice::MEMORY_UNKNOWN) return 0;
        LOG(WARNING) << "applyPause: remote segment #" << remote_segment
                     << " not found";
        return -ENOENT;
    }
    std::vector<std::string> peer_nic_paths;
    bool peer_used_fallback = false;
    const auto &peer_matrix = peer_desc->topology.matrixView();
    auto pit = peer_matrix.find(remote_dev);
    if (pit != peer_matrix.end()) {
        for (const auto &hca_name : pit->second.preferred_hca) {
            peer_nic_paths.push_back(
                MakeNicPath(peer_desc->nicPathServerName(), hca_name));
        }
    }
    // Fallback 1: 没找到 remote_dev 或 preferred_hca 为空 → 查 wildcard
    if (peer_nic_paths.empty()) {
        auto pwit = peer_matrix.find(kWildcardLocation);
        if (pwit != peer_matrix.end()) {
            for (const auto &hca_name : pwit->second.preferred_hca) {
                peer_nic_paths.push_back(
                    MakeNicPath(peer_desc->nicPathServerName(), hca_name));
            }
            if (!peer_nic_paths.empty()) peer_used_fallback = true;
        }
    }
    // Fallback 2: wildcard 也空 → 用对端 topology 里**所有** HCA 名字兜底
    //             （无法反查 context_list_，但 peer 的 matrix 已穷举了所有
    //              它注册过的 HCA；对那些 HCA 发 setPause 到对应 EP 即可）
    if (peer_nic_paths.empty()) {
        std::set<std::string> all_hcas;
        for (const auto &kv : peer_matrix) {
            for (const auto &hca_name : kv.second.preferred_hca) {
                all_hcas.insert(hca_name);
            }
            for (const auto &hca_name : kv.second.avail_hca) {
                all_hcas.insert(hca_name);
            }
        }
        for (const auto &hca_name : all_hcas) {
            peer_nic_paths.push_back(
                MakeNicPath(peer_desc->nicPathServerName(), hca_name));
        }
        if (!peer_nic_paths.empty()) peer_used_fallback = true;
    }
    if (peer_nic_paths.empty()) {
        if (paused == Slice::MEMORY_UNKNOWN) return 0;
        LOG(WARNING) << "applyPause: no remote NIC available for remote_dev '"
                     << remote_dev << "' on segment #" << remote_segment;
        return -ENODEV;
    }
    if (peer_used_fallback) {
        // The GPU watcher replays pause every 10 ms. Keep the diagnostic, but
        // do not turn a persistent fallback into a stderr/I/O storm.
        LOG_FIRST_N(WARNING, 1) << "applyPause: remote_dev '" << remote_dev
                                << "' has no explicit peer topology entry; "
                                << "falling back to " << peer_nic_paths.size()
                                << " peer NIC path(s).";
    }

    // [APPLY-PAUSE-TIMING] 第 1 段结束：所有 topology 查询/快照已完成
    if (log_timing) {
        t_after_topo_ns = static_cast<uint64_t>(getCurrentTimeInNano());
    }

    // --- 3. 对每个 (local_nic × peer_nic_path) 组合，查 endpoint 并写 pause ---
    //         下发到无目标介质流量的 EP 只是 no-op，不会误伤其它 slice。
    int touched = 0;
    for (const auto &ctx : context_list_) {
        if (!ctx) continue;
        const std::string local_nic = ctx->deviceName();
        if (std::find(local_nics.begin(), local_nics.end(), local_nic) ==
            local_nics.end()) {
            continue;
        }
        for (const auto &peer_path : peer_nic_paths) {
            auto ep = ctx->peekEndpoint(peer_path);
            if (!ep) continue;  // EP 尚未建立 → 跳过（新建时默认为 0）
            // resume 整体清零；pause 原子的同时更新介质和方向掩码。
            ep->setPause(paused, ratio, direction_mask);
            ++touched;
        }
    }
    // [APPLY-PAUSE-TIMING] 第 2 段结束：所有 setPause 调用已完成（真正干活）
    if (log_timing) {
        t_after_setpause_ns = static_cast<uint64_t>(getCurrentTimeInNano());
    }

    const char *media_str = (paused == Slice::MEMORY_DRAM) ? "DRAM"
                            : (paused == Slice::MEMORY_HBM) ? "HBM"
                            : (paused == Slice::MEMORY_UNKNOWN) ? "none(resume)"
                            : "?";
    // pause 零命中告警：EP 尚未建立 → 本次调用无副作用。调用方应在 EP
    // 可能建立后重放 pause（见 v4 文档 §3.2 best-effort 定性）。每个进程保留
    // 首次 WARNING，后续重放不重复刷日志；resume 零命中保持 INFO。
    if (paused != Slice::MEMORY_UNKNOWN && touched == 0) {
        LOG_FIRST_N(WARNING, 1)
            << "pauseTransfer: no existing endpoint matched for"
            << " local_dev=" << local_dev << " segment=" << remote_segment
            << " remote_dev=" << remote_dev << " paused_type=" << paused << "("
            << media_str << ")"
            << " direction_mask=" << static_cast<unsigned>(direction_mask)
            << " ratio=" << ratio
            << "; pause is best-effort and requires replay after"
               " endpoints are established";
    } else if (globalConfig().log_pause_audit) {
        // 成功下发的 INFO 日志只在 MC_LOG_PAUSE_AUDIT=1 时打印。
        // 和 log_pause_timing 独立 —— 性能测试通常只开 TIMING 不开 AUDIT，
        // 避免这条 LOG(INFO) 的 ~65 μs stderr I/O 污染 api_pause_us。
        // 零命中的首次 WARNING 仍会打印，便于发现配置/生命周期问题。
        LOG(INFO) << (paused == Slice::MEMORY_UNKNOWN ? "resumeTransfer"
                                                        : "pauseTransfer")
                  << ": local_dev=" << local_dev
                  << " segment=" << remote_segment
                  << " remote_dev=" << remote_dev
                  << " paused_type=" << paused << "(" << media_str << ")"
                  << " direction_mask="
                  << static_cast<unsigned>(direction_mask)
                  << " ratio=" << ratio
                  << " touched_endpoints=" << touched;
    }
    // [APPLY-PAUSE-TIMING] 退出前打印四个关键时间戳。
    // 时序：
    //   entry        - applyPause 入口（已持有 GIL released 后的 C++ 执行）
    //   after_topo   - 两次 getMatrix() 快照 + metadata lookup + fallback 逻辑
    //                   完成后
    //   after_setpause - context_list_ × peer_nic_paths 遍历并对命中 EP 写
    //                   atomic pause_ 完成后（真正干活）
    //   exit         - 函数即将返回（包含上面的 LOG(INFO) 格式化开销）
    // 这样就能把 applyPause 内部的三段开销分开：
    //   topo_us     = after_topo - entry           ← getMatrix copy / metadata
    //   setpause_us = after_setpause - after_topo  ← 真正写入 pause_ 原子变量
    //   log_us      = exit - after_setpause        ← LOG(INFO) 格式化开销
    //   total_us    = exit - entry                 ← C++ 侧全部耗时
    // 和 Python 侧的 api_pause_us 对比：差值 = Python→nixl→mooncake-plugin
    //   以及 return 到 Python 这段 pybind 开销（含 GIL 等）。
    if (log_timing) {
        const uint64_t t_exit_ns =
            static_cast<uint64_t>(getCurrentTimeInNano());
        LOG(INFO) << "[APPLY-PAUSE-TIMING] "
                  << (paused == Slice::MEMORY_UNKNOWN ? "resume" : "pause")
                  << " topo_us=" << (t_after_topo_ns - t_entry_ns) / 1000.0
                  << " setpause_us="
                  << (t_after_setpause_ns - t_after_topo_ns) / 1000.0
                  << " log_us="
                  << (t_exit_ns - t_after_setpause_ns) / 1000.0
                  << " total_us=" << (t_exit_ns - t_entry_ns) / 1000.0
                  << " entry_ns=" << t_entry_ns
                  << " exit_ns=" << t_exit_ns
                  << " touched=" << touched;
    }
    // 零覆盖不致命：EP 可能还未建立，返回 0 不强制失败（见文档 §3.2）
    return 0;
}

}  // namespace mooncake
