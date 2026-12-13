// Copyright 2026 KVCache.AI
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

#include <gtest/gtest.h>

#include <atomic>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include "error.h"
#include "transport/rdma_transport/rdma_context.h"
#include "transport/rdma_transport/rdma_endpoint.h"
#include "transport/rdma_transport/rdma_transport.h"

#if defined(__has_feature)
#define MC_HAS_FEATURE(x) __has_feature(x)
#else
#define MC_HAS_FEATURE(x) 0
#endif
#if defined(__SANITIZE_ADDRESS__) || MC_HAS_FEATURE(address_sanitizer)
#include <sanitizer/lsan_interface.h>
#define MC_LSAN_IGNORE_OBJECT(p) __lsan_ignore_object(p)
#else
#define MC_LSAN_IGNORE_OBJECT(p) ((void)(p))
#endif

using namespace mooncake;

namespace mooncake {

class RdmaEndPointTestPeer {
   public:
    static void setStatus(RdmaEndPoint &endpoint, RdmaEndPoint::Status status) {
        endpoint.status_.store(status, std::memory_order_relaxed);
    }

    static void setReadyWaitStartTs(RdmaEndPoint &endpoint, uint64_t start_ts) {
        endpoint.ready_wait_start_ts_.store(start_ts,
                                            std::memory_order_relaxed);
    }

    static void setPeerQpNums(RdmaEndPoint &endpoint,
                              std::vector<uint32_t> peer_qp_nums) {
        endpoint.peer_qp_num_list_ = std::move(peer_qp_nums);
    }

    static size_t prepareSlicesForPause(
        std::vector<Transport::Slice *> &slices, int paused_type,
        uint8_t direction_mask) {
        return RdmaEndPoint::prepareSlicesForPause(slices, paused_type,
                                                   direction_mask);
    }
};

}  // namespace mooncake

namespace {

class RdmaEndPointStateTest : public ::testing::Test {
   protected:
    void SetUp() override {
        transport_ = new RdmaTransport();
        // Intentional leak: ~RdmaTransport dereferences metadata_, which is
        // null until install(). We only need it as RdmaContext's owner.
        MC_LSAN_IGNORE_OBJECT(transport_);
        context_ = std::make_unique<RdmaContext>(*transport_, "unused");
        endpoint_ = std::make_unique<RdmaEndPoint>(*context_);
    }

    RdmaTransport *transport_ = nullptr;
    std::unique_ptr<RdmaContext> context_;
    std::unique_ptr<RdmaEndPoint> endpoint_;
};

TEST_F(RdmaEndPointStateTest, WaitingReadyAckIsConnectedButNotReadyToSend) {
    RdmaEndPointTestPeer::setStatus(*endpoint_,
                                    RdmaEndPoint::CONNECTED_WAIT_READY_ACK);

    EXPECT_TRUE(endpoint_->connected());
    EXPECT_FALSE(endpoint_->readyToSend());
}

TEST_F(RdmaEndPointStateTest, ConnectedIsReadyToSend) {
    RdmaEndPointTestPeer::setStatus(*endpoint_, RdmaEndPoint::CONNECTED);

    EXPECT_TRUE(endpoint_->connected());
    EXPECT_TRUE(endpoint_->readyToSend());
}

TEST_F(RdmaEndPointStateTest, ReadyAckTimeoutOnlyAppliesToWaitingState) {
    RdmaEndPointTestPeer::setReadyWaitStartTs(*endpoint_, 1);

    RdmaEndPointTestPeer::setStatus(*endpoint_,
                                    RdmaEndPoint::CONNECTED_WAIT_READY_ACK);
    EXPECT_TRUE(endpoint_->readyAckTimedOut());

    RdmaEndPointTestPeer::setStatus(*endpoint_, RdmaEndPoint::CONNECTED);
    EXPECT_FALSE(endpoint_->readyAckTimedOut());
}

TEST_F(RdmaEndPointStateTest, ReadyAckWithSamePeerQpMarksEndpointReady) {
    endpoint_->setPeerNicPath("peer@nic");
    RdmaEndPointTestPeer::setPeerQpNums(*endpoint_, {11, 22});
    RdmaEndPointTestPeer::setReadyWaitStartTs(*endpoint_, 1);
    RdmaEndPointTestPeer::setStatus(*endpoint_,
                                    RdmaEndPoint::CONNECTED_WAIT_READY_ACK);

    RdmaEndPoint::HandShakeDesc peer_desc;
    peer_desc.ready_ack = true;
    peer_desc.ready_ack_supported = true;
    peer_desc.qp_num = {11, 22};
    RdmaEndPoint::HandShakeDesc local_desc;

    EXPECT_EQ(0, endpoint_->setupConnectionsByPassive(peer_desc, local_desc));
    EXPECT_TRUE(local_desc.reply_msg.empty());
    EXPECT_TRUE(endpoint_->connected());
    EXPECT_TRUE(endpoint_->readyToSend());
    EXPECT_FALSE(endpoint_->readyAckTimedOut());
}

TEST_F(RdmaEndPointStateTest, StaleReadyAckWithDifferentPeerQpDoesNotReset) {
    endpoint_->setPeerNicPath("peer@nic");
    RdmaEndPointTestPeer::setPeerQpNums(*endpoint_, {11, 22});
    RdmaEndPointTestPeer::setReadyWaitStartTs(*endpoint_, 1);
    RdmaEndPointTestPeer::setStatus(*endpoint_,
                                    RdmaEndPoint::CONNECTED_WAIT_READY_ACK);

    RdmaEndPoint::HandShakeDesc peer_desc;
    peer_desc.ready_ack = true;
    peer_desc.ready_ack_supported = true;
    peer_desc.qp_num = {33, 44};
    RdmaEndPoint::HandShakeDesc local_desc;

    EXPECT_EQ(ERR_REJECT_HANDSHAKE,
              endpoint_->setupConnectionsByPassive(peer_desc, local_desc));
    EXPECT_FALSE(local_desc.reply_msg.empty());
    EXPECT_TRUE(endpoint_->connected());
    EXPECT_FALSE(endpoint_->readyToSend());
    EXPECT_TRUE(endpoint_->readyAckTimedOut());
}

TEST_F(RdmaEndPointStateTest, PauseDirectionDefaultsToReadAndResumeResets) {
    EXPECT_EQ(0, endpoint_->getPause());
    EXPECT_EQ(Transport::PAUSE_READ, endpoint_->getPauseDirectionMask());

    endpoint_->setPause(Transport::Slice::MEMORY_DRAM, 0.5);
    EXPECT_EQ(Transport::Slice::MEMORY_DRAM, endpoint_->getPause());
    EXPECT_EQ(Transport::PAUSE_READ, endpoint_->getPauseDirectionMask());

    endpoint_->setPause(Transport::Slice::MEMORY_DRAM, 1.0,
                        Transport::PAUSE_ALL);
    EXPECT_EQ(Transport::PAUSE_ALL, endpoint_->getPauseDirectionMask());

    endpoint_->setPause(0, 0.0, Transport::PAUSE_ALL);
    EXPECT_EQ(0, endpoint_->getPause());
    EXPECT_EQ(Transport::PAUSE_READ, endpoint_->getPauseDirectionMask());
}

TEST_F(RdmaEndPointStateTest, PauseReplayPreservesOriginalCqeTimestamp) {
    const bool previous = globalConfig().log_pause_timing;
    globalConfig().log_pause_timing = true;
    endpoint_->setPause(Transport::Slice::MEMORY_DRAM, 1.0,
                        Transport::PAUSE_READ);
    const uint64_t marker =
        static_cast<uint64_t>(getCurrentTimeInNano());
    endpoint_->setLastCqeAfterPauseNs(marker);

    testing::internal::CaptureStderr();
    endpoint_->setPause(Transport::Slice::MEMORY_DRAM, 1.0,
                        Transport::PAUSE_READ);
    endpoint_->setPause(0, 0.0, Transport::PAUSE_READ);
    const std::string output = testing::internal::GetCapturedStderr();
    globalConfig().log_pause_timing = previous;

    EXPECT_NE(output.find("drained_ns=" + std::to_string(marker)),
              std::string::npos)
        << output;
}

TEST_F(RdmaEndPointStateTest, PauseCqeTrackingMatchesMediumAndDirection) {
    Transport::Slice read_slice, write_slice;
    read_slice.opcode = Transport::TransferRequest::READ;
    read_slice.memory_type = Transport::Slice::MEMORY_DRAM;
    write_slice.opcode = Transport::TransferRequest::WRITE;
    write_slice.memory_type = Transport::Slice::MEMORY_DRAM;

    endpoint_->setPause(Transport::Slice::MEMORY_DRAM, 1.0,
                        Transport::PAUSE_READ);
    EXPECT_TRUE(endpoint_->shouldTrackPauseCqe(read_slice));
    EXPECT_FALSE(endpoint_->shouldTrackPauseCqe(write_slice));
    read_slice.memory_type = Transport::Slice::MEMORY_HBM;
    EXPECT_FALSE(endpoint_->shouldTrackPauseCqe(read_slice));
    read_slice.memory_type = Transport::Slice::MEMORY_DRAM;

    endpoint_->setPause(Transport::Slice::MEMORY_DRAM, 1.0,
                        Transport::PAUSE_WRITE);
    EXPECT_FALSE(endpoint_->shouldTrackPauseCqe(read_slice));
    EXPECT_TRUE(endpoint_->shouldTrackPauseCqe(write_slice));

    endpoint_->setPause(Transport::Slice::MEMORY_DRAM, 1.0,
                        Transport::PAUSE_ALL);
    EXPECT_TRUE(endpoint_->shouldTrackPauseCqe(read_slice));
    EXPECT_TRUE(endpoint_->shouldTrackPauseCqe(write_slice));

    endpoint_->setPause(0, 0.0, Transport::PAUSE_ALL);
    EXPECT_FALSE(endpoint_->shouldTrackPauseCqe(read_slice));
    EXPECT_FALSE(endpoint_->shouldTrackPauseCqe(write_slice));
}

TEST(RdmaPauseSliceTest, ReadPauseKeepsPartitionFastPath) {
    Transport::Slice read_dram, read_hbm, write_dram, write_hbm;
    read_dram.opcode = Transport::TransferRequest::READ;
    read_dram.memory_type = Transport::Slice::MEMORY_DRAM;
    read_hbm.opcode = Transport::TransferRequest::READ;
    read_hbm.memory_type = Transport::Slice::MEMORY_HBM;
    write_dram.opcode = Transport::TransferRequest::WRITE;
    write_dram.memory_type = Transport::Slice::MEMORY_DRAM;
    write_hbm.opcode = Transport::TransferRequest::WRITE;
    write_hbm.memory_type = Transport::Slice::MEMORY_HBM;
    std::vector<Transport::Slice *> slices = {&read_dram, &read_hbm,
                                               &write_dram, &write_hbm};

    size_t usable = RdmaEndPointTestPeer::prepareSlicesForPause(
        slices, Transport::Slice::MEMORY_DRAM, Transport::PAUSE_READ);

    EXPECT_EQ(3U, usable);
    EXPECT_EQ(4U, slices.size());
    for (size_t i = 0; i < usable; ++i) EXPECT_NE(&read_dram, slices[i]);
}

TEST(RdmaPauseSliceTest, WritePauseAllowsReadsButKeepsWritesOrdered) {
    Transport::Slice read_hbm, write_hbm, write_dram, read_dram,
        write_hbm_after;
    read_hbm.opcode = Transport::TransferRequest::READ;
    read_hbm.memory_type = Transport::Slice::MEMORY_HBM;
    write_hbm.opcode = Transport::TransferRequest::WRITE;
    write_hbm.memory_type = Transport::Slice::MEMORY_HBM;
    write_dram.opcode = Transport::TransferRequest::WRITE;
    write_dram.memory_type = Transport::Slice::MEMORY_DRAM;
    read_dram.opcode = Transport::TransferRequest::READ;
    read_dram.memory_type = Transport::Slice::MEMORY_DRAM;
    write_hbm_after.opcode = Transport::TransferRequest::WRITE;
    write_hbm_after.memory_type = Transport::Slice::MEMORY_HBM;
    std::vector<Transport::Slice *> slices = {
        &read_hbm, &write_hbm, &write_dram, &read_dram, &write_hbm_after};

    size_t usable = RdmaEndPointTestPeer::prepareSlicesForPause(
        slices, Transport::Slice::MEMORY_DRAM, Transport::PAUSE_WRITE);

    ASSERT_EQ(3U, usable);
    EXPECT_EQ(&read_hbm, slices[0]);
    EXPECT_EQ(&write_hbm, slices[1]);
    EXPECT_EQ(&read_dram, slices[2]);
    EXPECT_EQ(&write_dram, slices[3]);
    EXPECT_EQ(&write_hbm_after, slices[4]);
}

TEST(RdmaPauseSliceTest, AllPauseDoesNotReorderSlices) {
    Transport::Slice read_hbm, write_dram, read_dram, write_hbm;
    read_hbm.opcode = Transport::TransferRequest::READ;
    read_hbm.memory_type = Transport::Slice::MEMORY_HBM;
    write_dram.opcode = Transport::TransferRequest::WRITE;
    write_dram.memory_type = Transport::Slice::MEMORY_DRAM;
    read_dram.opcode = Transport::TransferRequest::READ;
    read_dram.memory_type = Transport::Slice::MEMORY_DRAM;
    write_hbm.opcode = Transport::TransferRequest::WRITE;
    write_hbm.memory_type = Transport::Slice::MEMORY_HBM;
    std::vector<Transport::Slice *> slices = {&read_hbm, &write_dram,
                                               &read_dram, &write_hbm};
    const auto original = slices;

    size_t usable = RdmaEndPointTestPeer::prepareSlicesForPause(
        slices, Transport::Slice::MEMORY_DRAM, Transport::PAUSE_ALL);

    EXPECT_EQ(1U, usable);
    EXPECT_EQ(original, slices);
}

}  // namespace
