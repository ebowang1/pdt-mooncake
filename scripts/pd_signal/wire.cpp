// One RC QP for bidirectional inline state updates. Only the 8-byte
// aligned inbox is registered. No data WQEs or receive buffers use this QP.
#include "pd_gate.hpp"
#include <infiniband/verbs.h>
#include <sys/socket.h>
#include <thread>
#include <chrono>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <cerrno>
using namespace pds;
pds::Gate pds::gate;
struct Peer { ibv_gid gid; U addr; uint32_t rkey, qpn; };
static ibv_context* ctx;
static ibv_pd* pd;
static ibv_cq* cq;
static ibv_qp* qp;
static ibv_mr* mr;
static Peer remote;
#define CHECK(x) do { if (!(x)) { fprintf(stderr,"wire:%d failed: %s errno=%d\n", __LINE__, #x, errno); return -__LINE__; } } while(0)
extern "C" int setup(const char* name, int idx, Peer* info) {
    int n;
    auto list = ibv_get_device_list(&n);
    CHECK(list);
    for (int i=0;i<n;++i)
        if (!strcmp(ibv_get_device_name(list[i]),name)) ctx=ibv_open_device(list[i]);
    ibv_free_device_list(list);
    CHECK(ctx);
    pd=ibv_alloc_pd(ctx); CHECK(pd);
    cq=ibv_create_cq(ctx,64,nullptr,nullptr,0); CHECK(cq);
    mr=ibv_reg_mr(pd,&gate.signal,sizeof(U),IBV_ACCESS_LOCAL_WRITE|IBV_ACCESS_REMOTE_WRITE);
    CHECK(mr);
    ibv_qp_init_attr a{};
    a.send_cq=cq; a.recv_cq=cq; a.qp_type=IBV_QPT_RC;
    a.cap.max_send_wr=32; a.cap.max_recv_wr=1;
    a.cap.max_send_sge=a.cap.max_recv_sge=1; a.cap.max_inline_data=8;
    qp=ibv_create_qp(pd,&a); CHECK(qp);
    ibv_qp_attr q{};
    q.qp_state=IBV_QPS_INIT; q.port_num=1; q.pkey_index=0;
    q.qp_access_flags=IBV_ACCESS_REMOTE_WRITE;
    CHECK(ibv_modify_qp(qp,&q,IBV_QP_STATE|IBV_QP_PORT|IBV_QP_PKEY_INDEX|IBV_QP_ACCESS_FLAGS)==0);
    CHECK(!ibv_query_gid(ctx,1,idx,&info->gid));
    info->addr=(U)&gate.signal;
    info->rkey=mr->rkey; info->qpn=qp->qp_num;
    return 0;
}
extern "C" int link_peer(int idx,const Peer* dest) {
    remote=*dest;
    ibv_qp_attr q{};
    q.qp_state=IBV_QPS_RTR;
    q.dest_qp_num=dest->qpn; q.path_mtu=IBV_MTU_1024; q.rq_psn=0;
    q.max_dest_rd_atomic=1; q.min_rnr_timer=12;
    q.ah_attr.port_num=1; q.ah_attr.is_global=1;
    q.ah_attr.grh.dgid=dest->gid; q.ah_attr.grh.sgid_index=idx;
    q.ah_attr.grh.hop_limit=64; q.ah_attr.grh.traffic_class=160;
    CHECK(!ibv_modify_qp(qp,&q,IBV_QP_STATE|IBV_QP_AV|IBV_QP_PATH_MTU|IBV_QP_DEST_QPN|
        IBV_QP_RQ_PSN|IBV_QP_MAX_DEST_RD_ATOMIC|IBV_QP_MIN_RNR_TIMER));
    q.qp_state=IBV_QPS_RTS; q.timeout=14; q.retry_cnt=6; q.rnr_retry=6;
    q.sq_psn=0; q.max_rd_atomic=1;
    CHECK(!ibv_modify_qp(qp,&q,IBV_QP_STATE|IBV_QP_TIMEOUT|IBV_QP_RETRY_CNT|IBV_QP_RNR_RETRY|
        IBV_QP_SQ_PSN|IBV_QP_MAX_QP_RD_ATOMIC));
    return 0;
}
extern "C" void teardown() {
    if(qp) ibv_destroy_qp(qp);
    if(mr) ibv_dereg_mr(mr);
    if(cq) ibv_destroy_cq(cq);
    if(pd) ibv_dealloc_pd(pd);
    if(ctx) ibv_close_device(ctx);
}
static inline bool wait_word(U x) {
    U end=now()+5000000000ull;
    while (gate.read()!=x) if(now()>end) return false;
    return true;
}
static inline bool ring(U word) {
    ibv_sge sg{}; sg.addr=(U)&word; sg.length=sizeof(word);
    ibv_send_wr wr{},*bad=nullptr;
    wr.sg_list=&sg; wr.num_sge=1; wr.opcode=IBV_WR_RDMA_WRITE;
    wr.send_flags=IBV_SEND_INLINE|IBV_SEND_SIGNALED;
    wr.wr.rdma.remote_addr=remote.addr; wr.wr.rdma.rkey=remote.rkey;
    if(ibv_post_send(qp,&wr,&bad)) return false;
    ibv_wc wc{}; U start=now();
    for(;;) {
        int nr=ibv_poll_cq(cq,1,&wc);
        if(nr>0) return wc.status==IBV_WC_SUCCESS;
        if(nr<0 || now()-start>3000000000ull) return false;
    }
}
// The protocol issues PAUSE and RESUME on one ordered QP. Epochs never wrap
// during a session. ring() waits for its own CQE, not a receiver ACK.
extern "C" int publish(U epoch,int pause) {
    CHECK(epoch && epoch < (U(1)<<63));
    CHECK(ring((epoch<<1) | (pause!=0)));
    return 0;
}
extern "C" int echo_loop(int decoder,int tcpfd,U base,int n,U* result) {
    for (int i=0;i<n;++i) {
        U x=base+2*(i+1), got=0;
        U t=now();
        if (tcpfd>=0) {
            if(decoder) CHECK(send(tcpfd,&x,8,MSG_NOSIGNAL)==8);
            CHECK(recv(tcpfd,&got,8,MSG_WAITALL)==8 && x==got);
            if(!decoder) CHECK(send(tcpfd,&x,8,MSG_NOSIGNAL)==8);
        } else {
            if (decoder) CHECK(ring(x));
            CHECK(wait_word(x));
            if (!decoder) CHECK(ring(x));
        }
        result[i]=now()-t;
    }
    return 0;
}
// D send / P observe / P echo / D observe. Keep the minimum wire RTT.
extern "C" int calibrate(int decoder,U base,int n,U* result) {
    for(int i=0;i<n;++i) {
        U x=base+2*(i+1);
        if(decoder) {
            result[2*i]=now(); CHECK(ring(x)); CHECK(wait_word(x));
            result[2*i+1]=now();
        } else {
            CHECK(wait_word(x)); result[2*i]=now(); result[2*i+1]=now(); CHECK(ring(x));
        }
    }
    return 0;
}
extern "C" int prepare(U src,U dst,U bytes,unsigned cap) {
    CHECK(!gate.used && !(gate.read() & 1) && cap && cap<=1024);
    gate.length=bytes; gate.src=src; gate.dst=dst; gate.limit=cap;
    gate.done=0; gate.first_stop=0; gate.errors=0; gate.posts=0;
    gate.peak=0; gate.first_post=0; gate.last_post=0; gate.last_cq=0;
    gate.resume_post=0; gate.post_after_stop=0;
    return 0;
}
extern "C" int decoder_pause(U base,U* r) {
    CHECK(wait_word(base+1)); // independent ready notification
    r[0]=now(); CHECK(ring(base+1));
    r[1]=now();
    // A descheduled D can observe the quiet marker before the drain ACK.
    // Both markers imply that P has already observed a fully drained window.
    U deadline=now()+5000000000ull;
    while(gate.read()<base+2) CHECK(now()<deadline);
    r[2]=now();
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
    CHECK(wait_word(base+3)); // P finished recording the quiet interval
    r[3]=now(); CHECK(ring(base+2));
    return 0;
}
extern "C" int observe_pause(U base,U threshold,U* r) {
    U deadline=now()+5000000000ull;
    while(gate.done.load()<threshold) CHECK(now()<deadline);
    r[0]=gate.first_post.load();
    r[1]=gate.done.load();
    r[2]=now(); CHECK(ring(base+1));
    CHECK(wait_word(base+1));
    r[3]=now();
    r[4]=gate.used.load();
    while (!gate.first_stop.load() || gate.used.load() || gate.posts.load()!=gate.done.load()) {
        // A descheduled signaler may miss the entire transfer. Complete the
        // handshake, keep all timestamps, and classify this as a miss.
        if (gate.done.load()==gate.length/65536 && !gate.used.load()) break;
        if (now()>=deadline) {
            fprintf(stderr,"drain timeout: first=%lu used=%u posts=%lu done=%lu\n",
                gate.first_stop.load(),gate.used.load(),gate.posts.load(),gate.done.load());
            return -__LINE__;
        }
    }
    r[5]=now(); CHECK(ring(base+2));
    std::this_thread::sleep_for(std::chrono::microseconds(500));
    CHECK(gate.read()==base+1);
    r[6]=gate.first_stop.load(); r[7]=gate.last_post.load(); r[8]=gate.last_cq.load();
    r[9]=gate.posts.load(); r[10]=gate.done.load(); r[11]=gate.used.load();
    CHECK(ring(base+3));
    CHECK(wait_word(base+2));
    r[12]=now();
    return 0;
}
extern "C" int finish(U count,U* r) {
    r[13]=gate.posts.load(); r[14]=gate.done.load(); r[15]=gate.peak.load();
    r[16]=gate.resume_post.load(); r[17]=gate.post_after_stop.load();
    r[18]=gate.errors.load(); r[19]=gate.timeouts.load();
    CHECK(!gate.used && !r[18] && !r[19] && r[13]==count && r[14]==count && r[15]<=gate.limit);
    return 0;
}
