"""Paired experiment. D listens, P connects. Use only in an isolated, trusted test allocation."""
import argparse
import concurrent.futures
import ctypes as C
import json
import os
from pathlib import Path
import random
import socket
import statistics
import time
import types

import pd_credit_control as credit
from pd_credit_gate import PdCreditGate

parser = argparse.ArgumentParser()
parser.add_argument("role", choices=["p","d"])
parser.add_argument("label")
parser.add_argument("--p", default="29.209.115.238")
parser.add_argument("--d", default="29.209.104.16")
parser.add_argument("--port", type=int, default=39217)
parser.add_argument("--nic", default="mlx5_bond_4")
parser.add_argument("--gid", type=int, default=3)
parser.add_argument("--pairs", type=int, default=1000)
parser.add_argument("--blocks", type=int, default=5)
parser.add_argument("--per-block", type=int, default=20)
parser.add_argument("--depths", default="4,8,16,24,32,64")
parser.add_argument("--cpu", type=int, default=11)
args = parser.parse_args()
dec = args.role == "d"
ip = args.d if dec else args.p
U = C.c_uint64
lib = C.CDLL(str(Path("libpds.so").resolve()), mode=C.RTLD_GLOBAL)
wire = None
file = None

def check(ok, msg):
    if not ok:
        raise RuntimeError(msg)

def call(f, *a):
    rc = getattr(lib, f)(*a)
    check(rc == 0, f"{f} rc={rc}")

def send(obj):
    wire.sendall(json.dumps(obj, separators=(",",":")).encode()+b"\n")

def recv():
    line = file.readline(1000000)
    check(line.endswith(b"\n"), "incomplete record")
    return json.loads(line)

def connect():
    global wire, file
    if dec:
        with socket.socket() as listener:
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR,1)
            listener.bind((ip,args.port))
            listener.settimeout(150)
            listener.listen(1)
            print("READY",flush=True)
            wire, peer = listener.accept()
            check(peer[0]==args.p,"unexpected peer")
    else:
        deadline=time.monotonic()+25
        while True:
            wire=socket.socket()
            wire.settimeout(15)
            wire.bind((ip,0))
            try:
                wire.connect((args.d,args.port))
                break
            except ConnectionRefusedError:
                wire.close()
                if time.monotonic()>=deadline:
                    raise
                time.sleep(0.25)
    wire.settimeout(60)
    wire.setsockopt(socket.IPPROTO_TCP,socket.TCP_NODELAY,1)
    file=wire.makefile("rwb")
    peer=(U*4)()
    call("setup",args.nic.encode(),args.gid,peer)
    send(dict(qp=list(peer),params=[args.depths,args.blocks,args.per_block,args.pairs,args.label]))
    config=recv()
    check(config["params"]==[args.depths,args.blocks,args.per_block,args.pairs,args.label],"configuration mismatch")
    call("link_peer",args.gid,(U*4)(*config["qp"]))
    send("up")
    check(recv()=="up","connect failed")

def credit_test(count):
    # Same preconnected socket for all control RTTs. Reuse the actual framing,
    # state machine and command acknowledgement; no separate listener.
    key="decode-benchmark"
    if dec:
        controller=credit.PdCreditController()
        controller.register_target(key,args.p,args.port)
        conn=controller._connections[key][(args.p,args.port)]
        conn.sock,conn.stream=wire,file
        out=[]
        for i in range(count*2):
            t=time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW)
            ok=controller.revoke(key) if not i%2 else controller.grant(key,64*1024**2,1000)
            out.append(time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW)-t)
            check(ok,"credit rejected")
        return out
    agent=types.SimpleNamespace(gate=PdCreditGate())
    for _ in range(count*2):
        msg=credit._recv_json(file)
        credit._send_json(file,credit.PdCreditAgent.handle_credit_message(agent,msg))

def signals(out):
    n=args.pairs+100
    os.sched_setaffinity(0,{args.cpu})
    samples=credit_test(n)
    if dec:
        lat={"credit_revoke":samples[200::2],"credit_grant":samples[201::2]}
    wire.setblocking(True)
    for kind,fd in (("tcp",wire.fileno()),("rdma",-1)):
        values=(U*n)()
        call("echo_loop",int(dec),fd,U(0),n,values)
        if dec: lat[kind]=list(values)[100:]
    wire.settimeout(60)
    if dec:
        send(lat)
    else:
        lat=recv()
        write(out,dict(kind="signals",rtt_ns=lat))
        print("RTT ns", {k:statistics.median(v) for k,v in lat.items()},flush=True)

def write(out,data):
    if out:
        out.write(json.dumps(data,separators=(",",":"))+"\n")
        out.flush()

def run(out):
    import torch
    import mooncake.engine as me
    torch.set_num_threads(2)
    torch.cuda.set_device(0)
    print("engine",me.__file__,"GPU",torch.cuda.get_device_name(0),flush=True)
    engine=me.TransferEngine()
    check(engine.initialize(ip,"P2PHANDSHAKE","rdma",args.nic)==0,"init")
    size=128*1024**2
    total=size//65536
    base=2*(args.pairs+100)+100
    rng=random.Random(1217)
    runner=concurrent.futures.ThreadPoolExecutor(max_workers=1)
    def observe(*a):
        os.sched_setaffinity(0,{args.cpu})
        call("observe_pause",*a)
    for mode in ("hbm","host"):
        on_host=dec and mode=="host"
        opts={"device":"cpu","pin_memory":True} if on_host else {"device":"cuda:0"}
        buf=torch.empty(size//4,dtype=torch.int32,**opts)
        pattern=torch.arange(size//4,dtype=torch.int32,device=buf.device)
        addr=buf.data_ptr()
        check(engine.register_memory(addr,size,"cpu:0" if on_host else "cuda:0")==0,"register")
        try:
            if dec:
                send([ip+":"+str(engine.get_rpc_port()),addr])
            else:
                target,remote=recv()
            def transfer():
                rc=engine.transfer_sync_write(target,addr,remote,size)
                check(rc==0,f"PD WRITE rc={rc}")
            def reset(i):
                if dec:
                    buf.fill_(-1)
                else:
                    torch.add(pattern,i,out=buf)
                if not on_host: torch.cuda.synchronize()
            def integrity(i):
                if dec:
                    check(recv()=="done","missing done")
                    if not on_host: torch.cuda.synchronize()
                    ok=torch.equal(buf,pattern+i)
                    send(ok)
                else:
                    send("done")
                    ok=recv()
                check(ok,"payload mismatch")
            reset(0)
            send("warm")
            check(recv()=="warm","warm")
            if not dec:
                stats=(U*20)()
                call("prepare",U(addr),U(remote),U(size),16)
                transfer()
                print("warm",mode,flush=True)
                try: call("finish",U(total),stats)
                finally: print("counts",list(stats)[13:],flush=True)
            integrity(0)
            i=0
            for block in range(args.blocks):
                depths=[int(x) for x in args.depths.split(",")]
                rng.shuffle(depths)
                for cap in depths:
                    for j in range(args.per_block):
                        i+=1
                        reset(i)
                        threshold=rng.randint(512,1152)
                        stats=(U*20)()
                        clock=(U*32)()
                        if not dec:
                            call("prepare",U(addr),U(remote),U(size),cap)
                        send([mode,cap,i])
                        check(recv()==[mode,cap,i],"out of sync")
                        call("calibrate",int(dec),U(base),16,clock)
                        base+=32
                        if dec:
                            os.sched_setaffinity(0,{args.cpu})
                            call("decoder_pause",U(base),stats)
                            send([list(clock),list(stats)[:4]])
                        else:
                            wait=runner.submit(observe,U(base),U(threshold),stats)
                            transfer()
                            wait.result(timeout=10)
                            call("finish",U(total),stats)
                            dclock,dts=recv()
                        integrity(i)
                        if not dec:
                            write(out,dict(kind=mode,block=block,cap=cap,index=i,
                                threshold=threshold,p=list(stats),d=dts,
                                cal_p=list(clock),cal_d=dclock,bytes=size,ok=True))
                        base+=2
                print(mode,block,i,flush=True)
        finally:
            engine.unregister_memory(addr)
    runner.shutdown()
    send("complete")
    check(recv()=="complete","missing final handshake")

if __name__=="__main__":
    original=os.sched_getaffinity(0)
    connect()
    try:
        with open(args.label+"-"+args.role+".jsonl","x") as out:
            signals(out if not dec else None)
            os.sched_setaffinity(0,original-{args.cpu})
            if args.blocks:
                run(out if not dec else None)
        print("PASS",flush=True)
    finally:
        lib.teardown()
        file.close()
        wire.close()
