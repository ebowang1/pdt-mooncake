#!/usr/bin/env python3
"""Validate watcher-driven GPU HBM RDMA WRITE pause/resume on two hosts."""

from __future__ import annotations

import argparse
import concurrent.futures
import ctypes
import json
import socket
import time


BASELINE_BYTES = 4 * 1024 * 1024


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def make_engine(local_ip, device_name):
    from mooncake.engine import TransferEngine

    engine = TransferEngine()
    rc = engine.initialize(local_ip, "P2PHANDSHAKE", "rdma", device_name)
    require(rc == 0, f"TransferEngine.initialize failed: rc={rc}")
    return engine


def make_tensor(size, gpu, zeros):
    import torch

    torch.cuda.set_device(gpu)
    if zeros:
        return torch.zeros(size, dtype=torch.uint8, device=f"cuda:{gpu}")
    return torch.arange(size, dtype=torch.uint8, device=f"cuda:{gpu}")


def register_buffer(engine, tensor, gpu):
    rc = engine.register_memory(tensor.data_ptr(), tensor.nbytes, f"cuda:{gpu}")
    require(rc == 0, f"register_memory(cuda:{gpu}) failed: rc={rc}")


def unregister_buffer(engine, tensor):
    engine.unregister_memory(tensor.data_ptr())


class JsonChannel:
    def __init__(self, sock, timeout):
        self.sock = sock
        self.sock.settimeout(timeout)
        self.stream = self.sock.makefile("rwb")

    def send(self, value):
        self.stream.write((json.dumps(value) + "\n").encode())
        self.stream.flush()

    def recv(self):
        line = self.stream.readline()
        require(line, "control channel closed unexpectedly")
        return json.loads(line.decode())

    def request(self, value):
        self.send(value)
        return self.recv()

    def close(self):
        self.stream.close()
        self.sock.close()


def run_target(args):
    import torch

    size = args.size_mb * 1024 * 1024
    engine = make_engine(args.local_ip, args.device_name)
    destination = make_tensor(size, args.gpu, zeros=True)
    expected = make_tensor(size, args.gpu, zeros=False)
    channel = None
    registered = False
    try:
        register_buffer(engine, destination, args.gpu)
        registered = True
        session_id = f"{args.local_ip}:{engine.get_rpc_port()}"
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server:
            server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            server.bind((args.local_ip, args.control_port))
            server.listen(1)
            print(
                f"TARGET_LISTEN {json.dumps({'session_id': session_id, 'port': args.control_port})}",
                flush=True,
            )
            server.settimeout(args.operation_timeout)
            conn, _ = server.accept()
            with conn:
                channel = JsonChannel(conn, args.operation_timeout)
                channel.send(
                    {
                        "type": "READY",
                        "session_id": session_id,
                        "remote_ptr": destination.data_ptr(),
                        "bytes": size,
                        "gpu": args.gpu,
                    }
                )
                while True:
                    message = channel.recv()
                    command = message["cmd"]
                    if command == "BASELINE":
                        ok = torch.equal(
                            destination[:BASELINE_BYTES], expected[:BASELINE_BYTES]
                        )
                        channel.send({"type": "BASELINE_OK", "ok": bool(ok)})
                        require(ok, "baseline WRITE payload mismatch")
                    elif command == "RESET":
                        destination.zero_()
                        torch.cuda.synchronize()
                        channel.send({"type": "RESET_OK"})
                    elif command == "INFLIGHT":
                        deadline = time.monotonic() + args.operation_timeout
                        while time.monotonic() < deadline:
                            if int(destination[:65536].sum().item()) != 0:
                                channel.send({"type": "PROGRESS"})
                                break
                            time.sleep(0.0002)
                        else:
                            raise AssertionError("target observed no WRITE progress")
                    elif command == "VERIFY":
                        ok = torch.equal(destination, expected)
                        channel.send({"type": "VERIFY_OK", "ok": bool(ok)})
                        require(ok, "final WRITE payload mismatch")
                    elif command == "EXIT":
                        channel.send({"type": "BYE"})
                        break
                    else:
                        raise AssertionError(f"unknown command: {command}")
    finally:
        if channel is not None:
            channel.close()
        if registered:
            unregister_buffer(engine, destination)
    return 0


def write_all(engine, session_id, source, remote_ptr, length):
    rc = engine.transfer_sync_write(
        session_id, source.data_ptr(), remote_ptr, length
    )
    require(rc == 0, f"transfer_sync_write failed: rc={rc}")


def run_initiator(args):
    size = args.size_mb * 1024 * 1024
    engine = make_engine(args.local_ip, args.device_name)
    source = make_tensor(size, args.gpu, zeros=False)
    channel = None
    registered = False
    watcher_registered = False
    signal = ctypes.c_uint32(0)
    future = None
    try:
        register_buffer(engine, source, args.gpu)
        registered = True
        with socket.create_connection(
            (args.target_ip, args.control_port), timeout=args.operation_timeout
        ) as sock:
            channel = JsonChannel(sock, args.operation_timeout)
            ready = channel.recv()
            require(ready["type"] == "READY", f"unexpected target message: {ready}")
            session_id = ready["session_id"]
            remote_ptr = ready["remote_ptr"]
            target_gpu = ready["gpu"]
            require(ready["bytes"] == size, "target/source size mismatch")

            write_all(engine, session_id, source, remote_ptr, BASELINE_BYTES)
            baseline = channel.request({"cmd": "BASELINE"})
            require(baseline["type"] == "BASELINE_OK" and baseline["ok"],
                    f"baseline verification failed: {baseline}")

            local_dev = f"cuda:{args.gpu}"
            remote_dev = f"cuda:{target_gpu}"
            rules = [(local_dev, session_id, remote_dev, "write")]
            rc = engine.register_pause_rules(
                ctypes.addressof(signal), rules, args.poll_interval_us,
                args.watchdog_ms,
            )
            require(rc == 0, f"register_pause_rules failed: rc={rc}")
            watcher_registered = True

            result = None
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                for attempt in range(1, args.attempts + 1):
                    print(f"QOS_PHASE_BEGIN inflight_write_attempt_{attempt}", flush=True)
                    reset = channel.request({"cmd": "RESET"})
                    require(reset["type"] == "RESET_OK", f"reset failed: {reset}")
                    channel.send({"cmd": "INFLIGHT"})
                    future = pool.submit(
                        write_all, engine, session_id, source, remote_ptr, size
                    )
                    progress = channel.recv()
                    require(progress["type"] == "PROGRESS",
                            f"unexpected progress response: {progress}")
                    signal.value = 1
                    print("QOS_EVENT inflight_pause_requested", flush=True)
                    time.sleep(max(0.1, args.poll_interval_us * 10 / 1_000_000))
                    print("QOS_EVENT inflight_pause_applied", flush=True)
                    if future.done():
                        future.result()
                        signal.value = 0
                        print(
                            f"QOS_PHASE_END inflight_write_attempt_{attempt} outcome=not_pending",
                            flush=True,
                        )
                        continue
                    print("QOS_EVENT inflight_pending_after_pause", flush=True)
                    time.sleep(args.stall_ms / 1000.0)
                    require(not future.done(), "WRITE completed during pause")
                    signal.value = 0
                    print("QOS_EVENT inflight_resume_requested", flush=True)
                    future.result(timeout=args.operation_timeout)
                    verify = channel.request({"cmd": "VERIFY"})
                    require(
                        verify["type"] == "VERIFY_OK" and verify["ok"],
                        f"payload verification failed: {verify}",
                    )
                    print("QOS_EVENT inflight_resume_completed", flush=True)
                    print(
                        f"QOS_PHASE_END inflight_write_attempt_{attempt} outcome=intercepted",
                        flush=True,
                    )
                    result = {
                        "attempt": attempt,
                        "pending_after_pause": True,
                        "payload_correct_after_resume": True,
                        "stall_ms": args.stall_ms,
                        "rules": rules,
                    }
                    break
            require(result is not None, "no in-flight WRITE remained pending")
            channel.request({"cmd": "EXIT"})
            print("PD_WRITE_RESULT " + json.dumps(result), flush=True)
    finally:
        signal.value = 0
        if watcher_registered:
            engine.unregister_pause_signal()
        if future is not None and not future.done():
            future.result(timeout=args.operation_timeout)
        if channel is not None:
            try:
                channel.send({"cmd": "EXIT"})
            except Exception:
                pass
            channel.close()
        if registered:
            unregister_buffer(engine, source)
    return 0


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--role", choices=("target", "initiator"), required=True)
    parser.add_argument("--local-ip", required=True)
    parser.add_argument("--target-ip")
    parser.add_argument("--device-name", default="mlx5_bond_1")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--control-port", type=int, default=19090)
    parser.add_argument("--size-mb", type=int, default=256)
    parser.add_argument("--stall-ms", type=int, default=500)
    parser.add_argument("--poll-interval-us", type=int, default=100)
    parser.add_argument("--watchdog-ms", type=int, default=5000)
    parser.add_argument("--attempts", type=int, default=5)
    parser.add_argument("--operation-timeout", type=float, default=30.0)
    return parser


def main():
    args = build_parser().parse_args()
    if args.role == "initiator" and not args.target_ip:
        raise SystemExit("--target-ip is required for initiator")
    if args.role == "target":
        return run_target(args)
    return run_initiator(args)


if __name__ == "__main__":
    raise SystemExit(main())
