#!/usr/bin/env python3
"""Live Mooncake Store RDMA pause/resume validation using a shared engine.

The default mode creates three fresh client processes:
  1. seed: put a known object through an external TransferEngine;
  2. worker: exercise watcher replay/recovery and READ/WRITE/ALL pause;
  3. cleanup: remove only the keys created by this run.

A fresh worker is intentional: its first READ happens after the watcher is
registered, so periodic pause replay must cover the newly created endpoint.
The client mounts no local segment and the local hot cache is disabled. Thus
get_into() must read the remote Store replica rather than a local cache copy.

Example:
  python scripts/test_mooncake_rdma_qos_live.py \
    --local-hostname 10.0.0.1 \
    --master-server-addr 10.0.0.2:50051 \
    --remote-agent 10.0.0.2:12345 \
    --device-name mlx5_1 --size-mb 256

Requirements: rebuilt mooncake.engine and mooncake.store extensions, RDMA,
P2PHANDSHAKE, and an existing remote Mooncake Store registered to the master.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import ctypes
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import time
import traceback
import uuid

MIB = 1024 * 1024
DIRECTION_MASK = {"read": 1, "write": 2, "all": 3}
WRITE_BATCH_SIZE = 4
PATTERN_SIZE = MIB
AUDIT_RE = re.compile(
    r"(pauseTransfer|resumeTransfer):.*?"
    r"direction_mask=(\d+).*?touched_endpoints=(\d+)"
)
TIMING_RE = re.compile(r"\[PAUSE-TIMING].*?T_down_us=([0-9.eE+-]+)")


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def test_keys(prefix):
    return [
        f"{prefix}/seed",
        f"{prefix}/write-warmup",
        f"{prefix}/read-write",
        f"{prefix}/default-read-write",
        *[f"{prefix}/write-batch-{i}" for i in range(WRITE_BATCH_SIZE)],
        f"{prefix}/all-write",
        f"{prefix}/watcher-all-write",
        f"{prefix}/seed-b",
        f"{prefix}/multi-a-write",
        f"{prefix}/multi-b-write",
    ]


class Payload:
    def __init__(self, size, seed="mooncake-rdma-qos-live-v1"):
        self.size = size
        self.pattern = hashlib.shake_256(seed.encode()).digest(PATTERN_SIZE)
        self.source = (ctypes.c_ubyte * size)()
        self.destination = (ctypes.c_ubyte * size)()
        for offset in range(0, size, PATTERN_SIZE):
            length = min(PATTERN_SIZE, size - offset)
            ctypes.memmove(ctypes.addressof(self.source) + offset,
                           self.pattern, length)
        self.source_digest = self.digest(self.source)
        self.clear_destination()
        sample_count = min(32, size)
        self.sample_offsets = sorted({
            (i * size) // sample_count for i in range(sample_count)
        }) if sample_count else []

    @staticmethod
    def ptr(buffer):
        return ctypes.addressof(buffer)

    @staticmethod
    def digest(buffer):
        return hashlib.sha256(memoryview(buffer).cast("B")).hexdigest()

    def clear_destination(self):
        ctypes.memset(self.ptr(self.destination), 0, self.size)

    def verify_destination(self, operation):
        actual = self.digest(self.destination)
        require(
            actual == self.source_digest,
            f"{operation}: payload mismatch: expected={self.source_digest} "
            f"actual={actual}",
        )

    def has_remote_data_progress(self):
        for offset in self.sample_offsets:
            expected = self.pattern[offset % PATTERN_SIZE]
            if expected != 0 and self.destination[offset] == expected:
                return True
        return False


class LiveContext:
    def __init__(self, args, with_payload=False):
        require(args.metadata_server == "P2PHANDSHAKE",
                "This validation requires P2PHANDSHAKE")
        require(args.protocol == "rdma", "This validation requires RDMA")
        require(args.local_dev and args.remote_dev,
                "local_dev and remote_dev must be non-empty")

        from mooncake.engine import TransferEngine
        from mooncake.store import MooncakeDistributedStore

        self.args = args
        self.engine = TransferEngine()
        rc = self.engine.initialize(
            args.local_hostname,
            args.metadata_server,
            args.protocol,
            args.device_name,
        )
        require(rc == 0, f"TransferEngine.initialize failed: rc={rc}")
        host = args.local_hostname
        if ":" in host and host.rsplit(":", 1)[1].isdigit():
            host = host.rsplit(":", 1)[0]
        self.session_id = f"{host}:{self.engine.get_rpc_port()}"

        self.store = MooncakeDistributedStore()
        rc = self.store.setup(
            self.session_id,
            args.metadata_server,
            0,
            0,
            args.protocol,
            args.device_name,
            args.master_server_addr,
            self.engine.get_engine(),
        )
        require(rc == 0, f"MooncakeDistributedStore.setup failed: rc={rc}")

        preferred_segment = args.preferred_segment or args.remote_agent
        self.replicate_config = self._new_replicate_config(preferred_segment)
        self.payload = Payload(args.size_mb * MIB) if with_payload else None
        self.registered_ptrs = []
        if with_payload:
            for buffer in (self.payload.source, self.payload.destination):
                ptr = Payload.ptr(buffer)
                rc = self.store.register_buffer(ptr, args.size_mb * MIB,
                                                args.local_dev)
                require(
                    rc == 0,
                    f"register_buffer(ptr, size, {args.local_dev}) failed: {rc}",
                )
                self.registered_ptrs.append(ptr)

    @staticmethod
    def _new_replicate_config(preferred_segment):
        from mooncake.store import ReplicateConfig

        config = ReplicateConfig()
        config.replica_num = 1
        config.preferred_segments = [preferred_segment]
        config.preferred_segment = preferred_segment
        config.with_hard_pin = True
        return config

    def put(self, key, preferred_segment=None):
        config = self.replicate_config
        if preferred_segment is not None:
            config = self._new_replicate_config(preferred_segment)
        rc = self.store.put_from(
            key,
            Payload.ptr(self.payload.source),
            self.payload.size,
            config,
        )
        require(rc == 0, f"put_from({key}) failed: rc={rc}")
        return rc

    def put_batch(self, keys):
        results = self.store.batch_put_from(
            keys,
            [Payload.ptr(self.payload.source)] * len(keys),
            [self.payload.size] * len(keys),
            self.replicate_config,
        )
        require(len(results) == len(keys),
                f"batch_put_from returned {len(results)}/{len(keys)} results")
        require(all(rc == 0 for rc in results),
                f"batch_put_from failed: results={results}")
        return results

    def get(self, key):
        rc = self.store.get_into(
            key,
            Payload.ptr(self.payload.destination),
            self.payload.size,
        )
        require(rc == self.payload.size,
                f"get_into({key}) failed: rc={rc}, expected={self.payload.size}")
        return rc

    def pause(self, direction, ratio=1.0):
        args = self.args
        if direction is None:
            rc = self.engine.pause_transfer(
                args.local_dev, args.remote_agent, args.remote_dev, ratio
            )
        else:
            rc = self.engine.pause_transfer(
                args.local_dev,
                args.remote_agent,
                args.remote_dev,
                ratio,
                direction,
            )
        require(rc == 0, f"pause_transfer({direction}) failed: rc={rc}")

    def resume(self):
        args = self.args
        rc = self.engine.resume_transfer(
            args.local_dev, args.remote_agent, args.remote_dev
        )
        require(rc == 0, f"resume_transfer failed: rc={rc}")

    def close(self):
        first_error = None
        if self.payload is not None:
            for ptr in reversed(self.registered_ptrs):
                try:
                    rc = self.store.unregister_buffer(ptr)
                    if rc != 0 and first_error is None:
                        first_error = RuntimeError(
                            f"unregister_buffer failed: ptr={ptr}, rc={rc}"
                        )
                except Exception as exc:  # continue releasing the other buffer
                    if first_error is None:
                        first_error = exc
            self.registered_ptrs.clear()
        try:
            rc = self.store.close()
            if rc != 0 and first_error is None:
                first_error = RuntimeError(f"store.close failed: rc={rc}")
        except Exception as exc:
            if first_error is None:
                first_error = exc
        self.store = None
        self.engine = None
        if first_error is not None:
            raise first_error


class PauseScope:
    """Always resume and drain adopted operations before leaving a failed test."""

    def __init__(self, context, pool, direction, ratio=1.0):
        self.context = context
        self.pool = pool
        self.direction = direction
        self.ratio = ratio
        self.futures = []

    def submit(self, fn, *args):
        future = self.pool.submit(fn, *args)
        self.futures.append(future)
        return future

    def adopt(self, future):
        self.futures.append(future)
        return future

    def __enter__(self):
        self.context.pause(self.direction, self.ratio)
        return self

    def __exit__(self, exc_type, exc_value, exc_tb):
        cleanup_error = None
        try:
            self.context.resume()
        except Exception as exc:
            cleanup_error = exc
        for future in self.futures:
            try:
                future.result(timeout=self.context.args.operation_timeout)
            except Exception as exc:
                if cleanup_error is None:
                    cleanup_error = exc
        if cleanup_error is not None and exc_type is None:
            raise cleanup_error
        if cleanup_error is not None:
            print(f"[CLEANUP-ERROR] {cleanup_error}", flush=True)
        return False


def wait_future(future, args, label):
    return future.result(timeout=args.operation_timeout)


def assert_pending(future, args, label):
    time.sleep(args.stall_ms / 1000.0)
    if future.done():
        future.result()
        raise AssertionError(
            f"{label}: operation completed during the {args.stall_ms} ms pause"
        )


def test_default_direction_is_read(context, pool, prefix):
    key = f"{prefix}/default-read-write"
    context.payload.clear_destination()
    with PauseScope(context, pool, None) as scope:
        read = scope.submit(context.get, f"{prefix}/seed")
        assert_pending(read, context.args, "default direction READ")
        write = scope.submit(context.put, key)
        wait_future(write, context.args, "WRITE during default READ pause")
    context.payload.verify_destination("default READ resume")
    context.payload.clear_destination()
    context.get(key)
    context.payload.verify_destination("WRITE during default READ pause")
    return {"default_direction": "read", "ratio": 1.0}


def test_read_direction(context, pool, prefix):
    key = f"{prefix}/read-write"
    context.payload.clear_destination()
    with PauseScope(context, pool, "read", ratio=0.5) as scope:
        read = scope.submit(context.get, f"{prefix}/seed")
        assert_pending(read, context.args, "READ with ratio=0.5")
        write = scope.submit(context.put, key)
        wait_future(write, context.args, "WRITE during READ pause")
    context.payload.verify_destination("READ resume")
    context.payload.clear_destination()
    context.get(key)
    context.payload.verify_destination("WRITE during READ pause")
    return {"paused": "read", "continued": "write", "ratio": 0.5}


def test_write_direction(context, pool, prefix):
    keys = [f"{prefix}/write-batch-{i}" for i in range(WRITE_BATCH_SIZE)]
    context.payload.clear_destination()
    with PauseScope(context, pool, "write") as scope:
        write = scope.submit(context.put_batch, keys)
        assert_pending(write, context.args, "batch WRITE")
        read = scope.submit(context.get, f"{prefix}/seed")
        wait_future(read, context.args, "READ during WRITE pause")
    context.payload.verify_destination("READ during WRITE pause")
    for key in keys:
        context.payload.clear_destination()
        context.get(key)
        context.payload.verify_destination(f"resumed WRITE key={key}")
    return {"paused": "write", "continued": "read", "batch_size": len(keys)}


def test_all_directions(context, pool, prefix):
    key = f"{prefix}/all-write"
    context.payload.clear_destination()
    with PauseScope(context, pool, "all") as scope:
        read = scope.submit(context.get, f"{prefix}/seed")
        write = scope.submit(context.put, key)
        assert_pending(read, context.args, "READ during ALL pause")
        assert_pending(write, context.args, "WRITE during ALL pause")
    context.payload.verify_destination("ALL READ resume")
    context.payload.clear_destination()
    context.get(key)
    context.payload.verify_destination("ALL WRITE resume")
    return {"paused": "read+write"}


def test_watcher_late_endpoint(context, pool, prefix, signal):
    args = context.args
    print("QOS_PHASE_BEGIN watcher_late_endpoint", flush=True)
    signal.value = 1
    stop = threading.Event()
    lock = threading.Lock()
    state = {"started": 0, "completed": 0}

    def read_loop():
        while not stop.is_set():
            with lock:
                state["started"] += 1
            context.get(f"{prefix}/seed")
            with lock:
                state["completed"] += 1
        return state["completed"]

    rc = context.engine.register_pause_rules(
        ctypes.addressof(signal),
        [(args.local_dev, args.remote_agent, args.remote_dev, "read")],
        args.poll_interval_us,
        args.watchdog_ms,
    )
    require(rc == 0, f"register_pause_rules failed: rc={rc}")
    require(context.engine.pause_watcher_active(), "watcher is not active")

    future = pool.submit(read_loop)
    stalled_at = None
    try:
        deadline = time.monotonic() + args.operation_timeout
        while True:
            with lock:
                started = state["started"]
            if started:
                break
            require(time.monotonic() < deadline, "READ loop did not start")
            time.sleep(0.001)
        print("QOS_EVENT late_read_started", flush=True)
        last_completed = -1
        last_change = time.monotonic()
        while time.monotonic() < deadline:
            require(not future.done(), "READ loop exited before resume")
            with lock:
                completed = state["completed"]
            if completed != last_completed:
                last_completed = completed
                last_change = time.monotonic()
            if time.monotonic() - last_change >= args.stall_ms / 1000.0:
                stalled_at = completed
                break
            time.sleep(0.005)
        require(
            stalled_at is not None,
            "READ completions never stopped; late-endpoint pause replay failed",
        )
        print(
            f"QOS_EVENT late_stall_detected completed={stalled_at}",
            flush=True,
        )
    finally:
        print("QOS_EVENT late_resume_requested", flush=True)
        signal.value = 0
        stop.set()
        final_count = future.result(timeout=args.operation_timeout)
    require(final_count > stalled_at,
            f"READ did not resume: stalled={stalled_at}, final={final_count}")
    context.payload.verify_destination("late-endpoint watcher resume")
    print("QOS_PHASE_END watcher_late_endpoint", flush=True)
    return {
        "signal_address": ctypes.addressof(signal),
        "stalled_completed_reads": stalled_at,
        "final_completed_reads": final_count,
    }


def test_watcher_all(context, pool, prefix, signal):
    args = context.args
    key = f"{prefix}/watcher-all-write"
    print("QOS_PHASE_BEGIN watcher_all", flush=True)
    signal.value = 0
    rc = context.engine.register_pause_rules(
        ctypes.addressof(signal),
        [(args.local_dev, args.remote_agent, args.remote_dev, "all")],
        args.poll_interval_us,
        args.watchdog_ms,
    )
    require(rc == 0, f"watcher ALL registration failed: rc={rc}")
    context.payload.clear_destination()
    signal.value = 1
    time.sleep(max(0.1, args.poll_interval_us * 10 / 1_000_000))
    read = pool.submit(context.get, f"{prefix}/seed")
    write = pool.submit(context.put, key)
    try:
        assert_pending(read, args, "watcher ALL GET")
        assert_pending(write, args, "watcher ALL PUT")
        signal.value = 0
        wait_future(read, args, "watcher ALL GET resume")
        wait_future(write, args, "watcher ALL PUT resume")
    finally:
        signal.value = 0
        for future in (read, write):
            future.result(timeout=args.operation_timeout)
    context.payload.verify_destination("watcher ALL GET resume")
    context.payload.clear_destination()
    context.get(key)
    context.payload.verify_destination("watcher ALL PUT resume")
    print("QOS_PHASE_END watcher_all", flush=True)
    return {"paused": "read+write", "write_key": key}


def test_multi_rule(context, pool, prefix, signal):
    args = context.args
    require(args.remote_agent_b, "multi-rule validation requires --remote-agent-b")
    segment_a = args.preferred_segment or args.remote_agent
    segment_b = args.preferred_segment_b or args.remote_agent_b
    seed_a = f"{prefix}/seed"
    seed_b = f"{prefix}/seed-b"
    key_a = f"{prefix}/multi-a-write"
    key_b = f"{prefix}/multi-b-write"
    print("QOS_PHASE_BEGIN multi_rule", flush=True)
    signal.value = 0
    rules = [
        (args.local_dev, args.remote_agent, args.remote_dev, "read"),
        (args.local_dev, args.remote_agent_b, args.remote_dev, "write"),
    ]
    rc = context.engine.register_pause_rules(
        ctypes.addressof(signal),
        rules,
        args.poll_interval_us,
        args.watchdog_ms,
    )
    require(rc == 0, f"multi-rule registration failed: rc={rc}")

    signal.value = 1
    time.sleep(max(0.1, args.poll_interval_us * 10 / 1_000_000))
    read_a = pool.submit(context.get, seed_a)
    write_b = pool.submit(context.put, key_b, segment_b)
    try:
        assert_pending(read_a, args, "multi-rule Store-A READ")
        assert_pending(write_b, args, "multi-rule Store-B WRITE")

        # Different targets and directions must not be paused by these rules.
        context.payload.clear_destination()
        context.get(seed_b)
        context.payload.verify_destination("multi-rule Store-B READ bypass")
        context.put(key_a, segment_a)
        require(context.store.is_exist(key_a) == 1,
                "multi-rule Store-A WRITE did not bypass READ pause")
        require(not read_a.done(), "Store-A READ completed before resume")
        require(not write_b.done(), "Store-B WRITE completed before resume")

        signal.value = 0
        wait_future(read_a, args, "multi-rule Store-A READ resume")
        wait_future(write_b, args, "multi-rule Store-B WRITE resume")
    finally:
        signal.value = 0
        for future in (read_a, write_b):
            future.result(timeout=args.operation_timeout)

    context.payload.verify_destination("multi-rule Store-A READ resume")
    for key, label in ((key_a, "Store-A WRITE"), (key_b, "Store-B WRITE")):
        context.payload.clear_destination()
        context.get(key)
        context.payload.verify_destination(f"multi-rule {label} resume")
    print("QOS_PHASE_END multi_rule", flush=True)
    return {
        "paused": ["Store-A READ", "Store-B WRITE"],
        "bypassed": ["Store-A WRITE", "Store-B READ"],
        "rules": rules,
    }


def test_watcher_watchdog(context, pool, prefix, signal):
    args = context.args
    signal.value = 0
    # Re-register with the same live Host word. The first watcher has already
    # covered late endpoint replay; the new registration starts at a clean
    # zero edge and retains the signal until after the watchdog fires.
    rc = context.engine.register_pause_signal(
        ctypes.addressof(signal),
        args.local_dev,
        [args.remote_agent],
        args.remote_dev,
        "read",
        args.poll_interval_us,
        args.watchdog_ms,
    )
    require(rc == 0, f"watcher re-registration failed: rc={rc}")
    errors_before = context.engine.pause_watcher_errors()

    def start_paused_read():
        context.payload.clear_destination()
        signal.value = 1
        time.sleep(max(0.1, args.poll_interval_us * 10 / 1_000_000))
        started = time.monotonic()
        future = pool.submit(context.get, f"{prefix}/seed")
        return future, started

    future = None
    try:
        future, started = start_paused_read()
        assert_pending(future, args, "READ before watchdog")
        wait_future(future, args, "READ after watchdog")
        elapsed = time.monotonic() - started
        errors_after = context.engine.pause_watcher_errors()
        require(errors_after == errors_before + 1,
                f"watchdog error count did not increase by one: "
                f"before={errors_before}, after={errors_after}")
        require(elapsed >= args.watchdog_ms / 1000.0 * 0.7,
                f"READ resumed too early for watchdog: elapsed={elapsed:.3f}s")
        require(signal.value == 1, "test signal changed unexpectedly")
        context.payload.verify_destination("watchdog resume")

        # The watchdog remains in effect until the signal returns to zero.
        context.payload.clear_destination()
        context.get(f"{prefix}/seed")
        context.payload.verify_destination("post-watchdog READ")

        # A zero -> one transition must arm a fresh pause window.
        signal.value = 0
        time.sleep(0.1)
        future, _ = start_paused_read()
        assert_pending(future, args, "READ in window after watchdog")
        signal.value = 0
        wait_future(future, args, "READ resume in window after watchdog")
        context.payload.verify_destination("next watcher window")
        require(context.engine.pause_watcher_errors() == errors_after,
                "unexpected watcher error in the next window")
    finally:
        signal.value = 0
        if future is not None:
            future.result(timeout=args.operation_timeout)
    return {
        "watchdog_ms": args.watchdog_ms,
        "elapsed_seconds": elapsed,
        "watcher_errors_before": errors_before,
        "watcher_errors_after": errors_after,
        "next_window": "pass",
    }


def test_inflight_read(context, pool, prefix):
    args = context.args
    for attempt in range(1, args.inflight_attempts + 1):
        phase = f"inflight_read_attempt_{attempt}"
        print(f"QOS_PHASE_BEGIN {phase}", flush=True)
        context.payload.clear_destination()
        future = pool.submit(context.get, f"{prefix}/seed")
        print("QOS_EVENT inflight_started", flush=True)
        deadline = time.monotonic() + args.operation_timeout
        progressed = False
        while time.monotonic() < deadline and not future.done():
            if context.payload.has_remote_data_progress():
                progressed = True
                break
            time.sleep(0.0002)
        if not progressed or future.done():
            wait_future(future, args, f"inflight attempt {attempt} without pause")
            context.payload.verify_destination(
                f"inflight attempt {attempt} without pause"
            )
            print(f"QOS_PHASE_END {phase} outcome=not_intercepted", flush=True)
            continue

        print("QOS_EVENT inflight_progress_observed", flush=True)
        scope = PauseScope(context, pool, "read")
        scope.adopt(future)
        intercepted = False
        print("QOS_EVENT inflight_pause_requested", flush=True)
        with scope:
            print("QOS_EVENT inflight_pause_applied", flush=True)
            if future.done():
                print("QOS_EVENT inflight_completed_before_pause", flush=True)
            else:
                intercepted = True
                print("QOS_EVENT inflight_pending_after_pause", flush=True)
                time.sleep(args.drain_grace_ms / 1000.0)
        print("QOS_EVENT inflight_resume_completed", flush=True)
        wait_future(future, args, "inflight READ resume")
        context.payload.verify_destination("inflight READ resume")
        if not intercepted:
            print(f"QOS_PHASE_END {phase} outcome=not_pending", flush=True)
            continue
        print(f"QOS_PHASE_END {phase} outcome=intercepted", flush=True)
        return {
            "attempt": attempt,
            "progress_observed_before_pause": True,
            "pending_after_pause": True,
            "drain_grace_ms": args.drain_grace_ms,
            "payload_correct_after_resume": True,
        }
    raise AssertionError(
        f"No in-flight READ remained pending after pause in "
        f"{args.inflight_attempts} attempts; increase --size-mb so the "
        "transfer remains active longer"
    )


def run_seed(args):
    context = LiveContext(args, with_payload=True)
    try:
        # Store put() treats an existing object as success without a WRITE.
        # Reject a reused prefix so every control-path WRITE is real I/O.
        for existing_key in test_keys(args.key_prefix):
            state = context.store.is_exist(existing_key)
            require(state == 0,
                    f"test key already exists or query failed: "
                    f"key={existing_key}, is_exist={state}; use a fresh "
                    "--key-prefix")
        key = f"{args.key_prefix}/seed"
        print("QOS_SEED_PUT_STARTED", flush=True)
        context.put(key)
        print("QOS_SEED_PUT_COMPLETED", flush=True)
        require(context.store.is_exist(key) == 1,
                f"seed key does not exist after put: {key}")
        if args.remote_agent_b:
            key_b = f"{args.key_prefix}/seed-b"
            segment_b = args.preferred_segment_b or args.remote_agent_b
            print("QOS_SEED_B_PUT_STARTED", flush=True)
            context.put(key_b, segment_b)
            print("QOS_SEED_B_PUT_COMPLETED", flush=True)
            require(context.store.is_exist(key_b) == 1,
                    f"second Store seed key does not exist after put: {key_b}")
        print(json.dumps({"mode": "seed", "key": key,
                          "sha256": context.payload.source_digest}), flush=True)
    finally:
        context.close()
    return 0


def run_worker(args):
    context = LiveContext(args, with_payload=True)
    results = {}
    watcher_registered = False
    # The C++ watcher dereferences this Host word asynchronously. Keep its
    # owner alive until after unregister_pause_signal() has joined the thread.
    watcher_signal = ctypes.c_uint32(0)
    try:
        require(context.store.is_exist(f"{args.key_prefix}/seed") == 1,
                "seed key is missing; refusing to test a nonexistent object")
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            # unregister_pause_signal() is safe even if registration fails.
            watcher_registered = True
            results["watcher_late_endpoint"] = test_watcher_late_endpoint(
                context, pool, args.key_prefix, watcher_signal
            )
            results["watcher_all"] = test_watcher_all(
                context, pool, args.key_prefix, watcher_signal
            )
            if args.remote_agent_b:
                results["multi_rule"] = test_multi_rule(
                    context, pool, args.key_prefix, watcher_signal
                )
            results["watcher_watchdog"] = test_watcher_watchdog(
                context, pool, args.key_prefix, watcher_signal
            )
            rc = context.engine.unregister_pause_signal()
            require(rc == 0, f"unregister_pause_signal failed: rc={rc}")
            watcher_registered = False
            require(not context.engine.pause_watcher_active(),
                    "watcher remained active after unregister")

            # Establish the WRITE path before testing WRITE pause. READ was
            # established by the fresh-process watcher replay test above.
            warmup_key = f"{args.key_prefix}/write-warmup"
            context.put(warmup_key)
            results["default_direction"] = test_default_direction_is_read(
                context, pool, args.key_prefix
            )
            results["read_direction"] = test_read_direction(
                context, pool, args.key_prefix
            )
            results["write_direction"] = test_write_direction(
                context, pool, args.key_prefix
            )
            results["all_directions"] = test_all_directions(
                context, pool, args.key_prefix
            )
            results["inflight_read"] = test_inflight_read(
                context, pool, args.key_prefix
            )
        results["shared_engine"] = {
            "session_id": context.session_id,
            "remote_agent": args.remote_agent,
            "engine_ptr": context.engine.get_engine_ptr(),
            "global_segment_size": 0,
            "local_buffer_size": 0,
            "local_hot_cache": False,
            "buffer_location": args.local_dev,
        }
        print("QOS_RESULT " + json.dumps(results, sort_keys=True), flush=True)
    finally:
        if watcher_registered:
            context.engine.unregister_pause_signal()
        else:
            # Idempotent best-effort recovery before unregistering memory.
            try:
                context.resume()
            except Exception as exc:
                print(f"[CLEANUP-ERROR] final resume: {exc}", flush=True)
        context.close()
    return 0


def run_cleanup(args):
    context = LiveContext(args)
    errors = []
    try:
        for key in test_keys(args.key_prefix):
            try:
                rc = context.store.remove(key, True)
                if rc != 0:
                    state = context.store.is_exist(key)
                    if state == 0:
                        continue  # A failed seed may have left no object.
                    errors.append({"key": key, "rc": rc, "is_exist": state})
            except Exception as exc:
                errors.append({"key": key, "error": str(exc)})
        print(json.dumps({"mode": "cleanup", "errors": errors}), flush=True)
        require(not errors, f"cleanup failed: {errors}")
    finally:
        context.close()
    return 0


def audit_entries(text):
    return [
        {
            "operation": match.group(1),
            "mask": int(match.group(2)),
            "touched": int(match.group(3)),
        }
        for match in AUDIT_RE.finditer(text)
    ]


def phase_text(text, phase):
    begin = f"QOS_PHASE_BEGIN {phase}"
    end = f"QOS_PHASE_END {phase}"
    if begin not in text or end not in text:
        return ""
    return text.split(begin, 1)[1].split(end, 1)[0]


def parse_audit_log(text, require_drain_timing=True):
    entries = audit_entries(text)
    positive_by_direction = {}
    for entry in entries:
        if entry["operation"] == "pauseTransfer" and entry["touched"] > 0:
            mask = entry["mask"]
            positive_by_direction[mask] = max(
                entry["touched"], positive_by_direction.get(mask, 0)
            )
    missing = [name for name, mask in DIRECTION_MASK.items()
               if mask not in positive_by_direction]
    timings = [float(value) for value in TIMING_RE.findall(text)]
    errors = []
    if missing:
        errors.append(f"no positive touched_endpoints for directions: {missing}")

    late = phase_text(text, "watcher_late_endpoint")
    late_positive = []
    late_resumed = []
    if not late:
        errors.append("missing complete watcher_late_endpoint phase")
    else:
        started_marker = "QOS_EVENT late_read_started"
        stall_marker = "QOS_EVENT late_stall_detected"
        resume_marker = "QOS_EVENT late_resume_requested"
        if not all(marker in late for marker in
                   (started_marker, stall_marker, resume_marker)):
            errors.append("late-endpoint phase lacks start/stall/resume markers")
        else:
            before_stall = late.split(started_marker, 1)[1].split(
                stall_marker, 1
            )[0]
            late_positive = [
                entry for entry in audit_entries(before_stall)
                if entry["operation"] == "pauseTransfer"
                and entry["mask"] == DIRECTION_MASK["read"]
                and entry["touched"] > 0
            ]
            if not late_positive:
                errors.append(
                    "late-endpoint replay has no positive READ pause between "
                    "late_read_started and late_stall_detected"
                )
            after_resume = late.split(resume_marker, 1)[1]
            late_resumed = [
                entry for entry in audit_entries(after_resume)
                if entry["operation"] == "resumeTransfer"
                and entry["touched"] > 0
            ]
            if not late_resumed:
                errors.append("late-endpoint phase lacks a positive resume")

    inflight_phase = None
    inflight_timings = []
    pending_phase_found = False
    phase_names = re.findall(
        r"^QOS_PHASE_BEGIN (inflight_read_attempt_\d+)$", text, re.MULTILINE
    )
    for phase in phase_names:
        phase_content = phase_text(text, phase)
        if "QOS_EVENT inflight_pending_after_pause" not in phase_content:
            continue
        if "QOS_EVENT inflight_resume_completed" not in phase_content:
            continue
        pending_phase_found = True
        candidate_timings = [
            float(value) for value in TIMING_RE.findall(phase_content)
        ]
        if any(value > 0 for value in candidate_timings):
            inflight_phase = phase
            inflight_timings = candidate_timings
            break
    if not pending_phase_found:
        errors.append("no in-flight attempt remained pending after pause")
    if require_drain_timing and inflight_phase is None:
        errors.append("no positive T_down_us in the same pending in-flight "
                      "attempt; increase --size-mb and retry")

    watchdog_count = text.count("RDMA pause watchdog fired after")
    if watchdog_count < 1:
        errors.append("watchdog log was not observed")
    summary = {
        "audit_lines": len(entries),
        "positive_touched_endpoints": {
            name: positive_by_direction.get(mask, 0)
            for name, mask in DIRECTION_MASK.items()
        },
        "late_replay_positive_touched": max(
            (entry["touched"] for entry in late_positive), default=0
        ),
        "late_resume_positive_touched": max(
            (entry["touched"] for entry in late_resumed), default=0
        ),
        "inflight_phase": inflight_phase,
        "inflight_t_down_us": inflight_timings,
        "t_down_us": timings,
        "watchdog_count": watchdog_count,
        "zero_hit_warnings": text.count("no existing endpoint matched"),
        "errors": errors,
    }
    if errors:
        raise AssertionError("; ".join(errors))
    return summary


def child_command(args, mode):
    command = [
        sys.executable,
        "-u",
        str(Path(__file__).resolve()),
        "--mode",
        mode,
        "--local-hostname",
        args.local_hostname,
        "--master-server-addr",
        args.master_server_addr,
        "--remote-agent",
        args.remote_agent,
        "--metadata-server",
        args.metadata_server,
        "--protocol",
        args.protocol,
        "--device-name",
        args.device_name,
        "--local-dev",
        args.local_dev,
        "--remote-dev",
        args.remote_dev,
        "--size-mb",
        str(args.size_mb),
        "--key-prefix",
        args.key_prefix,
        "--stall-ms",
        str(args.stall_ms),
        "--operation-timeout",
        str(args.operation_timeout),
        "--watchdog-ms",
        str(args.watchdog_ms),
        "--poll-interval-us",
        str(args.poll_interval_us),
        "--drain-grace-ms",
        str(args.drain_grace_ms),
        "--inflight-attempts",
        str(args.inflight_attempts),
    ]
    if args.preferred_segment:
        command.extend(["--preferred-segment", args.preferred_segment])
    if args.remote_agent_b:
        command.extend(["--remote-agent-b", args.remote_agent_b])
    if args.preferred_segment_b:
        command.extend(["--preferred-segment-b", args.preferred_segment_b])
    if args.allow_same_host:
        command.append("--allow-same-host")
    return command


def run_logged_child(args, mode):
    log_path = Path(args.output_dir) / f"{mode}.log"
    env = os.environ.copy()
    env.update({
        "PYTHONUNBUFFERED": "1",
        "GLOG_logtostderr": "1",
        "MC_LOG_PAUSE_AUDIT": "1",
        "MC_LOG_PAUSE_TIMING": "1",
    })
    # No environment variable is the supported disabled-hot-cache setting.
    env.pop("MC_STORE_LOCAL_HOT_CACHE_SIZE", None)
    started = time.monotonic()
    try:
        with log_path.open("w", encoding="utf-8") as log:
            completed = subprocess.run(
                child_command(args, mode),
                stdout=log,
                stderr=subprocess.STDOUT,
                env=env,
                timeout=args.process_timeout,
                check=False,
            )
        rc = completed.returncode
    except subprocess.TimeoutExpired:
        rc = -1
    text = log_path.read_text(encoding="utf-8", errors="replace")
    tail = text.splitlines()[-60:]
    print(f"\n===== {mode} rc={rc} log={log_path} (last 60 lines) =====")
    print("\n".join(tail))
    require(rc == 0, f"{mode} failed: rc={rc}; full log: {log_path}")
    print(f"===== {mode} passed in {time.monotonic() - started:.3f}s =====",
          flush=True)
    return text, log_path


def run_auto(args):
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    seed_log = output_dir / "seed.log"
    cleanup_needed = False
    worker_error = None
    try:
        try:
            _, seed_log = run_logged_child(args, "seed")
            cleanup_needed = True
        except Exception:
            # A timeout can happen after put_from() but before the success rc.
            # The marker is emitted only after all prefix keys were confirmed
            # absent, so cleanup cannot delete a previous run's objects.
            if seed_log.exists() and "QOS_SEED_PUT_STARTED" in seed_log.read_text(
                encoding="utf-8", errors="replace"
            ):
                cleanup_needed = True
            raise
        worker_text, worker_log = run_logged_child(args, "worker")
        audit = parse_audit_log(
            worker_text,
            require_drain_timing=not args.allow_missing_drain_timing,
        )
        result_lines = [line for line in worker_text.splitlines()
                        if line.startswith("QOS_RESULT ")]
        require(len(result_lines) == 1,
                f"expected one QOS_RESULT line, got {len(result_lines)}")
        worker_results = json.loads(result_lines[0][len("QOS_RESULT "):])
    except Exception as exc:
        worker_error = exc
    finally:
        if cleanup_needed:
            try:
                run_logged_child(args, "cleanup")
            except Exception as cleanup_error:
                if worker_error is None:
                    worker_error = cleanup_error
                else:
                    print(f"[CLEANUP-ERROR] {cleanup_error}", flush=True)
    if worker_error is not None:
        raise worker_error

    result = {
        "status": "pass",
        "config": {
            "local_hostname": args.local_hostname,
            "master_server_addr": args.master_server_addr,
            "remote_agent": args.remote_agent,
            "remote_agent_b": args.remote_agent_b,
            "preferred_segment": args.preferred_segment or args.remote_agent,
            "preferred_segment_b": (
                args.preferred_segment_b or args.remote_agent_b
            ),
            "device_name": args.device_name,
            "local_dev": args.local_dev,
            "remote_dev": args.remote_dev,
            "size_mb": args.size_mb,
            "key_prefix": args.key_prefix,
            "distinct_host_precheck": not args.allow_same_host,
        },
        "worker_results": worker_results,
        "audit": audit,
        "logs": {
            "seed": str(seed_log),
            "worker": str(worker_log),
            "cleanup": str(output_dir / "cleanup.log"),
        },
    }
    result_path = output_dir / "result.json"
    result_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n",
                           encoding="utf-8")
    print("\nPASS: shared-engine Mooncake READ/WRITE/ALL QoS, late-endpoint "
          "replay, watchdog recovery, resume correctness, and in-flight drain")
    print(json.dumps(result["audit"], indent=2, sort_keys=True))
    print(f"result={result_path}")
    return 0


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("auto", "seed", "worker", "cleanup"),
                        default="auto", help=argparse.SUPPRESS)
    parser.add_argument("--local-hostname",
                        default=os.getenv("MOONCAKE_LOCAL_HOSTNAME", "localhost"))
    parser.add_argument("--master-server-addr",
                        default=os.getenv("MOONCAKE_MASTER", "127.0.0.1:50051"))
    parser.add_argument("--remote-agent", required=True,
                        help="remote Store TransferEngine session host:port")
    parser.add_argument("--remote-agent-b",
                        help="optional second Store agent for multi-rule validation")
    parser.add_argument("--preferred-segment-b",
                        help="master segment name for second Store allocation")
    parser.add_argument("--preferred-segment",
                        help="master segment name used for object allocation; "
                             "defaults to remote_agent")
    parser.add_argument("--metadata-server",
                        default=os.getenv("MOONCAKE_TE_META_DATA_SERVER",
                                          "P2PHANDSHAKE"))
    parser.add_argument("--protocol", default="rdma")
    parser.add_argument("--device-name", default=os.getenv("MOONCAKE_DEVICE", ""))
    parser.add_argument("--local-dev", default="cpu:0")
    parser.add_argument("--remote-dev", default="cpu:0")
    parser.add_argument("--size-mb", type=int, default=256)
    parser.add_argument("--key-prefix",
                        default=f"mooncake-rdma-qos-{os.getpid()}-{uuid.uuid4().hex[:8]}")
    parser.add_argument("--stall-ms", type=int, default=500)
    parser.add_argument("--operation-timeout", type=float, default=20.0)
    parser.add_argument("--watchdog-ms", type=int, default=1500)
    parser.add_argument("--poll-interval-us", type=int, default=100)
    parser.add_argument("--drain-grace-ms", type=int, default=100)
    parser.add_argument("--inflight-attempts", type=int, default=5)
    parser.add_argument("--process-timeout", type=float, default=240.0)
    parser.add_argument("--allow-same-host", action="store_true",
                        help="debug only: allow client and Store on the same host")
    parser.add_argument("--allow-missing-drain-timing", action="store_true",
                        help="debug only: accept a run without T_down_us evidence")
    parser.add_argument("--output-dir",
                        default=f"mooncake-rdma-qos-result-{int(time.time())}")
    return parser


def normalized_host(value):
    host = value.strip().lower()
    if host.startswith("[") and "]" in host:
        host = host[1:].split("]", 1)[0]
    elif host.count(":") == 1:
        candidate, port = host.rsplit(":", 1)
        if port.isdigit():
            host = candidate
    if host in ("localhost", "::1"):
        return "127.0.0.1"
    return host


def validate_args(args):
    require(args.size_mb > 0, "--size-mb must be positive")
    require(args.stall_ms > 0, "--stall-ms must be positive")
    require(args.operation_timeout > args.stall_ms / 1000.0,
            "--operation-timeout must exceed --stall-ms")
    require(args.watchdog_ms >= 100, "--watchdog-ms must be at least 100")
    require(args.poll_interval_us >= 10,
            "--poll-interval-us must be at least 10")
    require(args.watchdog_ms > args.stall_ms + 300,
            "--watchdog-ms must exceed --stall-ms by at least 300 ms")
    signal_wait = max(0.1, args.poll_interval_us * 10 / 1_000_000)
    require(args.operation_timeout > args.watchdog_ms / 1000.0 + signal_wait,
            "--operation-timeout must exceed watchdog_ms plus the initial "
            "signal propagation wait")
    require(args.inflight_attempts > 0,
            "--inflight-attempts must be positive")
    require(args.process_timeout > 0, "--process-timeout must be positive")
    if not args.allow_same_host:
        require(normalized_host(args.local_hostname)
                != normalized_host(args.remote_agent),
                "client and remote Store must use distinct hosts; "
                "--allow-same-host is only for local debugging")


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        validate_args(args)
        if args.mode == "auto":
            return run_auto(args)
        if args.mode == "seed":
            return run_seed(args)
        if args.mode == "worker":
            return run_worker(args)
        return run_cleanup(args)
    except Exception:
        print(f"\nFAIL: mode={args.mode}", flush=True)
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
