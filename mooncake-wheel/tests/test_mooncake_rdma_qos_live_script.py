import concurrent.futures
import ctypes
import importlib.util
from pathlib import Path
import threading
from types import SimpleNamespace

import unittest


_CASE = unittest.TestCase()


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "test_mooncake_rdma_qos_live.py"
SPEC = importlib.util.spec_from_file_location("mooncake_rdma_qos_live", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def make_args(*extra):
    return MODULE.build_parser().parse_args(
        [
            "--remote-agent",
            "store.example:12345",
            "--size-mb",
            "1",
            "--key-prefix",
            "unit-test-prefix",
            *extra,
        ]
    )


class FakeContext:
    """Pause-before-I/O model used to exercise the script's direction matrix."""

    def __init__(self):
        self.args = SimpleNamespace(stall_ms=30, operation_timeout=2.0)
        self.payload = MODULE.Payload(MODULE.MIB)
        self.store = {}
        self.condition = threading.Condition()
        self.pause_mask = 0
        self.pause_calls = []

    def pause(self, direction, ratio=1.0):
        mask = 1 if direction is None else MODULE.DIRECTION_MASK[direction]
        with self.condition:
            self.pause_mask = mask
            self.pause_calls.append((direction, ratio))

    def resume(self):
        with self.condition:
            self.pause_mask = 0
            self.condition.notify_all()

    def put(self, key):
        with self.condition:
            while self.pause_mask & MODULE.DIRECTION_MASK["write"]:
                self.condition.wait()
            self.store[key] = self.payload.source_digest
        return 0

    def put_batch(self, keys):
        results = []
        for key in keys:
            results.append(self.put(key))
        return results

    def get(self, key):
        with self.condition:
            while self.pause_mask & MODULE.DIRECTION_MASK["read"]:
                self.condition.wait()
            require = self.store[key] == self.payload.source_digest
            if require:
                ctypes.memmove(
                    MODULE.Payload.ptr(self.payload.destination),
                    MODULE.Payload.ptr(self.payload.source),
                    self.payload.size,
                )
                return self.payload.size
            raise AssertionError(f"missing or corrupt fake key: {key}")


def test_payload_is_deterministic_and_detects_progress():
    payload = MODULE.Payload(MODULE.MIB + 17)
    assert not payload.has_remote_data_progress()
    offset = next(
        offset
        for offset in payload.sample_offsets
        if payload.pattern[offset % MODULE.PATTERN_SIZE] != 0
    )
    payload.destination[offset] = payload.pattern[offset % MODULE.PATTERN_SIZE]
    assert payload.has_remote_data_progress()
    payload.verify_destination = MODULE.Payload.verify_destination.__get__(payload)
    with _CASE.assertRaisesRegex(AssertionError, "payload mismatch"):
        payload.verify_destination("unit test")
    payload.clear_destination()
    ctypes.memmove(
        payload.ptr(payload.destination),
        payload.ptr(payload.source),
        payload.size,
    )
    payload.verify_destination("unit test")


def test_direction_matrix_runs_real_script_functions():
    context = FakeContext()
    prefix = "directions"
    context.store[f"{prefix}/seed"] = context.payload.source_digest
    context.store[f"{prefix}/write-warmup"] = context.payload.source_digest
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        default = MODULE.test_default_direction_is_read(context, pool, prefix)
        read = MODULE.test_read_direction(context, pool, prefix)
        write = MODULE.test_write_direction(context, pool, prefix)
        all_directions = MODULE.test_all_directions(context, pool, prefix)
    assert default["default_direction"] == "read"
    assert read["ratio"] == 0.5
    assert write["batch_size"] == MODULE.WRITE_BATCH_SIZE
    assert all_directions["paused"] == "read+write"
    # The cleanup manifest also covers separate watcher/multi-target phases.
    expected = {
        f"{prefix}/seed", f"{prefix}/write-warmup",
        f"{prefix}/default-read-write", f"{prefix}/read-write",
        f"{prefix}/all-write",
        *(f"{prefix}/write-batch-{i}" for i in range(MODULE.WRITE_BATCH_SIZE)),
    }
    assert set(context.store) == expected
    assert expected <= set(MODULE.test_keys(prefix))
    assert (None, 1.0) in context.pause_calls
    assert ("read", 0.5) in context.pause_calls


def test_pause_scope_resumes_and_drains_after_test_failure():
    context = FakeContext()
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        with _CASE.assertRaisesRegex(RuntimeError, "injected"):
            with MODULE.PauseScope(context, pool, "read") as scope:
                scope.submit(context.get, "unused")
                raise RuntimeError("injected")
    assert context.pause_mask == 0


def synthetic_audit_log():
    return """
QOS_PHASE_BEGIN watcher_late_endpoint
W1212 pauseTransfer: no existing endpoint matched for local_dev=cpu:0
QOS_EVENT late_read_started
I1212 pauseTransfer: local_dev=cpu:0 direction_mask=1 ratio=1 touched_endpoints=2
QOS_EVENT late_stall_detected completed=0
QOS_EVENT late_resume_requested
I1212 resumeTransfer: local_dev=cpu:0 direction_mask=1 ratio=0 touched_endpoints=2
QOS_PHASE_END watcher_late_endpoint
I1212 pauseTransfer: local_dev=cpu:0 direction_mask=2 ratio=1 touched_endpoints=1
I1212 pauseTransfer: local_dev=cpu:0 direction_mask=3 ratio=1 touched_endpoints=4
QOS_PHASE_BEGIN inflight_read_attempt_1
QOS_EVENT inflight_pending_after_pause
I1212 [PAUSE-TIMING] ep=peer@nic set_ns=1 drained_ns=2 T_down_us=12.5
QOS_EVENT inflight_resume_completed
QOS_PHASE_END inflight_read_attempt_1 outcome=intercepted
E1212 RDMA pause watchdog fired after 1500 ms; resuming targets
"""


def test_audit_parser_requires_positive_hits_watchdog_and_drain():
    summary = MODULE.parse_audit_log(synthetic_audit_log())
    assert summary["positive_touched_endpoints"] == {
        "read": 2,
        "write": 1,
        "all": 4,
    }
    assert summary["t_down_us"] == [12.5]
    assert summary["watchdog_count"] == 1
    assert summary["zero_hit_warnings"] == 1

    with _CASE.assertRaisesRegex(AssertionError, "write"):
        MODULE.parse_audit_log(
            synthetic_audit_log().replace("direction_mask=2", "direction_mask=0")
        )
    with _CASE.assertRaisesRegex(AssertionError, "T_down_us"):
        MODULE.parse_audit_log(synthetic_audit_log().replace("T_down_us=12.5", ""))
    assert MODULE.parse_audit_log(
        synthetic_audit_log().replace("T_down_us=12.5", ""),
        require_drain_timing=False,
    )["watchdog_count"] == 1


def test_audit_evidence_must_belong_to_the_target_phase():
    late_pause = (
        "I1212 pauseTransfer: local_dev=cpu:0 direction_mask=1 "
        "ratio=1 touched_endpoints=2"
    )
    moved_before_start = synthetic_audit_log().replace(
        f"QOS_EVENT late_read_started\n{late_pause}",
        f"{late_pause}\nQOS_EVENT late_read_started",
    )
    with _CASE.assertRaisesRegex(AssertionError, "late-endpoint replay"):
        MODULE.parse_audit_log(moved_before_start)

    no_pending = synthetic_audit_log().replace(
        "QOS_EVENT inflight_pending_after_pause",
        "QOS_EVENT inflight_completed_before_pause",
    )
    with _CASE.assertRaisesRegex(AssertionError, "remained pending"):
        MODULE.parse_audit_log(no_pending)

    unrelated_timing = synthetic_audit_log().replace(
        "I1212 [PAUSE-TIMING] ep=peer@nic set_ns=1 drained_ns=2 T_down_us=12.5\n",
        "",
    ) + "\nI1212 [PAUSE-TIMING] ep=other T_down_us=99\n"
    with _CASE.assertRaisesRegex(AssertionError, "same pending in-flight"):
        MODULE.parse_audit_log(unrelated_timing)


def test_cross_host_and_watchdog_timeout_prechecks():
    same_host = make_args(
        "--local-hostname",
        "127.0.0.1",
        "--remote-agent",
        "127.0.0.1:12345",
    )
    with _CASE.assertRaisesRegex(AssertionError, "distinct hosts"):
        MODULE.validate_args(same_host)
    same_host.allow_same_host = True
    MODULE.validate_args(same_host)

    short_timeout = make_args("--operation-timeout", "1.0")
    with _CASE.assertRaisesRegex(AssertionError, "operation-timeout"):
        MODULE.validate_args(short_timeout)


def test_child_command_round_trip_preserves_live_configuration():
    args = make_args(
        "--device-name",
        "mlx5_1",
        "--size-mb",
        "32",
        "--preferred-segment",
        "store-segment:12345",
    )
    command = MODULE.child_command(args, "worker")
    child_args = MODULE.build_parser().parse_args(command[3:])
    assert child_args.mode == "worker"
    assert child_args.remote_agent == args.remote_agent
    assert child_args.preferred_segment == "store-segment:12345"
    assert child_args.device_name == "mlx5_1"
    assert child_args.size_mb == 32
    assert child_args.key_prefix == args.key_prefix
    assert child_args.local_dev == args.local_dev
    assert child_args.remote_dev == args.remote_dev


def test_watchdog_must_leave_room_for_the_pending_assertion():
    args = make_args("--stall-ms", "1200", "--watchdog-ms", "1500")
    with _CASE.assertRaisesRegex(AssertionError, "watchdog-ms"):
        MODULE.validate_args(args)


def test_cleanup_keys_are_unique_and_scoped():
    keys = MODULE.test_keys("scoped-prefix")
    assert len(keys) == len(set(keys))
    assert all(key.startswith("scoped-prefix/") for key in keys)
    for suffix in ("write-warmup", "watcher-all-write", "seed-b",
                   "multi-a-write", "multi-b-write"):
        assert f"scoped-prefix/{suffix}" in keys


def load_tests(loader, tests, pattern):
    """Allow dependency-free execution through python -m unittest."""
    suite = unittest.TestSuite()
    for name, value in sorted(globals().items()):
        if name.startswith("test_") and callable(value):
            suite.addTest(unittest.FunctionTestCase(value, description=name))
    return suite


if __name__ == "__main__":
    unittest.main(verbosity=2)
