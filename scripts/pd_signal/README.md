# D→P RDMA WRITE signal for PD transfers

This isolated two-host prototype uses a dedicated RC QP and a single aligned, registered 8-byte CPU word in each process. One ordered writer publishes increasing generation numbers with a low PAUSE bit. The control address is never used for KV data. Run only on a trusted pair with exclusive access to the selected GPU and test port. The TCP exchange of connection descriptors is for a private test network and does not implement authentication.

## Implementation

- `wire.cpp` configures verbs, transmits inline signaled writes, polls the inbox and records raw times. `publish(epoch, pause)` is a sender primitive. Use a fresh, strictly increasing epoch for **every** transition, including RESUME. It waits for local control completion. The timed experiment sends the same encoded words directly with `ring`. READY, drain ACK and snapshot ACK are measurement traffic.
- `pd_gate.hpp` admits only a bound HBM source, destination range, segment and WRITE. Binding is by first matching warm-up transfer. There is one active data session per process. Configure while idle. One 5-second watchdog releases a stuck remote epoch and marks the sample invalid. Use a fresh MR on reconnect. The word requires DMA-coherent memory and indivisible aligned 64-bit reads on the platform.
- `build.py` checks the two upstream source hashes, inserts hooks into private copies of Mooncake `rdma_endpoint.cpp` and `worker_pool.cpp` and relinks a separate Python extension. The existing local pause check is retained. The independent WRITE gate clips a batch to available credits, rechecks at post, leaves a deferred suffix in order, rolls back unposted credits and returns credits when polling CQEs. A transport error invalidates the run. The benchmark does not support resetting the transport mid-transfer.
- The new path never calls Python Credit to send data. The original Python Credit classes serve as a single-peer RTT baseline. Reference timing and log counters are part of this experimental build. No other Mooncake library or inference launcher is modified.

## Reproduce

Use Mooncake 083dd63 with a Linux CUDA/verbs build matching the recorded base. Both hosts need `BASEP/mooncake/engine.so` and the P host needs its original CMake build tree with compile_commands.json and engine.dir/link.txt. This checkout's experiment uses `BASEP=/vllm-workspace/qos-results/p1-1216a`. Both hosts use the Python venv at `/vllm-workspace/.sglang_venv`. The original build is never overwritten.

Copy this directory to a new private folder on each host. Include `pd_credit_control.py` and `pd_credit_gate.py` from `sglang-all/python/sglang/srt/disaggregation` at 069c1c4 in that folder. Use identical filenames and flags. Confirm the selected H20 GPU is reserved and idle, bond/GID and CPU affinity are correct, and the bootstrap port is available. Replace lab-specific IPs, GPUID, path and affinity as needed.

```bash
export BASEP=/vllm-workspace/qos-results/p1-1216a
python3 -B build.py p  # on Prefill only
python3 -B build.py d  # on Decode only
```

Start D first, then P after READY in the D log. Choose a fresh label for each run. Execution is bounded by timeout, each side writes its own log, and all measurement records go to P. The P JSONL includes the paired D timestamps.

```bash
GPU=3 bash run.sh d main3 --pairs 2000 --blocks 5 --per-block 20
GPU=3 bash run.sh p main3 --pairs 2000 --blocks 5 --per-block 20
# On P, after both logs show PASS:
xz -k main3-p.jsonl
python3 -B analyze.py main3-p.jsonl.xz
python3 -B plot.py main3
```

The plotting script needs matplotlib and a CJK font. The analysis itself uses only the standard library. Verify the expected number of rows, missed windows and per-depth counts before quoting results. A completed signal benchmark with `--blocks 0` measures idle control only.

## Data fields

Timestamps are CLOCK_MONOTONIC_RAW ns. Control RTTs are measured at D. Each control trial is a revoke / grant pair for Python Credit, one TCP echo, or one bidirectional RC write echo. Do not interpret RTT/2 as a hardware timestamp.

The first JSONL record holds `rtt_ns`. Remaining records hold one transfer each. `cal_d` contains 16 local send / echo-received pairs. `cal_p` contains 16 local observed / echo-start pairs. `d` holds PAUSE start, control CQ polled, drain ACK observed, and RESUME start. `p` holds:

| Index | Meaning |
|---|---|
| 0–2 | first data post, completions at trigger, READY send time |
| 3–5 | observer saw pause, outstanding at that observation, drain ACK send time |
| 6–8 | first pause in posting path, last post and last CQ poll before resume |
| 9–12 | accepted, completed and outstanding counts while paused, observer saw resume |
| 13–16 | total accepted, total completed, peak reserved, first resumed post |
| 17–19 | posts observed after gate detection while paused, errors, watchdog releases |

`analyze.py` computes clock bounds, validates the pending and quiet intervals and reports issued-to-last-CQE estimates alongside a D-only confirmation time. The latter includes the return ACK. No inference service, multi-rank fan-out, CUDA marker triggering or EP scheduling is included.
