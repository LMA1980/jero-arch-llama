# Main CI Incident Report — `LMA1980/jero-arch-llama` (`2026-12-19`)

- **Date**: 2026-12-19
- **Repository**: `LMA1980/jero-arch-llama`
- **Commit on `main`**: `0e1507c17c28ec77e355bb2a4ed17c1d1e226383` (PR `#60`)
- **Failed Job / Stage**: `job-1797678906-0e1507c1` / `bench-run` on `worker-riscv64`
- **Tracking Issue**: `#61`

## 1. Summary

Following the merge of PR `#60` to `main`, the post-merge `bench-run` stage (`cargo bench`) failed to spawn on `worker-riscv64` with:

```text
Failed to spawn tool process 'cargo-bench' (["cargo", "bench"]): Invalid argument (os error 22)
```

All pre-merge hygiene, lint, security audit, coverage, and Miri stages passed.

## 2. Root Cause

The `k3_hardware_bench` sandbox profile in `.actionrunner/security.yml` and `.muci/security.yml` configured:

```yaml
cpu_affinity_mask: 0xFFFF
require_set_ai_thread: false
```

On the SpacemiT K3 heterogeneous (`spacemit-hmp`) kernel, Cluster 0 (`X100`, cores `0–7`, mask `0x00FF`) and Cluster 1 (`A100`, cores `8–15`, mask `0xFF00`) are distinct scheduling domains:

- Unregistered threads cannot include Cluster 1 (`0xFF00`) in `sched_setaffinity`; passing `0xFFFF` fails immediately with `EINVAL` (`os error 22`).
- Threads registered via `/proc/set_ai_thread` (`PF_AI_THREAD`) are bound exclusively to Cluster 1 (`0xFF00`), so `sched_setaffinity(0, 0xFFFF)` also fails with `EINVAL`.

Because `KernelSandbox` applies `sched_setaffinity` in `pre_exec` using the profile's `cpu_affinity_mask` before `execve`, spawning `cargo bench` under `k3_hardware_bench` deterministically failed with `Invalid argument (os error 22)` on `worker-riscv64`.

## 3. How the Regression Reached `main`

In `.actionrunner/ActionRunner.yml` and `.muci/mu-ci.yml`, `bench-run` is wired only under `on_action.merge`, not `on_action.pull_request` or `on_action.push`. As a result, pre-merge PR checks (`#60`) did not exercise `k3_hardware_bench` on `worker-riscv64`, allowing the invalid `0xFFFF` affinity mask in `security.yml` to remain undetected until a post-merge `merge` event executed on `worker-riscv64`.

## 4. Remediation & Preventive Measures

1. **Immediate Fix**: Updated `k3_hardware_bench.cpu_affinity_mask` from `0xFFFF` to `0x00FF` (Cluster 0 `X100`, cores `0–7`) in both `.actionrunner/security.yml` and `.muci/security.yml`, keeping `require_set_ai_thread: false` so the parent `cargo bench` process starts cleanly on Cluster 0 while child worker threads can conditionally register `/proc/set_ai_thread` for Cluster 1 (`0xFF00`).
1. **Preventive Controls**:
   - Keep `.actionrunner/security.yml` and `.muci/security.yml` synchronized whenever modifying sandbox profiles.
   - Ensure SpacemiT K3 parent-process profiles always target a single cluster domain (`0x00FF` for `X100`, or `0xFF00` with `require_set_ai_thread: true` for `A100`), never the combined `0xFFFF` mask.
