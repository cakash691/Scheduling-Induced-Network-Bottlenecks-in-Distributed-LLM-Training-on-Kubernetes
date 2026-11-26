# Scheduling-Induced Network Bottlenecks in Distributed LLM Training on Kubernetes

Graduate Systems (CSE638), IIIT-Delhi · Individual project by Akash Chakraborty

Data-parallel training synchronizes gradients over the network on every step, but the default Kubernetes scheduler places pods without knowing about that traffic. This project measures how much it matters where a job's pods land, all on one node or spread one per node, as the delay between nodes grows.

LLM-scale training motivates the question; the workload itself is small (see [Limitations](#limitations)).

## What it does

- **Workload** (`G23_electra_train.py`): an ELECTRA-style pair of networks, a generator and a discriminator (12.6M parameters in total), each wrapped in PyTorch DDP with the `gloo` backend on CPU. Every step synchronizes 50.4 MB of fp32 gradients. Each run trains for 50 steps on synthetic data.
- **Cluster**: [kind](https://kind.sigs.k8s.io/) with 1 control-plane and 4 worker nodes, all Docker containers on one Mac.
- **Placement**: required `podAffinity` (all pods on one node) or `podAntiAffinity` (one pod per node) on `kubernetes.io/hostname`.
- **Network delay**: `tc netem` on each worker's `eth0`, so only traffic leaving a node is delayed: 0, 1, 5, 10 and 25 ms one way (a round trip gains twice that). Traffic between pods on the same node never reaches `eth0`.
- **Sweep**: 2 and 4 pods × 5 delays × 2 placements × 5 runs = 100 runs. Rank 0 records each step's forward, backward and optimizer time, CPU use (`/proc/stat`) and bytes sent (`/proc/net/dev`), and prints them as CSV to its log, which the sweep script saves.

## Results

From a re-run in November 2026 (environment under [Running it](#running-it)). Time for 50 training steps, mean ± standard deviation of 5 runs:

| One-way delay | 2 pods, co-located | 2 pods, spread | Spread ÷ co-located | 4 pods, co-located | 4 pods, spread | Spread ÷ co-located |
|---:|---:|---:|---:|---:|---:|---:|
| 0 ms  | 10.7 ± 0.5 s | 12.2 ± 0.3 s | 1.14× | 24.2 ± 0.3 s | 24.8 ± 0.2 s  | 1.03× |
| 1 ms  | 10.5 ± 0.4 s | 13.1 ± 0.3 s | 1.25× | 24.2 ± 0.2 s | 25.8 ± 0.3 s  | 1.06× |
| 5 ms  | 10.3 ± 0.2 s | 19.6 ± 0.1 s | 1.90× | 23.3 ± 0.4 s | 36.4 ± 0.2 s  | 1.56× |
| 10 ms | 10.4 ± 0.1 s | 29.5 ± 0.3 s | 2.84× | 24.3 ± 0.2 s | 52.9 ± 0.2 s  | 2.18× |
| 25 ms | 10.6 ± 0.5 s | 60.6 ± 0.3 s | 5.69× | 23.9 ± 0.3 s | 100.1 ± 0.3 s | 4.19× |

![Time for 50 steps against injected delay](G23_sweep_plot.png)
![Time per phase in each condition](G23_phase_plot.png)

**What the data shows**

1. **Co-located pods don't notice the delay.** They take 10.3–10.7 s (2 pods) and 23.3–24.3 s (4 pods) at every delay, because their traffic never leaves the node.
2. **Spread pods slow down linearly with the delay** (R² ≥ 0.997). Each millisecond of one-way delay adds about 39 ms to every training step with 2 pods, and 61 ms with 4.
3. **The added time is in the backward pass**, where DDP all-reduces gradients: 98–101% of it at 5–25 ms, while forward and optimizer time change by at most 0.5 s. Backward also includes gradient computation, and the all-reduce wasn't timed on its own, so this attribution is an inference.
4. **The bytes stay the same; the CPUs wait.** Rank 0 sends 2.52 GB (2 pods) or 3.79 GB (4 pods) per run at every delay, within 0.2% of the ring all-reduce estimate. VM-wide CPU use falls from 87% to 21% (2 pods) and from 90% to 26% (4 pods) between 0 and 25 ms.
5. **The cost follows bytes, not ring steps.** 4 pods pay 1.56× as much per millisecond as 2 pods: close to the 1.5× growth in bytes per rank, far from the 3× growth in ring all-reduce steps.

**Earlier run (April 2026).** Same setup with older software (Kubernetes 1.35, Docker 29.2; the PyTorch version wasn't recorded). The cost per millisecond (40 and 61 ms per step), the bytes and the backward-pass share matched November. The co-located runs were slower (16–17 s and 36–37 s), so the same delay cost gave smaller ratios: 3.96× and 3.01× at 25 ms. At 0 ms the two runs disagree (spread was 8–12% faster in April and 3–14% slower in November), so I draw no conclusion there.

## Limitations

- **One machine.** All five nodes share one Docker VM (8 CPUs, 7.7 GiB). Absolute times won't match a real cluster; the trends are the result.
- **Emulated network.** Fixed delay only: no jitter, loss or bandwidth limit. 1 ms one way is roughly the distance between cloud zones; 25 ms is a stress test.
- **Forced placement.** Both placements come from required affinity rules; the default scheduler's own choices weren't measured.
- **Small, CPU-only workload.** 12.6M parameters on synthetic data with `gloo` on CPUs: no GPUs or NCCL, and nowhere near LLM scale.
- **VM-wide CPU.** `/proc/stat` isn't per-container, so CPU use covers the whole VM, not one pod.

## Running it

Tested on macOS 26.6 (Apple silicon), Docker 29.9.3 (Docker Desktop VM with 8 CPUs and 7.7 GiB), kind v0.33.0 (Kubernetes 1.37) and PyTorch 2.14.1 (CPU, pinned in `G23_Dockerfile`). The analysis scripts need Python 3 with `numpy` and `matplotlib`; the Makefile calls `python`.

```bash
# Cluster: the name must be llm-cluster (the scripts use it)
kind create cluster --config kind-config.yaml --name llm-cluster
kubectl get nodes                                  # 1 control-plane + 4 workers, all Ready

# Build the image and load it into kind
make -f G23_Makefile build

# Smoke test: one 2-pod run, about 20 s
make -f G23_Makefile run-affinity

# Full sweeps: about 30 and 45 minutes; each clears the delay when it ends
make -f G23_Makefile sweep          # 2 pods -> results_<delay>ms/
make -f G23_Makefile sweep-w4       # 4 pods -> results_w4_<delay>ms/

# Summary table and the two figures
make -f G23_Makefile sweep-summary sweep-plot phase-plot

# Clean up
make -f G23_Makefile netem-clear
kind delete cluster --name llm-cluster
```

To set a delay by hand, run `make -f G23_Makefile netem-apply DELAY_MS=10`, check it with `netem-status` and remove it with `netem-clear`. For a shorter sweep: `LATENCIES="0 5 25" NUM_TRIALS=3 ./G23_sweep_run.sh`.

Each run's CSV has one row per step: step, loss, step/forward/backward/optimizer time, cumulative time, CPU %, and rank 0's received and sent bytes.

### Troubleshooting

| Symptom | Fix |
|---|---|
| `Cannot connect to the Docker daemon` | Start Docker Desktop and wait until it's running |
| Pods stuck in `ErrImageNeverPull` | The image isn't in the cluster: `make -f G23_Makefile build` |
| 4-pod spread pods stay `Pending` | Needs 4 schedulable workers: check `kubectl get nodes` |
| Runs much slower than expected | A delay is still applied: `netem-status`, then `netem-clear` |
| A sweep was interrupted | `make -f G23_Makefile clean && make -f G23_Makefile netem-clear`, then rerun it |

## Files

| File | Purpose |
|---|---|
| `G23_electra_train.py` | DDP workload and per-step measurements |
| `G23_Dockerfile` | `python:3.10-slim` with CPU PyTorch 2.14.1 and NumPy |
| `kind-config.yaml` | 1 control-plane + 4 workers |
| `G23_k8s_affinity.yaml`, `G23_k8s_antiaffinity.yaml` | 2-pod jobs: rendezvous Service, rank 0 and one more rank |
| `G23_k8s_affinity_w4.yaml`, `G23_k8s_antiaffinity_w4.yaml` | 4-pod jobs |
| `G23_netem_apply.sh`, `G23_netem_clear.sh`, `G23_netem_status.sh` | Add, remove and show the delay on every worker |
| `G23_sweep_run.sh`, `G23_sweep_run_w4.sh` | Full sweeps for 2 and 4 pods |
| `G23_sweep_summary.py` | Averages every `results*/` folder into `G23_sweep_summary.csv` |
| `G23_sweep_plot.py`, `G23_phase_plot.py` | The two figures above |
| `G23_plot.py` | Charts for one results folder: `make -f G23_Makefile plot-folder FOLDER=results_w4_25ms` |
| `G23_Makefile` | Build, run, sweep, analysis, delay and cleanup targets |

## References

1. K. Clark, M.-T. Luong, Q. V. Le, C. D. Manning. *ELECTRA: Pre-training Text Encoders as Discriminators Rather Than Generators.* ICLR 2020.
2. S. Li, Y. Zhao, R. Varma, et al. *PyTorch Distributed: Experiences on Accelerating Data Parallel Training.* PVLDB 13(12), 2020.
