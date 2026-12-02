<div align="center">

# Parallel World-Model Planning

**How much does parallel trajectory evaluation accelerate a planner?**

CSCI 596 · Scientific Computing and Visualization · Parallel planning & experiments

[Visualization](#serial-vs-parallel) · [Framework](#parallel-design) · [Measured results](#measured-results) · [Reproduce](#reproduce)

</div>

This project studies **parallel candidate evaluation in model-predictive planning**. A cross-entropy method (CEM) planner samples action sequences, predicts their costs, refines the sampling distribution, and executes the first action of the best sequence. Candidate trajectories within a round are independent: they can be evaluated one at a time or together.

The implementation compares serial and parallel rollout evaluation, with batch-scaling experiments and closed-loop navigation. Adaptive stopping remains an optional way to reduce sequential optimization rounds; **parallel efficiency and end-to-end latency are the central questions**.

> **Scope:** all measurements use the supplied **LatentNav-2D analytic navigation model**, which observes 2D positions directly. No learned visual world model, pretrained network, or robot was evaluated. Hardware and measurement conditions are documented with the results.

## Serial vs parallel

![The same candidate trajectories evaluated one at a time on the left and together on the right](assets/serial-parallel.gif)

[View a still frame](assets/serial-parallel-preview.png)

**Same futures, different execution order.** The left panel evaluates one candidate at a time; the right advances all eight candidates together. Each trajectory still unfolds step by step. The paths come from the recorded first CEM round in the cluttered scene; the progress bars show how many of their rollout steps have been evaluated. This is an illustrative schedule, not a measured speedup or a hardware recording. Real latency includes transfers, synchronization, and the rest of the planner.

### Planning in action

![Recorded serial and parallel planners navigating the cluttered scene](assets/parallel-planning.gif)

The native CPU and CUDA runs replay at the **same control step**, showing candidate futures in teal, the selected plan in gold, and the executed path in white. Both use the recorded adaptive-policy episode in the cluttered scene. Matching playback speed helps compare behavior; it does not imply equal runtime. Source trajectories: [serial](results/parallel/planning-cpu/trajectories.json) and [parallel](results/parallel/planning-cuda/trajectories.json).

## Parallel design

![Compact two-row planning framework: observe, sample, parallel rollouts, refine, check, and act](assets/parallel-framework.png)

- **Parallel axis:** one CUDA thread per candidate trajectory; 128 threads per block, with a bounds check for partial blocks.
- **Sequential axes:** the prediction horizon inside each trajectory, CEM refinement rounds, and closed-loop control actions.
- **Shared objective:** CPU and CUDA call the same float32 scoring function, including swept segment–circle collision detection, goal distance, and action penalties. Compilation disables fused multiply-add contraction and does not enable fast math.
- **Data flow:** a persistent native worker receives state, goal, obstacles, and a candidate-major action array. GPU buffers grow on demand and are reused. Each score call uploads inputs and synchronously returns all costs.
- **Remaining CPU work:** candidate generation, elite sorting, distribution updates, stopping checks, and IPC. This implementation does not claim to run the entire planner on GPU.

For population `N`, horizon `H`, and `K` obstacles, rollout work is `O(N × H × K)` for nonempty obstacle sets (`O(N × H)` without obstacles). The action buffer contains `2 × N × H` float32 values. A CUDA thread processes its own `H` steps in order. The existing candidate-major layout is simple but produces strided accesses across neighboring threads; a time-major layout is a useful next optimization.

The scoring contract remains:

```js
await model.score(state, flatActions, population, horizon, scene);
// Returns one finite cost per candidate.
```

`AnalyticWorldModel` runs directly in JavaScript. `NativeWorldModel('cpu')` and `NativeWorldModel('cuda')` use the native worker. The original browser WebGPU implementation is retained as an experimental backend and was not used for these measurements.

## Measured results

### Batch scaling

Measured on **2026-12-02**, with an AMD EPYC 9654 host, NVIDIA H200, CUDA toolkit 12.8, driver 570.195.03, and Node.js 22.22.1. Physical GPU 7 was selected using `CUDA_VISIBLE_DEVICES=7`. GPU utilization was approximately 95–100% from concurrent workloads around the experiment; exact before/after snapshots are in the manifest.

The experiment sweeps **4 populations × 2 horizons × 3 seeds** in the cluttered scene. Each shape/seed has 3 unrecorded warm-up calls per backend and 9 measured calls per backend, with CPU/GPU order alternating across repeats: **432 timed calls total**. Each shape uses the median of 27 samples per backend. Actions are generated once per seed and reused for timing.

Three timing boundaries are recorded:

1. **Compute:** a monotonic host clock for the serial CPU loop; CUDA events around the GPU kernel. Event timing can still be affected by shared-GPU scheduling.
2. **Native service:** compute plus synchronous host/device transfers for CUDA; excludes capacity growth and worker-side request decoding.
3. **Full scoring call:** JavaScript wall time including validation, packing, IPC, native processing, transfers, and cost decoding. This is not a complete CEM planning call.

| Candidates | Horizon | CPU compute | CUDA compute | CPU full call | CUDA full call | Full-call speedup |
|---:|---:|---:|---:|---:|---:|---:|
| 192 | 12 | 0.150 ms | 0.013 ms | 0.453 ms | 4.158 ms | 0.11× |
| 1,024 | 12 | 0.796 ms | 1.467 ms | 1.523 ms | 2.438 ms | 0.62× |
| 8,192 | 12 | 6.927 ms | 1.775 ms | 10.730 ms | 5.757 ms | 1.86× |
| 65,536 | 12 | 21.620 ms | 3.187 ms | 35.876 ms | 18.247 ms | 1.97× |
| 192 | 48 | 0.596 ms | 3.592 ms | 0.834 ms | 3.877 ms | 0.22× |
| 1,024 | 48 | 1.254 ms | 3.760 ms | 2.226 ms | 4.738 ms | 0.47× |
| 8,192 | 48 | 10.175 ms | 2.348 ms | 17.074 ms | 9.302 ms | 1.84× |
| 65,536 | 48 | 91.482 ms | 1.802 ms | 149.056 ms | 59.881 ms | 2.49× |

Speedup is the CPU median divided by the CUDA median; values below 1 mean CUDA was slower. The baseline is one native CPU thread, not an optimized multicore implementation. The nonmonotonic GPU timings reflect an uncontrolled shared device and should not be interpreted as a clean hardware scaling curve.

![Measured CPU and CUDA rollout scaling](assets/parallel-scaling.png)

At 65,536 candidates and horizon 48, the observed **compute speedup is 50.77×**, **transfer-inclusive native-service speedup is 28.50×**, and **full scoring-call speedup is 2.49×**. This gap shows why a fast kernel alone is insufficient. At 192 candidates, launch, transfer, scheduling, and bridge overhead outweigh the benefit.

**Correctness:** all candidate costs in the scaling sweep matched exactly between the native CPU and CUDA implementations in this run (maximum absolute difference: 0). The runner checks absolute/relative tolerances and aborts on a mismatch. Separate tests compare both native backends to the original JavaScript scorer, exercise partial blocks and multiple horizons, and check a swept collision case. Exact agreement on these inputs is not a guarantee for every floating-point boundary case.

Raw data: [samples](results/parallel/samples.json), [summary](results/parallel/summary.json), [configuration](configs/parallel.json), [hardware and source hashes](results/parallel/manifest.json).

### Complete planning calls

A separate smoke experiment uses **3 scenes × 3 paired seeds × 5 policies × 3 backends = 135 episodes**. Each backend ran 45 episodes and succeeded in all 45. The small sample and easy scenes verify integration; they do not establish a general success-rate advantage. The following values include sampling, all CEM rounds, scoring, selection, and stopping checks.

| Policy | Candidates / round | Mean rounds | JavaScript CPU | Native CPU bridge | CUDA bridge |
|---|---:|---:|---:|---:|---:|
| Fixed-small | 96 | 3.00 | 0.566 ms | 0.687 ms | 13.365 ms |
| Fixed-large | 192 | 8.00 | 2.196 ms | 2.980 ms | 36.740 ms |
| Adaptive | 192 | 4.66 | 1.432 ms | 2.009 ms | 19.987 ms |
| Action-only stopping | 192 | 4.14 | 1.269 ms | 1.714 ms | 18.525 ms |
| Gain-only stopping | 192 | 4.35 | 1.334 ms | 1.791 ms | 19.469 ms |

These are **mean complete planning-call latencies**, unlike the median scoring-call timings above. Backend runs were separate; method order rotates within each run. Host and GPU load were not controlled, so ratios are descriptive.

The GPU version is **slower for the current small planning populations**. Adaptive stopping reduces the mean number of CUDA rounds from 8 to 4.66, but does not remove transfer or IPC overhead. Fixed-small remains the cheapest successful policy on these easy tasks. Moving sampling and elite updates onto the device, batching independent environments, or using a more expensive learned dynamics model are plausible next experiments, not demonstrated improvements.

Each backend directory contains episode outcomes, every planning call, captured trajectories, summaries, and a manifest: [JavaScript](results/parallel/planning-js/), [native CPU](results/parallel/planning-cpu/), [CUDA](results/parallel/planning-cuda/).

## Reproduce

Requirements: Linux on a little-endian host, Node.js 18+, a C++17-capable CUDA toolkit (`nvcc`), and an NVIDIA GPU compatible with the selected architecture. The default build includes `compute_80` PTX for Ampere or newer GPUs. No npm packages are needed for the planner or experiments.

```bash
git clone https://github.com/RayJiazy/adaptive-wm-planning.git
cd adaptive-wm-planning

# Build the persistent CPU/CUDA worker.
npm run build:cuda
# Optional architecture override, e.g. for H200:
# CUDA_ARCH=sm_90 npm run build:cuda

# Original CPU tests plus worker failure handling; hardware checks are opt-in.
npm test
CUDA_VISIBLE_DEVICES=0 npm run test:cuda

# Batch-scaling experiment; use a new output directory to preserve included data.
CUDA_VISIBLE_DEVICES=0 node tools/benchmark_parallel.mjs --out results/quick-scaling

# Same small closed-loop experiment on all three backends.
node tools/run_benchmark.mjs --backend js --episodes 3 --out results/quick-js
node tools/run_benchmark.mjs --backend cpu --episodes 3 --out results/quick-cpu
CUDA_VISIBLE_DEVICES=0 node tools/run_benchmark.mjs --backend cuda --episodes 3 --out results/quick-cuda

# Plot the checked-in scaling measurements.
python3 -m pip install -r requirements.txt
python3 tools/plot_parallel.py
# Rebuild the framework and both trajectory animations from the recorded runs.
python3 tools/render_planning_visuals.py
# Or plot a fresh run:
# python3 tools/plot_parallel.py --results results/quick-scaling --out assets/quick-scaling
```

Select an available GPU on your machine. To reproduce the recorded device selection on the original host, use `CUDA_VISIBLE_DEVICES=7`. A missing executable or CUDA failure is reported as an error; there is no silent CPU fallback. `--backend js` works without a CUDA installation.

`npm run benchmark` writes the scaling run to `results/parallel`. `npm run benchmark:planning` retains the original JavaScript CPU experiment defaults. Manifests record source SHA-256 hashes, seeds, hardware, and timing settings. Fixed inputs are reproducible; timings on a shared machine will vary.

## Repository guide

| Path | Purpose |
|---|---|
| `native/rollout.cu` | Shared CPU/CUDA objective, CUDA kernel, persistent binary worker |
| `src/native.js` | Scoring adapter, worker lifecycle, validation and timing metadata |
| `src/planner.js` | CEM, warm starts, fixed budgets and adaptive stopping |
| `src/world.js` | JavaScript reference model and closed-loop simulator |
| `src/gpu.js`, `src/rollout.wgsl` | Original experimental browser WebGPU backend |
| `tools/build_cuda.sh` | Reproducible native build without fast math |
| `tools/benchmark_parallel.mjs` | Paired inputs, numerical checks and timing sweep |
| `tools/run_benchmark.mjs` | Closed-loop runner with `js`, `cpu`, `cuda` backends |
| `tools/plot_parallel.py` | Data-driven PNG, SVG and PDF scaling figure |
| `tools/render_planning_visuals.py` | Compact framework, serial/parallel scheduling animation and control replay |
| `configs/parallel.json` | Populations, horizons, seeds, warm-up and repetitions |
| `results/parallel/` | New measured GPU/CPU results and provenance |
| `tests/` | Planning behavior, scoring parity and worker failure tests |
| `docs/PROPOSAL.md` | Parallel-computing project plan and limitations |

The original 450-episode CPU experiment remains in the top level of `results/`; the original visualizations and plotting scripts are retained as historical artifacts. They are not evidence for the new GPU measurements. The repository name is retained so existing links continue to work.

## Next experiments

1. Measure on an idle device, interleave repeated backend runs, and report uncertainty before making hardware-performance claims.
2. Compare candidate-major and time-major layouts; measure memory access and branch divergence around obstacles.
3. Keep sampling, scoring, elite selection, and distribution updates resident on the GPU to reduce the serial fraction and data movement.
4. Batch multiple independent environments and compare to a multicore CPU baseline at matched workloads.
5. Replace analytic dynamics with a frozen learned world model while retaining paired-input checks and end-to-end timing.

This prototype was developed with AI assistance. All new numerical claims are traceable to the checked-in runners and raw measurements.
