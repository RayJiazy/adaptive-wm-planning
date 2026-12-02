# GPU-Parallel World-Model Planning

## Project question

When does parallel candidate evaluation reduce the wall-clock cost of model-predictive planning, and how much of the kernel speedup survives data movement and sequential optimization?

The project focuses on parallel computing: workload decomposition, GPU execution, numerical validation, throughput, latency, and the serial fraction of the application. The current world model is an analytic 2D navigation proxy. Learned visual dynamics are a possible extension.

## Implemented system

A CEM planner samples N action sequences of H steps, evaluates their costs, selects an elite set, and updates its distribution. Candidates are independent within a round. The CUDA implementation launches one thread per candidate in blocks of 128 threads; each thread traverses its horizon sequentially. CEM rounds and environment steps remain dependent and sequential.

A shared C++ scoring function runs in a serial native CPU baseline and in the CUDA kernel. It implements bounded motion, swept collision detection, action penalties, and terminal/running goal costs in float32. Fast math is disabled and FMA contraction is disabled. A persistent binary worker provides the same asynchronous scoring interface as the JavaScript reference model. Device allocations are reused, but candidate upload and cost download occur every round.

Sampling, elite selection, distribution updates, adaptive stopping, and process communication remain on the CPU. Candidate-major memory layout is retained from the original planner. These choices make integration simple and expose practical limits of accelerating only one component.

## Hypotheses

- Larger candidate batches can amortize dispatch and transfer costs and expose more GPU parallelism.
- Longer horizons increase per-thread sequential work; they do not introduce an additional parallel axis in this implementation.
- Kernel-only speedup can substantially exceed full scoring-call speedup because of communication and CPU work.
- Adaptive stopping can reduce sequential rounds, but does not by itself make a small batch efficient on a GPU.

These are testable workload-dependent hypotheses, not universal guarantees.

## Completed experiments

**Scaling:** populations 192, 1,024, 8,192, and 65,536; horizons 12 and 48; three seeds; three warm-up calls and nine measured repeats per backend per shape/seed. CPU/GPU execution order alternates across repeats. There are 432 timed calls. Numerical checks compare every candidate cost for each shape and seed before timing.

**Closed loop:** three scenes, three paired seeds per scene, five planning policies, and three backends: direct JavaScript CPU, native CPU, and CUDA. All 135 episodes succeeded. The tasks are easy and the sample is small; this is an integration smoke experiment.

Hardware: AMD EPYC 9654 host and shared NVIDIA H200, CUDA 12.8. Other GPU jobs were active. The manifests record hardware snapshots and source hashes. Raw samples, episode logs, and planning-call logs are committed under `results/parallel/`.

At 65,536 candidates and horizon 48, observed speedups relative to the serial native CPU were 50.77× for compute, 28.50× for transfer-inclusive native service, and 2.49× for the full scoring call. Small candidate populations were slower on CUDA. The complete small-population planner was also slower on CUDA than either CPU path. These negative results are part of the project outcome.

## Measurement boundaries

- CPU compute uses a monotonic wall clock around the serial scoring loop.
- GPU compute uses CUDA events around the kernel, with completion ensured by blocking readback.
- Native service includes host/device transfers and synchronization, excluding buffer growth and protocol decoding.
- Full scoring-call latency includes validation, packing, IPC, native work, transfers, and decoding.
- Complete planning-call latency additionally includes sampling, selection, distribution updates, and all optimization rounds.

Scaling tables use medians over 27 measurements per backend/shape. Planning tables use means over actual planning calls. The two tables measure different scopes and must not be mixed. Warm-up removes startup costs from steady-state scaling measurements. Input batches are reused within each seed; candidate generation is outside the scaling timer but inside complete planning latency.

## Limitations

Shared-GPU scheduling produces noisy, nonmonotonic timings. The baseline uses a single native CPU thread and is not a multicore comparison. The analytic dynamics are far cheaper than a learned visual model. Native CPU/CUDA agreement was exact on the measured batches, but float32 and JavaScript arithmetic can disagree near collision boundaries. All easy navigation episodes succeeded, so the study cannot establish a control-quality advantage. Current measurements do not establish a clean scaling law, multi-GPU efficiency, or production real-time performance.

## Next milestones

| Stage | Deliverable | Validation |
|---|---|---|
| 1 | Repeat on an idle GPU and add a multicore CPU baseline | Paired inputs, repeated runs, uncertainty intervals |
| 2 | Compare candidate-major and time-major action layouts | Same objective, transfer and kernel timings, profiler evidence |
| 3 | Move CEM sampling and elite updates onto GPU | End-to-end planning latency and unchanged task objective |
| 4 | Batch independent environments or integrate learned dynamics | Matched workloads, task success, latency and memory use |

The central deliverable is a reproducible explanation of when GPU parallelism helps the application and which overheads limit the benefit.
