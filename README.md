<div align="center">

# Adaptive Parallel Planning with Visual World Models

**When is another imagined future worth the computation?**

CSCI 596 · Scientific Computing and Visualization · Research Proposal & Prototype

[Overview](#overview) · [Framework](#framework) · [Results](#results) · [Reproduce](#reproduce) · [Research plan](docs/PROPOSAL.md)

</div>

![Project concept: observation, multiple imagined futures, and goal-directed action](assets/overview.png)

## Overview

A world-model planner searches over possible action sequences, predicts their consequences, and executes the first action of the best plan. The computational cost grows with the number of candidate sequences, rollout horizon, and optimization rounds. Yet different decisions may require very different amounts of search.

This project investigates **decision-aware computation allocation**: continue planning while the selected action is changing or the predicted objective is improving, then stop once both signals stabilize. The research goal is to improve the trade-off between closed-loop task success and planning cost under a frozen visual world model.

The repository includes a working CEM planner, a two-signal stopping rule, a CPU rollout model, an optional WebGPU rollout kernel, reproducible experiment logs, and a research plan for transferring the method to learned visual dynamics.

> **Experiment scope.** The included numbers are actual runs of the supplied **LatentNav-2D analytic navigation simulator**, not measurements from DINO-WM, RoboJEPA, Push-T, or a real robot. The current model observes 2D positions directly. A learned visual encoder/predictor is part of the proposed next stage. The supplied benchmark ran on CPU; no GPU speedup is claimed.

## Planning in action

![Recorded adaptive planning trajectories in a narrow passage and a cluttered field](assets/planning.gif)

*Recorded trajectories from the first benchmark episode in two scenes. Green lines show candidate futures, gold shows the selected plan, white shows the executed path, and the green ring marks the goal. The controller executes one action and replans.*

## Framework

![Adaptive planner framework with the refinement loop](assets/framework.png)

1. **Observe:** obtain the current state and goal representation.
2. **Sample:** draw temporally correlated candidate action sequences from a Gaussian distribution.
3. **Roll out:** evaluate all candidates using the same dynamics model and goal objective.
4. **Refine:** fit the sampling distribution to the elite candidates and preserve the incumbent plan.
5. **Stop or continue:** execute the next action when the stopping conditions persist, or use the remaining search budget.

All compared policies use the same objective, dynamics, elite fraction, correlated noise, and shifted warm start. Fixed-large and Adaptive also use the same population and maximum iteration budget.

### Decision-level stopping

Let $a_0^{(k)}$ be the first action in the best plan after iteration $k$, and $J_k$ its best-so-far predicted cost. We track:

$$d_k=\lVert a_0^{(k)}-a_0^{(k-1)}\rVert_2,\qquad
 g_k=\frac{\max(0,J_{k-1}-J_k)}{\max(|J_{k-1}|,10^{-6})}.$$

Stop when $d_k<\epsilon_a$ and $g_k<\epsilon_J$ hold for a patience window, after a minimum number of iterations. Otherwise continue to the hard budget cap. The first iteration has no previous decision and cannot trigger convergence.

| Parameter | Default |
|---|---:|
| Prediction horizon | 12 actions |
| Adaptive / fixed-large population | 192 |
| Fixed-small population | 96 |
| Maximum iterations | 8 |
| Fixed-small iterations | 3 |
| Minimum adaptive iterations | 3 |
| Patience | 2 consecutive comparisons |
| Action-change threshold | 0.14 |
| Relative-improvement threshold | 0.025 |
| Elite fraction | 0.12 |

**Why two signals?** An action can stop changing while the search continues improving the remainder of the trajectory. Conversely, the best cost can plateau while competing actions still switch. Neither signal guarantees model correctness; the evaluation must measure executed task success.

### Parallel computation

Candidate trajectories are independent within one CEM round. `src/rollout.wgsl` assigns one WebGPU invocation to each candidate, with 64 invocations per workgroup. Time steps within one trajectory remain sequential. `src/gpu.js` provides buffer management and readback through the same scoring interface as the CPU model.

The GPU path is an optional implementation and has not been validated on hardware in this release. Small workloads may be dominated by dispatch and readback overhead. CPU timing results below must not be interpreted as GPU timings.

## Results

The included run evaluates **3 scenes × 30 paired seeds × 5 policies = 450 episodes**. Each episode permits at most 45 control actions. A run succeeds when its final distance to the goal falls below 0.075. Method execution order rotates across episodes to reduce systematic timing bias. An unrecorded warm-up precedes measurement.

| Policy | Success | Rollouts / call | Iterations / call | CPU latency / call |
|---|---:|---:|---:|---:|
| Fixed-small | 100.0% | 288.0 | 3.00 | 0.322 ms |
| Fixed-large | 100.0% | 1536.0 | 8.00 | 1.702 ms |
| Adaptive | 100.0% | 885.9 | 4.61 | 0.978 ms |
| Action-only stopping | 100.0% | 777.1 | 4.05 | 0.863 ms |
| Gain-only stopping | 100.0% | 853.6 | 4.45 | 0.938 ms |

Adaptive uses **42.3% fewer candidate rollouts per planning call than Fixed-large** in this run. This is a descriptive result for the included proxy, not a general performance guarantee.

### Computation and latency

| Search budget | CPU planning latency |
|:---:|:---:|
| ![Mean rollout budget by scene](assets/compute.png) | ![Measured latency distribution](assets/latency.png) |

*Budget bars average over planning calls. Latency curves are empirical CDFs; their display ends at the largest method-specific 99th percentile. Raw tail measurements remain in `results/planning_steps.csv`. Timings depend on host hardware, load, and JavaScript JIT behavior.*

### Stopping-rule ablations

![Stopping-rule ablation comparing average optimization iterations](assets/ablation.png)

**Interpretation.** Every policy solves all 90 episodes assigned to it. Fixed-small is the cheapest successful baseline on these easy tasks. The study therefore verifies the stopping mechanism and its computational effect; it does **not** establish that adaptive search outperforms a tuned small fixed budget. The two-signal rule also spends more compute than either single-signal ablation, without an observed success benefit here.

**What remains unresolved.** Difficult scenes, learned-model errors, and stochastic execution may change this trade-off. Success-rate comparisons require more challenging held-out tasks, multiple seeds, uncertainty estimates, and matched total-compute or wall-clock evaluations. Lower predicted cost alone is insufficient evidence of better control.

## Reproduce

The planner and benchmark require **Node.js 18+** with no npm dependencies. Plotting requires Python 3.10+, Pillow, and ReportLab.

```bash
# From this repository directory
node --test tests/planner.test.mjs
node tools/run_benchmark.mjs

# Rebuild the vector figures and trajectory animation
python3 -m pip install -r requirements.txt
python3 tools/plot_results.py
```

The plotting script writes SVG and PDF figures, a trajectory PNG, and the GIF. The README uses PNG copies of the vector figures for broad renderer compatibility. To refresh those PNG copies, install Sharp and run:

```bash
npm install --no-save sharp
node tools/rasterize.mjs
```

For a quick run without overwriting the included experiment:

```bash
node tools/run_benchmark.mjs --episodes 3 --seed 596 --out results/quick
```

`results/manifest.json` records the hardware, Node version, seed, full settings, row counts, runtime, and SHA-256 hashes of experiment source files. Deterministic trajectory outcomes are reproducible for a fixed implementation; wall-clock timings are not expected to match exactly.

## Repository guide

| Path | Contents |
|---|---|
| `README.md` | Project explanation, figures, and measured proxy results |
| `docs/PROPOSAL.md` | Research goals, evaluation plan, milestones, and limitations |
| `src/planner.js` | CEM planning, warm starts, and adaptive stopping |
| `src/world.js` | Analytic dynamics, collision handling, and scoring interface |
| `src/gpu.js`, `src/rollout.wgsl` | Optional parallel WebGPU rollout backend |
| `configs/benchmark.json` | Recorded benchmark configuration |
| `tools/run_benchmark.mjs` | Seeded experiment runner and provenance capture |
| `tools/plot_results.py` | Data-driven vector plots and trajectory animation |
| `results/episodes.csv` | Episode outcomes, final distances, collisions, compute totals |
| `results/planning_steps.csv` | Every planning call, stopping reason, budget, and latency |
| `results/trajectories.json` | Recorded paths and candidate trajectories |
| `assets/` | README figures, PDF/SVG originals, and animation |
| `tests/` | Determinism, budget, stopping, collision, and control checks |

## Research direction

The next stage uses a frozen visual world model and evaluates the same decision rule on goal-conditioned manipulation and navigation. The main hypothesis is that **the usefulness of additional search varies across states, and observable decision stability can help allocate computation**. The contribution must be established against both tuned fixed budgets and existing efficient optimizers such as iCEM; adaptive stopping is not assumed to be novel by itself.

See the [full proposal](docs/PROPOSAL.md) for the experimental design and schedule.

## References

- Zhou et al. **DINO-WM: World Models on Pre-trained Visual Features enable Zero-shot Planning.** [Project](https://dino-wm.github.io/) · [Paper](https://arxiv.org/abs/2411.04983)
- Pinneri et al. **Sample-efficient Cross-Entropy Method for Real-time Planning.** CoRL 2020. [Paper](https://proceedings.mlr.press/v155/pinneri21a.html)
- **JEPA-WMs:** official code, datasets, and pretrained world models. [Repository](https://github.com/facebookresearch/jepa-wms)
- **RoboJEPA: Scaling Robotic Latent World Models.** [Project](https://robojepa.github.io/)

## Acknowledgements

Repository presentation was inspired by the structure of [Vanshika Gahlawat's CSCI 596 project](https://github.com/VanshikaGahlawat/CSCI-596-Final-Project). Its fluid-simulation code, images, and results were not reused. This prototype and documentation were developed with AI assistance; all included quantitative results are traceable to the supplied experiment runner.
