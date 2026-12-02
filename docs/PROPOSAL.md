# Research Proposal
## Adaptive Parallel Planning with Visual World Models

### 1. Main goal
Develop and evaluate a decision-aware stopping rule for population-based planning under frozen visual world models. The objective is an improved success-versus-compute trade-off in closed-loop control.

### 2. Tangible benefits
Reduce unnecessary model rollouts and planning latency on easy decisions while preserving search capacity for difficult states. Potential applications include robotic manipulation and image-goal navigation.

### 3. Technical challenges
Decision stability can reflect premature convergence or model error. Short-horizon latent costs may misrank executable plans. Small GPU batches can be inefficient, while large batches waste samples. Any stopping rule adds overhead and changes the visited state distribution.

### 4. Approach
Start with CEM under a frozen model. Track first-action drift and relative best-cost improvement. Stop after both remain below calibrated thresholds for a patience window. Execute one action, observe again, and replan. Keep horizon and action parameterization fixed in primary comparisons.

### 5. Why this might work
The working hypothesis is that the marginal control benefit of another search round varies by state. Test this directly: retain intermediate plans, continue search offline, and compare their executed outcomes from cloned simulator states. A low drift signal is a hypothesis about marginal benefit, not a correctness certificate.

### 6. Proposed contribution
A measured relationship between search stability and downstream benefit; an adaptive controller; and an analysis of its computational trade-offs on parallel hardware. Novelty must be assessed against adaptive MPC, early stopping, and efficient CEM variants. No claim of first discovery is made.

### 7. Extensions
Deadline-constrained planning, model-uncertainty-aware budget allocation, distributed trajectory evaluation, and budget sharing across simultaneous environments. These are future extensions rather than implemented features.

### 8. Evaluation
Use compatible released JEPA-WM/DINO-WM checkpoints and start with Push-T and PointMaze. Freeze checkpoints and split calibration and test seeds. Tune all baselines on the calibration split using comparable tuning resources. Compare fixed-small/medium/large CEM, iCEM, adaptive stopping, and single-signal ablations. Hold physical horizon, execution interval, observations, and goal costs constant.

Report task success with episode-level confidence intervals, median and p95 planning latency, total episode model transitions, memory use, and throughput. Compare both matched rollout budgets and matched wall-clock budgets. Sweep stopping thresholds and GPU batch size. Synchronize GPU timing and include host/device transfers and stopping overhead. Report failures and negative results.

### 9. Completed work
Implemented seeded CEM, analytic proxy dynamics, swept collision detection, warm starts, adaptive stopping, two ablations, experiment logging, figures, and six passing tests. Executed 450 CPU proxy episodes. An optional WebGPU rollout kernel is implemented but hardware validation remains pending. Pretrained visual-model integration is not complete.

All policies solved the included easy proxy. Fixed-small was cheapest, so current results establish functionality rather than adaptive superiority.

### 10. Proposed schedule
| Week | Deliverable |
|---|---|
| 1 | Integrate one released visual world model; reproduce a fixed-budget baseline |
| 2 | Calibrate stopping criteria; instrument model and system costs |
| 3 | Run paired-seed comparisons, ablations, and failure analysis |
| 4 | Evaluate hardware scaling; prepare report and presentation |

### World-model adapter contract
The current planner calls `await model.score(state, flatActions, population, horizon, scene)` and expects one finite cost per sequence. A learned adapter must encode the current observation and goal, predict action-conditioned latent trajectories, and return the model's goal-reaching objective. The current two-dimensional actions must be generalized to the target environment before integration; the proxy is not a drop-in robotics benchmark.
