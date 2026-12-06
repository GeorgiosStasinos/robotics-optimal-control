# 03 · Cart Double Pendulum: Trajectory Optimization & TVLQR

A single horizontal cart force actuates a coupled cart and double-pendulum system. The objective is to generate a trajectory from the downward configuration to the upright configuration and investigate tracking with time-varying feedback.

## Implementations

| Script | Purpose |
| --- | --- |
| `modeling.py` | Nonlinear six-state dynamics, RK4 integration and animation. |
| `trajectory_optimization.py` | Trapezoidal integration, nonlinear trajectory constraints, squared-input objective and CyIpopt optimization. |
| `tvlqr_experiment.py` | Reference-trajectory linearization with JAX and time-varying Riccati feedback attempt. |

## Run

```bash
python 03-trajectory-optimization/modeling.py
python 03-trajectory-optimization/trajectory_optimization.py
python 03-trajectory-optimization/tvlqr_experiment.py
```

Trajectory optimization and TVLQR require CyIpopt and a working IPOPT installation. The TVLQR script also has an interactive prompt before its animation. Its original optimizer is configured for at most 20 iterations; solver success and constraint residuals should be checked before interpreting a trajectory as feasible.

## Original results

<p align="center">
  <img src="results/swingup_frames_a.png" alt="Reported cart swing-up frames" width="42%">
  <img src="results/swingup_frames_b.png" alt="Additional reported cart swing-up frames" width="42%">
</p>

The report illustrates a planned motion with the cart moving left and then right, followed by an upright pendulum configuration. These are historical simulation frames, not a fresh verification of feasibility or closed-loop stability. [Open-loop example](results/model_motion.png).

## Limitations

The original report describes successful extraction of local A and B matrices but an unsuccessful completion of the TVLQR control pipeline. The implementation is retained as a research prototype; its feedback performance is not validated. The plotting section of the TVLQR script renders the optimization solution rather than the closed-loop trajectory, so it cannot establish TVLQR tracking quality.

Figures are extracted from Assignment 3's original report. The code is retained as submitted, with filenames reorganized for this portfolio.
