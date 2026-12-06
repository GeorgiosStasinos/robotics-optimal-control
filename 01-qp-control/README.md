# 01 · Numerical Integration & QP Control

A planar point mass is actuated by radial and tangential forces under gravity. The assignment investigates numerical integration, constrained optimization and trajectory tracking.

## Implementations

| Script | Purpose |
| --- | --- |
| `modeling.py` | PD-controlled motion using explicit Euler, semi-implicit Euler, RK4 and midpoint integration. |
| `admm_qp.py` | Educational two-variable ADMM/OSQP-inspired quadratic programming prototype. |
| `qp_controller.py` | ProxSuite QP-based tracking experiment using RK4 dynamics. |

## Run

From the repository root, after installing the dependencies:

```bash
python 01-qp-control/modeling.py
python 01-qp-control/admm_qp.py
python 01-qp-control/qp_controller.py
```

The modeling script enables explicit Euler by default. Alternative integration examples are available in the commented blocks near the end. The QP generates random problem data; its results are not deterministic. The tracking script requires ProxSuite.

## Original results

<img src="results/euler_comparison.png" alt="Explicit and semi-implicit Euler comparison" width="720">

<img src="results/rk4_midpoint_comparison.png" alt="RK4 and midpoint comparison" width="720">

The original report found that semi-implicit Euler showed less deviation in its tested examples, rather than establishing a general accuracy ranking. [Additional integration plots](results/semi_implicit_comparison.png) and [target detail](results/target_detail.png) are available.

<img src="results/qp_examples.png" alt="Reported QP examples" width="720">

## Limitations

- The custom QP solver gave mixed results; it is not the official OSQP implementation or a validated general-purpose solver. The report also includes [unsuccessful examples](results/qp_unsuccessful_examples.png). The sparse option is unfinished (`C` is undefined); the default dense example is the intended entry point.
- The ProxSuite controller did not achieve the desired tracking. Its QP objective does not use `des_acc`, and the saved trajectory contains acceleration components rather than measured positions. The [original tracking plot](results/qp_tracking_attempt.png) is retained as a historical experiment, not evidence of position tracking.

Figures are extracted from Assignment 1's original report. The code is retained as submitted, with filenames reorganized for this portfolio.
