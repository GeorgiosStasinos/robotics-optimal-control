# 02 · Double Pendulum: LQR & MPC

A two-link nonlinear pendulum with two torque inputs is simulated and controlled using a linearized discrete-time model.

## Implementations

| Script | Purpose |
| --- | --- |
| `modeling.py` | Mass, Coriolis and gravity terms; RK4 simulation and animation. |
| `lqr.py` | JAX differentiation of the discrete dynamics, backward Riccati recursion and saturated state feedback. |
| `mpc_experiment.py` | Finite-horizon quadratic objective with SLSQP, linear equality constraints and input bounds. |

## Run

```bash
python 02-double-pendulum/modeling.py
python 02-double-pendulum/lqr.py
python 02-double-pendulum/mpc_experiment.py
```

The scripts render Matplotlib animations. LQR uses a reference state of `[pi, 0, 0, 0]`; the torque inputs are clipped to ±5. The MPC experiment uses a horizon of 5 and input limits of ±10.

## Original results

<p align="center">
  <img src="results/lqr_initial.png" alt="LQR initial configuration" width="46%">
  <img src="results/lqr_final.png" alt="LQR final configuration" width="46%">
</p>

The original report describes an initial fall followed by an approach to the selected equilibrium, with a non-optimal swing-up. It does not establish global stability or optimal swing-up performance. [Open-loop modeling example](results/model_motion.png).

## Limitations

The MPC implementation is experimental. The original JAX linearization was not integrated successfully with the SciPy optimization workflow; the submitted script uses identity-shaped placeholder matrices instead of the true linearized dynamics. Consequently, successful nonlinear pendulum tracking is not established. The report also notes slower optimization for longer horizons.

Figures are extracted from Assignment 2's original report. The code is retained as submitted, with filenames reorganized for this portfolio.
