# 04 · Iterative LQR & Control Limits

An educational iterative LQR (iLQR) prototype explores optimal control with a four-state toy system and one scalar input. The code contains RK4 dynamics and derivatives, quadratic costs, a backward pass and an Armijo-style line search.

## Implementations

| Script | Purpose |
| --- | --- |
| `ilqr.py` | Unconstrained baseline. |
| `ilqr_clamping.py` | Direct clipping of control inputs to [-5, 5]. |
| `ilqr_squashing_experiment.py` | Hyperbolic-tangent input squashing experiment. |

## Run

```bash
python 04-ilqr/ilqr.py
python 04-ilqr/ilqr_clamping.py
python 04-ilqr/ilqr_squashing_experiment.py
```

The original iterative solvers have no fixed outer iteration or line-search limit. If a run stalls, stop it with Ctrl+C. The baseline uses a five-second horizon with a 0.05-second step. The demonstration dynamics are `x_dot = x + u` with scalar broadcasting; this is a toy model, not a physical cart-pendulum simulation.

## Original results

<p align="center">
  <img src="results/ilqr_response.png" alt="Unconstrained iLQR response from the original report" width="46%">
  <img src="results/clamping_response.png" alt="Clamped iLQR response from the original report" width="46%">
</p>

The report shows position/angle response plots for the baseline and clamped examples, with a bounded input trace in the latter. The two examples use different initial states; they are not a controlled comparison of the methods.

## Limitations

- Clamping was reported to work for the illustrated initial state, but not robustly for other initial conditions.
- The squashing implementation did not converge reliably in the original work. Its derivatives do not include the full squashing chain rule.
- Box-QP was discussed as a possible control-limited DDP approach but was not implemented. Evaluation on the two earlier pendulum systems was also not completed.
- The stated input Jacobian is not consistent with scalar broadcasting in the toy dynamics. No general convergence or optimality guarantee is claimed.

Figures are extracted from Assignment 4's original report. The code is retained as submitted, with filenames reorganized for this portfolio.
