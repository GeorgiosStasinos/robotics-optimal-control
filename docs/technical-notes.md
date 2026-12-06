# Technical notes and provenance

The repository is based on the final submission directories for Assignments 1–4 in the supplied archive. Earlier copies, RAR files, the course's lab/lecture repository and its Git metadata are excluded. Original Greek reports contain a student identifier and are not redistributed. English summaries preserve the scope and limitations recorded in those reports. Result images are extracted from the reports without generating new simulation data. Code files are byte-for-byte copies of the final scripts, with descriptive English filenames.

## Scope and status

| Assignment | Demonstration reported in original work | Unresolved work |
| --- | --- | --- |
| 1 | Integration comparisons; mixed ADMM/QP examples | General QP reliability and ProxSuite trajectory tracking |
| 2 | Nonlinear modeling; LQR approach to selected equilibrium | True linearized MPC integration and tracking |
| 3 | Modeling; reported optimized swing-up frames | Validated TVLQR tracking and solver feasibility checks |
| 4 | Baseline and clamping plots on a toy model | Robust convergence, squashing, Box-QP and evaluation on pendulum systems |

The repository does not claim that every script converges, achieves tracking, or is a production-ready solver. See the individual assignment pages for specific implementation limitations.

## References

- [Course materials (ECEDK904, 2024)](https://github.com/upatras-lar/ecedk904-2024), identified in the supplied course repository's origin configuration. Course materials are not bundled here.
- [OSQP: An Operator Splitting Solver for Quadratic Programs](https://arxiv.org/abs/1711.08013)
- [ProxSuite](https://github.com/Simple-Robotics/proxsuite)
- [JAX](https://docs.jax.dev/)
- [CyIpopt](https://cyipopt.readthedocs.io/)

No new license is assigned. Verify applicable course publication rules and rights to the submitted code and figures before making this portfolio public.
