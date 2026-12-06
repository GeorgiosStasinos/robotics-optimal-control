# Robotics & Optimal Control

A collection of four Python projects developed for the **Robotic Systems II** course at the University of Patras, exploring nonlinear dynamics, numerical integration, trajectory optimization and optimal control.

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white) ![NumPy](https://img.shields.io/badge/NumPy-Numerical%20Computing-013243) ![JAX](https://img.shields.io/badge/JAX-Automatic%20Differentiation-555555) ![Control](https://img.shields.io/badge/Optimal%20Control-LQR%20%2F%20MPC-555555)

## Projects

| Project | Methods |
| --- | --- |
| [01 · Planar Mass & QP Control](01-qp-control/) | Euler, RK4, PD, ADMM, ProxSuite |
| [02 · Double Pendulum](02-double-pendulum/) | JAX linearization, LQR, experimental MPC |
| [03 · Cart Double Pendulum](03-trajectory-optimization/) | Trajectory optimization, IPOPT, experimental TVLQR |
| [04 · Iterative LQR](04-ilqr/) | iLQR, input clamping, experimental squashing |

## Simulation results

<p align="center">
  <img src="01-qp-control/results/euler_comparison.png" alt="Euler integration comparison" width="90%">
</p>
<p align="center"><sub>Numerical integration of a planar point mass.</sub></p>

<p align="center">
  <img src="02-double-pendulum/results/lqr_final.png" alt="Double-pendulum LQR final state" width="46%">
  <img src="04-ilqr/results/clamping_response.png" alt="Clamped iLQR response" width="46%">
</p>
<p align="center"><sub>Double-pendulum LQR configuration and bounded-input iLQR experiment.</sub></p>

The images are taken from the original assignment reports. Each project page documents the implementation, execution commands, results and known limitations. Experimental methods are identified explicitly; not all controllers achieved their intended objectives.

## Getting started

Python 3.11 is a suggested starting environment. Create a virtual environment and install the core dependencies:

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# Linux / macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
python 01-qp-control/modeling.py
```

For JAX, ProxSuite and IPOPT installation, see [environment setup](docs/setup.md). Each assignment has its own entry points and visualization routines.

## About

**Georgios Stasinos** — Robotic Systems II coursework, University of Patras.

This repository preserves the original implementation logic and separates completed demonstrations from exploratory or unfinished methods. Course labs and lecture notebooks are excluded. See [technical notes](docs/technical-notes.md) for provenance and validation scope.
