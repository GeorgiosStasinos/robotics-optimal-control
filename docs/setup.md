# Environment setup

The original dependency versions were not recorded. Python 3.11 is a suggested starting point, not a reproduced or guaranteed environment. Use a new virtual environment.

## Core dependencies

```bash
python -m pip install -r requirements.txt
```

NumPy, SciPy and Matplotlib support the basic numerical examples. JAX and ProxSuite are optional for the corresponding scripts:

```bash
python -m pip install -r requirements-optional.txt
```

## IPOPT / CyIpopt

Assignment 3's trajectory and TVLQR scripts additionally require CyIpopt with IPOPT native libraries. A separate Conda environment is recommended if pip installation is difficult:

```bash
conda create -n robotics-control -c conda-forge python=3.11 numpy scipy matplotlib cyipopt
conda activate robotics-control
python -m pip install jax proxsuite
```

Consult [CyIpopt installation documentation](https://cyipopt.readthedocs.io/en/stable/install.html) for platform-specific requirements and [JAX installation documentation](https://docs.jax.dev/en/latest/installation.html) for CPU/GPU support. A graphical Matplotlib backend is required for interactive animations. Several original scripts call `plt.pause()` and can take time to display. The iLQR variants may stall; interrupt with Ctrl+C if necessary.

## Syntax checks

```bash
python -m unittest discover -s tests -v
```

These checks parse the 12 scripts and verify that the referenced result images are present. They do not execute or validate the numerical algorithms.
