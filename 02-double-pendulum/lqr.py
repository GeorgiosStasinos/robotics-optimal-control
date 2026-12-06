import numpy as np
from jax import jacfwd, jit
import jax.numpy as jnp
import matplotlib.pyplot as plt

# System Parameters
g = 9.81
m1 = 1
l1 = 0.5
m2 = 1
l2 = 0.5
dt = 0.05

# Returns a 1x4 Row for [q1_dot,q2_dot,q1_double_dot,q2_double_dot]
def dynamics(state, u):
    q1 = state[0] 
    q2 = state[1]
    q1_dot = state[2]
    q2_dot = state[3]
    u1 = u[0]
    u2 = u[1]

    # MASS MATRIX
    M = jnp.array([
        [l1**2*m1 + l2**2*m2 + l1**2*m2 + 2*l1*m2*l2*jnp.cos(q2), l2**2*m2 + l1*m2*l2*jnp.cos(q2)],
        [l2**2*m2 + l1*m2*l2*jnp.cos(q2), l2**2*m2]
    ])

    # CORIOLIS MATIX
    C = jnp.array([
        [-2*q2_dot*l1*m2*l2*jnp.sin(q2), -q2_dot*l1*m2*l2*jnp.sin(q2)],
        [q1_dot*l1*m2*l2*jnp.sin(q2), 0]
    ])

    # GRAVITY VECTOR
    G = jnp.array([
        -g*m1*l1*jnp.sin(q1) - g*m2*(l1*jnp.sin(q1) + l2*jnp.sin(q1 + q2)),
        -g*m2*l2*jnp.sin(q1 + q2)
    ])

    # Solving the equation for q_double_dot
    q_ddot = jnp.linalg.inv(M) @ (jnp.array([u1, u2]) - C @ jnp.array([q1_dot, q2_dot]) + G)

    return jnp.array([q1_dot, q2_dot, q_ddot[0], q_ddot[1]])

# Runge-Kutta
def runge_kutta(x, u):
    f1 = dynamics(x, u)
    f2 = dynamics(x + dt/2 * f1, u)
    f3 = dynamics(x + dt/2 * f2, u)
    f4 = dynamics(x + dt * f3, u)
    return x + dt/6 * (f1 + 2*f2 + 2*f3 + f4)

# Linearization Function
def linearize(x_bar, u_bar):
    # Just to be sure because it jax doesn't work awith everything
    x_bar = jnp.asarray(x_bar, dtype=jnp.float32)
    u_bar = jnp.asarray(u_bar, dtype=jnp.float32)

    # Flatten for jax
    def rk_wrapped(state, control):
        return runge_kutta(state, control).flatten()

    A_func = jit(jacfwd(rk_wrapped, argnums=0))
    B_func = jit(jacfwd(rk_wrapped, argnums=1))

    A = A_func(x_bar, u_bar).reshape((4, 4))
    B = B_func(x_bar, u_bar).reshape((4, 2))
    return A, B

# Riccati LQR
def lqr_discrete(A, B, Q, R, N_steps=200):
    # Initialize the Ps and Ks
    Ps = [np.zeros((A.shape[0], A.shape[0])) for _ in range(N_steps + 1)]
    Ks = [np.zeros((B.shape[1], A.shape[0])) for _ in range(N_steps)]

    # Terminal cost
    Ps[-1] = Q 
    # Ricatti backward
    for k in range(N_steps - 1, -1, -1):
        tmp = R + B.T @ Ps[k + 1] @ B
        Ks[k] = np.linalg.solve(tmp, B.T @ Ps[k + 1] @ A)
        Ps[k] = Q + A.T @ Ps[k + 1] @ (A - B @ Ks[k])

    return Ks[0]  # Return the first gain matrix

# Simulation Loop -aka main
def simulate(x0, A, B, K, steps=200):
    x = x0.copy()
    # First state in trajectory
    trajectory = [x]
    for _ in range(steps):
        u = -K @ (x - x_bar)
        # Limit control inputs
        u = np.clip(u, -5, 5)
        # Calculate next state and store it
        x = runge_kutta(x, u)
        trajectory.append(x)
    return np.array(trajectory)

# Function for calculating the points of the system
def calculate_positions(x):
    q1, q2 = x[0], x[1]
    # First mass position
    x1 = l1 * np.sin(q1)
    y1 = -l1 * np.cos(q1)
    # Second mass position
    x2 = x1 + l2 * np.sin(q1 + q2)
    y2 = y1 - l2 * np.cos(q1 + q2)
    return (x1, y1), (x2, y2)

# Visualization of the system
def visualize_trajectory(trajectory):
    for i in range(len(trajectory)):
        plt.xlim(-l1 - l2 - 0.1, l1 + l2 + 0.1)
        plt.ylim(-l1 - l2 - 0.1, l1 + l2 + 0.1)
        plt.scatter(0, 0, color='green')  # Base pivot

        # Calculate positions
        (x1, y1), (x2, y2) = calculate_positions(trajectory[i])

        # Plot first mass and link
        plt.scatter(x1, y1, color='black')
        plt.plot([0, x1], [0, y1], color='black')

        # Plot second mass and link
        plt.scatter(x2, y2, color='black')
        plt.plot([x1, x2], [y1, y2], color='black')

        # Wait for 0.1s for the next frame
        plt.pause(0.1)
        # Clear figure for the next frame
        plt.clf()
    plt.show()

# Fixed Points for linearazation
x_bar = jnp.array([jnp.pi, 0.0, 0.0, 0.0], dtype=jnp.float32)
u_bar = jnp.array([0.0, 0.0], dtype=jnp.float32)

# Cost Matrices
Q = np.diag([100, 100, 10, 10])
R = np.diag([1, 1])

# Linearize the System
A, B = linearize(x_bar, u_bar)

# Compute LQR Riccati
K = lqr_discrete(A, B, Q, R)

# Initial state
x0 = np.array([jnp.pi+0.2, jnp.pi/2, 0, 0])
# x0 = np.array([0, 0, 0, 0])

# Simulate and visualize
trajectory = simulate(x0, A, B, K)
visualize_trajectory(trajectory)
