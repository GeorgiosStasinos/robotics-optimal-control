import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from jax import jacfwd, jit
import jax.numpy as jnp
import matplotlib.pyplot as plt

# System Parameters
g = 9.81
m1 = 1
l1 = 0.5
m2 = 1
l2 = 0.5
dt = 0.01
# H = 20  # Horizon length
H = 5

# Returns a 4x1 Row for [q1_dot,q2_dot,q1_double_dot,q2_double_dot]
def dynamics(state, u):
    q1 = state[0, 0]
    q2 = state[1, 0]
    q1_dot = state[2, 0]
    q2_dot = state[3, 0]

    # MASS MATRIX
    M_matrix = np.array([
        [l1**2 * m1 + l2**2 * m2 + l1**2 * m2 + 2 * l1 * m2 * l2 * np.cos(q2), l2**2 * m2 + l1 * m2 * l2 * np.cos(q2)],
        [l2**2 * m2 + l1 * m2 * l2 * np.cos(q2), l2**2 * m2]
    ])

    # CORIOLIS MATIX
    C_matrix = np.array([
        [-2 * q2_dot * l1 * m2 * l2 * np.sin(q2), -q2_dot * l1 * m2 * l2 * np.sin(q2)],
        [q1_dot * l1 * m2 * l2 * np.sin(q2), 0]
    ])

    # GRAVITY VECTOR
    G_matrix = np.array([
        [-g * m1 * l1 * np.sin(q1) - g * m2 * (l1 * np.sin(q1) + l2 * np.sin(q1 + q2))],
        [-g * m2 * l2 * np.sin(q1 + q2)]
    ])

    # Solving the equation for q_double_dot
    q_double_dot = np.linalg.inv(M_matrix) @ (u - C_matrix @ state[2:4] + G_matrix)

    q_double_dot = q_double_dot.flatten()
    return np.array([[q1_dot], [q2_dot], [q_double_dot[0]], [q_double_dot[1]]])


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

# Runge-Kutta
def runge_kutta(state, u):
    f1 = dynamics(state, u)
    f2 = dynamics(state + f1 * (dt / 2), u)
    f3 = dynamics(state + f2 * (dt / 2), u)
    f4 = dynamics(state + f3 * dt, u)
    return state + (dt / 6) * (f1 + 2 * f2 + 2 * f3 + f4)

# Function for calculating the points of the system
def calculate_positions(state):
    q1, q2 = state[0, 0], state[1, 0]
    # First mass position
    x1 = l1 * np.sin(q1)
    y1 = -l1 * np.cos(q1)
    # Second mass position
    x2 = x1 + l2 * np.sin(q1 + q2)
    y2 = y1 - l2 * np.cos(q1 + q2)
    return (x1, y1), (x2, y2)

# MPC Controller
def mpc_controller(state, target_state, A, B, Q, R, P_H, H):
    # Solve the MPC
    n_states = A.shape[0]
    n_controls = B.shape[1]
    x_ref = target_state.flatten()

    def cost_function(z):
        # Quadratic cost function
        x = z[:H * n_states].reshape((H, n_states))
        u = z[H * n_states:].reshape((H - 1, n_controls))
        cost = 0

        # Sum quadratic cost
        for k in range(H - 1):
            cost += (x[k] - x_ref).T @ Q @ (x[k] - x_ref) + u[k].T @ R @ u[k]
        # Terminal cost
        cost += (x[-1] - x_ref).T @ P_H @ (x[-1] - x_ref)
        return cost

    # Constraints
    def dynamics_constraints(z):
        x = z[:H * n_states].reshape((H, n_states))
        u = z[H * n_states:].reshape((H - 1, n_controls))
        constraints = []
        # Initial state
        constraints.append(x[0] - state.flatten())
        for k in range(H - 1):
            constraints.append(x[k + 1] - (A @ x[k] + B @ u[k]))
        return np.concatenate(constraints)

    # Bounds
    z_bounds = [(-np.inf, np.inf)] * (H * n_states) + [(u_limits[0], u_limits[1])] * ((H - 1) * n_controls)

    # Initial guess
    z0 = np.zeros(H * n_states + (H - 1) * n_controls)

    # Solve QP
    res = minimize(
        cost_function,
        z0,
        bounds=z_bounds,
        constraints={"type": "eq", "fun": dynamics_constraints},
        method="SLSQP"
    )
    if res.success:
        return res.x[H * n_states:H * n_states + n_controls]
    else:
        raise ValueError("MPC optimization failed")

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


# Simulation Loop
def simulate_mpc(state, target_state, A, B, Q, R, P_H, H, steps=100):
    trajectory = [state]
    for _ in range(steps):
        print("WAIT FOR THIS TO GO TO 99->",_)
        u = mpc_controller(state, target_state, A, B, Q, R, P_H, H)
        state = runge_kutta(state, u.reshape(-1, 1))
        trajectory.append(state)
    return trajectory


# Fixed Point and Matrices
x_bar = jnp.array([jnp.pi, 0.0, 0.0, 0.0], dtype=jnp.float32)  # Fixed point
u_bar = jnp.array([0.0, 0.0], dtype=jnp.float32)  


# Initial State
state0 = np.array([[np.pi],  # q1
                   [0],          # q2
                   [0.],         # q1_dot
                   [0.]])        # q2_dot

u_limits = [-10, 10]  # Control input limits

A = np.eye(4)
B = np.eye(4, 2)
# A, B = linearize(x_bar, u_bar) # NOT WORKING

# Cost Matrices
Q = np.diag([100, 100, 10, 10])
R = np.diag([1, 1])
P_H = Q

# Simulate and visualize
trajectory = simulate_mpc(state0, x_bar, A, B, Q, R, P_H, H)
visualize_trajectory(trajectory)