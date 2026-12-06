import numpy as np
import matplotlib.pyplot as plt
import cyipopt
import jax
import jax.numpy as jnp
from jax import jacfwd, jit

# System parameters
m1 = 0.5  # kg
m2 = 0.5  # kg
m3 = 0.5  # kg
l2 = 0.6  # meters
l3 = 0.6  # meters
b = 0.1
g = 9.81  # m/s^2
I2 = (1 / 12) * m2 * l2**2
I3 = (1 / 12) * m3 * l3**2
dt = 0.05  # Time step

N = 6  # State dimension
M = 1  # Control dimension

# Trajectory Parameters
K = 101
x_target = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])

# --- Dynamics Function ---
def dynamics(x,u):
    theta2, theta3, x_dot, theta2_dot, theta3_dot = x[1], x[2], x[3], x[4], x[5]
    
    matrix_1 = jnp.array([
        [(m1 + m2 + m3), -0.5 * (m2 + 2 * m3) * l2 * jnp.cos(theta2), -0.5 * m3 * l3 * jnp.cos(theta3)],
        [-(0.5 * m2 + m3) * l2 * jnp.cos(theta2), m3 * l2 * l2 + I2 + 0.25 * m2 * l2 * l2, 0.5 * m3 * l2 * l3 * jnp.cos(theta2 - theta3)],
        [-0.5 * m3 * l3 * jnp.cos(theta3), 0.5 * m3 * l2 * l3 * jnp.cos(theta2 - theta3), 0.25 * m2 * l3 * l3 + I3]
    ])
    
    # Compute terms
    term1 = (u - b * x_dot- 0.5 * (m2 + 2 * m3) * l2 * theta2_dot**2 * jnp.sin(theta2)- 0.5 * m3 * l3 * theta3_dot**2 * jnp.sin(theta3))
    
    term2 = ((0.5 * m2 + m3) * l2 * g * jnp.sin(theta2)- 0.5 * m3 * l2 * l3 * theta3_dot**2 * jnp.sin(theta2 - theta3))
    
    term3 = (0.5 * m3 * l3 * (g * jnp.sin(theta3) + l2 * theta2_dot**2 * jnp.sin(theta2 - theta3)))

    matrix_2 = jnp.concatenate([
        jnp.asarray(term1).reshape(-1),
        jnp.asarray(term2).reshape(-1),
        jnp.asarray(term3).reshape(-1),
    ])

    # Solve for accelerations
    accelerations = jnp.linalg.solve(matrix_1, matrix_2)

    # Return the state derivatives
    return jnp.array([x[3], x[4], x[5], *accelerations])

# Runge-Kutta integration
def runge_kutta(x, u):
    f1 = dynamics(x, u)
    f2 = dynamics(x + f1 * (dt / 2), u)
    f3 = dynamics(x + f2 * (dt / 2), u)
    f4 = dynamics(x + f3 * dt, u)
    return x + (dt / 6) * (f1 + 2 * f2 + 2 * f3 + f4)

# Linearize the system
def linearize(x_ref, u_ref):
    # Wrapping the dynamics for jax
    def dynamics_wrapped(x, u):
        return dynamics(x, u)

    # Compute Jacobians
    A_func = jit(jacfwd(dynamics_wrapped, argnums=0))  # State
    B_func = jit(jacfwd(dynamics_wrapped, argnums=1))  # Control

    # Compute Jacobians at the reference point
    A = A_func(x_ref, u_ref)  
    B = B_func(x_ref, u_ref)  
    return A, B


# Steal it from part 2
@jax.jit
def trapezoidal_integration(x, u):
    x_next_guess = x + dynamics(x, u) * dt
    for _ in range(10):
        prev_guess = x_next_guess
        dynamics_at_next = dynamics(x_next_guess, u)
        x_next_guess = x + (dt / 2) * (dynamics(x, u) + dynamics_at_next)
        
        converged = jnp.allclose(x_next_guess, prev_guess, atol=1e-6)
        x_next_guess = jax.lax.cond(converged, lambda _: prev_guess, lambda _: x_next_guess, operand=None)
    return x_next_guess


# --- Trajectory Optimization Class ---
# Steal if from part 2
class CartPendulumTrajOpt:
    def __init__(self):
        self.target = x_target
        self.dt = dt
        self.iteration = 0  # Track iterations

    def objective(self, x):
        if self.iteration % 10 == 0:  # Print every 10 iterations
            print(f"Objective evaluated at iteration {self.iteration}")
        u = x[K * N:]  # Control inputs
        self.iteration += 1
        return np.sum(u**2)

    def gradient(self, x):
        grad = np.zeros(x_dim)
        grad[K * N:] = 2 * x[K * N:]
        return grad

    def constraints(self, x):
        x_states = x[: K * N].reshape((K, N))
        u_controls = x[K * N :].reshape((K - 1, M))

        dyn_constraints = jax.vmap(
            lambda x0, x1, u: x1 - trapezoidal_integration(x0, u),
            in_axes=(0, 0, 0),
        )(x_states[:-1], x_states[1:], u_controls)

        return jnp.concatenate([
            dyn_constraints.flatten(),
            x_states[0] - initial_state,
            x_states[-1] - self.target,
        ])
    
    def jacobian(self, x):
        return np.array(jax.jacobian(self.constraints)(x))

# --- Initialization ---
x_dim = K * N + (K - 1) * M
eq_dim = (K - 1) * N + 2 * N

initial_state = np.array([0.0, np.pi, np.pi, 0.0, 0.0, 0.0])
final_state = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])

x0 = np.zeros((x_dim,))
for k in range(K):
    alpha = k / (K - 1)
    x0[k * N : (k + 1) * N] = (1 - alpha) * initial_state + alpha * final_state

x0[K * N :] = 0.0  # Control inputs

# --- Bounds ---
lb = np.full(x_dim, -np.inf)
ub = np.full(x_dim, np.inf)
lb[K * N :] = -20.0
ub[K * N :] = 20.0
cl = np.zeros(eq_dim)
cu = np.zeros(eq_dim)

# --- Optimization ---
nlp = cyipopt.Problem(
    n=x_dim,
    m=eq_dim,
    problem_obj=CartPendulumTrajOpt(),
    lb=lb,
    ub=ub,
    cl=cl,
    cu=cu,
)
nlp.add_option("tol", 1e-4)
nlp.add_option("acceptable_tol", 1e-3)
nlp.add_option("max_iter", 20)
# nlp.add_option("max_iter", 100)
nlp.add_option("acceptable_iter", 5)  # Early stopping
nlp.add_option("print_level", 0)

# Solve
x_sol, _ = nlp.solve(x0)

# For storing A and B
A_list = []
B_list = []

# Extract states from x_sol
states = x_sol[: K * N].reshape((K, N))
controls = x_sol[K * N :].reshape((K - 1, M))
state_t0 = states[0]

# TVLQR controller
def tvlqr(A_list, B_list, Q, R):
    n = A_list[0].shape[0]
    m = B_list[0].shape[1]

    P = Q
    K_list = []

    for A, B in zip(reversed(A_list), reversed(B_list)):
        try:
            K = np.linalg.inv(R + B.T @ P @ B) @ (B.T @ P @ A)
            K = np.clip(K, -1e3, 1e3)  # Avoid divergence
            P = Q + A.T @ P @ A - P @ B @ K
            K_list.insert(0, K)
        except np.linalg.LinAlgError:
            print("Singular matrix in TVLQR. Fallback to zero gains.")
            K_list.insert(0, np.zeros((m, n)))

    return K_list


def simulate_tvlqr(x0, u_ref, x_ref, K_list):
    x = x0.copy()
    trajectory = [x.flatten()]

    for t in range(len(K_list)):
        # Gain
        K = K_list[t]
        
        # Compute the control input
        u_t = -K @ (x - x_ref[t].reshape(-1, 1)) + u_ref[t].reshape(-1, 1)
        u_t = jnp.clip(u_t, -20, 20)  # Clip control

        print(f"Timestep {t}: x = {x.flatten()}, u_t = {u_t.flatten()}")
        
        # Simulate the next state
        x = runge_kutta(x, u_t.flatten())  # Apply the control to dynamics
        
        trajectory.append(x.flatten())

    return np.array(trajectory)


# Linearize at each time step
for k in range(K - 1):
    x_k = states[k]
    u_k = controls[k]
    
    # Linearize around the current state and control
    A_k, B_k = linearize(jnp.array(x_k), jnp.array(u_k))
    
    # Add to lists
    A_list.append(A_k)
    B_list.append(B_k)

# Parameters
Q = np.diag([10, 10, 10, 1, 1, 1])
R = np.diag([50])

time_steps = 101

# Compute TVLQR gains
K_list = tvlqr(A_list, B_list, Q, R)

# Reference trajectory and control from the optimization solution
x_ref = states  # Extracted from x_sol
u_ref = controls  # Extracted from x_sol

x0 = np.array([[0.0], [np.pi], [np.pi], [0.0], [0.0], [0.0]])  # Initial state
trajectory = simulate_tvlqr(x0, u_ref, x_ref, K_list)

input("PRESS ENTER TO SEE THE VISUALAZATION")

# --- Visualization ---
plt.figure()
for k in range(K):
    x = x_sol[k * N]
    theta2 = x_sol[k * N + 1] + np.pi / 2
    theta3 = x_sol[k * N + 2] + np.pi / 2

    # Cart position
    x_cart = x
    y_cart = 0

    # First pendulum link
    x2 = x_cart + l2 * np.cos(theta2)
    y2 = y_cart + l2 * np.sin(theta2)

    # Second pendulum link
    x3 = x2 + l3 * np.cos(theta3)
    y3 = y2 + l3 * np.sin(theta3)

    # Clear the figure
    plt.clf()
    plt.xlim(-2, 2)
    plt.ylim(-2, 2)

    # Draw cart
    plt.plot(x_cart, y_cart, 'ks', markersize=10, label='Cart')


    # Draw first link
    plt.plot([x_cart, x2], [y_cart, y2], 'b-', linewidth=2, label='Link 1')

    # Draw second link
    plt.plot([x2, x3], [y2, y3], 'r-', linewidth=2, label='Link 2')

    # Draw joints
    plt.plot(x_cart, y_cart, 'ko', markersize=8)  # Cart pivot
    plt.plot(x2, y2, 'bo', markersize=8)         # First joint
    plt.plot(x3, y3, 'ro', markersize=8)         # Second joint

    plt.pause(0.2)

plt.show()
