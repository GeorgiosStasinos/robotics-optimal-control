import numpy as np
import matplotlib.pyplot as plt
from jax.numpy.linalg import norm
import cyipopt
import jax
import jax.numpy as jnp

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

    # Combine terms into matrix_2 using jnp.concatenate cause of JAX
    matrix_2 = jnp.concatenate([
        jnp.asarray(term1).reshape(-1),
        jnp.asarray(term2).reshape(-1),
        jnp.asarray(term3).reshape(-1),
    ])

    # Solve for accelerations
    accelerations = jnp.linalg.solve(matrix_1, matrix_2)

    # Return the state derivatives
    return jnp.array([x[3], x[4], x[5], *accelerations])

@jax.jit
def trapezoidal_integration(x, u):
    # Compute next state by euler
    x_next_guess = x + dynamics(x, u) * dt
    for _ in range(10):
        prev_guess = x_next_guess
        dynamics_at_next = dynamics(x_next_guess, u)
        # Trapezoidal rule
        x_next_guess = x + (dt / 2) * (dynamics(x, u) + dynamics_at_next)
        
        # jax compatible stuf
        converged = jnp.allclose(x_next_guess, prev_guess, atol=1e-6)
        x_next_guess = jax.lax.cond(converged, lambda _: prev_guess, lambda _: x_next_guess, operand=None)
    return x_next_guess

# --- Trajectory Optimization Class ---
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

        # Jax compatible stuff
        dyn_constraints = jax.vmap(
            lambda x0, x1, u: x1 - trapezoidal_integration(x0, u),
            in_axes=(0, 0, 0),
        )(x_states[:-1], x_states[1:], u_controls)

        # Concatenate with initial and final state constraints
        return jnp.concatenate([
            dyn_constraints.flatten(),
            x_states[0] - initial_state,
            x_states[-1] - self.target,
        ])
    
    def jacobian(self, x):
        # Compute the Jacobian of constraints using JAX
        return np.array(jax.jacobian(self.constraints)(x))

# --- Initialization ---
x_dim = K * N + (K - 1) * M
eq_dim = (K - 1) * N + 2 * N

# Init and Final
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

# ADD OPTIONS
nlp.add_option("tol", 1e-4)
nlp.add_option("acceptable_tol", 1e-3)
nlp.add_option("acceptable_iter", 5)  # Early stopping
nlp.add_option("print_level", 0)

# Try with 20 max iters
nlp.add_option("max_iter", 20)

# Try with 100 max iters
# nlp.add_option("max_iter", 100)

# Solve
x_sol, _ = nlp.solve(x0)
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

    plt.pause(0.15)

plt.show()
