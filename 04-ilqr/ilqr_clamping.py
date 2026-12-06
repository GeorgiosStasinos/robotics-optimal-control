import numpy as np
import time
import matplotlib.pyplot as plt

# System Dimensions
N = 4  # Variables
M = 1  # Control inputs

# Cost Function Parameters
Q = np.diag(np.array([0.1, 0.1, 0.01, 0.01]))
R = 0.01 * np.eye(M)
Qf = 10. * np.eye(N)
x_target = np.zeros((N, 1))

# Control limits
u_min = np.array([-5])
u_max = np.array([5])

# Time Step
dt = 0.05
tf = 5.
K = round(tf / dt) + 1
print("K =", K)

# Easy dynamics for our first aproach
def system_dynamics(x, u):
    x_dot = x + u
    return x_dot

# Jacobians dx
def system_dynamics_dx(x, u):
    return np.eye(N)

# Jacobians du
def system_dynamics_du(x, u):
    return np.eye(N, M)

# RK4 Integration
def system_rk4(x, u):
    f1 = system_dynamics(x, u)
    f2 = system_dynamics(x + 0.5 * dt * f1, u)
    f3 = system_dynamics(x + 0.5 * dt * f2, u)
    f4 = system_dynamics(x + dt * f3, u)
    x_n = x + (dt/6.)*(f1 + 2. * f2 + 2. * f3 + f4)
    return x_n

# RK4 Jacobians dx
def system_rk4_dx(x, u):
    N = x.shape[0]
    x2 = x + 0.5 * dt * system_dynamics(x, u)
    x3 = x + 0.5 * dt * system_dynamics(x2, u)
    x4 = x + dt * system_dynamics(x3, u)
    dfdx = system_dynamics_dx(x, u)
    dfdx2 = system_dynamics_dx(x2, u)
    dfdx3 = system_dynamics_dx(x3, u)
    dfdx4 = system_dynamics_dx(x4, u)
    dx2dx = np.eye(N) + 0.5 * dt * dfdx
    dx3dx = np.eye(N) + 0.5 * dt * dfdx2 @ dx2dx
    dx4dx = np.eye(N) + dt * dfdx3 @ dx3dx
    return np.eye(N) + dt/6. * (dfdx + 2. * dfdx2 @ dx2dx + 2. * dfdx3 @ dx3dx + dfdx4 @ dx4dx)

# RK4 Jacobians du
def system_rk4_du(x, u):
    N = x.shape[0]
    x2 = x + 0.5 * dt * system_dynamics(x, u)
    x3 = x + 0.5 * dt * system_dynamics(x2, u)
    x4 = x + dt * system_dynamics(x3, u)
    dfdu = system_dynamics_du(x, u)
    dfdu2 = system_dynamics_du(x2, u)
    dfdu3 = system_dynamics_du(x3, u)
    dfdu4 = system_dynamics_du(x4, u)
    dfdx2 = system_dynamics_dx(x2, u)
    dx2du = 0.5 * dt * dfdu
    df2du = dfdx2 @ dx2du + dfdu2
    dfdx3 = system_dynamics_dx(x3, u)
    dx3du = 0.5 * dt * np.eye(N) @ df2du
    df3du = dfdx3 @ dx3du + dfdu3
    dfdx4 = system_dynamics_dx(x4, u)
    dx4du = dt * np.eye(N) @ df3du
    df4du = dfdx4 @ dx4du + dfdu4
    return (dt/6.) * (dfdu + 2. * df2du + 2. * df3du + df4du)


#Jacobian with respect to the state
def deriv_f_wrt_x(x, u):
    return system_rk4_dx(x, u)

#Jacobian with respect to the control input
def deriv_f_wrt_u(x, u):
    return system_rk4_du(x, u)

# Cost Functions
def cost(x, u):
    return np.sum(0.5 * (x - x_target).T @ Q @ (x - x_target) + 0.5 * u.T @ R @ u)

def terminal_cost(x):
    return np.sum(0.5 * (x - x_target).T @ Qf @ (x - x_target))

def deriv_terminal_cost(x):
    return Qf @ (x - x_target)

def hessian_terminal_cost(x):
    return Qf

def deriv_cost_wrt_x(x, u):
    return Q @ (x - x_target)

def deriv_cost_wrt_u(x, u):
    return R @ u

def hessian_cost_wrt_xx(x, u):
    return Q

def hessian_cost_wrt_uu(x, u):
    return R

def hessian_cost_wrt_xu(x, u):
    return np.zeros((N, M))

def hessian_cost_wrt_ux(x, u):
    return np.zeros((M, N))

# iLQR Function with Control Clamping
def iLQR(f, f_dx, f_du, cost, terminal_cost, deriv_cost_wrt_x, deriv_cost_wrt_u, hessian_cost_wrt_xx, hessian_cost_wrt_uu, hessian_cost_wrt_xu, deriv_terminal_cost, hessian_terminal_cost, x0, x_target, Q, R, Qf, dt, tf):
    # Timesteps
    K = round(tf / dt) + 1

    # Initialize state and cotnroll
    traj_x = [np.zeros((N, 1))] * K
    traj_u = [0.1 * np.ones((M, 1))] * (K - 1)
    traj_x[0] = np.copy(x0)
    
    # Initial cost calculation
    J = 0.
    for i in range(K - 1):
        J += cost(traj_x[i], traj_u[i])
        traj_x[i + 1] = f(traj_x[i], traj_u[i])
    J += terminal_cost(traj_x[K - 1])
    print("Initial cost:", J)

    tol = 1e-4
    c = 0.5
    b = 0.01
    # Initialize control change steps
    ds = [np.ones((M, 1))] * (K - 1)
    prev_J = J

    iters = 0
    x_curr = [np.copy(traj_x[i]) for i in range(K)]
    u_curr = [np.copy(traj_u[i]) for i in range(K - 1)]

    t0 = time.time()

    #LOOP
    while np.max(np.abs(np.array(ds))) > tol:
        # Perform the backward pass to compute gradients and Hessians
        delta_J, ps, Ps, ds, Ks = backward_pass(traj_x, traj_u, deriv_cost_wrt_x, deriv_cost_wrt_u, deriv_f_wrt_x, deriv_f_wrt_u, deriv_terminal_cost, hessian_terminal_cost, hessian_cost_wrt_xx, hessian_cost_wrt_uu, hessian_cost_wrt_xu)

        # Line search
        a = 1.
        x_curr[0] = np.copy(x0)
        J = 0.
        for i in range(K - 1):
            # Apply control clamping
            u_curr[i] = np.clip(np.copy(traj_u[i]) - a * ds[i] - Ks[i] @ (x_curr[i] - traj_x[i]), u_min, u_max)
            J += cost(x_curr[i], u_curr[i])
            x_curr[i + 1] = f(x_curr[i], u_curr[i])
        J += terminal_cost(x_curr[K - 1])

        # Armijo
        while J > (prev_J - b * a * delta_J):
            a = c * a
            x_curr[0] = np.copy(x0)
            J = 0.
            for i in range(K - 1):
                # Apply control clamping
                u_curr[i] = np.clip(np.copy(traj_u[i]) - a * ds[i] - Ks[i] @ (x_curr[i] - traj_x[i]), u_min, u_max)
                J += cost(x_curr[i], u_curr[i])
                x_curr[i + 1] = f(x_curr[i], u_curr[i])
            J += terminal_cost(x_curr[K - 1])

        # Update traj and cost
        traj_x = [np.copy(x_curr[i]) for i in range(K)]
        traj_u = [np.copy(u_curr[i]) for i in range(K - 1)]
        prev_J = J
        iters += 1
        print(str(iters) + ":", J, delta_J, np.max(np.abs(np.array(ds))))

    t1 = time.time()
    print("Found solution in", t1 - t0, "seconds and", iters, "iterations!")
    print("Cost:", J)

    # Rollout with feedback only
    x_curr[0] = np.copy(x0)
    J = 0.
    for i in range(K - 1):
        # Apply control clamping
        u_curr[i] = np.clip(np.copy(traj_u[i]) - Ks[i] @ (x_curr[i] - traj_x[i]), u_min, u_max)
        J += cost(x_curr[i], u_curr[i])
        x_curr[i + 1] = f(x_curr[i], u_curr[i])
    J += terminal_cost(x_curr[K - 1])

    print("Cost of TVLQR:", J)

    return traj_x, traj_u

# Backward pass function
def backward_pass(traj_x, traj_u, deriv_cost_wrt_x, deriv_cost_wrt_u, deriv_f_wrt_x, deriv_f_wrt_u, deriv_terminal_cost, hessian_terminal_cost, hessian_cost_wrt_xx, hessian_cost_wrt_uu, hessian_cost_wrt_xu):
    delta_J = 0.
    ps = [np.zeros((N, 1))] * K
    Ps = [np.zeros((N, N))] * K
    ds = [np.zeros((M, 1))] * (K - 1)
    Ks = [np.zeros((M, N))] * (K - 1)

    # Terminal conditions
    ps[K - 1] = deriv_terminal_cost(traj_x[K - 1])
    Ps[K - 1] = hessian_terminal_cost(traj_x[K - 1])

    # Backward pass to compute gradients and Hessians
    for i in range(K - 2, -1, -1):
        q = deriv_cost_wrt_x(traj_x[i], traj_u[i])
        r = deriv_cost_wrt_u(traj_x[i], traj_u[i])
        A = deriv_f_wrt_x(traj_x[i], traj_u[i])
        B = deriv_f_wrt_u(traj_x[i], traj_u[i])
        gx = q + A.T @ ps[i + 1]
        gu = r + B.T @ ps[i + 1]
        Gxx = hessian_cost_wrt_xx(traj_x[i], traj_u[i]) + A.T @ Ps[i + 1] @ A
        Guu = hessian_cost_wrt_uu(traj_x[i], traj_u[i]) + B.T @ Ps[i + 1] @ B
        Gxu = hessian_cost_wrt_xu(traj_x[i], traj_u[i]) + A.T @ Ps[i + 1] @ B
        Gux = hessian_cost_wrt_xu(traj_x[i], traj_u[i]).T + B.T @ Ps[i + 1] @ A
        ds[i] = np.linalg.solve(Guu, gu)
        Ks[i] = np.linalg.solve(Guu, Gux)
        ps[i] = gx - Ks[i].T @ gu + Ks[i].T @ Guu @ ds[i] - Gxu @ ds[i]
        Ps[i] = Gxx + Ks[i].T @ Guu @ Ks[i] - Gxu @ Ks[i] - Ks[i].T @ Gux
        delta_J += gu.T @ ds[i]

    return delta_J, ps, Ps, ds, Ks

# Usage
x0 = np.array([[1.], [1.], [0], [0]])
traj_x, traj_u = iLQR(system_rk4, system_rk4_dx, system_rk4_du, cost, terminal_cost, deriv_cost_wrt_x, deriv_cost_wrt_u, hessian_cost_wrt_xx, hessian_cost_wrt_uu, hessian_cost_wrt_xu, deriv_terminal_cost, hessian_terminal_cost, x0, x_target, Q, R, Qf, dt, tf)

# # Plotting the results
# fig = plt.figure()
# ax = fig.add_subplot(1, 1, 1)
# ax.plot([k * dt for k in range(K)], [traj_x[k][0, 0] for k in range(K)], label="x")
# ax.plot([k * dt for k in range(K)], [traj_x[k][1, 0] for k in range(K)], label="θ")
# plt.xlabel("Time")
# plt.legend()
# plt.show()
# Plotting the results with control input
fig, ax = plt.subplots(2, 1, figsize=(10, 8))

# Set plot title
fig.suptitle("iLQR System Response Over Time")

# Plotting state trajectories
ax[0].plot([k * dt for k in range(K)], [traj_x[k][0, 0] for k in range(K)], label="x Position", linestyle='-', marker='o')
ax[0].plot([k * dt for k in range(K)], [traj_x[k][1, 0] for k in range(K)], label="θ Angle", linestyle='-', marker='x')
ax[0].set_xlabel("Time [s]")
ax[0].set_ylabel("State")
ax[0].grid(True)
ax[0].legend()

# Plotting control input trajectory
ax[1].plot([k * dt for k in range(K - 1)], [traj_u[k][0, 0] for k in range(K - 1)], label="Control Input u", linestyle='-', marker='s')
ax[1].set_xlabel("Time [s]")
ax[1].set_ylabel("Control Input")
ax[1].grid(True)
ax[1].legend()

# Adjust layout and show plot
plt.tight_layout(rect=[0, 0.03, 1, 0.95])
plt.show()

