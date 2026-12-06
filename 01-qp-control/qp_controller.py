import numpy as np
import proxsuite
import matplotlib.pyplot as plt

# System parameters
m = 5  
g = 9.81  
dt = 0.01


def compute_r(x):
    eps = 1e-6  # Avoid division by zero
    norm = np.sqrt(x[0]**2 + x[1]**2 + eps) # Distance
    rx = x[0] / norm
    ry = x[1] / norm
    return np.array([[rx], [ry]])


# Function of the dynamics of our system
def f(x, u):
    r = compute_r(x)
    return np.array([x[2],
                  x[3],
                  [(r[0, 0, 0] * u[0, 0] - r[1, 0, 0] * u[1, 0]) / m],
                  [((r[1, 0, 0] * u[0, 0] + r[0, 0, 0] * u[1, 0]) / m) - g]])


# We will use the runge_kutta from the first part
def runge_kutta_4th(x,u,dt):
    f1 = f(x,u)
    f2 = f(x + f1*dt/2,u)
    f3 = f(x+f2*dt/2,u)
    f4 = f(x+f3*dt,u)
    return x + (dt/6)*(f1+2*f2+2*f3+f4)


# Define the QP problem
def setup_qp(x,des_acc):
    # Define Q, q (objective function)
    q = -2 * np.array([
        1000,  # Scale x position term
        1000,  # Scale y position term
        0.01,  # Scale x velocity term
        0.01  # Scale y velocity term
    ])

    # Define A, b (equality constraints)
    r = compute_r(x)
    rx = r[0, 0, 0]
    ry = r[1, 0, 0]

    b = np.array([[0,-m*g]]).T

    # The S matrix here is not the identity In, where n is the joints
    S = -1*np.array([[rx,-ry],
                     [ry,rx]])
    
    # The equality constrain matrix Ax = b
    Mass_Matrix = np.eye(2)*m
    A = np.hstack((Mass_Matrix,S))
    
    return q, A, b

# We create a cosinusoidal trajectory with this function
def desired_trajectory(t):
    x_des = np.sin(t)
    y_des = np.sin(t) 
    return np.array([x_des, y_des])


# Here starts the main()
x0 = np.array([[0.0], [1.0], [0.0], [0.0]])  # Initial state [x, y, x_dot, y_dot]
T = 100 # Total simulation time
trajectory = []


# Since part 2 is not working properly we will try to solve our problem with proxsuite
# We setup the QP to our problem
qp = proxsuite.proxqp.dense.QP(4, 2, 0)
# Init the qp 
# Q = diag([100, 100, 10, 10]
qp.init(np.diag([1000, 1000, 10, 10]), np.zeros(4), np.zeros((2, 4)), np.zeros(2))

# No control inputs at the start
u = np.array([[0],[0]])

# Calculate the dynamics for the first step
dyn = f(x0,u)

# Loop
for t in np.arange(0, T, dt):
    # Create the desired trajectory
    x_des = np.sin(t) 
    y_des = np.sin(t) 

    # Desired Velocity
    des_vel_x = np.cos(t)
    des_vel_y = np.cos(t) 

    # Desired Acceleration
    des_acc_x = 1500*(x_des-x0[0,0])-700*des_vel_x
    des_acc_y = 1500*(x_des-x0[1,0])-700*des_vel_y
    desired_acc = np.array([des_acc_x,des_acc_y])

    state = np.array([dyn[2],dyn[3],u[0],u[1]]) # [x_double_dot,y_double_dot,f,t]

    # Setup QP with current state and desired trajectory
    q, A, b = setup_qp(x0,desired_acc)
    # Update value on QP
    qp.update(g=q,A=A,b=b)
    qp.solve()

    z = qp.results.x

    # Extract control inputs (f, τ)
    u = np.array([[z[2]],[z[3]]])

    # Update state using system dynamics
    x0 = runge_kutta_4th(x0, u, dt)
    dyn = f(x0,u)
    # Save the trajectory
    trajectory.append(state[:2])


# Here starts the Visualization Part
trajectory = np.array(trajectory)
plt.plot(trajectory[:, 0], trajectory[:, 1], label="Actual")

x = np.arange(0, T, 0.1)
y = np.sin(x)
plt.plot(y, y, color='green')

plt.legend()
plt.xlabel("X Position")
plt.ylabel("Y Position")
plt.title("Trajectory Tracking")
plt.grid()
plt.show()