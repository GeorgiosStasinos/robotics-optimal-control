import numpy as np
import matplotlib.pyplot as plt  

# System parameters
m1 = 0.5  # kg
m2 = 0.5  # kg
m3 = 0.5  # kg
l2 = 0.6  # meters
l3 = 0.6  # meters
b = 0.1
g = 9.81  # m/s^2
I2 = (1 / 12) * m2 * l2 * l2
I3 = (1 / 12) * m3 * l3 * l3
dt = 0.05  

# Initial state and control input
x0 = np.array([[0.0], [np.pi], [np.pi], [0.], [0.0], [0.0]])  # x, theta2, theta3, x_dot, theta2_dot, theta3_dot
u0 = np.array([5.])  # Control input

# Another example
# x0 = np.array([[0.0], [0.0], [0.0], [0.], [0.0], [0.0]])  # x, theta2, theta3, x_dot, theta2_dot, theta3_dot
# u0 = np.array([0.])  # Control input

# Dynamics function
def dynamics(x, u):
    theta2 = x[1, 0]
    theta3 = x[2, 0]
    x_dot = np.clip(x[3, 0], -5, 5)  # Clip cart velocity to [-5,+5]
    theta2_dot = np.clip(x[4, 0], -10, 10)  # Clip theta2_dot to [-10,+10]
    theta3_dot = np.clip(x[5, 0], -10, 10)  # Clip theta3_dot to [-10,+10]

    # Dynamics equations
    matrix_1 = np.array([
        [(m1 + m2 + m3), -0.5 * (m2 + 2 * m3) * l2 * np.cos(theta2), -0.5 * m3 * l3 * np.cos(theta3)],
        [-(0.5 * m2 + m3) * l2 * np.cos(theta2), m3 * l2 * l2 + I2 + 0.25 * m2 * l2 * l2, 0.5 * m3 * l2 * l3 * np.cos(theta2 - theta3)],
        [-0.5 * m3 * l3 * np.cos(theta3), 0.5 * m3 * l2 * l3 * np.cos(theta2 - theta3), 0.25 * m2 * l3 * l3 + I3]
    ])

    matrix_2 = np.array([
        [u[0] - b * x_dot - 0.5 * (m2 + 2 * m3) * l2 * theta2_dot**2 * np.sin(theta2)- 0.5 * m3 * l3 * theta3_dot**2 * np.sin(theta3)],
        [(0.5 * m2 + m3) * l2 * g * np.sin(theta2) - 0.5 * m3 * l2 * l3 * theta3_dot**2 * np.sin(theta2 - theta3)],
        [0.5 * m3 * l3 * (g * np.sin(theta3) + l2 * theta2_dot**2 * np.sin(theta2 - theta3))]
    ])
    
    # Solving for double_dots
    accelerations = np.linalg.solve(matrix_1, matrix_2)
    return np.array([[x_dot], [theta2_dot], [theta3_dot], [accelerations[0, 0]], [accelerations[1, 0]], [accelerations[2, 0]]])

# Runge-Kutta integration
def runge_kutta(x, u):
    f1 = dynamics(x, u)
    f2 = dynamics(x + f1 * (dt / 2), u)
    f3 = dynamics(x + f2 * (dt / 2), u)
    f4 = dynamics(x + f3 * dt, u)
    return x + (dt / 6) * (f1 + 2 * f2 + 2 * f3 + f4)

# For store
allx = [x0[0, 0]]
alltheta2 = [x0[1, 0]]
alltheta3 = [x0[2, 0]]

it = 100
for i in range(it):
    # Calculate the next state
    x0 = runge_kutta(x0, u0)
    # Store it
    allx.append(x0[0, 0])
    alltheta2.append(x0[1, 0])
    alltheta3.append(x0[2, 0])

# Visualization using clearing and redrawing
plt.figure()
for frame in range(len(allx)):
    x = allx[frame]
    theta2 = alltheta2[frame] + np.pi / 2
    theta3 = alltheta3[frame] + np.pi / 2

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

    plt.pause(0.05)

plt.show()
