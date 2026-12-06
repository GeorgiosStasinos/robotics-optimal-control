import numpy as np
import matplotlib.pyplot as plt

# System Parameters
g = 9.81
m1 = 1
l1 = 0.5
m2 = 1
l2 = 0.5
dt = 0.01


# Returns a 4x1 Column for [q1_dot,q2_dot,q1_double_dot,q2_double_dot]
def dynamics(state,u):
    q1 = state[0,0] 
    q2 = state[1,0]
    q1_dot = state[2,0]
    q2_dot = state[3,0]

    # MASS MATRIX
    M1_1 = l1*l1*m1+l2*l2*m2+l1*l1*m2+2*l1*m2*l2*np.cos(q2)
    M1_2 = l2*l2*m2+l1*m2*l2*np.cos(q2)
    M2_1 = l2*l2*m2+l1*m2*l2*np.cos(q2)
    M2_2 = l2*l2*m2
    M_matrix = np.array([[M1_1,M1_2],
                         [M2_1,M2_2]])

    # CORIOLIS MATIX
    C1_1 = -2*q2_dot*l1*m2*l2*np.sin(q2)
    C1_2 = -q2_dot*l1*m2*l2*np.sin(q2)
    C2_1 = q1_dot*l1*m2*l2*np.sin(q2)
    C2_2 = 0
    C_matrix = np.array([[C1_1,C1_2],
                         [C2_1,C2_2]])

    # GRAVITY VECTOR
    G1_1 = -g*m1*l1*np.sin(q1)-g*m2*(l1*np.sin(q1)+l2*np.sin(q1+q2))
    G2_1 = -g*m2*l2*np.sin(q1+q2)

    G_matrix = np.array([[G1_1],
                         [G2_1]])
    
    # Solving the equation for q_double_dot
    q_double_dot = np.linalg.inv(M_matrix)@(u - C_matrix@state[2:4] + G_matrix)

    return np.array([[q1_dot],[q2_dot],q_double_dot[0],q_double_dot[1]])

# Simple Runge Kutta
def Runge_Kutta(state,u):
    f1 = dynamics(state,u)
    f2 = dynamics(state + f1*(dt/2),u)
    f3 = dynamics(state + f2*(dt/2),u)
    f4 = dynamics(state +f3*dt,u)
    return state + (dt/6)*(f1+2*f2+2*f3+f4)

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

# Simulation Loop -aka main
def simulate(state, u, iterations=100):
    # First state in trajectory
    trajectory = [state]
    for _ in range(iterations):
        # Calculate next state and store it
        state = Runge_Kutta(state, u)
        trajectory.append(state)
    return trajectory

# Visualization of the system
def visualize_trajectory(trajectory):
    for state in trajectory:
        plt.xlim(-l1 - l2 - 0.1, l1 + l2 + 0.1)
        plt.ylim(-l1 - l2 - 0.1, l1 + l2 + 0.1)
        plt.scatter(0, 0, color='green')  # Base pivot

        # Calculate positions
        (x1, y1), (x2, y2) = calculate_positions(state)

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

# Initial state
state0 = np.array([[(np.pi/2)],   # q1
                  [0],   # q2
                  [0.],   # q1_dot
                  [0.]])  # q2_dot

# Initial Controll inputs
u0 = np.array([[0.],      # u1
               [0.]])     # u2

# Simulate and visualize
trajectory = simulate(state0, u0, iterations=200)
visualize_trajectory(trajectory)
