import numpy as np
import matplotlib.pyplot as plt

# System parameters
g = 9.81
m = 5
dt = 0.01

# Starting position
state = np.array([[0], [1], [0.], [0.]]) # x ,y, x_dot , y_dot

# Desired Position
x_desired = np.array([[1], [2], [0.], [0.]]) # x ,y, x_dot , y_dot

# Typical pd-> return the values of u
def pd_controller(kp,kd,err,pre_err,step):
    u =kp*err + kd * (err - pre_err)/step
    pre_err = np.copy(err)
    return [u,pre_err]

# For my dynamics
def compute_r(x):
    eps = 1e-6  # Avoid division by zero
    norm = np.sqrt(x[0]**2 + x[1]**2 + eps) # Distance
    rx = x[0] / norm
    ry = x[1] / norm
    return np.array([[rx], [ry]])

# System dynamics
def f(state, u):
    r = compute_r(state)
    rx = r[0, 0, 0]
    ry = r[1, 0, 0]
    f = u[0, 0]
    t = u[1, 0]
    x_dot = state[2]
    y_dot = state[3]
    l = np.array([x_dot,
                  y_dot,
                  [(rx * f - ry * t) / m],
                  [((ry * f + rx * t) / m) - g]])
    return l.reshape((4, 1))


# Lists that store Data for our Integrators
all_x1 = [state[0, 0]]
all_y1 = [state[1, 0]]
all_x2 = [state[0, 0]]
all_y2 = [state[1, 0]]
all_x3 = [state[0, 0]]
all_y3 = [state[1, 0]]
all_x4 = [state[0, 0]]
all_y4 = [state[1, 0]]


# Fist integrator
def simple_euler(state,u,dt):
    # Calculate dynamics
    dyn = f(state, u)
    # Update x and y
    x_new = state[0, 0] + state[2,0] * dt
    y_new = state[1, 0] + state[3,0] * dt
    # Update x_dot and y_dot
    x_dot_new = dyn[0, 0] + dyn[2, 0] * dt
    y_dot_new = dyn[1, 0] + dyn[3, 0] * dt
    # Store data
    all_x1.append(x_new)
    all_y1.append(y_new)
    return np.array([[x_new], [y_new], [x_dot_new], [y_dot_new]])


def do_simple_euler(state, dt, it):
    i = 0
    # PD GAINS
    kp = 1500
    kd = 200
    if i == 0:
        x = state
        pre_err = 0
    error = x_desired - x

    # While we are not clsoe enough to the desired point keep on trying
    while not( np.abs(error[0,0])<1e-3 and np.abs(error[1,0])<1e-3):
            error = x_desired - x
            [u,pre_err] = pd_controller(kp,kd,error,pre_err,dt)
            x = simple_euler(x, u, dt)
            if i==it:
                print(f"Solution not found after {i} iterations, the error is:{error}.")
                break
            if  np.abs(error[0,0])<1e-3 and np.abs(error[1,0])<1e-3:
                 print(f"Solution found after {i} iterations, the error is:{error}.")
            i = i + 1
    return None

# Second integrator 
def semi_implicit_euler(state, u, dt):
    # Calculate dynamics
    dyn = f(state, u)
    # Now first update x_dot and y_dot
    x_dot_new = dyn[0, 0] + dyn[2, 0] * dt
    y_dot_new = dyn[1, 0] + dyn[3, 0] * dt
    # So we can use it to update the x and y
    x_new = state[0, 0] + x_dot_new * dt
    y_new = state[1, 0] + y_dot_new * dt
    # Store data
    all_x2.append(x_new)
    all_y2.append(y_new)
    return np.array([[x_new], [y_new], [x_dot_new], [y_dot_new]])


def do_semi_implicit_euler(state, dt, it):
    i = 0
    # PD GAINS
    kp = 1500
    kd = 200
    if i == 0:
        x = state
        pre_err = 0
    error = x_desired - x
    # While we are not clsoe enough to the desired point keep on trying
    while not( np.abs(error[0,0])<1e-3 and np.abs(error[1,0])<1e-3):
            error = x_desired - x
            [u,pre_err] = pd_controller(kp,kd,error,pre_err,dt)
            x = semi_implicit_euler(x, u, dt)
            if i==it:
                print(f"Solution not found after {i} iterations, the error is:{error}.")
                break
            if  np.abs(error[0,0])<1e-3 and np.abs(error[1,0])<1e-3:
                 print(f"Solution found after {i} iterations, the error is:{error}.")
            i = i + 1
    return None

# Third integrator
def runge_kutta_4th(state,u,dt):
    # Dynamis per state 
    f1 = f(state,u)
    f2 = f(state + f1*dt/2,u)
    f3 = f(state+f2*dt/2,u)
    f4 = f(state+f3*dt,u)
    x_new =state + (dt/6)*(f1+2*f2+2*f3+f4)
    # Store data
    all_x3.append(x_new[0,0])
    all_y3.append(x_new[1,0])
    return x_new


def do_runge_kutta_4th(state,dt,it):
    i = 0
    # PD GAINS
    kp = 1500
    kd = 200
    if i == 0:
        x = state
        pre_err = 0
    error = x_desired - x
    # While we are not clsoe enough to the desired point keep on trying
    while not( np.abs(error[0,0])<1e-3 and np.abs(error[1,0])<1e-3):
            error = x_desired - x
            [u,pre_err] = pd_controller(kp,kd,error,pre_err,dt)
            x = runge_kutta_4th(x, u, dt)
            if i==it:
                print(f"Solution not found after {i} iterations, the error is:{error}.")
                break
            if  np.abs(error[0,0])<1e-3 and np.abs(error[1,0])<1e-3:
                 print(f"Solution found after {i} iterations, the error is:{error}.")
            i = i + 1
    return None


# Fourth Integrator
def midpoint_integration(state,u,dt):
    # Calculate middle state
    xm = state + f(state,u)*dt/2
    # Use it for the new state
    x_new = state +f(xm,u)*dt
    # Store data
    all_x4.append(x_new[0, 0])
    all_y4.append(x_new[1, 0])
    return x_new


def do_midpoint_integration(state,dt,it):
    i = 0
    # PD gain
    kp = 1500
    kd = 200
    if i == 0:
        x = state
        pre_err = 0
    error = x_desired - x
    # While we are not clsoe enough to the desired point keep on trying
    while not( np.abs(error[0,0])<1e-3 and np.abs(error[1,0])<1e-3):
            print(i)
            error = x_desired - x
            [u,pre_err] = pd_controller(kp,kd,error,pre_err,dt)
            x = midpoint_integration(x, u, dt)

            if i==it:
                print(f"Solution not found after {i} iterations, the error is:{error}.")
                break
            if  np.abs(error[0,0])<1e-3 and np.abs(error[1,0])<1e-3:
                 print(f"Solution found after {i} iterations, the error is:{error}.")
            i = i + 1
    return None



# VISUALAZATION OF THE SYSTEM
plt.figure()
plt.grid()
plt.xlabel("X")
plt.ylabel("Y")
plt.legend(["Start","Desired"])
plt.scatter(state[0],state[1],color='green') # PLOT THE STARTING POINT
plt.scatter(x_desired[0],x_desired[1],color='red') # PLOT THE DESIRED POINT


#  NUMBER OF ITERATIONS IN ORDER TO FIND SOLUTIONS
# it = 10
it = 100
# it = 1000

'''  

ONLY ONE OF THE BELLOW WORKS ON TIME. Please comment and uncomment
the integraton you want to use


'''

''' EXAMPLE WITH SIMPLE EULER INTEGRATION '''
do_simple_euler(state, dt, it)
plt.title("SIMPLE EULER\nMASS OVER ITERATIONS")
plt.plot(all_x1, all_y1)


''' EXAMPLE WITH SEMI-IMPLICIT EULER INTEGRATION '''
# do_semi_implicit_euler(state, dt, it)
# plt.title("SEMI-IMPLICIT EULER\nMASS OVER ITERATIONS")
# plt.plot(all_x2[:-1], all_y2[:-1])

''' EXAMPLE WITH RUNGE KUTTA 4TH ORDER INTEGRATION '''
# do_runge_kutta_4th(state, dt, it)
# plt.title("RUNGE KUTTA 4TH ORDER\nMASS OVER ITERATIONS")
# plt.plot(all_x3[:-1], all_y3[:-1])


''' EXAMPLE WITH RUNGE KUTTA 4TH ORDER INTEGRATION '''
# do_midpoint_integration(state, dt, it)
# plt.title("MIDPOINT\nMASS OVER ITERATIONS")
# plt.plot(all_x4[:-1], all_y4[:-1])
# print(len(all_x4))


plt.show()
