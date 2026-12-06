import numpy as np
import scipy as spa
import matplotlib.pyplot as plt


def generate_mixed_qp(n, sparse=False):
    H = np.random.randn(n, n)
    H = H.T @ H  # Ensure H is positive semi-definite
    q = np.random.randn(n)
    A = np.random.randn(2, n)  # Equality constraints
    u = np.random.rand(2) + 0.5  # Upper bounds
    l = -np.random.rand(2) - 0.5  # Lower bounds
    
    if sparse:
        H = spa.csr_matrix(H)
        A = spa.csr_matrix(A)
        C = spa.csr_matrix(C)
    
    return H, q, A, u, l
n = 2
n_eq = 2
n_in = 2

r=100
s=1e-6
a=1.6

P, q, A, u, l = generate_mixed_qp(n)

# P = np.array([[3.04814728, 3.47704098],
#               [3.47704098, 5.79168074]])
# q = np.array([0.32203735, 1.56706655])
# A = np.array([[-2.57874859, -0.16436596],
#               [-0.18484147, -0.13616439]])
# u = np.array([0.740736 ,  1.30820466])
# l = np.array([-1.04851878, -1.16375928])


x = np.array([[0],[0]]) # 2x1
y = np.array([[0],[0]]) # 2x1
z = np.array([[1],[1]]) # 2x1
plt.figure(figsize=(6, 6))
plt.scatter(x[0], x[1], color='green', label='Start', zorder=3)



def solve(P,s,A,r,q,a,u,l,x,z,y):
    first_one = np.block([ [ P+s*np.eye(np.shape(A)[0]) , A.T ] 
                            ,[ A , -(1/r)*np.eye(np.shape(A)[0]) ]])
    second_one = np.block([[s*x - q.reshape(n,1)],
                        [z -(1/r)*y ]])

    solution = np.linalg.solve(first_one,second_one)
    x_new_hat = solution[0:2]
    u_new = solution[2:4]
    z_new_hat = z + (1/r)*(u_new-y)
    x_new = a*x_new_hat + (1-a)*x
    z_new = a*z_new_hat + (1-a)*z + -(1/r)*y
    if z_new[0,0]>u[0]:
        z_new[0,0] = u[0]
    if z_new[1,0]>u[1]:
        z_new[1,0] = u[1]
    if z_new[0,0]<l[0]:
        z_new[0,0] = l[0]
    if z_new[1,0]<l[1]:
        z_new[1,0] = l[1]
    y_new = y + r*(a*z_new_hat + (1-a)*z - z_new)
    return [x_new,z_new,y_new,z_new_hat]

max_iter = 1000
tol = 1e-3
trajectory_x = []  # Store trajectory of x


for k in range(max_iter):
        trajectory_x.append(x.flatten())
        [x,z,y,z_hat] = solve(P,s,A,r,q,a,u,l,x,z,y)
        primal_residual = np.linalg.norm(A @ x - z)
        dual_residual = np.linalg.norm(r * A.T @ (z - z_hat))
        
        if primal_residual < tol and dual_residual < tol:
            print(f'Converged in {k + 1} iterations.')
            break
        if k == max_iter-1:
            print(f'Did not Converged in {k + 1} iterations.')
            break




# Plot the final solution
plt.scatter(x[0], x[1], color='red', label='Final Solution', zorder=3)

# Plot feasibility region as lines
plt.plot([l[0], l[0]], [l[1], u[1]], color='blue', linestyle='--', label='Bounds')
plt.plot([u[0], u[0]], [l[1], u[1]], color='blue', linestyle='--')
plt.plot([l[0], u[0]], [l[1], l[1]], color='blue', linestyle='--')
plt.plot([l[0], u[0]], [u[1], u[1]], color='blue', linestyle='--')

x_vals = np.linspace(l[0]-1, u[0]+1, 200)  # Create a range of x-values for plotting

# A[0] and A[1] are the coefficients of the equality constraints
y1_vals = (z[0] - A[0, 0] * x_vals) / A[0, 1]  # Equation for the first constraint
y2_vals = (z[1] - A[1, 0] * x_vals) / A[1, 1]  # Equation for the second constraint

plt.plot(x_vals, y1_vals, label=f'EQ 1', color='green', linestyle='-')
plt.plot(x_vals, y2_vals, label=f'EQ 2', color='purple', linestyle='-')


plt.title("Final Solution and Feasibility Bounds")
plt.xlabel("$x_1$")
plt.ylabel("$x_2$")
plt.grid()
plt.legend()
plt.show()

print("Final values of x:", x.T)
