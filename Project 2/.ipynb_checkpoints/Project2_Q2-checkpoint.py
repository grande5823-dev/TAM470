from types import SimpleNamespace
import time
import numpy as np
from matplotlib import pyplot as plt
import math
from functools import reduce
import pandas as pd
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve

#Set up base parameters
def parameters(beta=0.01, eps=0.8, h=50, Nx: int = 41): #Default values, seeing as they get changed in later questions
    T_ = 298.15 #Reference, ambient. surrounding temp value
    L = 0.20 ; H = 0.1 #m
    dx = L / (Nx-1)
    Ny = round(H/dx) + 1 #Solving for Ny assuming delta_x = delta_y
    dy = H / (Ny-1) #Resolve for delta_y, arbitrary but sanity check
    p = SimpleNamespace(
        L = 0.20, #m
        H = 0.10, #m
        k_0 = 15, #W/(mK)
        beta = beta, #K^-1
        rho = 2500, #kg/m^3
        c_p = 900, #J/(kgK)
        T_=T_, T_ref = T_, T_inf = T_, T_sur = T_, #K
        eps = eps,
        sigma = 5.67e-8, #W/(m^2 K^4)
        h = h, #W/(m^2 K)
        q_base = 20000, #W/m^3
        Nx = Nx, #Nodes in x direction
        Ny = Ny,
        dx = dx,
        dy=dy,
    )
    return p

def k_(T,p): #Idealized nonlinear conductivity law
    k = p.k_0*( 1 + p.beta*( T-p.T_ref ) )
    return k

def dq_dt3(t): #Solving for triple derivative of q value given t
    t = np.asarray(t, dtype=float)

    #Check domain bounds: raise exceptino if any point is out of [0,2400]
    if np.any(t < 0) or np.any(t > 2400):
        raise ValueError(f"All t values must be in [0,2400]. Found values in range [{t.min()}, {t.max()}].")

    #Condition list for piecewise function t
    condlist = [
        t < 600,
        (t >= 600) & (t < 1200),
        (t >= 1200) & (t <= 2400)
    ]
    #Values given conditions for piecewise function t
    funclist = [
        20000,
        40000,
        0
    ]
    return np.piecewise(t, condlist, funclist)


#-----
#Problem 2.1/2.2
def steady_state(N = 41, plot = False):
    p = parameters(beta=0.0, eps = 0.0, Nx = N) #From Problem 2 setup
    
    gx = p.k_0 / p.dx**2 #Variable for simplicity
    gy = p.k_0 / p.dy**2
    Nx, Ny = p.Nx, p.Ny
    
    #Main T grid. All start with 2*gx + 2*gy 
    main = np.full((Nx,Ny), 2*gx + 2*gy, dtype = float)
    
    main[-1,:] += 2.0 * p.h / p.dx #Right edge convection
    main[:,0] += 2.0 * p.h / p.dy #Bottom edge convection
    
    #Set up neighbor coefficients (Conduction)
    right = np.full((Nx,Ny), -gx, dtype = float) # i+1
    left = np.full((Nx,Ny), -gx, dtype = float) #i-1
    top = np.full((Nx,Ny), -gy, dtype = float) #j+1
    bot = np.full((Nx,Ny), -gy, dtype = float) #-1
    
    #Half control vloume multiplies conduction on edge cases
    right[0,:] *= 2.0 ; left[-1,:] *= 2.0
    top[:,0] *= 2.0 ; bot[:,-1] *= 2.0
    
    #Zero out non-existent neighbors
    right[-1,:] = 0.0 #x=L won't have right node
    left[0,:] = 0.0
    top[:,-1] = 0.0 ; bot[:,0] = 0.0
    
    '''
    Assemble sparse matrix direcly from flattned diagonals using scipy diags
    Flattening maps i,j to m = i*ny + j
    In row m of A, each neighbor sits at a fixed offset from m
     - top (i,j+1) : offset of +1
     - bot (i,j-1) ; offset of -1
     - right(i+1,j) : offset of +Ny
     - left (i-1,j)  offset of -Ny
    
    Slice off entries from 1-D arrays to fit into A matrix
     - top and right slice off ends [:-k]
     - bot and left slice off beginning [k:]
    '''
    A = diags(
        diagonals = [
            main.ravel(),
            top.ravel()[:-1],
            bot.ravel()[1:],
            right.ravel()[:-Ny],
            left.ravel()[Ny:],
        ],
        offsets = [0,1,-1,Ny, -Ny],
        format = "csr"
    )
    
    b = np.full((Nx,Ny), p.q_base, dtype = float) #Initialze b matrix with q_gen in each cell
    b[-1,:] += (2.0 * p.h / p.dx) * p.T_inf #Right side cooled
    b[:,0] += (2.0 * p.h / p.dy) * p.T_inf #Bottom side cooled
    
    T = spsolve(A,b.ravel()).reshape((Nx,Ny)) #Solve for T matrix
    
    #-----
    #Problem 2.2: Plotting
    
    #Build coordinate grids matching T's (Nx, Ny) shape
    x = np.linspace(0, p.L, p.Nx)
    y = np.linspace(0, p.H, p.Ny)
    X, Y = np.meshgrid(x, y, indexing="ij")
    
    #Locate T_max and T_min
    idx_max = np.unravel_index(np.argmax(T), T.shape) #Index for max T (i,j)
    idx_min = np.unravel_index(np.argmin(T), T.shape) #Index for min T (i,j)
    T_max, T_min = T[idx_max], T[idx_min] #Get values of T_max/T_min using indices 
    
    #Using the same indices (i,j) for T_max/T_min, get their x and y position values
    x_max, y_max = x[idx_max[0]], y[idx_max[1]]
    x_min, y_min = x[idx_min[0]], y[idx_min[1]]
    
    print(f"T_max = {T_max:.4f} K at (x, y) = ({x_max:.4f} m, {y_max:.4f} m)")
    print(f"T_min = {T_min:.4f} K at (x, y) = ({x_min:.4f} m, {y_min:.4f} m)")

    if plot:
        #Plot 2D temperature field
        fig, ax = plt.subplots(figsize=(7.5, 4))
        cf = ax.contourf(X, Y, T, levels=25, cmap="inferno")
        cs = ax.contour(X, Y, T, levels=10, colors="white", linewidths=0.5, alpha=0.5)
        ax.clabel(cs, inline=True, fontsize=8, fmt="%.1f K")
        
        cbar = fig.colorbar(cf, ax=ax)
        cbar.set_label("Temperature [K]")
        
        # Plot markers for T_max and T_min (also satisfies the report's legend requirement)
        ax.plot(x_max, y_max, "wo", markersize=10, markeredgecolor="k",
                label=f"$T_{{max}}$ = {T_max:.2f} K at ({x_max:.2f}, {y_max:.2f}) m")
        ax.plot(x_min, y_min, "cs", markersize=10, markeredgecolor="k",
                label=f"$T_{{min}}$ = {T_min:.2f} K at ({x_min:.2f}, {y_min:.2f}) m")
        
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")
        ax.set_title(f"Linear Steady-State Temperature Field (Nx,Ny) = ({p.Nx},{p.Ny})")
        ax.set_aspect("equal")  # L x H aspect ratio 
        ax.legend(loc="lower left", framealpha=0.9)
        
        plt.tight_layout()
        plt.savefig(f"Linear Steady State N={N}.png")
        print(f"Plot saved as Linear Steady State: N={N}.png")
        plt.show()

    return p,T


'''
Question 2.3
1-D verification with non-uniform heat source
Tests interior central difference and left half control volume Neumann boundary
against the analytical solution
'''

def T_exact(x, p, a=0.1): #Exact solution equation
    T = p.T_ref + p.q_base/(2*p.k_0) * (p.L**2 - x**2) + (a*p.q_base*p.L**2) * ( np.cos(np.pi*x / p.L) + 1) / (np.pi**2 * p.k_0)
    return T

def q_source(x, p, a=0.1): #q_gen equation
    q = p.q_base * ( 1 + a*np.cos(np.pi*x / p.L) )
    return q
        
def solver_1D(p,N=41, a=0.1):
    dx = p.L / (N-1)
    x = np.linspace(0.0,p.L,N)
    gx = p.k_0 / dx**2

    main = np.full(N,2.0*gx, dtype = float) #Main diagonal
    main[-1] = 1 #T(L) = Tb

    upper = np.full(N-1, -gx, dtype = float) #Conduction right side
    upper[0] *= 2.0 # Leftmost node half-CV (T'(0) = 0 )

    lower = np.full(N-1, -gx, dtype = float) #Conduction left side
    lower[-1] = 0.0 # No i-1 neighbor

    A = diags(
        diagonals = [main,upper,lower],
        offsets=[0,1,-1],
        format = "csr"
    )

    b = q_source(x, p, a=a) #b matrix
    b[-1] = p.T_ref #Dirichlet condition

    T_num = spsolve(A,b) #Solve for T matrix
    max_err = np.max(np.abs(T_num-T_exact(x, p, a=a))) #Find max error between x position

    return dx, max_err, x, T_num

def verify_w_1D(a=0.1, plot = True):
    p = parameters(beta = 0.0, eps = 0.0)
    dxs, errs = [],[]
    sols = {}

    N_list = [11,21,41,81] #N values for 1d solver
    
    for N in N_list:
        dx, err, x, T = solver_1D(p, N, a=a)
        dxs.append(dx) ; errs.append(err)
        sols[N] = (x,T)
        
    orders = [np.nan] #First order can't be founc without previous error or timestep
    orders += [np.log(errs[k-1] / errs[k]) / np.log(dxs[k-1] / dxs[k]) for k in range(1, len(N_list))] #Find p value using pre/curr error/timestep

    #Set up dataframe to hold N, timestep, max error, and p order
    df_verify = pd.DataFrame({
        "N": N_list,
        "dx [m]": dxs,
        "Max Nodal Error [K]": errs,
        "Observed Order p": orders,
    })
    print("\nQuestion 2.3: 1D Verification Results")
    print(df_verify.to_string(index=False)) #Print dataframe

    if plot:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))

        # Temperature profile comparison
        x_fine = np.linspace(0.0, p.L, 400) #finely spaced x values for exact solution plotting
        ax1.plot(x_fine, T_exact(x_fine, p, a=a), "k-", linewidth=1.8, label="Exact Solution")
        ax1.plot(sols[11][0], sols[11][1], "ro--", markersize=5, label="FDM ($N = 11$)")
        ax1.plot(sols[81][0], sols[81][1], "b^", markersize=4, markevery=4, label="FDM ($N = 81$)")
        ax1.set_xlabel("x [m]")
        ax1.set_ylabel("Temperature [K]")
        ax1.set_title("1D Slab Verification Profile")
        ax1.grid(True, alpha=0.3)
        ax1.legend()

        # Convergence rate plot
        dxs_arr = np.array(dxs)
        errs_arr = np.array(errs)
        ax2.loglog(dxs_arr, errs_arr, "bo-", linewidth=1.8, markersize=6, label="Max Nodal Error")
        ax2.loglog(
            dxs_arr,
            errs_arr[0] * (dxs_arr / dxs_arr[0]) ** 2,
            "k--",
            linewidth=1.2,
            label="2nd-Order Slope ($O(\\Delta x^2)$)",
        )
        ax2.set_xlabel("Grid Spacing $\\Delta x$ [m]")
        ax2.set_ylabel("Max Nodal Error [K]")
        ax2.set_title("Observed Order of Accuracy")
        ax2.grid(True, which="both", alpha=0.3)
        ax2.legend()

        plt.tight_layout()
        plt.savefig("Q2_3_verification.png")
        print("Plot saved to Q2_3_verification.png")
        plt.show()

    return df_verify



def main():
    steady_state(plot=True)
    df = verify_w_1D()

if __name__ == "__main__":
    main()