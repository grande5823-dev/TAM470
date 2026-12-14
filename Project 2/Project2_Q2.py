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
        plt.savefig(f"Linear Steady State: N={N}.png")
        print(f"Plot saved as Linear Steady State: N={N}.png")
        plt.show()

    return p,T


def main():
    steady_state(plot=True)

if __name__ == "__main__":
    main()