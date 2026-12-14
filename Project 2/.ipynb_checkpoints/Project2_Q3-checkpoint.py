from types import SimpleNamespace
import numpy as np
from matplotlib import pyplot as plt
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

def grid_T(p):
    #Setting up domain bounds in meters
    x_min = 0; y_min = 0
    x_max = p.L; y_max = p.H

    x = np.linspace(0, p.L, p.Nx) #x grid points, [0,L]
    y = np.linspace(0, p.H, p.Ny) #y grid points, [0,H]

    X,Y = np.meshgrid(x,y, indexing= 'ij') #2d Arrays X and Y, helps evaluate T as T=f(X,Y) ; X[i,j] holds xi and Y[i,j] hold yj

    T = np.full((p.Nx, p.Ny), p.T_, dtype = float) #Initial grid of temperatures using reference temp to fill uniformly according to T(x,y,0) = 298.15 K
    return T

#Conservative (flux) discretization.
def D_interior(T,p):
    k = k_(T,p) #Solve for fluxes at each ij given Temperature gradient
    '''
    Split matrix by slicing off last row, first row, last column, and first column
    In theory, we now have two matrices with the same size, with each having cut off the first and last edge respectively
    e.g. original had i=0,1,2,3,4 and split into i=0,1,2,3 and i=1,2,3,4. each with the proper j values intact
    By adding the matrices, we are doing operation k_ij + k_i+1,j for all indices in one go
    From here we can obtain k_i+half,j which is 0.5 * (k_ij + ki+1,j)
    We apply similar concept to k_i,j+half

    Conceptually can also be applied to T_i+1,j - T_i,j
    Because T_i+1,j and T_i-1,j are equivalent but using different i node as reference
    (at i = 2, k_i+half * T_i+1 - T_i is k_2.5*(T3-T2) and 
        at i = 3, k_i-half * (T_i - T_i-1) or k_2.5*(T3-T2) are equivalent),
    solving for all in terms of T_i+1 and then slice to get T_i-1
     -> flux_x = k_i+half,j * (T_i+1,j - T_i,j) / dx
    To then apply to D_ij equation, slice to get positive portion and negative portions for x and y
    and then add and divide by the second dx/dy respectively.
    D needs the same shape as T matrix, but is only for interior nodes, rationale for D[1:-1, 1:-1]
    '''
    k_i = k[:-1,:] #All rows except the last (i=0,1,2,...Nx-2)
    k_i_plus = k[1:,:] #All rows except the first one (i=1,2,3...Nx-1)
    k_half_x = 0.5 * (k_i + k_i_plus) #matrix for k_i+half,j
    
    k_j = k[:,:-1]; k_j_plus = k[:,1:]
    k_half_y = 0.5 * (k_j + k_j_plus)
    
    flux_x = k_half_x * (T[1:,:] - T[:-1,:]) / p.dx # subtracting T_i+1 - T_i for all rows before multiplying by k_half/dx
    flux_y = k_half_y * (T[:,1:] - T[:,:-1]) / p.dy
    
    flux_x_plus = flux_x[1:, 1:-1] #for k_i+half portion, keeping (i=1,2,3..,Nx-2)
    flux_x_minus = flux_x[:-1, 1:-1] #for k_i-half portion, keeping (i=0,1,2,3,...Nx-3)

    flux_y_plus = flux_y[1:-1, 1:] #for k_i,j+half portion, keeping (j=1,2,3,...Ny-2)
    flux_y_minus = flux_y[1:-1, :-1] # for k_i,j-half portion, keeping (j=0,1,2,...Ny-3)

    D = np.zeros_like(T) #initialize D matrix, zeros_like used to copy shape of T

    D[1:-1, 1:-1] = (flux_x_plus - flux_x_minus) / p.dx + (flux_y_plus - flux_y_minus) / p.dy
    return D, flux_x, flux_y
    
    
'''
Governing equations for boundary treatement
Lower right corner and insulated counrdaties
Split into two functions, since rewrtitting FE as (1-cij) removes T^4 factor and lets combine h and hr
'''
def hr(T,p): #Effective Radiation Coefficient from equation 6
    h = p.eps * p.sigma * (T + p.T_sur) * (T**2 + p.T_sur**2)
    return h

def q_loss(T,p): #From equation 4, rewrtiting by substituting hr
    q = (p.h + hr(T,p)) * (T - p.T_inf)
    return q

'''
Solve for boundary conditions
Edge cases for insulated left and top edges
Edge cases for cooled right and bottom edges
Corners cases may have either insulated/insulated, insulated/cooled, cooled/cooled
'''
def D_complete(T,p): #Solve for boundary condition: lower right corner, both faces exchange heat
    
    D, flux_x, flux_y = D_interior(T,p) #Get interior D matrix and solved flux values 
    
    #Left Edge (x=0,i=0, interior j=D[i=0, j=1:-1]); insulated
    D[0,1:-1] =  2* flux_x[0,1:-1]/p.dx + (flux_y[0,1:] - flux_y[0,:-1]) /p.dy  

    #Right Edge (x=L,i=-1 or D[-1:,]); cooled
    D[-1,1:-1] = 2*( -flux_x[-1,1:-1] - q_loss(T[-1,1:-1], p) ) / p.dx + (flux_y[-1,1:] - flux_y[-1,:-1]) / p.dy

    #Bottom Edge (y=0, j=0); cooled
    D[1:-1,0] = 2*( flux_y[1:-1,0] - q_loss(T[1:-1,0], p) ) / p.dy + (flux_x[1:,0] - flux_x[:-1,0]) / p.dx

    #Top Edge (y=H, j=-1); insulated q_loss = 0
    D[1:-1,-1] = -2*flux_y[1:-1,-1]/p.dy + (flux_x[1:,-1] - flux_x[:-1,-1]) / p.dx

    #Bottome Right Corner; cooled right and bottom
    D[-1,0] = 2* (-flux_x[-1,0] - q_loss(T[-1,0], p)) / p.dx + 2* (flux_y[-1,0] - q_loss(T[-1,0], p)) / p.dy

    #Bottom Left Corner; insulated left and cooled bottom
    D[0,0] = 2*flux_x[0,0]/p.dx + 2* (flux_y[0,0] - q_loss(T[0,0], p)) / p.dy

    #Top Left Corner; insulated left and top
    D[0,-1] = 2*flux_x[0,-1]/p.dx + 2*(-flux_y[0,-1]) / p.dy

    #Top Right Corner; insulated top and cooled right
    D[-1,-1] = 2*(-flux_x[-1,-1] - q_loss(T[-1,-1], p)) /p.dx + 2*(-flux_y[-1,-1]) / p.dy

    return D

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
        plt.show()

    return p,T
    
'''
Solves div(k(T) gradien(T)) + q_base = 0
using Picard iteration
'''
def picard_ss(
    p,
    T_init = None, #Initial T grid
    resi_tol = 1e-6, #Residual tolerance
    tol_dT = 1e-5, #Temperature update tolerance
    omega = 1.0, #Relaxation factor
    max_iter = 200,
):
    Nx, Ny = p.Nx, p.Ny #rename variables for ease
    T = grid_T(p) if T_init is None else T_init.copy() #Initialize T grid using function or copy input T grid

    res_hist, dT_hist = [], [] #Initialize histories for residuals and dT

    for m in range(1,max_iter+1): #Picard for loop
        k = k_(T,p) #Solve for current (lagged) k values
        
        #Similar to slicing for flux in problem 1 Dij. slice for gx,gy variables
        gx = 0.5 * (k[:-1,:] + k[1:,:]) / p.dx**2
        gy = 0.5 * (k[:,:-1] + k[:,1:]) / p.dy**2

        # Initialize neighbor conduction grids with zeros (out-of-bounds edges stay 0.0)
        right = np.zeros((Nx, Ny), dtype=float)
        left  = np.zeros((Nx, Ny), dtype=float)
        top   = np.zeros((Nx, Ny), dtype=float)
        bot   = np.zeros((Nx, Ny), dtype=float)

        right[:-1, :] = -gx   # i+1
        left[1:, :]   = -gx   # i-1
        top[:, :-1]   = -gy   # j+1
        bot[:, 1:]    = -gy   # j-1
        
        #Half control vloume multiplies conduction on edge cases
        right[0,:] *= 2.0 ; left[-1,:] *= 2.0
        top[:,0] *= 2.0 ; bot[:,-1] *= 2.0

        h_eff = p.h + hr(T,p) #Effective convection
        main = -(right + left + top + bot) #Main diagonal = sum of conduction weights + cooling
        main[-1,:] += 2.0 * h_eff[-1,:] / p.dx #Right edge coooling
        main[:,0] += 2.0 * h_eff[:,0] / p.dy #Bottom edge cooling        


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

        #Assemble b matrix, starting with all having q_gen
        b = np.full((Nx, Ny), p.q_base, dtype=float)
        b[-1, :] += (2.0 * h_eff[-1, :] / p.dx) * p.T_inf #Right Edge Cooling
        b[:, 0]  += (2.0 * h_eff[:, 0] / p.dy) * p.T_inf #Bottom Edge cooling

        #Solve ilnear system and then apply relaxation ratio
        T_star = spsolve(A, b.ravel()).reshape((Nx, Ny))
        T_next = T + omega * (T_star - T)

        # 7. Compute temperature update and true nonlinear residual
        max_dT = np.max(np.abs(T_next - T)) #Temperature update
        R_nonlinear = D_complete(T_next, p) + p.q_base #Compute non linear residue
        rel_res = np.max(np.abs(R_nonlinear)) / p.q_base #Find relative residue

        #Add to histories
        dT_hist.append(max_dT) 
        res_hist.append(rel_res)
        
        T = T_next #Update T^m

        if rel_res < resi_tol and max_dT < tol_dT: #Check if both residue and temperature update targets are me
            break
    else:
        print(f"Warning: Picard did not converge within {max_iter} iterations.")

    #Create dictiorany of histories and information of picard iteration
    info = {
        "iterations": len(res_hist),
        "res_hist": np.array(res_hist),
        "dT_hist": np.array(dT_hist),
        "final_rel_res": res_hist[-1],
        "final_dT": dT_hist[-1],
    }
    return T, info   


'''
Running question 3
Run picard iteration using residual target of 1e-6
and update target of 1e-5 K
Residual normalization takes Dij at T and adds q_gen
normalized by volumetric q_gen
'''

def run_q3(plot = True):
    #Baseline linear solution frtom problem 2 (beta = 0.0, eps = 0.0) used as initial guess
    p_q2, T_q2 = steady_state(N=41, plot = False) #get parameters and T grid from steady state function solver. don't plot

    cases = {"base": parameters(beta=0.0, eps=0.0, h=50, Nx=41) , 
            "Case 1": parameters(beta=0.0, eps=0.8, h=50, Nx=41),
            "Case 2": parameters(beta=0.01, eps=0.0, h=50, Nx=41),
            "Case 3": parameters(beta=0.01, eps=0.8, h=50, Nx=41),}

    #Initialize list/dictionaries to retain histories of case runs
    summary_rows=[]
    histories = {}
    solutions = {}

    for c in cases:
        p = cases[c]
        if p.beta == 0.0 and p.eps == 0.0: #Direct linear solve from Q2 (0 PIcard iteration)
            T_sol = T_q2
            n_iter = 0 #No picard iteration
            final_res = np.max(np.abs(D_complete(T_sol,p) + p.q_base)) / p.q_base
            final_dT = 0.0 #Reference so update is 0
        else: #Run picard iteration on the three cases, using base T as initial guess
            T_sol, info = picard_ss(p, T_init=T_q2)
            n_iter = info["iterations"]
            final_res = info["final_rel_res"]
            final_dT = info["final_dT"]
            histories[c] = info

        solutions[c] = (p, T_sol)
        summary_rows.append({
            "Model Case": c,
            "T_max [K]": np.max(T_sol),
            "T_min [K]": np.min(T_sol),
            "Picard Iterations": n_iter,
            "Final Rel. Residual": f"{final_res:.2e}",
            "Final Max dT [K]": f"{final_dT:.2e}",
        })

    df_q3 = pd.DataFrame(summary_rows)
    print("\nQuestion 3.3: Steady-State Model Comparison")
    print(df_q3.to_string(index=False))

    #Residual & temperature-update convergence plot
    if plot:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))

        for label, info in histories.items():
            iters = np.arange(1, info["iterations"] + 1)
            ax1.semilogy(iters, info["res_hist"], "o-", markersize=4, label=label)
            ax2.semilogy(iters, info["dT_hist"], "s-", markersize=4, label=label)

        ax1.axhline(1e-6, color="k", linestyle="--", linewidth=1.1, label="Residual Tol ($10^{-6}$)")
        ax1.set_xlabel("Picard Iteration $m$")
        ax1.set_ylabel("Normalized Nonlinear Residual $r_{\\mathrm{norm}}$")
        ax1.set_title("Question 3.2: Nonlinear Residual Convergence")
        ax1.grid(True, which="both", alpha=0.3)
        ax1.legend(fontsize=8)

        ax2.axhline(1e-5, color="k", linestyle="--", linewidth=1.1, label="Update Tol ($10^{-5}$ K)")
        ax2.set_xlabel("Picard Iteration $m$")
        ax2.set_ylabel("Max Update $\\max |T^{(m+1)} - T^{(m)}|$ [K]")
        ax2.set_title("Temperature Update Convergence")
        ax2.grid(True, which="both", alpha=0.3)
        ax2.legend(fontsize=8)

        plt.tight_layout()
        plt.savefig("Q3_2.png")
        print("Plot saved as Q3_2.png")
        plt.show()

    return df_q3, solutions

def main():
    run_q3()
    

if __name__ == "__main__":
    main()