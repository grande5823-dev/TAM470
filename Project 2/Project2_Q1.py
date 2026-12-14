from types import SimpleNamespace
import time
import numpy as np
from matplotlib import pyplot as plt
import math
from functools import reduce
import pandas as pd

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

'''
Compute maximum stable timestep for Forward Euler using 1-cij >= 0
Must hold for interior nodes, edge nodes, and corner nodes
Finding maximum timestep and then multiply by SF, default 0.8,
to stay with safe range
Optional display max dt value
'''
def compute_stable_dt(T,p, disp=False):
    k = k_(T,p) #get k values for T grid

    #-----Same as was done for interior nodes in Dij
    k_i = k[:-1,:] #All rows except the last (i=0,1,2,...Nx-2)
    k_i_plus = k[1:,:] #All rows except the first one (i=1,2,3...Nx-1)
    k_half_x = 0.5 * (k_i + k_i_plus) #matrix for k_i+half,j
    
    k_j = k[:,:-1]; k_j_plus = k[:,1:]
    k_half_y = 0.5 * (k_j + k_j_plus)
    #-----

    #New matrix which hold cij value for each node
    rate = np.zeros_like(T)

    #Rates for interoir conduction
    rate[1:-1,:] += (k_half_x[1:,:] + k_half_x[:-1,:]) / p.dx**2
    rate[:,1:-1] += (k_half_y[:,1:] + k_half_y[:,:-1]) / p.dy**2

    #Half/Quarter control volume conduction on edges
    rate[0,:] += 2 * k_half_x[0,:] / p.dx**2 #Left Edge
    rate[-1,:] += 2 * k_half_x[-1,:] / p.dx**2 #Right Edge
    rate[:,0] += 2 * k_half_y[:,0] / p.dy**2 #Bottom edge
    rate[:,-1] += 2 * k_half_y[:,-1] / p.dy**2 #Top edge

    h_eff = p.h + hr(T,p) #Solving for effective convection/radiation loss i.e. h + h_r
    #Cooled boundaries (right and bottom edges)
    rate[-1,:] += 2 * h_eff[-1,:] / p.dx
    rate[:,0] += 2 * h_eff[:,0] / p.dy

    #cij = dt * rate / (rho * c_p) <= 1
    #Using max rate value to find max dt
    dt_max = (p.rho * p.c_p) / np.max(rate)
    if disp:
        print(f"Max dt = {dt_max:.4f}")
    return dt_max

'''
After finding dt_max using compute_stable_dt for given parameters setup,
use this function to find dt that is less than dt_max, but also snaps to set values
so that it lands evenly on the breakpoints
Also, use ratio of dt_max, helps reduce dt value and stay away from instability region
'''
def find_dt(dt_max, SF = 0.8, breakpoints=(600.0,1200.0,2400.0)):
    if dt_max <= 0:
        raise ValueError("dt_max must be positive")
    else:
        dt_max*=SF

    scale = 1E6 #Preserve up to microsecond precision in breakpoints
    scaled_bps = [int(round(bp*scale)) for bp in breakpoints] #Scaled up breakpoint values
    T_base = reduce(math.gcd, scaled_bps) / scale #Find Greatest Common Denominator and then unscale

    m = int(math.floor(T_base / dt_max)) + 1 #Round down T_base/dt_max and add 1 to ensure dt<dt_max
    dt = T_base / m #Solve for dt by reducing T_base out of equation
    return dt
    

'''
Forward Euler function
Checks to make sure chose dt value lands on desired time values of 600,1200 and t_end
otherwise, throw a ValueError
Then creates T grid, determines N steps and t values for steps
Solves for T_n+1 using equation 8 from project sheet
Includes sanity check where q_gen is 0, and should output T field where T=T_inf everywhere
Also keeps track of T history for chosen nodes
'''
def forward_euler(p, dt, t_end=2400, SF=0.8, sanity_check=False):

    breakpoints = [600,1200,float(t_end)] #Points where dt has to land
    for bp in breakpoints:
        n_steps = bp/dt
        if abs(n_steps - round(n_steps)) > 1e-9:
            raise ValueError(f"dt={dt} does not land evenly on breakpoint t = {bp} s.")
    
    T = grid_T(p)
    t = 0.0
    N = int(round(t_end/dt)) #N time steps

    x = np.linspace(0, p.L, p.Nx); y = np.linspace(0, p.H, p.Ny) #Grid coordinates
    ic = p.Nx//2 ; jc = p.Ny//2 #Centers: x = L/2, y = H/2

    #Create 1D history arrays
    t_hist = np.zeros(N+1)
    T_center = np.zeros(N+1) ; T_corner = np.zeros(N+1) ; T_max = np.zeros(N+1)
    x_max = np.zeros(N+1) ; y_max = np.zeros(N+1)

    #Initial states at t = 0
    T_center[0] = T[ic,jc] ; T_corner[0] = T[-1,0] #T[ic,jc] is center node; T[-1,0] is bottom right node
    T_max[0] = np.max(T)

    #.shape gets shape of T array (41,21) default
    #.argmax gets largest value if T array was flattened to 1D array
    #.unravel_index converts from 1D index back into 2D index for given grid shape
    idx_max = np.unravel_index(np.argmax(T), T.shape)
    
    x_max[0], y_max[0] = x[idx_max[0]], y[idx_max[1]] #Pulls index values for Tmax and appends respecively for x,y lengths
    
    for n in range(N): #From 0 to N-1
        t = round(n * dt, 10) #Rounding prevents float drift, value of t at timestep n

        q_gen = 0.0 if sanity_check else float(dq_dt3(t)) #If sanity check, q = 0, else solve using dq_dt3 function
        D = D_complete(T,p) #Solve for Dij matrix at given t and T grid
        T = T + (dt / (p.rho * p.c_p)) * (D + q_gen) #Solve for T_n+1 using equation8

        #Keepp histories of desired values
        t_hist[n+1] = round((n+1) * dt, 10) #Round to nearest tenth and append to time history array
        T_center[n+1] = T[ic,jc] ; T_corner[n+1] = T[-1,0]
        T_max[n+1] = np.max(T)
        idx_max = np.unravel_index(np.argmax(T), T.shape)
        x_max[n+1], y_max[n+1] = x[idx_max[0]], y[idx_max[1]]
    
        # Stop cleanly if an unstable dt causes blow-up (used in Question 1.4)
        if not np.all(np.isfinite(T)) or np.max(np.abs(T)) > 1e5:
            t_hist = t_hist[:n + 2]
            T_center = T_center[:n + 2]
            T_corner = T_corner[:n + 2]
            T_max = T_max[:n + 2]
            x_max = x_max[:n + 2]
            y_max = y_max[:n + 2]
            print(f"Unstable dt. End at t ~= {t_hist[-1]:.2f} s")
            break
    #Append histories into one dictionary for compactness        
    hist = {
        "t": t_hist,
        "T_center": T_center,
        "T_corner": T_corner,
        "T_max": T_max,
        "x_max": x_max,
        "y_max": y_max,
    }
    return T, hist

'''
Run all parts for outputs of Question 1
'''
def part1_3():
    '''
    Question 1.1/1.3
    
    Includes sanity check q_dddot = 0 and forward euler run
    w/ plotted histories of center node and bottom left node and Tmax node
    '''
    p = parameters()  # Default for Nx is 41
    T = grid_T(p) #Create temperature 2d grid
    dt_exact = compute_stable_dt(T,p, True) #find maximum stable timerstep dt, True parameter prints value
    dt = find_dt(dt_exact) #find "safe" stable timestep dt
    
    #Ungraded sanity check: must stay identically at T_inf = 298.15 K
    T_sanity, hist = forward_euler(p, dt, sanity_check=True)
    print(f"Sanity check max |T - T_inf| = {np.max(np.abs(T_sanity - p.T_inf)):.3e} K") #Should be ~0
    
    #Solve using forward euler method
    T_final, hist = forward_euler(p, dt)
    #print(f"dt = {dt:.6f} s | Final T_min = {np.min(T_final):.2f} K | Final T_max = {np.max(T_final):.2f} K")
    t = hist["t"] #Pull time values from history dictionary
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 7.5), sharex=True)
    
    # Plot 1: Center (L/2, H/2) and Lower-Right Cooled Corner (L, 0)
    ax1.plot(t, hist["T_center"], label=r"Center $(L/2, H/2)$", linewidth=2)
    ax1.plot(t, hist["T_corner"], label=r"Lower-right corner $(L, 0)$", linewidth=2)
    for bp in (600, 1200):
        ax1.axvline(bp, color="gray", linestyle="--", linewidth=1, alpha=0.7)
    ax1.set_ylabel("Temperature [K]")
    ax1.set_title(rf"Question 1.3: Point Temperature Histories (Nx={p.Nx}, dt$\approx${dt:.4f} s)")
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    
    # Plot 2: T_max(t) reported separately
    ax2.plot(t, hist["T_max"], label=r"Instantaneous $T_{\max}(t)$", color="tab:red", linewidth=2)
    for bp in (600, 1200):
        ax2.axvline(bp, color="gray", linestyle="--", linewidth=1, alpha=0.7)
    ax2.set_xlabel("Time $t$ [s]")
    ax2.set_ylabel(r"$T_{\max}(t)$ [K]")
    ax2.set_title(r"Instantaneous Maximum Temperature $T_{\max}(t)$")
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    
    plt.tight_layout()
    plt.savefig("Question1.3.png")
    plt.show()

def part4():
    '''
    Question 1.4
    Using already found dt_exact, and find_dt function,
    pass SF values of 0.8 (stable) and (1.2) unstable to obtain dt
    values which land on breakpoint and for stable and unstable FE calculation
    Then plot
    '''
    p = parameters()  # Default for Nx is 41
    T = grid_T(p) #Create temperature 2d grid
    dt_exact = compute_stable_dt(T,p, True) #find maximum stable timerstep dt, True parameter prints value
    dt_stable = find_dt(dt_exact, SF=0.8)
    dt_unstable = find_dt(dt_exact, SF=1.2)
    
    _, hist_stable = forward_euler(p, dt_stable)
    _, hist_unstable = forward_euler(p, dt_unstable)
    
    '''
    print(f"dt_exact = {dt_exact:.4f} s")
    print(f"Stable dt   = {dt_stable:.4f} s | Final T_max = {hist_stable['T_max'][-1]:.2f} K")
    print(f"Unstable dt = {dt_unstable:.4f} s | Stopped at t = {hist_unstable['t'][-1]:.2f} s, |T_max| = {np.max(np.abs(hist_unstable['T_max'])):.2e} K")
    '''
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    
    # Left: Stable solution
    ax1.plot(hist_stable["t"], hist_stable["T_max"], label=rf"$T_{{\max}}(t)$ ($\Delta t \approx {dt_stable:.4f}$ s)", color="tab:blue", linewidth=2)
    ax1.set_xlabel("Time $t$ [s]")
    ax1.set_ylabel("Temperature [K]")
    ax1.set_title(r"Stable Explicit Run ($\Delta t < \Delta t_{\max}$)")
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    
    # Right: Unstable blow-up (log scale captures exponential growth before overflow)
    ax2.semilogy(hist_unstable["t"], np.abs(hist_unstable["T_max"]), label=rf"$|T_{{\max}}(t)|$ ($\Delta t \approx {dt_unstable:.4f}$ s)", color="tab:red", linewidth=2)
    ax2.set_xlabel("Time $t$ [s]")
    ax2.set_ylabel(r"$|T_{\max}(t)|$ [K] (log scale)")
    ax2.set_title(r"Unstable Explicit Run ($\Delta t > \Delta t_{\max}$)")
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    
    plt.tight_layout()
    plt.savefig("Question1.4.png")
    plt.show()

def part5():
    '''
    Question 1.5 Time-step refinement
    Knowing that max dt was found to be ~ 0.9207,
    use dt = [0.8,0.4,0.2] and reference of 0.05 (0.05 * 4 = 0.2; x4 smaller)
    and all are a common factor of breakpoints
    
    Convergence tolerance: 0.01 K on T_max(t)
    Convergence criteria based on Q5 max deltaT of less than 5 K
    Chosen so truncation error from time-step is less than 0.2% of 5K target
    
    Physical reference of thermocouples have typical uncertainty of 0.1-0.5 K, 
    making discretization nagligible
    '''
    
    p = parameters()
    dt_list = [0.8, 0.4, 0.2]
    dt_ref = 0.05
    
    _, hist_ref = forward_euler(p,dt_ref) #Solve using reference timestep
    T_max_ref = hist_ref["T_max"] #Array of max T history from reference timestep
    peak_ref = np.max(T_max_ref) #Maximum T value in reference solve
    
    tol_T = 1e-2 #Convergence tolerance
    
    rows = [] #Initialize list of dictionaries, each dictionray becomes one df row
    results = {} #Initialize dictionray to hold histories of results for each dt
    
    #Run each dt and record error metrics
    for idx, dt_test in enumerate(dt_list): #Bundle index (0,1,2) w/ dt (0.8,0.4,0.2) ; avoid index = 0, index =+ 1
        _, hist_test = forward_euler(p, dt_test) #Run FE solver for dt
        results[dt_test] = hist_test #Record hist dictionary in results dict
    
        #Index alignment because dt_test is an integer multiple of dt_ref
        stride = int(round(dt_test / dt_ref)) #Find the "step" value to line up reference with current dt (reference has same time points, but more in between points)
        err_t = np.abs(hist_test["T_max"] - T_max_ref[::stride]) #Use stride value to "step" and slice reference T_max and find abs errors for all points
    
        e_inf = np.max(err_t) #Find max absolute error
        e_peak = abs(np.max(hist_test["T_max"]) - peak_ref) #Find difference betwen max temps, not restricted to same time point
    
        #Find order p (error ratio)
        if idx ==0:
            order_p = np.nan #Can't find p without prev error and/or dt
        else:
            prev_dt = rows[idx-1]["dt [s]"]
            prev_err = rows[idx-1]["Max_err"]
            r = prev_dt / dt_test #Used to solve p
            order_p = np.log(prev_err / e_inf) / np.log(r) #p = ln(e_prev / e_curr) / ln(dt_prev / dt_curr)
        
        #Collect information into rows dictionary
        rows.append({
            "dt [s]": dt_test, #dt size
            "Peak T_max [K]": np.max(hist_test["T_max"]), #Peak T_max from run
            "Max_err": e_inf, #Max absolute error between T_max and reference
            "Peak_err": e_peak, #Max error between T_max and reference (not subject to same time point)
            "Order_p": order_p, #p value
            "Meets_Tol": e_inf <= tol_T, #True if max abs error is less than given tolerance
        })
    
    rows_df = pd.DataFrame(rows)
    print(f"Reference (dt = {dt_ref} s): Peak T_max = {peak_ref:.6f} K\n")
    print(rows_df.to_string(index=False))
    
    #Plotting
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    
    # Left subplot: Error vs. time across the full operating cycle
    for dt_test in rows_df["dt [s]"]:
        stride = int(round(dt_test / dt_ref))
        t_sub = results[dt_test]["t"]
        err_sub = np.abs(results[dt_test]["T_max"] - T_max_ref[::stride])
        ax1.plot(t_sub, err_sub, label=rf"$\Delta t = {dt_test}$ s", linewidth=1.8)
    
    ax1.axhline(tol_T, color="k", linestyle="--", linewidth=1.2, label=rf"Tolerance ({tol_T} K)")
    ax1.set_xlabel("Time $t$ [s]")
    ax1.set_ylabel("T_max Error [K]")
    ax1.set_title(r"Transient Error in $T_{\max}(t)$ vs. Reference ($\Delta t_{\mathrm{ref}} = 0.05$ s)")
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    
    # Right subplot: Log-log convergence plot confirming O(dt^1) slope
    ax2.loglog(rows_df["dt [s]"], rows_df["Max_err"], "o-", linewidth=2, markersize=7, label=r"Max $|e|$")
    ref_line = rows_df["Max_err"].iloc[0] * (rows_df["dt [s]"] / rows_df["dt [s]"].iloc[0])**1
    ax2.loglog(rows_df["dt [s]"], ref_line, "k--", linewidth=1.3, label=r"First-order $O(h)$")
    ax2.axhline(tol_T, color="tab:red", linestyle=":", linewidth=1.3, label=rf"Tolerance ({tol_T} K)")
    ax2.set_xlabel(r"Time step $\Delta t$ [s]")
    ax2.set_ylabel("Max T_max Error [K]")
    ax2.set_title("Forward Euler Time-Step Convergence")
    ax2.grid(True, which="both", alpha=0.3)
    ax2.legend()
    
    plt.tight_layout()
    plt.savefig("Question1.5.png")
    plt.show()

def main():
    part1_3()
    part4()
    part5()

if __name__ == "__main__":
    main()