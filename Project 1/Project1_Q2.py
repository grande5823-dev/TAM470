from types import SimpleNamespace
import numpy as np
from matplotlib import pyplot as plt
import sympy as sp

#Function for paramaeters
#By setting up in SimpleNamespace, can later be called using prefix of variable chose (see initialize for p.___)
def parameters(h):
  theta1 = 10; theta2 = 25 #degrees
  t_end = 60 #Final time, s
  #h = 0.01 #Time step size
  #N = 4 #Number of time steps to take

  p = SimpleNamespace(
      #System Parameters
      m1 = 100, #kg
      m2 = 200, #kg
      L01 = 8, #m
      L02 = 3, #m
      k1 = 2e6, #N/m
      k2 = 1.3e5, #N/m
      g = 9.81, #m/s^2
      #Initial Conditions
      theta1 = np.deg2rad(10), #rad
      theta2 = np.deg2rad(25), #rad
      T1 = 2533, #N
      T2 = 1631, #N
      vh = 8/60, #m/s
      h = h,
      t_end = t_end,
      ax = 0.5, #m/s
      vmax = 1, #m/s
      D = 10, #m
      #Time intervals
      t2 = 10, #s
      ts = 12, #s
  )
  return p

#initialize initial positions and velocities
#x1,y1,x2,y2,dx1,dy1,dx2,dy2
def initialize(h):
  p = parameters(h)

  r1 = p.L01 + p.T1/p.k1; r2 = p.L02 + p.T2/p.k2 #m
  x1,y1 = r1*(np.sin(p.theta1)), r1*(-np.cos(p.theta1)) #Solving for x1,y1
  x2,y2 = r2*(np.sin(p.theta2)), r2*(-np.cos(p.theta2)) #Solving for x2,y2, relative to vertical
  x2 = x2+x1; y2 = y2+y1 #Add found values for x1 and y1 to values of x2 and y2 for total displacement

  dx1,dy1 = p.vh*(-np.sin(p.theta1)), p.vh*(np.cos(p.theta1))
  dx2,dy2 = p.vh*(-np.sin(p.theta1)), p.vh*(np.cos(p.theta1)) #According to value table from Question 2

  N = int(round(p.t_end/h)) #Rounded to prevent precision errors
  t = np.linspace(0, N*h, N+1, endpoint=True) # Time values
  u = np.zeros((N+1, 8), dtype=float) # Initialize the solution

  #Solve for initial u vector
  u[0] = [x1, y1, x2, y2, dx1, dy1, dx2, dy2]
  return t,u

#Function for prescribed motion
def x0(t,p):
  t1 = p.vmax / p.ax #Solving for t1 given parameter values

  #Condition list for piecewise prescribed motion
  condlist = [
      t<=t1,
      (t>t1) & (t<=p.t2),
      (t>p.t2) & (t<=p.ts),
  ]

  #Values of x(t) in piecewise format
  funclist = [
      lambda t: 0.5 * p.ax *t**2,
      lambda t: 0.5*p.ax*t1**2 + p.vmax*(t-t1),
      lambda t: p.D - 0.5*p.ax*(p.ts - t)**2,
      lambda t: p.D
  ]

  return np.piecewise(t, condlist, funclist)

#RHS of u' = f(u,t)
#output RHS in terms of u1'--u8'
def f(u,t,h,p):
  # Safe negative time check for both scalars and arrays
  if np.any(np.asarray(t) < 0.0):
    raise ValueError("t must be greater than or equal to 0")

  xo = x0(t,p) #Determine current prescribed position

  #Evaluate L1 and L2
  L1 = np.sqrt( (u[0]-xo)**2 + u[1]**2 )
  L2 = np.sqrt( (u[2]-u[0])**2 + (u[3]-u[1])**2 )

  #Solve for u' given equations of motion and first order odes
  du1 = u[4]; du2 = u[5]; du3 = u[6]; du4 = u[7]
  du5 = -p.k1/p.m1 * (1-p.L01/L1) * (u[0]-xo) + (p.k2 / p.m1) * (1 - p.L02 / L2) * (u[2] - u[0])
  du6 = -p.g - p.k2/p.m1 * (1-p.L02/L2) * (u[1]-u[3]) - p.k1/p.m1 * (1-p.L01/L1)*u[1]
  du7 = -p.k2/p.m2 * (1-p.L02/L2) * (u[2]-u[0])
  du8 = p.k2/p.m2 * (1-p.L02/L2) * (u[1]-u[3]) - p.g

  #Put all solved values into one array for output
  u_ = np.array([du1,du2,du3,du4,du5,du6,du7,du8])
  return u_

def energy(t,u,h):
  p = parameters(h)
  xo = x0(t,p)

  if u.ndim == 1: #Handles u array if only has dimension 1xn
    x1, y1, x2, y2 = u[0], u[1], u[2], u[3]
    vx1, vy1, vx2, vy2 = u[4], u[5], u[6], u[7]
  else: #Handles pulling respective values of u matrix with more than 1 row
    x1, y1, x2, y2 = u[:, 0], u[:, 1], u[:, 2], u[:, 3]
    vx1, vy1, vx2, vy2 = u[:, 4], u[:, 5], u[:, 6], u[:, 7]

  L1 = np.sqrt( (x1-xo)**2 + y1**2 )
  L2 = np.sqrt( (x2-x1)**2 + (y2-y1)**2 )
  v1_sq = vx1**2 + vy1**2 #Kept as sqaure root, does not get squared in energy equation
  v2_sq = vx2**2 + vy2**2

  E = 0.5*p.m1*v1_sq + 0.5*p.m2*v2_sq + 0.5*p.k1*(L1-p.L01)**2 + 0.5*p.k2*(L2-p.L02)**2 + p.m1*p.g*y1 + p.m2*p.g*y2
  return E

def rk4_safe(t,u,h):
  u=u.copy() #Avoids overwriting
  p=parameters(h)
  N=len(t) - 1 #Number of steps
  max_val = 1e3 #Set max value for values of u_n+1 to prevent extremely large value or errors in computing
  valid_steps = len(t)

  try:
    with np.errstate(over="raise", invalid="raise"):
      for n in range(N):
        un = u[n]; tn = t[n]; h = t[n+1] - tn

        #Common setup for RK4 method
        k1 = h*f(un,tn,h,p)
        k2 = h*f(un+0.5*k1,tn+0.5*h,h,p)
        k3 = h*f(un+0.5*k2,tn+0.5*h,h,p)
        k4 = h*f(un+k3,tn+h,h,p)

        #Solve for u_n+1
        u[n+1] = un + k1/6 + (k2+k3)/3 +k4/6

        #Check that values aren't blowing up over max_val set for u_n+1
        if np.max(np.abs(u[n+1])) > max_val:
          print(f"RK4 instability detected at step n={n+1} (t={t[n+1]:.4f}s): "
          f"max state = {np.max(np.abs(u[n+1])):.2e}")
          valid_steps = n+1
          break

  except FloatingPointError as e:
    print(f"[Error] Numerical overflow as step n={n+1} (t={t[n+1]:.4f}s: {e})")
    valid_steps = n+1

  return t[:valid_steps], u[:valid_steps]

def leapfrog_safe(t,u,h):
  u=u.copy() #Avoids overwriting
  p = parameters(h)
  N = len(t)-1 #Number of steps
  max_val = 1e3 #Set max value for values of u_n+1 to prevent extremely large value or errors in computing
  valid_steps = len(t)

  try:
    with np.errstate(over="raise", invalid="raise"):
      #Find starting u[1] rk2 midpoint step
      k1 = f(u[0],t[0] , h,p)
      k2 = f(u[0]+0.5*h*k1,t[0]+0.5*h , h,p)
      u[1] = u[0] + h*k2

      #Check that values aren't blowing up over max_val set for the first rk2 midpoint step
      if np.max(np.abs(u[1])) > max_val:
        print(f"Leapfrog instability detected at step n={n+1} (t={t[n+1]:.4f}s): "
        f"max state = {np.max(np.abs(u[n+1])):.2e}")
        return t[:1], u[:1]

      for n in range(1,N):
        un = u[n]; tn = t[n]; h = t[n+1] - tn
        u[n+1] = u[n-1] + 2*h*f(un,tn , h,p)

        #Check that values aren't blowing up over max_val set for u_n+1
        if np.max(np.abs(u[n+1])) > max_val:
          print(f"Leapfrog instability detected at step n={n+1} (t={t[n+1]:.4f}s): "
          f"max state = {np.max(np.abs(u[n+1])):.2e}")
          valid_steps = n+1
          break

  except FloatingPointError as e:
    print(f"[Error] Numerical overflow as step n={n+1} (t={t[n+1]:.4f}s: {e})")
    valid_steps = n + 1

  return t[:valid_steps], u[:valid_steps]

def find_w_max():
  #Define variables
  u1,u2,u3,u4,u5,u6,u7,u8 = sp.symbols('u1 u2 u3 u4 u5 u6 u7 u8')
  vars = sp.Matrix([u1,u2,u3,u4,u5,u6,u7,u8])

  #Pull initial values
  p = parameters(0.0002)
  xo = p.D

  #Setting intermediate variables
  L1 = sp.sqrt((u1-xo)**2 + u2**2); L2 = sp.sqrt((u3-u1)**2 + (u4-u2)**2)

  #Setting up functions for u'
  f1 = u5; f2=u6; f3=u7; f4=u8
  f5 = -p.k1/p.m1 * (1-p.L01/L1) * (u1-xo) + (p.k2 / p.m1) * (1 - p.L02 / L2) * (u3 - u1)
  f6 = -p.g - p.k2/p.m1 * (1-p.L02/L2) * (u2-u4) - p.k1/p.m1 * (1-p.L01/L1)*u2
  f7 = -p.k2/p.m2 * (1-p.L02/L2) * (u3-u1)
  f8 = p.k2/p.m2 * (1-p.L02/L2) * (u2-u4) - p.g

  F = sp.Matrix([f1,f2,f3,f4,f5,f6,f7,f8]) #Matrix u'

  #Solve for Jacbobian
  J_sym = F.jacobian(vars)

  #Solving for equilibrium solution
  L1_eq = p.L01 + (p.m1 + p.m2) * p.g / p.k1
  L2_eq = p.L02 + p.m2 * p.g / p.k2
  eq_subs = {u1: p.D, u2: -L1_eq, u3: p.D, u4: -L1_eq - L2_eq,
            u5: 0, u6: 0, u7: 0, u8: 0}

  #Substitute equilibrium values in Jacobian
  J = np.array(J_sym.subs(eq_subs), dtype=float)
  eigvals = np.linalg.eigvals(J) #Solve for eigenvalues
  w_max = np.max(np.abs(eigvals)) #Solve for w_max
  print(f"Leapfrog (need h * w_max < 1): h_max = {1.0/w_max:.6f}")
  print(f"RK4 (need h * w_max < sqrt(8)): h_max = {np.sqrt(8)/w_max:.6f}")

def run_case_a(h):
  #Solving system using rk4 method with h=0.0002
  #Used as reference for energy plotting
  h_ref = 0.0002
  t_ref,u_ref = initialize(h_ref)
  t_rk_ref, u_rk_ref = rk4_safe(t_ref,u_ref,h_ref)
  E_rk_ref = energy(t_rk_ref,u_rk_ref,h_ref)

  #Solving systems with rk4 and leapfrog methods
  #Leapfrog method start with rk2 midpoint
  t,u = initialize(h)
  t_lf, u_lf = leapfrog_safe(t,u,h)
  t_rk, u_rk = rk4_safe(t,u,h)

  #Solving for energy of systems at timepoints
  E_t_lf = energy(t_lf,u_lf,h) #Energy using leapfrog method
  E_t_rk = energy(t_rk,u_rk,h) #Energy using rk4 method
  E_0 = energy(t[0],u[0],h) #Energy at t=0
  #E = E_0*np.ones(len(t)) #Energy at t=0, full array for subtraction

  E_ref_lf = np.interp(t_lf,t_rk_ref,E_rk_ref) #Energy values using rk4 method with timestep 0.0002 as reference
  E_ref_rk = np.interp(t_rk, t_rk_ref, E_rk_ref)

  fig, (ax1,ax2) = plt.subplots(2,1,figsize=(6,8), sharex = True)

  ax1.plot(t_lf,E_t_lf-E_0, label = "Leapfrog")
  ax1.plot(t_rk,E_t_rk-E_0, label = "RK4")
  ax1.set_ylabel(r"$E(t)-E(0)$ [J]")
  ax1.set_title(f"Case A: System Energy and Energy Error ($h = {h}$ s)")
  ax1.axvline(12.0, color="k", linestyle="--", linewidth=1.2, label=r"Trolley stop ($t_s = 12$ s)")
  ax1.legend()
  ax1.grid(True, alpha=0.3)

  ax2.plot(t_lf,(E_t_lf-E_ref_lf), label = "Leapfrog Error")
  ax2.plot(t_rk,(E_t_rk-E_ref_rk), label = "RK4 Error")
  ax2.set_ylabel(r"$E(t) - E_{ref}(t)$ [J]")
  ax2.set_xlabel(r"Time $t$ [s]")
  ax2.axvline(12.0, color="k", linestyle="--", linewidth=1.2, label=r"Trolley stop ($t_s = 12$ s)")
  ax2.legend()
  ax2.grid(True, alpha=0.3)

  fig.savefig(f"Case A: h = {h}.png", dpi=300, bbox_inches="tight")

def run_rk4_stability(h):
  #Solving system using rk4 method with h=0.0002
  #Used as reference for energy plotting
  h_ref = 0.0002
  t_ref,u_ref = initialize(h_ref)
  t_rk_ref, u_rk_ref = rk4_safe(t_ref,u_ref,h_ref)
  E_rk_ref = energy(t_rk_ref,u_rk_ref,h_ref)

  #Solving systems with rk4 and leapfrog methods
  #Leapfrog method start with rk2 midpoint
  t,u = initialize(h)
  t_rk, u_rk = rk4_safe(t,u,h)

  #Solving for energy of systems at timepoints
  E_t_rk = energy(t_rk,u_rk,h) #Energy using rk4 method
  E_0 = energy(t[0],u[0],h) #Energy at t=0

  E_ref_rk = np.interp(t_rk, t_rk_ref, E_rk_ref)

  fig, (ax1,ax2) = plt.subplots(2,1,figsize=(6,8), sharex = True)

  ax1.plot(t_rk,E_t_rk-E_0, label = "RK4")
  ax1.set_ylabel(r"$E(t)-E(0)$ [J]")
  ax1.set_title(f"Case A: System Energy and Energy Error ($h = {h}$ s)")
  ax1.axvline(12.0, color="k", linestyle="--", linewidth=1.2, label=r"Trolley stop ($t_s = 12$ s)")
  ax1.legend()
  ax1.grid(True, alpha=0.3)

  ax2.plot(t_rk,(E_t_rk-E_ref_rk), label = "RK4 Error")
  ax2.set_ylabel(r"$E(t) - E_{ref}(t)$ [J]")
  ax2.set_xlabel(r"Time $t$ [s]")
  ax2.axvline(12.0, color="k", linestyle="--", linewidth=1.2, label=r"Trolley stop ($t_s = 12$ s)")
  ax2.legend()
  ax2.grid(True, alpha=0.3)
  fig.savefig(f"RK4 Stability Test: h = {h}.png", dpi=300, bbox_inches="tight")

def run_leapfrog_stability(h):
  #Solving system using rk4 method with h=0.0002
  #Used as reference for energy plotting
  h_ref = 0.0002
  t_ref,u_ref = initialize(h_ref)
  t_rk_ref, u_rk_ref = rk4_safe(t_ref,u_ref,h_ref)
  E_rk_ref = energy(t_rk_ref,u_rk_ref,h_ref)

  #Solving systems with rk4 and leapfrog methods
  #Leapfrog method start with rk2 midpoint
  t,u = initialize(h)
  t_lf, u_lf = leapfrog_safe(t,u,h)

  #Solving for energy of systems at timepoints
  E_t_lf = energy(t_lf,u_lf,h) #Energy using leapfrog method
  E_0 = energy(t[0],u[0],h) #Energy at t=0

  E_ref_lf = np.interp(t_lf,t_rk_ref,E_rk_ref) #Energy values using rk4 method with timestep 0.0002 as reference

  fig, (ax1,ax2) = plt.subplots(2,1,figsize=(6,8), sharex = True)

  ax1.plot(t_lf,E_t_lf-E_0, label = "Leapfrog")
  ax1.set_ylabel(r"$E(t)-E(0)$ [J]")
  ax1.set_title(f"Case A: System Energy and Energy Error ($h = {h}$ s)")
  ax1.axvline(12.0, color="k", linestyle="--", linewidth=1.2, label=r"Trolley stop ($t_s = 12$ s)")
  ax1.legend()
  ax1.grid(True, alpha=0.3)

  ax2.plot(t_lf,(E_t_lf-E_ref_lf), label = "Leapfrog Error")
  ax2.set_ylabel(r"$E(t) - E_{ref}(t)$ [J]")
  ax2.set_xlabel(r"Time $t$ [s]")
  ax2.axvline(12.0, color="k", linestyle="--", linewidth=1.2, label=r"Trolley stop ($t_s = 12$ s)")
  ax2.legend()
  ax2.grid(True, alpha=0.3)
  fig.savefig(f"Leapfrog Stability Test: h = {h}.png", dpi=300, bbox_inches="tight")

def time_average(t,y,dt,h):
  #Average y over sucessive timer intervals of width dt
  steps = max(1, int(round(dt/h))) #Establish grid points per interval, e.g. if h=0.01, dt = 0.05, there will be 5 points per interval
  n_bins = len(t) // steps #Number of full intervals. will have some leftover without error if division would have fractional remainder
  '''
  t_avg = t[:n_bins * steps] #Trimming t array to only have full intervals. i.e., gets rid of remainder
  t_avg = t_avg.reshape(n_bins, steps) #Rearrange 1D array into 2D table where n_bins are the rows and steps are columns
  t_avg = t_avg.mean(axis=1) #Averages columns for respective rows to collapse into 1D array of length n_bins
  '''
  t_avg = t[:n_bins*steps].reshape(n_bins, steps).mean(axis=1)
  y_avg = y[:n_bins * steps].reshape(n_bins, steps).mean(axis=1)
  return t_avg, y_avg

def run_leapfrog_average(h, dt = 0.5):
  #Solving system using rk4 method with h=0.0002
  #Used as reference for energy plotting
  h_ref = 0.0002
  t_ref,u_ref = initialize(h_ref)
  t_rk_ref, u_rk_ref = rk4_safe(t_ref,u_ref,h_ref)
  E_rk_ref = energy(t_rk_ref,u_rk_ref,h_ref)

  #Solving systems with rk4 and leapfrog methods
  #Leapfrog method start with rk2 midpoint
  t,u = initialize(h)
  t_lf, u_lf = leapfrog_safe(t,u,h)
  t_rk, u_rk = rk4_safe(t,u,h)

  #Solving for energy of systems at timepoints
  E_t_lf = energy(t_lf,u_lf,h) #Energy using leapfrog method
  E_t_rk = energy(t_rk,u_rk,h) #Energy using rk4 method
  E_0 = energy(t[0],u[0],h) #Energy at t=0
  #E = E_0*np.ones(len(t)) #Energy at t=0, full array for subtraction

  E_ref_lf = np.interp(t_lf,t_rk_ref,E_rk_ref) #Energy values using rk4 method with timestep 0.0002 as reference
  E_ref_rk = np.interp(t_rk, t_rk_ref, E_rk_ref)

  fig, (ax1,ax2) = plt.subplots(2,1,figsize=(6,8), sharex = True)

  #Masking to get value only after t >=12 s
  #When xo prescribed motion stays the same
  mask_lf = t_lf>=12
  mask_rk = t_rk>=12

  #Time-average Leapfrog energy and error over dt intervals
  t_lf_avg, E_t_lf_avg = time_average(t_lf[mask_lf],E_t_lf[mask_lf],dt,h)
  _, E_err_lf_avg = time_average(t_lf[mask_lf],E_t_lf[mask_lf] - E_ref_lf[mask_lf],dt,h)

  ax1.plot(t_lf_avg,E_t_lf_avg-E_0, label = f"Leapfrog ({dt}s avg)")
  ax1.plot(t_rk[mask_rk],E_t_rk[mask_rk]-E_0, label = "RK4 (unaveraged)")
  ax1.set_ylabel(r"$E(t)-E(0)$ [J]")
  ax1.set_title(f"Case A: System Energy and Energy Error ($h = {h}$ s)")
  ax1.axvline(12.0, color="k", linestyle="--", linewidth=1.2, label=r"Trolley stop ($t_s = 12$ s)")
  ax1.legend()
  ax1.grid(True, alpha=0.3)

  ax2.plot(t_lf_avg,E_err_lf_avg, label = "Leapfrog Error")
  ax2.plot(t_rk[mask_rk],(E_t_rk[mask_rk]-E_ref_rk[mask_rk]), label = "RK4 Error")
  ax2.set_ylabel(r"$E(t) - E_{ref}(t)$ [J]")
  ax2.set_xlabel(r"Time $t$ [s]")
  ax2.axvline(12.0, color="k", linestyle="--", linewidth=1.2, label=r"Trolley stop ($t_s = 12$ s)")
  ax2.legend()
  ax2.grid(True, alpha=0.3)
  fig.savefig(f"Leapfrog Averaging Plot: h = {h}.png", dpi=300, bbox_inches="tight")

  

def main():
    run_case_a(0.005)
    run_case_a(0.0025)
    run_case_a(0.00125)
    find_w_max()
    run_leapfrog_stability(0.0068)
    run_leapfrog_stability(0.0069)
    run_rk4_stability(0.0193)
    run_rk4_stability(0.0194)
    run_rk4_stability(0.02)
    run_leapfrog_average(0.00125)
    run_leapfrog_average(0.005)

if __name__ == "__main__":
    main()