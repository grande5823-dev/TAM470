from types import SimpleNamespace
import time
import numpy as np
from matplotlib import pyplot as plt
from scipy.integrate import solve_ivp


def parameters(h=0.0025, k1=2e6, k2=1.3e5):
  p = SimpleNamespace(
      # System Parameters (Table 2 defaults; k1, k2 overridable for Part 2)
      m1=100.0, #kg
      m2=200.0, #kg
      L01=8.0, #m
      L02=3.0, #m
      k1=k1, #N/m
      k2=k2, #N/m
      g=9.81, #m/s^2
      # Initial Conditions
      theta1=np.deg2rad(10.0), #rad
      theta2=np.deg2rad(25.0), #rad
      T1=2533.0, #N
      T2=1631.0, #N
      # Time parameters
      h=h,
      t_end=60.0, #s
    )
  return p


def initialize(h, p):
  #Compute stretched lengths r1,r2
  r1 = p.L01 + p.T1 / p.k1 ; r2 = p.L02 + p.T2 / p.k2

  x1, y1 = r1 * np.sin(p.theta1), -r1 * np.cos(p.theta1) #Solving for x1,y1
  x2 = x1 + r2 * np.sin(p.theta2) ; y2 = y1 - r2 * np.cos(p.theta2)

  # Case B: system starts at rest (all initial velocities = 0)
  dx1, dy1, dx2, dy2 = 0.0, 0.0, 0.0, 0.0

  N = int(round(p.t_end / h)) #Rounded to prevent precision errors
  t = np.linspace(0.0, N * h, N + 1, endpoint=True) #Time values
  u = np.zeros((N + 1, 8), dtype=float) #Initialize the u array solution

  #Solve for initial u vector
  u[0] = [x1, y1, x2, y2, dx1, dy1, dx2, dy2]
  return t, u


def f(u, t, p):
  xo = 0.0  # Stationary trolley

  #Evaluate L1 and L2
  L1 = np.sqrt((u[0] - xo)**2 + u[1]**2)
  L2 = np.sqrt((u[2] - u[0])**2 + (u[3] - u[1])**2)

  #Solve for u' given equations of motion and first order odes
  du1 = u[4]; du2 = u[5]; du3 = u[6]; du4 = u[7]
  du5 = -p.k1/p.m1 * (1-p.L01/L1) * (u[0]-xo) + (p.k2 / p.m1) * (1 - p.L02 / L2) * (u[2] - u[0])
  du6 = -p.g - p.k2/p.m1 * (1-p.L02/L2) * (u[1]-u[3]) - p.k1/p.m1 * (1-p.L01/L1)*u[1]
  du7 = -p.k2/p.m2 * (1-p.L02/L2) * (u[2]-u[0])
  du8 = p.k2/p.m2 * (1-p.L02/L2) * (u[1]-u[3]) - p.g

  #Put all solved values into one array for output
  u_ = np.array([du1,du2,du3,du4,du5,du6,du7,du8])
  return u_


def energy(u, p):
  xo = 0.0  # Stationary trolley for Case B

  if u.ndim == 1: #Handles u array if only has dimension 1xn
      x1, y1, x2, y2 = u[0], u[1], u[2], u[3]
      vx1, vy1, vx2, vy2 = u[4], u[5], u[6], u[7]
  else: #Handles pulling respective values of u matrix with more than 1 row
      x1, y1, x2, y2 = u[:, 0], u[:, 1], u[:, 2], u[:, 3]
      vx1, vy1, vx2, vy2 = u[:, 4], u[:, 5], u[:, 6], u[:, 7]

  L1 = np.sqrt((x1 - xo)**2 + y1**2)
  L2 = np.sqrt((x2 - x1)**2 + (y2 - y1)**2)
  v1_sq = vx1**2 + vy1**2 #Kept as sqaure root, does not get squared in energy equation
  v2_sq = vx2**2 + vy2**2

  E = 0.5*p.m1*v1_sq + 0.5*p.m2*v2_sq + 0.5*p.k1*(L1-p.L01)**2 + 0.5*p.k2*(L2-p.L02)**2 + p.m1*p.g*y1 + p.m2*p.g*y2
  return E


def rk4_safe(t, u, h, p):
  u = u.copy() #Avoids overwriting
  N = len(t) - 1 #Number of steps
  max_val = 1e3 #Set max value for values of u_n+1 to prevent extremely large value or errors in computing
  valid_steps = len(t)

  try:
    with np.errstate(over="raise", invalid="raise"):
      for n in range(N):

        un = u[n]; tn = t[n]; h = t[n+1] - tn
        #Common setup for RK4 method
        k1 = h*f(un,tn,p)
        k2 = h*f(un+0.5*k1,tn+0.5*h,p)
        k3 = h*f(un+0.5*k2,tn+0.5*h,p)
        k4 = h*f(un+k3,tn+h,p)

        #Solve for u_n+1
        u[n+1] = un + k1/6 + (k2+k3)/3 +k4/6

        if np.max(np.abs(u[n + 1])) > max_val:
          print(f"RK4 instability at n={n+1} (t={t[n+1]:.4f}s)")
          valid_steps = n + 1
          break
  except FloatingPointError as e:
    print(f"[Error] Numerical overflow at n={n+1}: {e}")
    valid_steps = n + 1

  return t[:valid_steps], u[:valid_steps]


def leapfrog_safe(t, u, h, p):
  u = u.copy()
  N = len(t) - 1
  max_val = 1e3
  valid_steps = len(t)

  try:
    with np.errstate(over="raise", invalid="raise"):
      k1 = f(u[0], t[0], p)
      k2 = f(u[0] + 0.5 * h * k1, t[0] + 0.5 * h, p)
      u[1] = u[0] + h * k2

      if np.max(np.abs(u[1])) > max_val:
        print("Leapfrog instability at step n=1")
        return t[:1], u[:1]

      for n in range(1, N):
        un = u[n]; tn = t[n]; dt = t[n + 1] - tn
        u[n + 1] = u[n - 1] + 2.0 * dt * f(un, tn, p)

        if np.max(np.abs(u[n + 1])) > max_val:
          print(f"Leapfrog instability at n={n+1} (t={t[n+1]:.4f}s)")
          valid_steps = n + 1
          break
  except FloatingPointError as e:
    print(f"[Error] Numerical overflow at n={n+1}: {e}")
    valid_steps = n + 1

  return t[:valid_steps], u[:valid_steps]


def run_part1():
    h = 0.0025 #Fixed timestep
    p = parameters(h=h)
    t, u = initialize(h, p)
    u0 = u[0] #Set initial position values
    E0 = energy(u0, p) #Solve for initial energy

    #Solving using leapfrog and rk4 schemes
    t_rk4, u_rk4 = rk4_safe(t, u, h, p)
    t_lf, u_lf = leapfrog_safe(t, u, h, p)

    # SciPy solvers
    sol_rk45 = solve_ivp(lambda t_val, y_val: f(y_val, t_val, p), (0.0, p.t_end), u0, method="RK45")
    sol_radau = solve_ivp(lambda t_val, y_val: f(y_val, t_val, p), (0.0, p.t_end), u0, method="Radau")

    # Compute energies
    E_rk4 = energy(u_rk4, p) - E0
    E_lf = energy(u_lf, p) - E0
    E_rk45 = energy(sol_rk45.y.T, p) - E0
    E_radau = energy(sol_radau.y.T, p) - E0

    y_limits = [None, (-.025,.1)] #Tuple to run plotting with unzoomed and then zoomed ylim, otherwise rk45 difference dominates

    for ylim in y_limits:
        plt.figure(figsize=(6, 4))
        plt.plot(sol_rk45.t, E_rk45, label=f"RK45 (dt_avg = {60.0 / (len(sol_rk45.t) - 1):.5f} s)")
        plt.plot(sol_radau.t, E_radau, label=f"Radau (dt_avg = {60.0 / (len(sol_radau.t) - 1):.5f} s)")
        plt.plot(t_rk4, E_rk4, label=f"RK4 (h = {h} s)")
        plt.plot(t_lf, E_lf, alpha=0.75, label=f"Leapfrog (h = {h} s)")
        plt.xlabel(r"Time $t$ [s]")
        plt.ylabel(r"$E(t) - E(0)$ [J]")

        if ylim is not None:
            plt.ylim(ylim)
            plt.title("Case B: Energy Comparison (Zoomed)")
            filename = f"Energy Comparison: h = {h} (zoomed).png" #Filename for saving
        else:
            plt.title("Case B: Energy Comparison")
            filename = f"Energy Comparison: h = {h}.png"

        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(filename, dpi=300, bbox_inches="tight")
        plt.show()


#Run system with Case B values, but also changing stiffness values
def run_part2():
    stiffnesses = [1e6, 1e7, 1e8, 1e9] #Set stiffness values
    table_rows = []

    for k in stiffnesses:
        p = parameters(k1=k, k2=k) #Call parameters with changed stiffness values
        _, u = initialize(p.h, p) #Recomputing initial positions given changing stiffnesses
        u0 = u[0] #Set initial position values
        E0 = energy(u0, p) #Solve for initial energy

        fig, ax = plt.subplots(figsize=(6, 4))
        for method in ["RK45", "Radau"]:
            t_start = time.perf_counter() #Start tome for solvers
            sol = solve_ivp(lambda t_val, y_val: f(y_val, t_val, p), (0.0, p.t_end), u0, method=method) #Solve using ivp
            elapsed = time.perf_counter() - t_start #Determine elapsed time

            n_steps = len(sol.t) - 1 #Number of steps taken from ivp
            dt_avg = 60.0 / n_steps #Get average time step value 60s/timesteps
            E_diff = energy(sol.y.T, p) - E0

            table_rows.append((k, method, elapsed, n_steps, dt_avg))
            ax.plot(sol.t, E_diff, label=f"{method} (dt_avg={dt_avg:.2e} s, time={elapsed:.3f} s)")

        ax.set_xlabel(r"Time $t$ [s]")
        ax.set_ylabel(r"$E(t) - E(0)$ [J]")
        ax.set_title(rf"Case B Energy Drift ($k_1 = k_2 = 10^{{{int(np.log10(k))}}}$ N/m)")
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(f"Energy Drift: k1 = k2 = {k:g}.png", dpi=300, bbox_inches="tight")
        plt.show()

    # Print summary table of wall-clock time and average step size
    print(f"{'k [N/m]':<10} | {'Solver':<6} | {'Wall Time [s]':<14} | {'N_steps':<10} | {'dt_avg [s]':<12}")
    print("-" * 62)
    for k, method, elapsed, n_steps, dt_avg in table_rows:
        print(f"{k:<10.0e} | {method:<6} | {elapsed:<14.4f} | {n_steps:<10d} | {dt_avg:<12.4e}")

def main():
    run_part1()
    run_part2()

if __name__ == "__main__":
    main()