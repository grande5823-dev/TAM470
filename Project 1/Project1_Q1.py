import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import quad


#Solving for cd given alpha
def test_function(alpha):
  cp_min, alpha_min, cp_h, alpha_a = initialize()
  cp = calc_cp(alpha, cp_min, alpha_min, cp_h, alpha_a)
  cd = cp*np.cos(alpha)
  return cd


#Solving for relative value of cd for given interval using scipy.integrate.quad with eps abs and rel of 1e-12
def cd_ref(a,b):
  cp_min, alpha_min, cp_h, alpha_a = initialize()
  f = lambda alpha: calc_cp(alpha, cp_min, alpha_min, cp_h, alpha_a)*np.cos(alpha)
  cd, err = quad(f, a, b, epsabs=1e-12, epsrel=1e-12)
  return cd

#Solving for cp, given values are from piecewise function
def calc_cp(alpha, cp_min, alpha_min, cp_h, alpha_a):
  alpha = np.asarray(alpha)
  # Check domain bounds: raise exception if any point is out of [0, pi]
  if np.any(alpha < 0) or np.any(alpha > np.pi):
      raise ValueError(f"All alpha values must be in [0, pi]. Found values in range [{alpha.min()}, {alpha.max()}].")

  condlist = [
      alpha <= alpha_min,
      (alpha > alpha_min) & (alpha <= alpha_a),
      (alpha > alpha_a) & (alpha <= np.pi)
  ]

  funclist = [
      lambda a: 1.0 - (1.0 - cp_min) * (np.sin(0.5 * np.pi * a / alpha_min))**2,
      lambda a: cp_min + (cp_h - cp_min) * ((a - alpha_min) / (alpha_a - alpha_min))**2,
      lambda a: cp_h
  ]

  return np.piecewise(alpha, condlist, funclist)

def simpson_estimates(h, f_left,f_quarter, f_mid, f_threequarter, f_right):
  Si = h/6 * (f_left + 4*f_mid + f_right)
  Si_2 = h/12 * (f_left + 4*f_quarter + 2*f_mid + 4*f_threequarter + f_right)
  return Si, Si_2

def error_estimate(Si, Si_2):
  return np.abs(Si-Si_2)/15

def interval_accepted(err,h,a,b,eps):
  return err <= h/(b-a)*eps

def adaptive_quad(f,a,b,eps,max_levels=50):

  x_eval = [] #Every point where f is evaluated
  def f_recorded(x):
    x_eval.append(x)
    return f(x)

  integral = 0.0

  #Each interval is stored as (left end, width, f at left end, f at right end),
  #so its end values are never recomputed.
  to_check = [(a, b - a, f_recorded(a), f_recorded(b))]

  for level in range(max_levels):
      next_level = [] # Initialize an empty list

      for x_left, h, f_left, f_right in to_check:
        f_quarter = f_recorded(x_left + h/4)
        f_threequarter = f_recorded(x_left + 3*h/4)
        f_mid = f_recorded(x_left + h/2)  #The only new point for this interval.

        T_coarse, T_fine = simpson_estimates(h, f_left, f_quarter, f_mid, f_threequarter, f_right)
        err = error_estimate(T_coarse, T_fine)

        if interval_accepted(err, h, a, b, eps) or level == max_levels - 1:
            integral += T_fine
        else:
            next_level.append((x_left, h/2, f_left, f_mid))         #left half
            next_level.append((x_left + h/2, h/2, f_mid, f_right))  #right half

      to_check = next_level
      if len(to_check) == 0:  #Every interval has been accepted.
          break

  return integral, x_eval

#---------------------------------------------------------------------------------
# Plot the integrand and the points the method chose
#---------------------------------------------------------------------------------
def plot_evaluation_points(f, a, b, x_evaluated, eps):
    x = np.linspace(a, b, 2000)
    y = [f(xs) for xs in x]
    n = len(x_evaluated)
    fig, (ax, ax_pts) = plt.subplots(2, 1, figsize=(6, 4), sharex=True,
                                     gridspec_kw={"height_ratios": [3, 1]})
    ax.plot(x, y, "k", label="f(x)")
    ax.set_ylabel("f(x)")
    ax.set_title("Evaluation points, adaptive (eps = %.0e)" % eps)
    ax.legend(); ax.grid(alpha=0.3)

    # Bottom panel: one row of tick marks per rule, both with n points.
    ax_pts.plot(x_evaluated, np.ones(n), "r|", ms=12)

    # FIXED: Only set tick for position 1 since we only have one label
    ax_pts.set_yticks([1], ["adaptive (%d)" % n])
    ax_pts.set_ylim(0.6, 1.4)
    ax_pts.set_xlabel("x"); ax_pts.grid(alpha=0.3, axis="x")
    fig.tight_layout()
    return fig


#---------------------------------------------------------------------------------
# Plot error vs cost for the adaptive and uniform rules
#---------------------------------------------------------------------------------
def plot_error_vs_evaluations(err_adaptive, tolerances):
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.loglog(tolerances, err_adaptive, "o-", label="adaptive simpson's")
    ax.loglog(tolerances, tolerances, "k--", label=r"error = $\epsilon$")
    ax.set_xlabel(r'error = $\epsilon$'); ax.set_ylabel(r"$|c_D - c_{D,ref}|$")
    ax.set_title("Absolute error vs tolerance")
    ax.legend(); ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig("Error vs Evaluations.png", dpi=300, bbox_inches="tight")
    return fig


def initialize():
    a, b = -1.0, 1.0 # Limits of the integral
    exact = -0.56681975015  #Exact value of the integral from -1 to 1 (Moin, Example 3.3).
    tolerances = [1e-2, 1e-3, 1e-4, 1e-5, 1e-6]  #Tolerances for the error table.

    #A loose tolerance keeps the plot readable: the points cluster at the spike (x = 0)
    #and the dip (x = 0.5), where f changes rapidly.
    eps_plot = 1e-2
    return a, b, exact, tolerances, eps_plot

#Main function for running code in Google Colab
def run_adaptive_quad(a,b):
  cd_ = cd_ref(a,b) #Obtain exact value for cd
  tolerances = [1e-2, 1e-3, 1e-4, 1e-5, 1e-6]  #Tolerances for the error table.

  errors = [] #Initialize empty list for errors
  for tolerance in tolerances: #Run adaptive quadrature for all tolerance values
    integral, x_evaluated = adaptive_quad(test_function, a, b, tolerance)
    error = np.abs(integral - cd_) #Calculate absolute error between exact value and simpson's integral
    errors.append(error)
    if tolerance == 1e-6: #For plotting solely when tolerance is 1e-6
      plot_evaluation_points(test_function, a, b, x_evaluated, tolerance)
      plt.savefig("Adaptive Quadrature eps = 1e-6.png", dpi=300, bbox_inches="tight")
      plt.show()

  plot_error_vs_evaluations(errors, tolerances)

  return


"""
Functions for part 2 of question 1
"""

#Setup standard x,w for Gauss Legendre
#For interval [-1,1]
def standard_points_weights(n):
  xi, w = np.polynomial.legendre.leggauss(n)
  return xi, w

#For interval [a,b] x values need to be remapped
#Done through transformation equation from Parvin Moiz textbook
def map_pts_to_interval(xi, a, b):
  x_mapped = (b+a)/2 + (b-a)*xi/2
  return x_mapped

#For interval [a,b] weights need to be remapped
#Done by taking derivative of x_mapped equation with respect to xi
def scale_wts_to_interval(w, a, b):
  w_mapped = (b-a)/2 * w
  return w_mapped

#Solve integral using approximation equation from Parvin Moiz 3.26
def gauss_legendre(f, a, b, n):
  xi, w = standard_points_weights(n)
  x = map_pts_to_interval(xi, a, b)
  w_ab = scale_wts_to_interval(w, a, b)

  integral = np.sum(w_ab * f(x))
  return integral


#---------------------------------------------------------------------------------
# Plot: the same points on [-1, 1] and on [a, b]
#---------------------------------------------------------------------------------
def plot_mapping(xi, x, a, b):
    fig, ax = plt.subplots(figsize=(8, 3.2))
    y_std, y_ab = 1.0, 0.0
    ax.hlines(y_std, -1, 1, color="tab:blue", lw=2)
    ax.hlines(y_ab, a, b, color="tab:red", lw=2)
    ax.plot(xi, np.full_like(xi, y_std), "o", color="tab:blue", label=r"$\xi_j$ from leggauss, on $[-1, 1]$")
    ax.plot(x, np.full_like(x, y_ab), "o", color="tab:red", label=r"$x_j$ after mapping, on $[a, b]$")
    for xi_j, x_j in zip(xi, x):  #Dashed line from each standard point to its image.
        ax.plot([xi_j, x_j], [y_std, y_ab], "k--", lw=0.7)
    ax.text(-1, y_std + 0.12, "-1", ha="center"); ax.text(1, y_std + 0.12, "+1", ha="center")
    ax.text(a, y_ab - 0.25, "a = %g" % a, ha="center"); ax.text(b, y_ab - 0.25, "b = %g" % b, ha="center")
    ax.set_ylim(-0.6, 1.5); ax.set_yticks([])
    ax.set_xlabel("coordinate")
    ax.set_title("Gauss-Legendre points on [-1, 1] and after mapping to [a, b]")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    return fig

#This part always runs: numpy's points and weights lie on [-1, 1].
def standard_points(n):
  xi, w = standard_points_weights(n)
  '''
  print("n = %d Gauss-Legendre points from numpy" % n)
  print("%3s %12s %12s" % ("j", "xi", "w"))
  for j in range(n):
      print("%3d %12.7f %12.7f" % (j + 1, xi[j], w[j]))
  print("all xi between -1 and 1: %s" % np.all(np.abs(xi) <= 1))
  print("sum of w = %.6f (length of [-1, 1] = 2)" % w.sum())
  '''
  return xi, w

#Solves for gauss quadrature of set interval and n points
#Returns error value between estimated and exact
def gauss_quad(a, b, n):
  exact = cd_ref(a,b) #Exact value of integral
  xi, w = standard_points(n)
  x = map_pts_to_interval(xi, a, b)
  w_ab = scale_wts_to_interval(w, a, b)
  I = gauss_legendre(test_function, a, b, n)
  error = np.abs(I - exact)
  return error

def plot_error_vs_n_points(n_points,errors):
  fig, ax = plt.subplots(figsize=(6, 4))
  ax.loglog(n_points, errors, "o-", label="Gauss-Legendre")
  ax.set_xlabel('Number of Points, n'); ax.set_ylabel('Absolute Error')
  ax.set_title('Absolute Error vs Number of Points')
  ax.legend(); ax.grid(alpha=0.3, which="both")
  fig.tight_layout()
  fig.savefig("Gauss Quadrature Error vs n Points.png", dpi=300, bbox_inches="tight")
  return fig

def run_gauss_quad(a,b):
  errors = [] #Setup empty list for error values
  n_points = np.arange(1,41)
  for n in n_points:
    error = gauss_quad(a,b,n)
    errors.append(error)
  plot_error_vs_n_points(n_points,errors)
  return

def run_gauss_quad_split(a,b):
  cp_min, alpha_min, cp_h, alpha_a = initialize() #Pull initial values
  errors = [] #Setup empty list for error values
  n_points = np.arange(1,41)

  #Setting up subintervals for estimation
  a1,b1 = a, alpha_min
  a2,b2 = alpha_min, alpha_a
  a3,b3 = alpha_a, b
  errors_sub = []

  for n in n_points:
    error = gauss_quad(a,b,n) #Error when estimating entire interval
    error1 = gauss_quad(a1,b1,n) #Error when estimating first subinterval
    error2 = gauss_quad(a2,b2,n) #Error when estimating second subinterval
    error3 = gauss_quad(a3,b3,n) #Error when estimating third subinterval

    errors.append(error)
    errors_sub.append(error1+error2+error3)

  fig, ax = plt.subplots(figsize=(6, 4))
  ax.loglog(n_points, errors, "o-", label="Entire Interval")
  ax.loglog(3*n_points, errors_sub, "o-", label="Subintervals") #Multiply number of points by three because each subinterval is estimated with n points
  ax.set_xlabel('Number of Points, n'); ax.set_ylabel('Absolute Error')
  ax.set_title('Absolute Error vs Number of Points')
  ax.legend(); ax.grid(alpha=0.3, which="both")
  fig.tight_layout()
  fig.savefig("Gauss Quadrature (Full vs Subinterval).png", dpi=300, bbox_inches="tight")
  plt.close(fig)
  return fig

    
    
#Initialize variables for situation
def initialize():
  cp_min = -1.5
  alpha_min = 75
  alpha_a = 105
  cp_h = -0.8
  alpha_min = np.deg2rad(alpha_min)
  alpha_a = np.deg2rad(alpha_a)

  return cp_min, alpha_min, cp_h, alpha_a
    
def main():
    #Run Part 1
    run_adaptive_quad(0, np.pi)
    run_gauss_quad(0,np.pi)
    run_gauss_quad_split(0,np.pi)

if __name__ == "__main__":
    main()