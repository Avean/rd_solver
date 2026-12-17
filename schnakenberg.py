"""
Schnakenberg model (two components u, v)

    u_t = Du Δu + a - u + u^2 v
    v_t = Dv Δv + b     - u^2 v

This file is the NUMERICAL layer: the grid, the matrices, the reaction terms
and the time-stepping scheme are all written out below, and you may change
anything here.  The window (plots, mouse painting, sliders) comes from the
`rdgui` package, which you never need to open.

This is the template file.  Like every model file it has three switches at
the top: CONFIG (which example; can also be changed in the window, menu
Presets), DIM (1 or 2) and SCHEME (the time-stepping scheme at the start:
explicit Euler, IMEX or Crank-Nicolson from section 4 of this file, or RK4,
ETDRK4, TR-BDF2, BDF2, ROS2 from schemes.py; the window switches it, panel
Method).

Run:   python schnakenberg.py
"""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import factorized

from matrices import grid, laplacian
from rdgui import run
from schemes import make_schemes

# =============================================================================
# 1. Configuration, grid and choice of scheme
# =============================================================================
CONFIG = "spots"
#   "spots"     steady state + small noise: the Turing pattern appears everywhere
#               at once (spots in 2D, peaks in 1D)
#   "invasion"  steady state + one bump in the centre, no noise: rings (2D) or
#               peaks (1D) spread outwards and break up into spots

DIM    = 1                                # space dimension: 1 or 2
N      = 200 if DIM == 1 else 128         # grid points per side (N**DIM unknowns per component)
LENGTH = 100.0                            # domain [0, LENGTH]  (a square in 2D)
BC     = "neumann"                        # "neumann", "periodic" or "dirichlet"
SCHEME = "imex"                           # scheme at the start; the window switches it (panel "Method"):
#   written in this file (section 4):  "euler", "imex", "crank-nicolson"
#   from schemes.py:  "rk4", "etdrk4" and the adaptive "tr-bdf2", "bdf2", "ros2"

h = LENGTH / N
x = grid(DIM, N, LENGTH)        # coordinates: x in 1D, (X, Y) in 2D (not needed here)
L = laplacian(DIM, N, h, BC)    # discrete Laplacian: (N**DIM x N**DIM) matrix, see matrices.py
I = sp.identity(N**DIM)         # identity matrix of the same size

# =============================================================================
# 2. Presets: parameter values of each configuration.  The chosen one gets
#    sliders; another one can be chosen in the window (menu Presets).
# =============================================================================
configs = {
    "spots":    dict(Du=1.0, Dv=40.0, a=0.1, b=0.9),
    "invasion": dict(Du=1.0, Dv=40.0, a=0.1, b=0.9),
}
params = dict(configs[CONFIG])          # a copy: the sliders change this dict
# time step (required name "dt"): explicit Euler is stable only for
# dt < h^2 / (2 * DIM * max(Du, Dv)), about 0.003 here
params["dt"] = 0.002 if SCHEME == "euler" else 0.05
# optional slider ranges; parameters not listed here get the range [0, 2 * value]
# the buttons 1-5 of the panel "Method" set dt (dt_max of an adaptive scheme) to one of these
SPEED_LEVELS = [1e-3, 1e-1, 1e1, 1e3, 1e5]
params["rtol"], params["atol"] = 1e-4, 1e-6     # tolerances of the adaptive schemes
ranges = {"Dv": (1.0, 100.0), "a": (0.0, 0.5), "b": (0.0, 2.0)}

# =============================================================================
# 3. Reaction terms:   U = [u, v]  ->  [f(u, v), g(u, v)]
#    u and v are vectors (one value per grid point); all operations are pointwise.
# =============================================================================
def reaction(U, p):
    u, v = U
    f = p["a"] - u + u**2 * v
    g = p["b"] - u**2 * v
    return np.array([f, g])

# =============================================================================
# 4. Numerical schemes.  Each scheme consists of two functions:
#
#      build(p)      -> dict of matrices; called at the start and again
#                       whenever a slider is moved (matrices depend on dt, D)
#      step(U, p, M) -> U at the next time level;  M is the dict from build()
#
#    Every matrix you put into the dict can be inspected in the "Matrices" tab.
# =============================================================================

# --- 4a. Explicit Euler ------------------------------------------------------
#     u^{n+1} = u^n + dt * ( Du L u^n + f(u^n, v^n) )
#     Stable only for dt < h^2 / (2 * DIM * max(Du, Dv))  (about 0.003 here).
#     Try a larger dt with the slider and watch the solution blow up.
def build_euler(p):
    return {"L": L}

def step_euler(U, p, M):
    u, v = U
    f, g = reaction(U, p)
    dt = p["dt"]
    u_new = u + dt * (p["Du"] * (M["L"] @ u) + f)      # @ = matrix times vector
    v_new = v + dt * (p["Dv"] * (M["L"] @ v) + g)
    return np.array([u_new, v_new])

# --- 4b. IMEX: implicit diffusion, explicit reaction -------------------------
#     (I - dt Du L) u^{n+1} = u^n + dt f(u^n, v^n)
#     Stable for much larger dt: diffusion no longer limits the time step.
def build_imex(p):
    A_u = I - p["dt"] * p["Du"] * L
    A_v = I - p["dt"] * p["Dv"] * L
    return {
        "L": L, "A_u": A_u, "A_v": A_v,
        # factorized(A) computes the LU decomposition of A once and returns a
        # function  b -> A^{-1} b  that is then cheap to call in every step
        "solve_u": factorized(A_u.tocsc()),
        "solve_v": factorized(A_v.tocsc()),
    }

def step_imex(U, p, M):
    u, v = U
    f, g = reaction(U, p)
    u_new = M["solve_u"](u + p["dt"] * f)      # solves A_u u_new = u + dt f
    v_new = M["solve_v"](v + p["dt"] * g)
    return np.array([u_new, v_new])

# --- 4c. Crank-Nicolson for diffusion, explicit Euler for reaction ----------
#     (I - dt/2 Du L) u^{n+1} = (I + dt/2 Du L) u^n + dt f(u^n, v^n)
def build_cn(p):
    dt = p["dt"]
    A_u = I - 0.5 * dt * p["Du"] * L
    B_u = I + 0.5 * dt * p["Du"] * L
    A_v = I - 0.5 * dt * p["Dv"] * L
    B_v = I + 0.5 * dt * p["Dv"] * L
    return {
        "L": L, "A_u": A_u, "B_u": B_u, "A_v": A_v, "B_v": B_v,
        "solve_u": factorized(A_u.tocsc()),
        "solve_v": factorized(A_v.tocsc()),
    }

def step_cn(U, p, M):
    u, v = U
    f, g = reaction(U, p)
    u_new = M["solve_u"](M["B_u"] @ u + p["dt"] * f)
    v_new = M["solve_v"](M["B_v"] @ v + p["dt"] * g)
    return np.array([u_new, v_new])

# =============================================================================
# 5. Initial condition of each configuration   (config = name of the preset)
#    (called again by the "Reset" button)
# =============================================================================
def initial(p, config):
    u_star = p["a"] + p["b"]                # homogeneous steady state
    v_star = p["b"] / u_star**2
    u = np.full(N**DIM, u_star)
    v = np.full(N**DIM, v_star)

    if config == "spots":
        u += 0.01 * np.random.randn(N**DIM)     # small noise everywhere
        v += 0.01 * np.random.randn(N**DIM)

    elif config == "invasion":
        if DIM == 1:
            r2 = (x - LENGTH / 2)**2
        else:
            X, Y = x
            r2 = (X - LENGTH / 2)**2 + (Y - LENGTH / 2)**2
        u += 0.5 * np.exp(-r2 / 9)              # one Gaussian bump in the centre

    return np.array([u, v])

# =============================================================================
# 6. Open the window
# =============================================================================
schemes = {
    "euler":          (build_euler, step_euler),
    "imex":           (build_imex,  step_imex),
    "crank-nicolson": (build_cn,    step_cn),
}
# more schemes from schemes.py: RK4, ETDRK4 and the adaptive TR-BDF2, BDF2, ROS2.
# diffusion(p) tells schemes.py the diffusion coefficient of every component.  A scheme
# written in this file is used in place of the one with the same name in schemes.py.
def diffusion(p):
    return [p["Du"], p["Dv"]]

for name, pair in make_schemes(reaction, L, diffusion, bc=BC, N=N, dim=DIM, h=h).items():
    schemes.setdefault(name, pair)
build, step = schemes[SCHEME]

run(
    step=step,
    build=build,
    initial=initial,
    params=params,
    configs=configs,          # presets (menu Presets in the window)
    config=CONFIG,
    reaction=reaction,        # for the phase plane (menu View)
    ranges=ranges,
    names=["u", "v"],
    dim=DIM,
    length=LENGTH,
    title=f"Schnakenberg ({DIM}D)",
    steps_per_frame=200 if SCHEME == "euler" else 10,   # Euler needs many small steps
    methods=schemes,          # all schemes: panel "Method" of the window
    method=SCHEME,            # the scheme to start with
    speed_levels=SPEED_LEVELS,
)
