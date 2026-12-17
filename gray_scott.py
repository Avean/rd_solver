"""
Gray-Scott model (two components u, v)

    u_t = Du Δu - u v^2 + F (1 - u)
    v_t = Dv Δv + u v^2 - (F + k) v

The state u = 1, v = 0 is stable; a local perturbation of v (click on the v
field!) starts a pattern that grows from it.  Different (F, k) give spots,
stripes, labyrinths, moving wave fragments -- choose one with CONFIG below
or in the window (menu Presets), or move the F and k sliders.

The grid spacing h = 1 with Du = 0.21, Dv = 0.105 is the same scaling as in
J. E. Pearson, "Complex patterns in a simple system", Science 261 (1993),
so his (F, k) values can be used directly.

Run:   python gray_scott.py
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
#   "spots"        spots that grow and divide until they fill the domain
#   "maze"         a labyrinth of stripes
#   "coral"        branching, coral-like stripes
#   "chaos"        wave fragments that move, collide and break up for ever
#   "replicating"  1D: a pulse that splits again and again (self-replication);
#                  2D: expanding rings that break into stripes
# (the names describe the 2D pictures; in 1D the patterns are their 1D cousins)

DIM    = 2                                # space dimension: 1 or 2
N      = 128 if DIM == 2 else 256         # grid points per side
LENGTH = float(N)                         # domain [0, LENGTH], so that h = 1
BC     = "periodic"                       # "neumann", "periodic" or "dirichlet"
SCHEME = "euler"                          # scheme at the start; the window switches it (panel "Method"):
#   written in this file (section 4):  "euler", "imex", "crank-nicolson"
#   from schemes.py:  "rk4", "etdrk4" and the adaptive "tr-bdf2", "bdf2", "ros2"

h = LENGTH / N
x = grid(DIM, N, LENGTH)        # coordinates: x in 1D, (X, Y) in 2D
L = laplacian(DIM, N, h, BC)    # discrete Laplacian
I = sp.identity(N**DIM)

# =============================================================================
# 2. Presets: parameter values of each configuration.  The chosen one gets
#    sliders; another one can be chosen in the window (menu Presets).
# =============================================================================
configs = {
    "spots":       dict(Du=0.21, Dv=0.105, F=0.0367, k=0.0649),
    "maze":        dict(Du=0.21, Dv=0.105, F=0.029,  k=0.057),
    "coral":       dict(Du=0.21, Dv=0.105, F=0.0545, k=0.062),
    "chaos":       dict(Du=0.21, Dv=0.105, F=0.018,  k=0.051),
    "replicating": dict(Du=0.21, Dv=0.105, F=0.04,   k=0.06),
}
params = dict(configs[CONFIG])          # a copy: the sliders change this dict
# time step (required name "dt"): explicit Euler is stable for dt < h^2 / (2 * DIM * Du)
# ~ 1.2 in 2D, so dt = 1 works for all three schemes; the implicit ones allow larger dt
params["dt"] = 1.0
# the buttons 1-5 of the panel "Method" set dt (dt_max of an adaptive scheme) to one of these
SPEED_LEVELS = [1e-3, 1e-1, 1e1, 1e3, 1e5]
params["rtol"], params["atol"] = 1e-4, 1e-6     # tolerances of the adaptive schemes
ranges = {"F": (0.0, 0.08), "k": (0.03, 0.08)}

# =============================================================================
# 3. Reaction terms
# =============================================================================
def reaction(U, p):
    u, v = U
    f = -u * v**2 + p["F"] * (1 - u)
    g = u * v**2 - (p["F"] + p["k"]) * v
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
# 5. Initial condition (the same for all presets; config = name of the preset):
#    u = 1, v = 0 with a small perturbed square in the middle
# =============================================================================
def initial(p, config):
    if DIM == 1:
        centre = np.abs(x - LENGTH / 2) < 5
    else:
        X, Y = x
        centre = (np.abs(X - LENGTH / 2) < 5) & (np.abs(Y - LENGTH / 2) < 5)
    u = np.ones(N**DIM)
    v = np.zeros(N**DIM)
    u[centre] = 0.5
    v[centre] = 0.25
    v += 0.01 * np.random.rand(N**DIM)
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
    title=f"Gray-Scott ({DIM}D)",
    brush={"size": 4.0, "strength": 0.5},   # optional starting brush settings
    steps_per_frame=20,
    methods=schemes,          # all schemes: panel "Method" of the window
    method=SCHEME,            # the scheme to start with
    speed_levels=SPEED_LEVELS,
)
