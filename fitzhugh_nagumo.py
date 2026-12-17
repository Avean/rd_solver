"""
FitzHugh-Nagumo model (u = fast activator / "voltage", v = slow recovery)

    u_t = Du Δu + u - u^3 / 3 - v
    v_t = Dv Δv + eps (u + beta(x) - gamma v)

Depending on the parameters the same equations give travelling pulses,
spiral waves, target waves, oscillations or stationary Turing patterns.
Choose one with CONFIG below or in the window (menu Presets); each
configuration is just a set of parameter values plus an initial condition
(section 2 and section 5).

beta(x) = beta - pacemaker * bump(x): with pacemaker > 0 a small spot in the
centre of the domain oscillates by itself and sends out waves (a "pacemaker").
In a homogeneous medium (pacemaker = 0) such repeating target waves do not
appear by themselves; the pacemaker slider works in every configuration.

Things to try with the mouse:
  * click on u (Add mode, strength ~2) to start a new wave; clicking again and
    again at the same place sends out a train of waves,
  * in Set mode with strength around -1.2 (the rest value of u) erase part of
    a wave front -- the free ends curl into spirals.

Run:   python fitzhugh_nagumo.py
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
CONFIG = "spiral"
#   "pulse"        excitable medium: a travelling pulse (1D) or ring wave (2D)
#   "spiral"       excitable medium: a broken wave front curls into a spiral (2D)
#   "spiral_pair"  excitable medium: a short broken front in the centre; both ends
#                  curl into two counter-rotating spirals that keep sending waves
#                  outwards (2D; no pacemaker needed)
#   "target"       excitable medium with a self-oscillating spot (pacemaker) in the
#                  centre: concentric target waves, again and again
#   "oscillatory"  every point oscillates by itself; a random start gives
#                  phase waves and many spirals
#   "turing"       v diffuses much faster than u: stationary Turing stripes
#   "turing_spots" the same with beta != 0 (broken symmetry u -> -u): spots

DIM    = 2                                # space dimension: 1 or 2
N      = 400 if DIM == 1 else 128         # grid points per side
LENGTH = 200.0 if DIM == 1 else 100.0     # domain [0, LENGTH]  (a square in 2D)
BC     = "neumann"                        # "neumann", "periodic" or "dirichlet"
SCHEME = "imex"                           # scheme at the start; the window switches it (panel "Method"):
#   written in this file (section 4):  "euler", "imex", "crank-nicolson"
#   from schemes.py:  "rk4", "etdrk4" and the adaptive "tr-bdf2", "bdf2", "ros2"

h = LENGTH / N
x = grid(DIM, N, LENGTH)        # coordinates: x in 1D, (X, Y) in 2D
L = laplacian(DIM, N, h, BC)    # discrete Laplacian
I = sp.identity(N**DIM)

# distance of every grid point from the centre of the domain
if DIM == 1:
    r = np.abs(x - LENGTH / 2)
else:
    X, Y = x
    r = np.hypot(X - LENGTH / 2, Y - LENGTH / 2)
bump = np.exp(-(r / 4.0)**2)     # 1 in the centre, ~0 further than ~8 away

# =============================================================================
# 2. Presets: parameter values of each configuration.  The chosen one gets
#    sliders; another one can be chosen in the window (menu Presets).
# =============================================================================
configs = {
    "pulse":        dict(Du=1.0, Dv=0.0,  eps=0.08, beta=0.7,  gamma=0.8, pacemaker=0.0),
    "spiral":       dict(Du=1.0, Dv=0.0,  eps=0.08, beta=0.55, gamma=0.8, pacemaker=0.0),
    "spiral_pair":  dict(Du=1.0, Dv=0.0,  eps=0.08, beta=0.55, gamma=0.8, pacemaker=0.0),
    "target":       dict(Du=1.0, Dv=0.0,  eps=0.08, beta=0.7,  gamma=0.8, pacemaker=0.6),
    "oscillatory":  dict(Du=1.0, Dv=0.0,  eps=0.08, beta=0.2,  gamma=0.8, pacemaker=0.0),
    "turing":       dict(Du=1.0, Dv=20.0, eps=3.0,  beta=0.0,  gamma=0.5, pacemaker=0.0),
    "turing_spots": dict(Du=1.0, Dv=20.0, eps=3.0,  beta=0.15, gamma=0.5, pacemaker=0.0),
}
params = dict(configs[CONFIG])          # a copy: the sliders change this dict
# time step (required name "dt"): explicit Euler is stable only for
# dt < h^2 / (2 * DIM * max(Du, Dv)); 0.005 is safe for all presets above (Dv <= 20)
params["dt"] = 0.005 if SCHEME == "euler" else 0.05
# the buttons 1-5 of the panel "Method" set dt (dt_max of an adaptive scheme) to one of these
SPEED_LEVELS = [1e-3, 1e-1, 1e1, 1e3, 1e5]
params["rtol"], params["atol"] = 1e-4, 1e-6     # tolerances of the adaptive schemes
ranges = {"Dv": (0.0, 40.0), "beta": (-1.0, 1.5), "gamma": (0.0, 2.0), "pacemaker": (0.0, 1.0)}

# =============================================================================
# 3. Reaction terms
# =============================================================================
def reaction(U, p):
    u, v = U
    beta = p["beta"] - p["pacemaker"] * bump         # beta(x): a vector
    f = u - u**3 / 3 - v
    g = p["eps"] * (u + beta - p["gamma"] * v)
    return np.array([f, g])

def rest_state(p):
    """Homogeneous steady state (away from the pacemaker):
    u - u^3/3 - (u + beta)/gamma = 0,   v = (u + beta)/gamma.
    If there are several solutions the smallest u is returned."""
    roots = np.roots([1.0, 0.0, -3 * (1 - 1 / p["gamma"]), 3 * p["beta"] / p["gamma"]])
    u_r = roots[np.abs(roots.imag) < 1e-9].real.min()
    return u_r, (u_r + p["beta"]) / p["gamma"]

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
    A_v = I - p["dt"] * p["Dv"] * L      # = I when Dv = 0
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
# =============================================================================
def initial(p, config):
    u_r, v_r = rest_state(p)
    u = np.full(N**DIM, u_r)
    v = np.full(N**DIM, v_r)

    if config == "pulse" or (config in ("spiral", "spiral_pair") and DIM == 1):
        if DIM == 1:
            # kick at the left end with a refractory tail behind it -> one pulse
            # moving to the right (with BC = "periodic" it circles for ever)
            u[(x > 10) & (x < 15)] = 2.0
            v[x <= 10] = 1.0
        else:
            u[r < 5] = 2.0                  # kick in the centre -> expanding ring

    elif config == "spiral":
        # half of a wave front: an excited strip in the upper half of the domain,
        # with a refractory tail behind it so that it can only move to the right
        upper = Y > LENGTH / 2
        front = upper & (X > LENGTH / 2 - 5) & (X < LENGTH / 2)
        tail = upper & (X <= LENGTH / 2 - 5)
        u[front] = 2.0
        v[tail] = 1.0

    elif config == "spiral_pair":
        # the same, but a short front (length 20) in the middle of the domain:
        # it moves upwards and both free ends curl into spirals
        segment = np.abs(X - LENGTH / 2) < 10
        u[segment & (Y > LENGTH / 2) & (Y < LENGTH / 2 + 4)] = 2.0
        v[segment & (Y <= LENGTH / 2) & (Y > LENGTH / 2 - 10)] = 1.0

    elif config == "target":
        pass                                # the pacemaker does the work

    elif config == "oscillatory":
        # random values on a coarse 8 x 8 grid (8 cells in 1D), copied to the fine
        # grid: patches that start at different phases of the oscillation
        if DIM == 1:
            patches_u = np.repeat(np.random.randn(8), N // 8)
            patches_v = np.repeat(np.random.randn(8), N // 8)
        else:
            patches_u = np.kron(np.random.randn(8, 8), np.ones((N // 8, N // 8))).ravel()
            patches_v = np.kron(np.random.randn(8, 8), np.ones((N // 8, N // 8))).ravel()
        u += 1.5 * patches_u
        v += 0.5 * patches_v

    elif config in ("turing", "turing_spots"):
        u += 0.01 * np.random.randn(N**DIM) # small noise around the steady state
        v += 0.01 * np.random.randn(N**DIM)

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
    title=f"FitzHugh-Nagumo ({DIM}D)",
    brush={"size": 3.0, "strength": 2.0},
    steps_per_frame=100 if SCHEME == "euler" else 10,   # Euler needs many small steps
    methods=schemes,          # all schemes: panel "Method" of the window
    method=SCHEME,            # the scheme to start with
    speed_levels=SPEED_LEVELS,
)
