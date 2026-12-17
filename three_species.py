"""
Cyclic competition of three species ("rock-paper-scissors"), n = 3 components

    a_t = D Δa + a (1 - rho) - sigma a c
    b_t = D Δb + b (1 - rho) - sigma b a
    c_t = D Δc + c (1 - rho) - sigma c b          rho = a + b + c

a is eaten by c, b by a, c by b.  The coexistence state a = b = c = 1/(3 + sigma)
is unstable and the populations chase each other: travelling waves in 1D,
rotating spirals in 2D.

This example shows that the window works with any number of components:
add a line to `names`, to `reaction`, to `step` and to `initial`.

Run:   python three_species.py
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
CONFIG = "random"
#   "random"   coexistence state + noise: many spirals (2D), travelling waves (1D;
#              sometimes one species takes over the whole domain -- press Reset)
#   "sectors"  2D: the three species fill three 120-degree sectors around the
#              centre -> one spiral rotating in the middle (more appear where the
#              sectors meet the boundary);  1D: three blocks -> travelling waves

DIM    = 2                                # space dimension: 1 or 2
N      = 400 if DIM == 1 else 128         # grid points per side
LENGTH = 200.0 if DIM == 1 else 100.0     # domain [0, LENGTH]  (a square in 2D)
BC     = "periodic"                       # "neumann", "periodic" or "dirichlet"
SCHEME = "imex"                           # scheme at the start; the window switches it (panel "Method"):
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
    "random":  dict(D=0.5, sigma=1.0),
    "sectors": dict(D=0.5, sigma=1.0),
}
params = dict(configs[CONFIG])          # a copy: the sliders change this dict
# time step (required name "dt"): explicit Euler is stable for dt < h^2 / (2 * DIM * D)
# ~ 0.25 here, so dt = 0.1 works for all three schemes (not if you move D up a lot)
params["dt"] = 0.1
# the buttons 1-5 of the panel "Method" set dt (dt_max of an adaptive scheme) to one of these
SPEED_LEVELS = [1e-3, 1e-1, 1e1, 1e3, 1e5]
params["rtol"], params["atol"] = 1e-4, 1e-6     # tolerances of the adaptive schemes
ranges = {"D": (0.05, 2.0), "sigma": (0.1, 3.0)}

# =============================================================================
# 3. Reaction terms:  [a, b, c] -> [f_a, f_b, f_c]
# =============================================================================
def reaction(U, p):
    a, b, c = U
    rho = a + b + c
    s = p["sigma"]
    fa = a * (1 - rho) - s * a * c
    fb = b * (1 - rho) - s * b * a
    fc = c * (1 - rho) - s * c * b
    return np.array([fa, fb, fc])

# =============================================================================
# 4. Numerical schemes.  Each scheme consists of two functions:
#
#      build(p)      -> dict of matrices; called at the start and again
#                       whenever a slider is moved (matrices depend on dt, D)
#      step(U, p, M) -> U at the next time level;  M is the dict from build()
#
#    All species have the same D, so one matrix serves all three.
# =============================================================================

# --- 4a. Explicit Euler ------------------------------------------------------
#     a^{n+1} = a^n + dt * ( D L a^n + f_a(a^n, b^n, c^n) )
def build_euler(p):
    return {"L": L}

def step_euler(U, p, M):
    a, b, c = U
    fa, fb, fc = reaction(U, p)
    dt, D = p["dt"], p["D"]
    a_new = a + dt * (D * (M["L"] @ a) + fa)           # @ = matrix times vector
    b_new = b + dt * (D * (M["L"] @ b) + fb)
    c_new = c + dt * (D * (M["L"] @ c) + fc)
    return np.array([a_new, b_new, c_new])

# --- 4b. IMEX: implicit diffusion, explicit reaction -------------------------
#     (I - dt D L) a^{n+1} = a^n + dt f_a(a^n, b^n, c^n)
def build_imex(p):
    A = I - p["dt"] * p["D"] * L
    return {"L": L, "A": A, "solve": factorized(A.tocsc())}

def step_imex(U, p, M):
    a, b, c = U
    fa, fb, fc = reaction(U, p)
    dt = p["dt"]
    a_new = M["solve"](a + dt * fa)
    b_new = M["solve"](b + dt * fb)
    c_new = M["solve"](c + dt * fc)
    return np.array([a_new, b_new, c_new])

# --- 4c. Crank-Nicolson for diffusion, explicit Euler for reaction ----------
#     (I - dt/2 D L) a^{n+1} = (I + dt/2 D L) a^n + dt f_a(a^n, b^n, c^n)
def build_cn(p):
    A = I - 0.5 * p["dt"] * p["D"] * L
    B = I + 0.5 * p["dt"] * p["D"] * L
    return {"L": L, "A": A, "B": B, "solve": factorized(A.tocsc())}

def step_cn(U, p, M):
    a, b, c = U
    fa, fb, fc = reaction(U, p)
    dt = p["dt"]
    a_new = M["solve"](M["B"] @ a + dt * fa)
    b_new = M["solve"](M["B"] @ b + dt * fb)
    c_new = M["solve"](M["B"] @ c + dt * fc)
    return np.array([a_new, b_new, c_new])

# =============================================================================
# 5. Initial condition of each configuration   (config = name of the preset)
# =============================================================================
def initial(p, config):
    if config == "random":
        s_star = 1 / (3 + p["sigma"])           # coexistence state + 10 % noise
        U = s_star * (1 + 0.1 * np.random.randn(3, N**DIM))
        return np.clip(U, 0, None)              # populations cannot be negative

    elif config == "sectors":
        if DIM == 1:
            part = np.floor(3 * x / LENGTH)     # 0, 1, 2: three blocks
        else:
            X, Y = x
            angle = np.mod(np.arctan2(Y - LENGTH / 2, X - LENGTH / 2), 2 * np.pi)
            part = np.floor(3 * angle / (2 * np.pi))     # 0, 1, 2: three sectors
        U = np.full((3, N**DIM), 0.02)
        for k in range(3):
            U[k, part == k] = 0.6
        return U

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
    return [p["D"], p["D"], p["D"]]   # the same D for a, b, c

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
    names=["a", "b", "c"],
    dim=DIM,
    length=LENGTH,
    title=f"Three species ({DIM}D)",
    brush={"size": 5.0, "strength": 0.5},
    methods=schemes,          # all schemes: panel "Method" of the window
    method=SCHEME,            # the scheme to start with
    speed_levels=SPEED_LEVELS,
)
