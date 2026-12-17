"""
Time-stepping schemes for reaction-diffusion systems

    U_t = D L U + R(U),       U = (u, v, ...)  (one row per component)

L is the discrete Laplacian (matrices.py), D = diag(D_1, ..., D_n) the diffusion
coefficients and R(U) = reaction(U, p) the reaction terms.  We write the whole
right-hand side as

    F(U) = D L U + R(U).

Every scheme is a pair of functions, exactly as in the model files:

    build(p)      -> dict M (matrices, factorisations, ...); called again after
                     every slider change
    step(U, p, M) -> the state after one time step

Use make_scheme(...) to get one pair, or make_schemes(...) to get all of them
(the window can then switch between them while it runs).

Fixed time step dt = p["dt"]:
    "euler"           explicit Euler                                   order 1
    "imex"            implicit diffusion, explicit reaction            order 1
    "crank-nicolson"  Crank-Nicolson diffusion, explicit reaction      order 1 (2 for the diffusion)
    "rk4"             classical Runge-Kutta 4                          order 4
    "etdrk4"          exponential time differencing RK4                order 4

Adaptive time step (dt chosen from the error estimate, never larger than
dt_max = p["dt"]; tolerances p["rtol"], p["atol"]):
    "tr-bdf2"         trapezoidal rule + BDF2, fully implicit, Newton  order 2
    "bdf2"            variable-step BDF2, fully implicit, Newton       order 2
    "ros2"            Rosenbrock ROS2, linearly implicit, L-stable    order 2

An adaptive step returns (U_new, info) with info["dt"] = the step actually taken;
the window adds it to the time t.  The fixed-step schemes return only U_new.
The explicit schemes are NOT protected against too large steps: with a large dt
they blow up, and the window says so.
"""
import numpy as np
import scipy.sparse as sp
import scipy.fft as sfft
from scipy.sparse.linalg import factorized, splu

FIXED = ["euler", "imex", "crank-nicolson", "rk4", "etdrk4"]
ADAPTIVE = ["tr-bdf2", "bdf2", "ros2"]
METHODS = FIXED + ADAPTIVE

RTOL, ATOL = 1e-4, 1e-6      # default tolerances of the adaptive schemes


# =============================================================================
# The problem: everything the schemes need to know about the model
# =============================================================================
class Problem:
    """reaction(U, p), the Laplacian L and diffusion(p) -> [D_1, ..., D_n].

    bc, N, dim, h are needed only by ETDRK4 (it diagonalises L with a fast transform).
    """

    def __init__(self, reaction, L, diffusion, bc=None, N=None, dim=None, h=None):
        self.reaction, self.L, self.diffusion = reaction, L.tocsr(), diffusion
        self.P = L.shape[0]                    # grid points per component
        self.bc, self.N, self.dim, self.h = bc, N, dim, h
        self.dt_hint = None                    # last step size of an adaptive scheme (kept when
                                               # build(p) is called again or the scheme is switched)

    def D(self, p):
        return np.asarray(self.diffusion(p), dtype=float)

    def R(self, U, p):
        """Reaction terms, always as an array of the same shape as U."""
        return np.broadcast_to(np.asarray(self.reaction(U, p), dtype=float), U.shape)

    def F(self, U, p, D=None):
        """Right-hand side F(U) = D L U + R(U), component by component."""
        D = self.D(p) if D is None else D
        R = self.R(U, p)
        return np.array([D[k] * (self.L @ U[k]) + R[k] for k in range(U.shape[0])])

    # ---- Jacobian ---------------------------------------------------------
    def jacobian(self, U, p):
        """Sparse Jacobian dF/dU of the whole system, for the vector U.ravel()
        (all values of u first, then all values of v, ...).

        The reaction at a grid point depends only on the values at the same point,
        so dR_k/dU_j is a diagonal matrix.  Its diagonal is found with ONE extra
        call of reaction per component j (a finite difference):
            dR_k/dU_j  ~  (R_k(U + delta e_j) - R_k(U)) / delta      at every point at once.
        The diffusion part is D_k L on the diagonal blocks.
        """
        n = U.shape[0]
        D = self.D(p)
        R0 = self.R(U, p)
        blocks = [[None] * n for _ in range(n)]
        for j in range(n):
            delta = 1e-7 * (1.0 + np.abs(U[j]))
            Up = U.copy()
            Up[j] += delta
            dR = (self.R(Up, p) - R0) / delta               # column j: dR_k/dU_j for every k
            for k in range(n):
                block = sp.diags(dR[k])
                if k == j:
                    block = block + D[k] * self.L
                blocks[k][j] = block
        return sp.bmat(blocks, format="csc")


def wrms(e, y0, y1, p):
    """Weighted root-mean-square norm of an error estimate e.  <= 1 means:
    the error is within the tolerance  atol + rtol * |y|."""
    rtol, atol = p.get("rtol", RTOL), p.get("atol", ATOL)
    scale = atol + rtol * np.maximum(np.abs(y0), np.abs(y1))
    return float(np.sqrt(np.mean((e / scale)**2)))


# =============================================================================
# 1. Fixed-step schemes
# =============================================================================

# --- 1a. Explicit Euler --------------------------------------------------------
#     U^{n+1} = U^n + dt F(U^n)
def build_euler(prob, p):
    return {"L": prob.L}

def step_euler(prob, U, p, M):
    return U + p["dt"] * prob.F(U, p)


# --- 1b. IMEX: implicit diffusion, explicit reaction ---------------------------
#     (I - dt D_k L) u_k^{n+1} = u_k^n + dt R_k(U^n)        for every component k
def build_imex(prob, p):
    I = sp.identity(prob.P, format="csc")
    M = {"L": prob.L, "solve": []}
    for k, Dk in enumerate(prob.D(p)):
        A = (I - p["dt"] * Dk * prob.L).tocsc()
        M[f"A_{k}"] = A
        M["solve"].append(factorized(A))      # LU once, then cheap solves
    return M

def step_imex(prob, U, p, M):
    R = prob.R(U, p)
    return np.array([M["solve"][k](U[k] + p["dt"] * R[k]) for k in range(U.shape[0])])


# --- 1c. Crank-Nicolson for diffusion, explicit Euler for reaction ------------
#     (I - dt/2 D_k L) u_k^{n+1} = (I + dt/2 D_k L) u_k^n + dt R_k(U^n)
def build_cn(prob, p):
    I = sp.identity(prob.P, format="csc")
    M = {"L": prob.L, "solve": [], "B": []}
    for k, Dk in enumerate(prob.D(p)):
        A = (I - 0.5 * p["dt"] * Dk * prob.L).tocsc()
        B = (I + 0.5 * p["dt"] * Dk * prob.L).tocsr()
        M[f"A_{k}"], M[f"B_{k}"] = A, B
        M["solve"].append(factorized(A))
        M["B"].append(B)
    return M

def step_cn(prob, U, p, M):
    R = prob.R(U, p)
    return np.array([M["solve"][k](M["B"][k] @ U[k] + p["dt"] * R[k]) for k in range(U.shape[0])])


# --- 1d. Classical Runge-Kutta 4 ----------------------------------------------
#     k1 = F(U),  k2 = F(U + dt/2 k1),  k3 = F(U + dt/2 k2),  k4 = F(U + dt k3)
#     U^{n+1} = U + dt/6 (k1 + 2 k2 + 2 k3 + k4)
#     Explicit: stable only for dt < 2.78 h^2 / (4 DIM max D).  No automatic sub-steps.
def build_rk4(prob, p):
    return {"L": prob.L}

def step_rk4(prob, U, p, M):
    dt, D = p["dt"], prob.D(p)
    k1 = prob.F(U, p, D)
    k2 = prob.F(U + 0.5 * dt * k1, p, D)
    k3 = prob.F(U + 0.5 * dt * k2, p, D)
    k4 = prob.F(U + dt * k3, p, D)
    return U + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


# --- 1e. ETDRK4 (Cox & Matthews 2002, evaluated as in Kassam & Trefethen 2005) -
#
#     The diffusion is solved EXACTLY.  L is diagonalised by a fast transform:
#         Neumann   -> discrete cosine transform  (DCT-II)
#         periodic  -> fast Fourier transform     (FFT)
#         Dirichlet -> discrete sine transform    (DST-II)
#     In the transformed variables every mode m of component k obeys the scalar ODE
#         a' = c a + r(t),     c = D_k mu_m  (mu_m = eigenvalue of L),
#     and the reaction r(t) is integrated with a 4th-order formula that uses the
#     functions  phi(z) = (e^z - 1)/z, ...  with z = dt*c:
#
#         a  = E2 U   + Q R(U)
#         b  = E2 U   + Q R(a)
#         c  = E2 a   + Q (2 R(b) - R(U))
#         U+ = E  U   + f1 R(U) + 2 f2 (R(a) + R(b)) + f3 R(c)
#
#     (all products mode by mode in the transformed space, E = e^{dt c}, E2 = e^{dt c/2}).
#     Q, f1, f2, f3 suffer from cancellation for small z; Kassam and Trefethen
#     evaluate them as averages over a small circle around z in the complex plane.
class Transform:
    """Diagonalisation of the Laplacian of matrices.py with a fast transform."""

    def __init__(self, bc, N, dim, h):
        self.bc, self.N, self.dim = bc, N, dim
        m = np.arange(N)
        if bc == "neumann":
            mu1 = -4.0 / h**2 * np.sin(np.pi * m / (2 * N))**2
        elif bc == "periodic":
            mu1 = -4.0 / h**2 * np.sin(np.pi * np.fft.fftfreq(N))**2    # = sin(pi m / N)^2 in FFT order
        elif bc == "dirichlet":
            mu1 = -4.0 / h**2 * np.sin(np.pi * (m + 1) / (2 * N))**2
        else:
            raise ValueError(f"unknown boundary condition {bc!r}")
        if dim == 1:
            self.mu = mu1
        else:
            # point (x_i, y_j) is stored at k = i + N*j, i.e. array[j, i]
            self.mu = (mu1[:, None] + mu1[None, :]).ravel()
        self.shape = (N,) if dim == 1 else (N, N)

    def forward(self, u):
        a = u.reshape(self.shape)
        if self.bc == "neumann":
            return sfft.dctn(a, type=2, norm="ortho").ravel()
        if self.bc == "dirichlet":
            return sfft.dstn(a, type=2, norm="ortho").ravel()
        return sfft.fftn(a).ravel()

    def backward(self, a):
        a = a.reshape(self.shape)
        if self.bc == "neumann":
            return sfft.idctn(a, type=2, norm="ortho").ravel()
        if self.bc == "dirichlet":
            return sfft.idstn(a, type=2, norm="ortho").ravel()
        return np.real(sfft.ifftn(a)).ravel()


def build_etdrk4(prob, p):
    if prob.bc is None:
        raise ValueError("ETDRK4 needs bc, N, dim, h (pass them to make_scheme)")
    if "T" not in prob.__dict__:
        prob.T = Transform(prob.bc, prob.N, prob.dim, prob.h)
    T, dt = prob.T, p["dt"]
    n_contour = 32
    r = np.exp(1j * np.pi * (np.arange(1, n_contour + 1) - 0.5) / n_contour)   # points on the unit circle
    coef = {"E": [], "E2": [], "Q": [], "f1": [], "f2": [], "f3": []}
    for Dk in prob.D(p):
        z = dt * Dk * T.mu                                   # dt * eigenvalue, for every mode
        Z = z[:, None] + r[None, :]                          # a circle around every z
        eZ = np.exp(Z)
        coef["E"].append(np.exp(z))
        coef["E2"].append(np.exp(z / 2))
        coef["Q"].append(dt * np.real(np.mean((np.exp(Z / 2) - 1) / Z, axis=1)))
        coef["f1"].append(dt * np.real(np.mean((-4 - Z + eZ * (4 - 3 * Z + Z**2)) / Z**3, axis=1)))
        coef["f2"].append(dt * np.real(np.mean((2 + Z + eZ * (-2 + Z)) / Z**3, axis=1)))
        coef["f3"].append(dt * np.real(np.mean((-4 - 3 * Z - Z**2 + eZ * (4 - Z)) / Z**3, axis=1)))
    M = {"L": prob.L}
    M.update({key: np.array(val) for key, val in coef.items()})
    return M

def step_etdrk4(prob, U, p, M):
    T, n = prob.T, U.shape[0]
    fwd = lambda V: np.array([T.forward(V[k]) for k in range(n)])
    bwd = lambda V: np.array([T.backward(V[k]) for k in range(n)])
    E, E2, Q, f1, f2, f3 = M["E"], M["E2"], M["Q"], M["f1"], M["f2"], M["f3"]
    v = fwd(U)
    Nv = fwd(prob.R(U, p))
    a = E2 * v + Q * Nv
    Na = fwd(prob.R(bwd(a), p))
    b = E2 * v + Q * Na
    Nb = fwd(prob.R(bwd(b), p))
    c = E2 * a + Q * (2 * Nb - Nv)
    Nc = fwd(prob.R(bwd(c), p))
    return bwd(E * v + f1 * Nv + 2 * f2 * (Na + Nb) + f3 * Nc)


# =============================================================================
# 2. Adaptive schemes
# =============================================================================
#
# Common ideas
# ------------
# * One call of step(...) makes ONE accepted step.  It tries a step size dt, estimates
#   the local error, and if the error is too large (wrms > 1) it tries again with a
#   smaller dt.  The next step starts with the step size proposed by the controller
#
#       dt_new = dt * min(5, max(0.2, 0.9 * err^(-1/(q+1))))      q = order of the estimate
#
#   and never larger than dt_max = p["dt"].
# * Implicit stages  z - c dt F(z) = rhs  are solved with Newton's method.  Its matrix
#   W = I - c dt J  (J = Jacobian) is expensive to factorise, so J and the LU of W are
#   KEPT from step to step as long as Newton converges well ("simplified Newton").
#   W is factorised again, with a new J at the present state, when c*dt has changed by
#   more than about 30 % since the last LU, or when Newton converges too slowly.  (Newton
#   still converges with a slightly wrong matrix, only a little slower; the solves are
#   cheap compared with a new LU.)  A small change of dt (factor between 1 and 1.2) is
#   not made at all.
#   ROS2 has no Newton iterations, but it keeps J and the LU in the same way (it is a
#   "W-method": its order is 2 for any matrix in place of J).
# * The memory (last dt, J, LU, previous state for BDF2) is in M["memory"].  The
#   window calls M["reset"]() after a mouse click, Reset or Load: then the old
#   Jacobian and the BDF2 history are thrown away.

class Memory:
    def __init__(self):
        self.dt_next = None          # step size proposed for the next step
        self.clear()

    def clear(self):
        self.J = None                # Jacobian, and whether it belongs to the current state
        self.J_fresh = False
        self.lu = None               # LU of W = I - c J, and the value c it was made for
        self.lu_c = None
        self.lu_exact = False        # was the last LU made for exactly the c asked for?
        self.history = None          # BDF2: (U_{n-1}, dt_{n-1})

    def mark_old(self):
        """The state moved on: the Jacobian is now only an approximation."""
        self.J_fresh = False


class StepFailed(Exception):
    pass


LU_BAND = 1.33      # the old LU is used while c / c_LU stays between 1/1.33 and 1.33

def _iteration_matrix(prob, mem, U, p, c):
    """LU of W = I - c J  (c = coefficient * dt).

    The old LU is used again as long as c is (nearly) the same.  When a new LU has to be
    made anyway, the Jacobian is computed again at the present state U first (it is
    cheap compared with the LU)."""
    if mem.lu is None or not (1 / LU_BAND <= c / mem.lu_c <= LU_BAND):
        if not mem.J_fresh:
            mem.J = prob.jacobian(U, p)
            mem.J_fresh = True
        W = (sp.identity(mem.J.shape[0], format="csc") - c * mem.J).tocsc()
        mem.lu = splu(W, permc_spec="MMD_AT_PLUS_A")       # this ordering gives the least fill-in here
        mem.lu_c = c
    mem.lu_exact = (c == mem.lu_c)
    return mem.lu


def _newton(prob, p, D, z0, rhs, c, lu, y_ref, max_iter=7):
    """Solve  z - c F(z) = rhs  (c = coefficient * dt) by simplified Newton,
    starting from z0, with the fixed LU of W = I - c J.  Returns (z, iterations)."""
    shape = z0.shape
    z = z0.copy()
    prev = None
    for it in range(1, max_iter + 1):
        G = z - c * prob.F(z, p, D) - rhs                  # residual
        dz = lu.solve(-G.ravel()).reshape(shape)           # Newton correction
        z += dz
        size = wrms(dz, y_ref, z, p)
        if not np.isfinite(size):
            raise StepFailed("Newton diverged")
        if size < 0.03:                                    # small compared to the tolerance
            return z, it
        if prev is not None:
            rate = size / prev
            if rate > 0.9:
                raise StepFailed("Newton converges too slowly")
            if rate / (1 - rate) * size < 0.03:            # the remaining corrections are small
                return z, it
        prev = size
    raise StepFailed("Newton did not converge")


def _first_dt(prob, U, p):
    """A guess for the very first step (Hairer, Norsett & Wanner): the solution changes
    by about 1 % in one step.  The controller corrects it after the first step."""
    d0 = wrms(U, U, U, p)                  # size of the solution  (in units of the tolerance)
    d1 = wrms(prob.F(U, p), U, U, p)       # size of its time derivative
    if d0 < 1e-5 or d1 < 1e-5:
        return min(p["dt"], 1e-6)
    return min(p["dt"], 0.01 * d0 / d1)


def _adaptive(prob, U, p, M, attempt, order, max_growth=5.0, dt_cap=np.inf):
    """Driver for one accepted adaptive step.  attempt(dt) returns (U_new, err, newton iterations).
    max_growth: largest factor between two steps; dt_cap: largest dt for THIS step."""
    mem = M["memory"]
    dt_max = float(p["dt"])
    dt = min(mem.dt_next or prob.dt_hint or _first_dt(prob, U, p), dt_max, dt_cap)
    rejected, newton = 0, 0
    while True:
        try:
            U_new, err, it = attempt(dt)
            newton += it
        except StepFailed:
            U_new, err = None, np.inf
            if not (mem.J_fresh and mem.lu_exact):  # first try again with a new Jacobian and
                mem.lu = None                      # an exact LU (made at the next _iteration_matrix)
                rejected += 1
                continue
        if err <= 1.0:
            break
        rejected += 1
        factor = 0.25 if not np.isfinite(err) else max(0.2, 0.9 * err**(-1.0 / (order + 1)))
        dt *= factor
        if dt < 1e-12 * max(1.0, dt_max):
            raise RuntimeError("the adaptive step size became too small "
                               "(the solution changes too fast, or the scheme failed)")
        if rejected > 60:
            raise RuntimeError("too many rejected steps")

    # step size for the next step
    factor = max_growth if err == 0 else min(max_growth, max(0.2, 0.9 * err**(-1.0 / (order + 1))))
    if rejected:
        factor = min(factor, 1.0)                  # no growth right after a rejection
    if 1.0 <= factor <= 1.2:
        factor = 1.0                               # keep dt: the LU can be used again
    mem.dt_next = min(dt * factor, dt_max)
    prob.dt_hint = mem.dt_next
    mem.mark_old()
    return U_new, {"dt": dt, "rejected": rejected, "newton": newton, "error": err,
                   "dt_next": mem.dt_next}


# --- 2a. TR-BDF2 (Bank et al. 1985; Hosea & Shampine 1996) -------------------
#
#     gamma = 2 - sqrt(2),  d = gamma / 2.  One step of size dt has two stages:
#
#     trapezoidal rule from t_n to t_n + gamma dt:
#         z - d dt F(z) = U_n + d dt F(U_n)
#     BDF2 through U_n, z, U_{n+1}:
#         U_{n+1} - d dt F(U_{n+1}) = ( z - (1 - gamma)^2 U_n ) / ( gamma (2 - gamma) )
#
#     With this gamma both stages have the SAME Newton matrix  I - d dt J.
#     Error estimate: the 3rd-order formula
#         U* = U_n + dt [ (1-w)/3 F(U_n) + (3w+1)/3 F(z) + d/3 F(U_{n+1}) ],  w = sqrt(2)/4,
#     minus U_{n+1}, "filtered" with (I - d dt J)^{-1} so that it stays small for
#     stiff components.
GAMMA = 2.0 - np.sqrt(2.0)
D_TR = GAMMA / 2.0
W_TR = np.sqrt(2.0) / 4.0

def build_trbdf2(prob, p):
    mem = Memory()
    return {"L": prob.L, "memory": mem, "reset": mem.clear}

def _trbdf2_attempt(prob, U, p, M, dt):
    mem, D = M["memory"], prob.D(p)
    c = D_TR * dt
    lu = _iteration_matrix(prob, mem, U, p, c)
    F0 = prob.F(U, p, D)
    # stage 1: trapezoidal rule.  Newton starts from one linearly implicit Euler step
    # z0 = U + W^{-1} (gamma dt F(U_n))  (an explicit guess would be far off for stiff diffusion)
    z0 = U + lu.solve(GAMMA * dt * F0.ravel()).reshape(U.shape)
    z, it1 = _newton(prob, p, D, z0, U + c * F0, c, lu, U)
    # stage 2: BDF2 (start from the straight line through U and z)
    rhs = (z - (1 - GAMMA)**2 * U) / (GAMMA * (2 - GAMMA))
    U1, it2 = _newton(prob, p, D, U + (z - U) / GAMMA, rhs, c, lu, U)
    # error estimate
    Fz, F1 = prob.F(z, p, D), prob.F(U1, p, D)
    est = dt * ((1 - W_TR) / 3 * F0 + (3 * W_TR + 1) / 3 * Fz + D_TR / 3 * F1) - (U1 - U)
    est = lu.solve(est.ravel()).reshape(U.shape)
    return U1, wrms(est, U, U1, p), it1 + it2

def step_trbdf2(prob, U, p, M):
    U1, info = _adaptive(prob, U, p, M, lambda dt: _trbdf2_attempt(prob, U, p, M, dt), order=2)
    M["memory"].history = (U, info["dt"])     # BDF2 can continue from a TR-BDF2 step
    return U1, info


# --- 2b. Variable-step BDF2 ---------------------------------------------------
#
#     With w = dt_n / dt_{n-1} (ratio of the new to the previous step):
#         U_{n+1} - b dt F(U_{n+1}) = (1+w)^2/(1+2w) U_n - w^2/(1+2w) U_{n-1},
#         b = (1+w)/(1+2w)                       (w = 1: the usual 4/3, -1/3, 2/3)
#     Predictor (start of Newton and error estimate): the parabola through U_{n-1}, U_n
#     with slope F(U_n) at t_n, evaluated at t_{n+1}:
#         U_P = U_n + dt F(U_n) + w^2 (U_{n-1} - U_n + dt_{n-1} F(U_n))
#     Local error (Milne's device):  err ~ (1+w)/(2+3w) (U_{n+1} - U_P), filtered.
#     The first step after a reset (no U_{n-1} yet) is a TR-BDF2 step.
#     w is kept below 2 (variable-step BDF2 is zero-stable for w < 1 + sqrt(2)).
def build_bdf2(prob, p):
    mem = Memory()
    return {"L": prob.L, "memory": mem, "reset": mem.clear}

def _bdf2_attempt(prob, U, p, M, dt):
    mem, D = M["memory"], prob.D(p)
    U_prev, dt_prev = mem.history
    w = dt / dt_prev
    b = (1 + w) / (1 + 2 * w)
    c = b * dt
    lu = _iteration_matrix(prob, mem, U, p, c)
    F0 = prob.F(U, p, D)
    U_P = U + dt * F0 + w**2 * (U_prev - U + dt_prev * F0)
    rhs = (1 + w)**2 / (1 + 2 * w) * U - w**2 / (1 + 2 * w) * U_prev
    U1, it = _newton(prob, p, D, U_P, rhs, c, lu, U)
    est = (1 + w) / (2 + 3 * w) * (U1 - U_P)
    est = lu.solve(est.ravel()).reshape(U.shape)
    return U1, wrms(est, U, U1, p), it

def step_bdf2(prob, U, p, M):
    mem = M["memory"]
    if mem.history is None:                       # no U_{n-1}: start with TR-BDF2
        return step_trbdf2(prob, U, p, M)
    dt_prev = mem.history[1]
    U1, info = _adaptive(prob, U, p, M, lambda dt: _bdf2_attempt(prob, U, p, M, dt), order=2,
                         max_growth=1.9, dt_cap=1.9 * dt_prev)        # w = dt / dt_prev <= 1.9
    mem.history = (U, info["dt"])
    return U1, info


# --- 2c. Rosenbrock ROS2 (Verwer, Spee, Blom & Hundsdorfer 1999) ---------------
#
#     Linearly implicit: no Newton iterations, only two linear systems with the
#     matrix W = I - g dt J  per step,  g = 1 + 1/sqrt(2):
#
#         W k1 = F(U_n)
#         W k2 = F(U_n + dt k1) - 2 k1
#         U_{n+1} = U_n + 3/2 dt k1 + 1/2 dt k2                 (order 2, L-stable)
#
#     The order is 2 for ANY matrix J (a "W-method"), so J and the LU of W can be kept
#     while dt does not change, exactly as in TR-BDF2.
#     Error estimate: U_n + dt k1 is a 1st-order (linearly implicit Euler) solution, so
#         est = U_{n+1} - (U_n + dt k1) = dt/2 (k1 + k2)        (an O(dt^2) estimate)
G_ROS = 1.0 + 1.0 / np.sqrt(2.0)

def build_ros2(prob, p):
    mem = Memory()
    return {"L": prob.L, "memory": mem, "reset": mem.clear}

def _ros2_attempt(prob, U, p, M, dt):
    mem, D, shape = M["memory"], prob.D(p), U.shape
    lu = _iteration_matrix(prob, mem, U, p, G_ROS * dt)
    k1 = lu.solve(prob.F(U, p, D).ravel()).reshape(shape)
    k2 = lu.solve((prob.F(U + dt * k1, p, D) - 2 * k1).ravel()).reshape(shape)
    U1 = U + 1.5 * dt * k1 + 0.5 * dt * k2
    if not np.isfinite(U1).all():
        return None, np.inf, 0
    return U1, wrms(0.5 * dt * (k1 + k2), U, U1, p), 0

def step_ros2(prob, U, p, M):
    return _adaptive(prob, U, p, M, lambda dt: _ros2_attempt(prob, U, p, M, dt), order=1)


# =============================================================================
# 3. Putting it together
# =============================================================================
_SCHEMES = {
    "euler":          (build_euler,   step_euler),
    "imex":           (build_imex,    step_imex),
    "crank-nicolson": (build_cn,      step_cn),
    "rk4":            (build_rk4,     step_rk4),
    "etdrk4":         (build_etdrk4,  step_etdrk4),
    "tr-bdf2":        (build_trbdf2,  step_trbdf2),
    "bdf2":           (build_bdf2,    step_bdf2),
    "ros2":           (build_ros2,    step_ros2),
}


def make_scheme(method, reaction, L, diffusion, bc=None, N=None, dim=None, h=None):
    """(build, step) of one scheme, ready for run(step=..., build=...).

    method     one of METHODS
    reaction   reaction(U, p) of the model file
    L          the discrete Laplacian (matrices.laplacian)
    diffusion  diffusion(p) -> list of diffusion coefficients, one per component,
               e.g.  lambda p: [p["Du"], p["Dv"]]
    bc, N, dim, h   grid data; needed only by "etdrk4"
    """
    prob = Problem(reaction, L, diffusion, bc, N, dim, h)
    return _bind(method, prob)


def make_schemes(reaction, L, diffusion, bc=None, N=None, dim=None, h=None, methods=None):
    """{name: (build, step)} for all METHODS (or the given list), sharing one Problem."""
    prob = Problem(reaction, L, diffusion, bc, N, dim, h)
    return {name: _bind(name, prob) for name in (methods or METHODS)}


def _bind(method, prob):
    if method not in _SCHEMES:
        raise ValueError(f"unknown method {method!r}; choose one of {METHODS}")
    build_fn, step_fn = _SCHEMES[method]

    def build(p):
        return build_fn(prob, p)

    def step(U, p, M):
        return step_fn(prob, U, p, M)

    build.__name__, step.__name__ = f"build_{method}", f"step_{method}"
    step.adaptive = build.adaptive = method in ADAPTIVE
    return build, step
