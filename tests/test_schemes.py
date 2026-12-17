"""
Checks of schemes.py.   Run:   python tests/test_schemes.py      (or: pytest tests)

* the fast transforms of ETDRK4 really diagonalise the Laplacian of matrices.py,
* every scheme converges with its order (compared with scipy's Radau at tight tolerance),
* the adaptive schemes keep the error near the tolerance and take large steps near a steady state,
* all schemes run on the FitzHugh-Nagumo presets (2D) and the implicit ones survive huge dt_max.
"""
import os
import sys
import time

import numpy as np
from scipy.integrate import solve_ivp

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import schemes                                                    # noqa: E402
from schemes import Problem, Transform, make_scheme, METHODS     # noqa: E402
from matrices import grid, laplacian                              # noqa: E402


# --------------------------------------------------------------------------- helpers
def fhn_reaction(bump):
    """FitzHugh-Nagumo as in FHN_methods.ipynb (u - u^3 - v)."""
    def reaction(U, p):
        u, v = U
        beta = p["beta"] - p["pacemaker"] * bump
        return np.array([u - u**3 - v, p["eps"] * (u + beta - p["gamma"] * v)])
    return reaction

DIFF = lambda p: [p["Du"], p["Dv"]]


def small_problem(bc="neumann"):
    """A smooth 1D test problem with two components."""
    N, length = 32, 10.0
    h = length / N
    x = grid(1, N, length)
    L = laplacian(1, N, h, bc)
    reaction = fhn_reaction(np.zeros(N))
    p = dict(Du=1.0, Dv=0.5, eps=0.3, beta=0.2, gamma=0.8, pacemaker=0.0, rtol=1e-8, atol=1e-10)
    U0 = np.array([np.cos(np.pi * x / length) + 0.3, 0.2 * np.sin(2 * np.pi * x / length)])
    return dict(N=N, h=h, L=L, reaction=reaction, p=p, U0=U0, bc=bc)


def reference(prob, U0, p, T):
    shape = U0.shape
    rhs = lambda t, y: prob.F(y.reshape(shape), p).ravel()
    sol = solve_ivp(rhs, (0, T), U0.ravel(), method="Radau", rtol=1e-12, atol=1e-13,
                    jac=lambda t, y: prob.jacobian(y.reshape(shape), p))
    return sol.y[:, -1].reshape(shape)


def run_fixed(method, sp, T, n_steps):
    """Integrate with exactly n_steps steps of equal size (also for the adaptive
    schemes: their single-attempt functions are called directly)."""
    prob = Problem(sp["reaction"], sp["L"], DIFF, sp["bc"], sp["N"], 1, sp["h"])
    dt = T / n_steps
    p = dict(sp["p"], dt=dt)
    build, step = schemes._SCHEMES[method]
    M = build(prob, p)
    U = sp["U0"].copy()
    for i in range(n_steps):
        if "memory" in M:                      # a new Jacobian and LU in every step
            M["memory"].J_fresh, M["memory"].lu = False, None
        if method == "tr-bdf2" or (method == "bdf2" and i == 0):
            U_new = schemes._trbdf2_attempt(prob, U, p, M, dt)[0]
        elif method == "bdf2":
            U_new = schemes._bdf2_attempt(prob, U, p, M, dt)[0]
        elif method == "ros2":
            U_new = schemes._ros2_attempt(prob, U, p, M, dt)[0]
        else:
            U_new = step(prob, U, p, M)
        if method == "bdf2":
            M["memory"].history = (U, dt)
        U = U_new
    return U, prob


def run_adaptive(method, prob, U0, p, T):
    build, step = make_scheme(method, prob.reaction, prob.L, prob.diffusion)
    M = build(p)
    U, t, n, rejected = U0.copy(), 0.0, 0, 0
    while t < T - 1e-12:
        q = dict(p, dt=min(p["dt"], T - t))
        U, info = step(U, q, M)
        t += info["dt"]
        n += 1
        rejected += info["rejected"]
    return U, n, rejected


# --------------------------------------------------------------------------- tests
def test_transform_diagonalises_laplacian():
    rng = np.random.default_rng(0)
    for bc in ("neumann", "periodic", "dirichlet"):
        for dim in (1, 2):
            N, h = 12, 0.7
            L = laplacian(dim, N, h, bc)
            T = Transform(bc, N, dim, h)
            u = rng.standard_normal(N**dim)
            via_transform = T.backward(T.mu * T.forward(u))
            assert np.allclose(L @ u, via_transform, atol=1e-10), (bc, dim)
            assert np.allclose(T.backward(T.forward(u)), u, atol=1e-12), (bc, dim)


def test_convergence_orders():
    T = 1.0
    sp_ = small_problem()
    prob = Problem(sp_["reaction"], sp_["L"], DIFF)
    U_ref = reference(prob, sp_["U0"], sp_["p"], T)
    # method: (expected order, two step counts)
    cases = {
        "euler":          (1, (40, 80)),
        "imex":           (1, (40, 80)),
        "crank-nicolson": (1, (40, 80)),
        "rk4":            (4, (20, 40)),
        "etdrk4":         (4, (10, 20)),
        "tr-bdf2":        (2, (20, 40)),
        "bdf2":           (2, (40, 80)),
        "ros2":           (2, (20, 40)),
    }
    print("\n  method          error(dt)    error(dt/2)  observed order")
    for method, (order, (n1, n2)) in cases.items():
        e1 = np.max(np.abs(run_fixed(method, sp_, T, n1)[0] - U_ref))
        e2 = np.max(np.abs(run_fixed(method, sp_, T, n2)[0] - U_ref))
        observed = np.log2(e1 / e2)
        print(f"  {method:15s} {e1:.3e}    {e2:.3e}    {observed:5.2f}   (expected {order})")
        assert abs(observed - order) < 0.35, (method, observed)


def test_adaptive_error_follows_tolerance():
    T = 2.0
    sp_ = small_problem()
    prob = Problem(sp_["reaction"], sp_["L"], DIFF)
    U_ref = reference(prob, sp_["U0"], sp_["p"], T)
    print("\n  method    rtol     error       steps  rejected")
    for method in ("tr-bdf2", "bdf2", "ros2"):
        errors = []
        for rtol in (1e-3, 1e-5):
            p = dict(sp_["p"], dt=10.0, rtol=rtol, atol=rtol * 1e-2)
            U, n, rej = run_adaptive(method, prob, sp_["U0"], p, T)
            err = np.max(np.abs(U - U_ref))
            errors.append(err)
            print(f"  {method:8s}  {rtol:.0e}   {err:.3e}   {n:5d}  {rej:5d}")
            assert err < 200 * rtol, (method, rtol, err)
        assert errors[1] < 0.2 * errors[0], (method, errors)


def test_large_steps_near_steady_state():
    """Linear decay to a steady state: the step size grows up to dt_max."""
    N, h = 64, 1.0
    L = laplacian(1, N, h, "neumann")
    reaction = lambda U, p: np.array([-U[0], 0.5 * (U[0] - U[1])])
    prob = Problem(reaction, L, lambda p: [1.0, 0.1])
    U0 = np.array([np.linspace(0, 1, N), np.zeros(N)])
    for method in ("tr-bdf2", "bdf2", "ros2"):
        build, step = make_scheme(method, reaction, L, lambda p: [1.0, 0.1])
        p = {"dt": 1e5, "rtol": 1e-4, "atol": 1e-6}
        M = build(p)
        U, t, dts = U0.copy(), 0.0, []
        while t < 3e5 and len(dts) < 3000:
            U, info = step(U, p, M)
            t += info["dt"]
            dts.append(info["dt"])
        print(f"\n  {method}: {len(dts)} steps to t = {t:.3g}, last dt = {dts[-1]:.3g}")
        assert dts[-1] == 1e5, (method, dts[-5:])
        assert max(dts) <= 1e5
        assert np.abs(U).max() < 1e-6, method


def fhn_2d(N=32, length=25.0):
    h = length / N
    X, Y = grid(2, N, length)
    r = np.hypot(X - length / 2, Y - length / 2)
    L = laplacian(2, N, h, "neumann")
    return N, h, L, fhn_reaction(np.exp(-(r / 4.0)**2)), r


def test_fhn_presets_all_methods():
    N, h, L, reaction, r = fhn_2d()
    presets = {
        "pulse":  dict(Du=1.0, Dv=0.0,  eps=0.08, beta=0.7, gamma=0.8, pacemaker=0.0),
        "turing": dict(Du=1.0, Dv=20.0, eps=3.0,  beta=0.0, gamma=0.5, pacemaker=0.0),
        "target": dict(Du=1.0, Dv=0.0,  eps=0.08, beta=0.7, gamma=0.8, pacemaker=0.6),
    }
    rng = np.random.default_rng(1)
    for name, pr in presets.items():
        U0 = np.array([np.where(r < 3, 1.0, -1.0), np.full(N * N, -0.3)]) + 0.01 * rng.standard_normal((2, N * N))
        for method in METHODS:
            build, step = make_scheme(method, reaction, L, DIFF, "neumann", N, 2, h)
            # small dt so that the explicit schemes are stable as well
            p = dict(pr, dt=0.005, rtol=1e-4, atol=1e-6)
            M = build(p)
            U, t = U0.copy(), 0.0
            for _ in range(5):
                out = step(U, p, M)
                U, dt = (out[0], out[1]["dt"]) if isinstance(out, tuple) else (out, p["dt"])
                t += dt
            assert np.isfinite(U).all(), (name, method)


def test_implicit_methods_survive_huge_dt():
    N, h, L, reaction, r = fhn_2d()
    p = dict(Du=1.0, Dv=20.0, eps=3.0, beta=0.0, gamma=0.5, pacemaker=0.0, dt=1e5, rtol=1e-4, atol=1e-6)
    rng = np.random.default_rng(2)
    U0 = 0.01 * rng.standard_normal((2, N * N))
    for method in ("tr-bdf2", "bdf2", "ros2"):
        build, step = make_scheme(method, reaction, L, DIFF)
        M = build(p)
        U, t = U0.copy(), 0.0
        start = time.perf_counter()
        for _ in range(30):
            U, info = step(U, p, M)
            t += info["dt"]
        assert np.isfinite(U).all(), method
        print(f"\n  {method}: 30 steps reach t = {t:.4g} in {time.perf_counter() - start:.2f} s, "
              f"last dt = {info['dt']:.3g}")
    # IMEX and ETDRK4 with dt = 1e5: allowed to give a poor result, but they must not crash
    for method in ("imex", "etdrk4"):
        build, step = make_scheme(method, reaction, L, DIFF, "neumann", N, 2, h)
        M = build(p)
        step(U0.copy(), p, M)


if __name__ == "__main__":
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for name, fn in tests:
        start = time.perf_counter()
        try:
            fn()
            print(f"PASS  {name}  ({time.perf_counter() - start:.1f} s)")
        except Exception as e:
            failed += 1
            import traceback
            traceback.print_exc()
            print(f"FAIL  {name}: {type(e).__name__}: {e}")
    print(f"\n{len(tests) - failed} passed, {failed} failed")
    sys.exit(1 if failed else 0)
