"""Tools that look at the reaction terms alone (the ODE without diffusion):
evaluating them at arbitrary points of the phase space, homogeneous steady states
and their stability.

reaction(U, p) in the model files works on the whole grid: U has shape
(n_components, N**dim), and some models use x-dependent terms (e.g. the pacemaker
in FitzHugh-Nagumo).  To evaluate it at arbitrary points we therefore put the points
into a full-size array, at grid positions where the reaction does not depend on x
("background" points), call reaction once, and read the values back.
"""
import numpy as np
from scipy.optimize import fsolve


class ReactionProbe:

    def __init__(self, reaction, n_components, n_points):
        self.reaction = reaction
        self.n = n_components
        self.n_points = n_points
        self._key = None
        self._background = None

    # ------------------------------------------------------------------
    def _call(self, U, p):
        with np.errstate(all="ignore"):
            R = np.asarray(self.reaction(U, p), dtype=float)
        return R.reshape(self.n, self.n_points)

    def background(self, p, base):
        """Grid indices where the reaction does not depend on x (cached per parameters)."""
        key = tuple(sorted((k, float(v)) for k, v in p.items()
                           if isinstance(v, (int, float, np.floating, np.integer))))
        if key == self._key and self._background is not None:
            return self._background
        ok = np.ones(self.n_points, dtype=bool)
        for shift in (0.0, 0.3137):           # two test states, in case one is special
            c = np.asarray(base, float) + shift
            R = self._call(np.repeat(c[:, None], self.n_points, axis=1), p)
            med = np.median(R, axis=1, keepdims=True)
            ok &= np.all(np.abs(R - med) <= 1e-9 * (1.0 + np.abs(med)), axis=0)
        idx = np.flatnonzero(ok)
        if idx.size == 0:
            idx = np.arange(self.n_points)
        self._key, self._background = key, idx
        return idx

    def evaluate(self, points, p, base):
        """Reaction terms at the points (array of shape (n_components, m))."""
        points = np.asarray(points, float)
        base = np.asarray(base, float)
        B = self.background(p, base)
        m = points.shape[1]
        out = np.full((self.n, m), np.nan)
        U0 = np.repeat(base[:, None], self.n_points, axis=1)
        for start in range(0, m, B.size):
            chunk = points[:, start:start + B.size]
            idx = B[:chunk.shape[1]]
            U = U0.copy()
            U[:, idx] = chunk
            out[:, start:start + chunk.shape[1]] = self._call(U, p)[:, idx]
        out[~np.isfinite(out)] = np.nan
        return out

    # ------------------------------------------------------------------
    def rhs(self, c, p):
        """Reaction terms of the homogeneous state c (a vector with one value per component)."""
        return self.evaluate(np.asarray(c, float)[:, None], p, c)[:, 0]

    def steady_state(self, guess, p):
        """A homogeneous steady state near `guess`, or None."""
        guess = np.asarray(guess, float)

        def F(c):
            r = self.rhs(c, p)
            return np.where(np.isfinite(r), r, 1e6)

        try:
            with np.errstate(all="ignore"):
                sol, info, ier, msg = fsolve(F, guess, full_output=True)
        except Exception:
            return None
        if ier != 1 or not np.isfinite(sol).all():
            return None
        if np.max(np.abs(F(sol))) > 1e-7 * (1.0 + np.max(np.abs(sol))):
            return None
        sol[np.abs(sol) < 1e-10 * (1.0 + np.max(np.abs(sol)))] = 0.0     # no "2e-19" or "-0"
        return sol + 0.0

    def jacobian(self, c, p):
        c = np.asarray(c, float)
        J = np.zeros((self.n, self.n))
        f0 = self.rhs(c, p)
        for j in range(self.n):
            dc = 1e-6 * (1.0 + abs(c[j]))
            e = c.copy()
            e[j] += dc
            J[:, j] = (self.rhs(e, p) - f0) / dc
        return J

    def stable(self, c, p):
        """Is the homogeneous steady state c stable for the ODE (no diffusion)?"""
        ev = np.linalg.eigvals(self.jacobian(c, p))
        return bool(np.all(ev.real < 0)), ev

    def steady_states(self, p, guesses):
        """All different steady states found from the list of guesses."""
        found = []
        for g in guesses:
            s = self.steady_state(g, p)
            if s is None:
                continue
            if any(np.max(np.abs(s - f)) < 1e-5 * (1.0 + np.max(np.abs(f))) for f in found):
                continue
            found.append(s)
        return found
