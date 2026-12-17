"""The simulation runs in its own thread, so that the window stays responsive.

The window (GUI thread) and the simulation thread share one Simulator object:

  * the window asks for work with request_steps(k) / request_build() and picks up
    the outcome with take_result() and snapshot();
  * mouse perturbations are passed as small functions  fn(U)  to perturb(); they are
    applied between two time steps, never in the middle of one;
  * set_state() (Reset, Load state) replaces the state; a batch of steps that was
    started from the old state is thrown away.

All shared data is protected by one lock.  NumPy and SciPy release Python's global
interpreter lock during their computations, so the two threads really run in parallel.
"""
import threading
import time
import traceback

import numpy as np

BATCH_BUDGET = 0.1     # seconds: a batch of steps stops after this long, so that the picture updates


class Simulator:

    def __init__(self, step_fn, build_fn, params, U, M):
        self.step_fn, self.build_fn, self.params = step_fn, build_fn, params
        self.lock = threading.Lock()
        self.wake = threading.Condition(self.lock)
        self.U, self.t, self.nsteps = U, 0.0, 0
        self.M, self.M_version = M, 0
        self.version = 0          # increased whenever U changes
        self.generation = 0       # increased by set_state(); older batches are thrown away
        self.pending = []         # perturbations waiting for the end of the current step
        self.job = None           # ("steps", k) or ("build",)
        self.busy = False
        self.need_build = False
        self.result = None
        self.alive = True
        self.thread = threading.Thread(target=self._loop, name="simulation", daemon=True)
        self.thread.start()

    # ------------------------------------------------------------------ window side
    def idle(self):
        with self.lock:
            return not self.busy and self.job is None

    def request_steps(self, k):
        """Compute k time steps (fewer if they take longer than BATCH_BUDGET)."""
        with self.wake:
            if self.job is not None:
                return False
            self.job = ("steps", int(k))
            self.wake.notify()
            return True

    def request_build(self):
        """Call build(p) again (after a parameter change) as soon as possible."""
        with self.wake:
            self.need_build = True
            if not self.busy and self.job is None:
                self.job = ("build",)
                self.wake.notify()

    def set_param(self, name, value):
        with self.lock:
            self.params[name] = value
            self.need_build = True

    def perturb(self, fn):
        """Apply fn(U) (changes U in place) now, or right after the current time step."""
        with self.lock:
            if self.busy:
                self.pending.append(fn)
            else:
                fn(self.U)
                self.version += 1

    def set_state(self, U, t=0.0, nsteps=0):
        with self.lock:
            self.U, self.t, self.nsteps = U, float(t), int(nsteps)
            self.pending.clear()
            self.generation += 1
            self.version += 1

    def snapshot(self):
        """A copy of the current state: (U, t, nsteps, version)."""
        with self.lock:
            return self.U.copy(), self.t, self.nsteps, self.version

    def matrices(self):
        with self.lock:
            return self.M, self.M_version

    def take_result(self):
        with self.lock:
            result, self.result = self.result, None
            return result

    def stop(self):
        with self.wake:
            self.alive = False
            self.wake.notify()
        self.thread.join(timeout=2.0)

    # ------------------------------------------------------------------ simulation thread
    def _loop(self):
        while True:
            with self.wake:
                while self.alive and self.job is None:
                    self.wake.wait()
                if not self.alive:
                    return
                job, self.job = self.job, None
                self.busy = True
            try:
                result = self._run(job)
            except Exception as e:                      # the thread must never die
                traceback.print_exc()
                result = ("error", f"{type(e).__name__}: {e}")
            with self.lock:
                self.busy = False
                for fn in self.pending:                 # clicks that came during the last step
                    fn(self.U)
                if self.pending:
                    self.version += 1
                self.pending.clear()
                if result is not None:
                    self.result = result

    def _params_and_matrices(self):
        """A consistent copy of the parameters, with build(p) called again if needed."""
        with self.lock:
            p = dict(self.params)
            need, self.need_build = self.need_build, False
        if need and self.build_fn is not None:
            M = self.build_fn(p)
            with self.lock:
                self.M = M
                self.M_version += 1
        with self.lock:
            return p, self.M

    def _run(self, job):
        try:
            p, M = self._params_and_matrices()
        except Exception as e:
            traceback.print_exc()
            return ("error", f"Error in build(p): {type(e).__name__}: {e}   (full traceback in the console)")
        if job[0] == "build":
            return None

        k = job[1]
        with self.lock:
            U, generation, t0, n0 = self.U, self.generation, self.t, self.nsteps
        try:
            dt = float(p["dt"])
        except Exception:
            return ("error", "params['dt'] is missing or not a number")

        start = time.perf_counter()
        done = 0
        try:
            # overflow inside a blowing-up solution is detected below, no need for warnings
            with np.errstate(over="ignore", invalid="ignore"):
                while done < k:
                    with self.lock:
                        if generation != self.generation:          # Reset / Load meanwhile
                            return None
                        for fn in self.pending:                    # mouse, between two steps
                            fn(U)
                        self.pending.clear()
                    U_new = np.asarray(self.step_fn(U, p, M), dtype=float)
                    if U_new.shape != U.shape:
                        raise ValueError(f"step() returned shape {U_new.shape}, expected {U.shape}")
                    U = U_new
                    done += 1
                    if time.perf_counter() - start > BATCH_BUDGET:
                        break
        except Exception as e:
            traceback.print_exc()
            return ("error", f"Error in step(U, p, M): {type(e).__name__}: {e}   (full traceback in the console)")

        if not np.isfinite(U).all():
            bad = [c for c in range(U.shape[0]) if not np.isfinite(U[c]).all()]
            return ("blowup", bad, t0, t0 + done * dt)

        with self.lock:
            if generation != self.generation:
                return None
            self.U, self.t, self.nsteps = U, t0 + done * dt, n0 + done
            self.version += 1
        return ("steps", done)
