"""
Checks of rdgui/simulator.py (no window needed).   Run:   python tests/test_simulator.py

* an old-style step(U, p, M) that returns only U advances t by p["dt"] per step,
* an adaptive step that returns (U, info) advances t by info["dt"],
* M["reset"]() is called after a perturbation (mouse) and after set_state (Reset / Load),
* set_scheme switches the scheme without losing the state.
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rdgui.simulator import Simulator      # noqa: E402


def wait_for_result(sim, timeout=5.0):
    start = time.perf_counter()
    while time.perf_counter() - start < timeout:
        r = sim.take_result()
        if r is not None:
            return r
        time.sleep(0.005)
    raise TimeoutError("no result from the simulation thread")


def wait_idle(sim, timeout=5.0):
    start = time.perf_counter()
    while not sim.idle():
        if time.perf_counter() - start > timeout:
            raise TimeoutError
        time.sleep(0.005)


def test_fixed_step_old_style():
    step = lambda U, p, M: U * (1 - p["dt"])
    sim = Simulator(step, None, {"dt": 0.1}, np.ones((2, 5)), {})
    try:
        sim.request_steps(7)
        assert wait_for_result(sim) == ("steps", 7)
        U, t, n, _ = sim.snapshot()
        assert n == 7 and abs(t - 0.7) < 1e-12
        assert np.allclose(U, 0.9**7)
        assert sim.stats()["dt"] == 0.1
    finally:
        sim.stop()


def test_adaptive_step_and_reset():
    calls = {"reset": 0, "build": 0}

    def build(p):
        calls["build"] += 1
        return {"reset": lambda: calls.__setitem__("reset", calls["reset"] + 1)}

    def step(U, p, M):                 # pretends to take steps 0.5, 1.0, 1.5, ... (capped by dt_max)
        dt = min(p["dt"], 0.5 * (step.k + 1))
        step.k += 1
        return U + 1, {"dt": dt, "rejected": 1, "newton": 3}
    step.k = 0

    p = {"dt": 10.0}
    sim = Simulator(step, build, p, np.zeros((1, 4)), build(p))
    try:
        sim.request_steps(3)
        assert wait_for_result(sim) == ("steps", 3)
        U, t, n, _ = sim.snapshot()
        assert abs(t - 3.0) < 1e-12 and n == 3          # 0.5 + 1.0 + 1.5
        s = sim.stats()
        assert s["dt"] == 1.5 and s["rejected"] == 3 and s["newton"] == 9 and s["accepted"] == 3

        # a mouse click while idle: applied at once, reset() before the next step
        wait_idle(sim)
        sim.perturb(lambda U: U.__setitem__((0, 0), 100.0))
        assert sim.snapshot()[0][0, 0] == 100.0
        resets = calls["reset"]
        sim.request_steps(1)
        wait_for_result(sim)
        assert calls["reset"] == resets + 1

        # Reset / Load: reset() again, statistics cleared
        wait_idle(sim)
        sim.set_state(np.zeros((1, 4)))
        assert sim.stats()["accepted"] == 0
        sim.request_steps(1)
        wait_for_result(sim)
        assert calls["reset"] == resets + 2

        # dt_max of an adaptive scheme: no build needed
        wait_idle(sim)
        builds = calls["build"]
        sim.set_param("dt", 0.25, rebuild=False)
        sim.request_steps(1)
        wait_for_result(sim)
        assert calls["build"] == builds and sim.stats()["dt"] == 0.25
    finally:
        sim.stop()


def test_set_scheme_keeps_state():
    sim = Simulator(lambda U, p, M: U + 1, None, {"dt": 1.0}, np.zeros((1, 3)), {})
    try:
        sim.request_steps(2)
        wait_for_result(sim)
        wait_idle(sim)
        sim.set_scheme(lambda U, p, M: (U * 10, {"dt": 0.5}), lambda p: {"name": "new"})
        wait_idle(sim)
        sim.request_steps(1)
        wait_for_result(sim)
        U, t, n, _ = sim.snapshot()
        assert np.allclose(U, 20.0) and abs(t - 2.5) < 1e-12 and n == 3
        assert sim.matrices()[0] == {"name": "new"}
    finally:
        sim.stop()


def test_blowup_restores_state():
    sim = Simulator(lambda U, p, M: U * 1e200, None, {"dt": 1.0}, np.ones((1, 3)), {})
    try:
        sim.request_steps(5)
        r = wait_for_result(sim)
        assert r[0] == "blowup"
        U, t, n, _ = sim.snapshot()
        assert np.allclose(U, 1.0) and t == 0.0 and n == 0
    finally:
        sim.stop()


if __name__ == "__main__":
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS  {name}")
        except Exception as e:
            failed += 1
            import traceback
            traceback.print_exc()
            print(f"FAIL  {name}: {type(e).__name__}: {e}")
    print(f"\n{len(tests) - failed} passed, {failed} failed")
    sys.exit(1 if failed else 0)
