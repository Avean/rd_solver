"""Main window and the `run` function."""
import inspect
import math
import os
import re
import time
import traceback

import numpy as np
import pyqtgraph as pg
from pyqtgraph.Qt import QtCore, QtGui, QtWidgets
from scipy.interpolate import PchipInterpolator

from .widgets import PaintViewBox, ParamRow, RangeTracker, component_color, plain_axes
from .diagnostics import TimeSeriesTab, KymographTab, MatrixTab, StepSizeTab
from .simulator import Simulator
from .model_tools import ReactionProbe
from .initial import InitialConditionDialog, make_initial, default_spec
from .phase_plane import PhasePlaneWindow

pg.setConfigOptions(imageAxisOrder="row-major", background="w", foreground="k", antialias=True)

COLORMAPS = ["viridis", "inferno", "magma", "plasma", "cividis", "turbo", "CET-D1", "CET-L1"]
FRAME_GAP_MS = 10         # pause between two frames, in which the window handles mouse and buttons
DEFAULT_RTOL, DEFAULT_ATOL = 1e-4, 1e-6     # tolerances of adaptive schemes (as in schemes.py)

_open_windows = []        # keep references so that windows are not garbage collected


def run(step, initial, params, build=None, *, names=None, dim=1, length=1.0, ranges=None,
        title="Reaction-diffusion", brush=None, steps_per_frame=10,
        configs=None, config=None, reaction=None, methods=None, method=None, speed_levels=None):
    """Open the interactive window and run the simulation.

    step(U, p, M)  -> new state.  U is an array of shape (n_components, N**dim).
    initial(p, config) -> initial state, same shape; config = name of the preset.
                      (initial(p) with one argument also works.)
    params         -> dict of parameters; must contain the time step "dt".
                      Every entry gets a slider; the window changes this dict.
    build(p)       -> dict M of matrices etc.; called at the start and after every
                      parameter change.  Optional.
    names          -> names of the components, e.g. ["u", "v"].
    dim, length    -> space dimension (1 or 2) and size of the domain [0, length]^dim.
    ranges         -> optional {name: (low, high)} slider ranges.
    brush          -> optional {"size": ..., "strength": ..., "mode": "Add"/"Set"}.
    steps_per_frame-> time steps computed between two pictures.
    configs, config-> optional presets {name: {parameter: value}} and the starting one;
                      they appear in the menu "Presets".
    reaction       -> optional reaction(U, p); needed for the phase plane and for
                      steady states in the menu "Initial condition".
    methods        -> optional {name: (build, step)} of several time-stepping schemes
                      (e.g. schemes.make_schemes(...)); the window gets a panel "Method"
                      to switch between them while running.  step may return
                      (U_new, info) with info["dt"] = the step actually taken.
    method         -> the scheme to start with (default: the one whose step is `step`).
    speed_levels   -> optional list of values of dt (dt_max of an adaptive scheme)
                      for the buttons 1, 2, 3, ... of the panel "Method".

    Returns the state when the window is closed.
    """
    if "dt" not in params:
        raise ValueError("params must contain the time step 'dt'")
    app = pg.mkQApp(title)
    win = SimulationWindow(step, initial, params, build, names, dim, length, ranges or {},
                           title, brush or {}, steps_per_frame, configs, config, reaction,
                           methods=methods, method=method, speed_levels=speed_levels)
    win.show()
    _open_windows.append(win)
    pg.exec()
    return win.U


class SimulationWindow(QtWidgets.QMainWindow):

    # -------------------------------------------------------------------------
    # set-up
    # -------------------------------------------------------------------------
    def __init__(self, step, initial, params, build, names, dim, length, ranges, title,
                 brush, steps_per_frame, configs=None, config=None, reaction=None,
                 methods=None, method=None, speed_levels=None):
        super().__init__()
        self.step_fn, self.initial_fn, self.build_fn = step, initial, build
        # several schemes to choose from (panel "Method"), see run()
        self.methods = dict(methods) if methods else {}
        self.method = None
        if self.methods:
            if method is None:
                method = next((nm for nm, (b, s) in self.methods.items() if s is step),
                              next(iter(self.methods)))
            if method not in self.methods:
                raise ValueError(f"method {method!r} is not one of {list(self.methods)}")
            self.method = method
            self.build_fn, self.step_fn = self.methods[method]
            params.setdefault("rtol", DEFAULT_RTOL)
            params.setdefault("atol", DEFAULT_ATOL)
        self.speed_levels = [float(v) for v in speed_levels] if speed_levels else []
        # these are set in the panel "Method", not with sliders
        self.hidden_params = {"dt", "rtol", "atol"} if self.methods else set()
        self.configs = dict(configs) if configs else {}
        self.config = config if config is not None else next(iter(self.configs), None)
        self.reaction = reaction
        self.ic = {"type": "preset"}            # current initial condition (Reset uses it)
        self.params = params                      # the student's dict (changed in place)
        self.dim, self.length, self.title = int(dim), float(length), title
        if self.dim not in (1, 2):
            raise ValueError("dim must be 1 or 2")

        self.M = self.build_fn(self.params) if self.build_fn else {}
        U = self._as_state(self._call_initial(self.config), "initial(p)")
        self.n, n_points = U.shape
        if self.dim == 1:
            self.N = n_points
        else:
            self.N = int(round(math.sqrt(n_points)))
            if self.N * self.N != n_points:
                raise ValueError(f"dim = 2 but initial(p) has {n_points} points per component, "
                                 "which is not N*N")
        self.names = list(names) if names is not None else [f"u{k + 1}" for k in range(self.n)]
        if len(self.names) != self.n:
            raise ValueError(f"{len(self.names)} names given but the state has {self.n} components")

        # grid (cell centres, as in matrices.py) -- used for the axes and the brush
        self.h = self.length / self.N
        self.x = (np.arange(self.N) + 0.5) * self.h
        if self.dim == 2:
            X, Y = np.meshgrid(self.x, self.x)
            self.X, self.Y = X.ravel(), Y.ravel()
        self.geom = {"n": self.n, "N": self.N, "dim": self.dim, "length": self.length, "x": self.x,
                     "X": getattr(self, "X", None), "Y": getattr(self, "Y", None)}
        self.probe = ReactionProbe(reaction, self.n, self.N**self.dim) if reaction is not None else None
        self.phase = None
        self.ic_dialog = None

        # the simulation itself runs in its own thread (simulator.py)
        self.sim = Simulator(self.step_fn, self.build_fn, self.params, U, self.M)
        self.shown_version = -1
        self.shown_M_version = 0
        self.last_batch_time = None
        self.running = False
        self.dirty = True
        self.last_paint = None
        self.stroke_weight = None
        self._last_diagnostics = 0.0
        self.y_ranges = {}
        self.steps_per_frame = int(steps_per_frame)
        self.speed = 0.0
        self.levels = RangeTracker()

        scale = float(np.nanmax(np.abs(U))) if U.size else 1.0
        self.brush = {
            "mode": brush.get("mode", "Add"),
            "size": float(brush.get("size", self.length / 25)),
            "strength": float(brush.get("strength", float(f"{0.5 * max(scale, 1e-3):.1g}"))),
        }

        self.base_title = title
        self._update_title()
        self.resize(1450, 900)
        self._build_ui(ranges)
        self._build_menus()
        self._render(force=True)

        # A single-shot timer, started again at the END of every frame: there is always
        # a pause of FRAME_GAP_MS between two frames, in which Qt can redraw the window
        # and react to the mouse and the buttons.  The time steps themselves are computed
        # in the simulation thread, in parallel with the drawing.
        self.closed = False
        self.timer = QtCore.QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(self._tick)
        self.timer.start(FRAME_GAP_MS)

    # the current state, time and step number live in the simulation thread
    @property
    def U(self):
        return self.sim.snapshot()[0]

    @property
    def t(self):
        return self.sim.t

    @property
    def nsteps(self):
        return self.sim.nsteps

    def _call_initial(self, config):
        """initial(p, config), or initial(p) for model files with the older signature."""
        try:
            n_args = len(inspect.signature(self.initial_fn).parameters)
        except (TypeError, ValueError):
            n_args = 2
        if n_args >= 2:
            return self.initial_fn(self.params, config)
        return self.initial_fn(self.params)

    def _update_title(self):
        self.title = self.base_title + (f" - preset: {self.config}" if self.config is not None else "")
        self.setWindowTitle(self.title)

    def _as_state(self, U, where):
        U = np.array(U, dtype=float)
        if U.ndim == 1:
            U = U[None, :]
        if U.ndim != 2:
            raise ValueError(f"{where} must return an array of shape (components, points), got {U.shape}")
        return U

    def _build_ui(self, ranges):
        central = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
        self.setCentralWidget(central)

        # left: control panel in a scroll area
        panel = QtWidgets.QWidget()
        pl = QtWidgets.QVBoxLayout(panel)
        pl.addWidget(self._simulation_box())
        if self.methods:
            pl.addWidget(self._method_box())
        pl.addWidget(self._brush_box())
        pl.addWidget(self._parameter_box(ranges))
        pl.addWidget(self._display_box())
        pl.addWidget(self._file_box())
        pl.addStretch(1)
        scroll = QtWidgets.QScrollArea()
        scroll.setWidget(panel)
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(340)
        scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        central.addWidget(scroll)

        # right: fields on top, diagnostics below
        right = QtWidgets.QSplitter(QtCore.Qt.Orientation.Vertical)
        right.addWidget(self._field_view())
        self.tabs = QtWidgets.QTabWidget()
        self.series = TimeSeriesTab(self.names, self.h**self.dim)
        self.kymo = KymographTab(self.names, self.N, self.length, self.dim, self._cmap())
        self.matrices = MatrixTab()
        self.tabs.addTab(self.series, "Time series")
        self.tabs.addTab(self.kymo, "Kymograph")
        self.tabs.addTab(self.matrices, "Matrices")
        self.steps_tab = None
        if self.methods:
            self.steps_tab = StepSizeTab()
            self.tabs.addTab(self.steps_tab, "Time step")
        self.tabs.currentChanged.connect(lambda i: self._render_diagnostics())
        right.addWidget(self.tabs)
        right.setSizes([600, 280])
        self.x_fine = np.linspace(self.x[0], self.x[-1], 4 * self.N)   # for smooth 1D curves
        self._smooth_changed(self.smooth_check.isChecked())
        central.addWidget(right)
        central.setSizes([350, 1100])

        self.message = QtWidgets.QLabel()
        self.message.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
        self.statusBar().addWidget(self.message, 1)
        self.show_message(f"{self.dim}D, N = {self.N} points per side, h = {self.h:.4g}, "
                          f"domain [0, {self.length:g}]" + ("^2" if self.dim == 2 else "")
                          + f", {self.n} components.   Space = run / pause.")

        self.matrices.set_matrices(self.M)

        shortcut_cls = getattr(QtGui, "QShortcut", None) or QtWidgets.QShortcut
        self._space = shortcut_cls(QtGui.QKeySequence("Space"), self)
        self._space.activated.connect(self.run_button.toggle)

    # --- menus ---------------------------------------------------------------
    def _build_menus(self):
        bar = self.menuBar()
        group_cls = getattr(QtGui, "QActionGroup", None) or QtWidgets.QActionGroup

        if self.configs:
            m = bar.addMenu("&Presets")
            group = group_cls(self)
            self.preset_actions = {}
            for name in self.configs:
                act = m.addAction(name)
                act.setCheckable(True)
                act.setChecked(name == self.config)
                group.addAction(act)
                act.triggered.connect(lambda checked=False, nm=name: self.choose_preset(nm))
                self.preset_actions[name] = act

        m = bar.addMenu("&Initial condition")
        act = m.addAction("From the preset (model file)")
        act.triggered.connect(self._use_preset_ic)
        m.addSeparator()
        for kind, label in (("constant", "Steady state + noise..."), ("bump", "Steady state + bump..."),
                            ("mode", "Steady state + cosine mode..."), ("halves", "Two halves (front)...")):
            act = m.addAction(label)
            act.triggered.connect(lambda checked=False, kd=kind: self._open_ic_dialog(kd))
        m.addSeparator()
        act = m.addAction("Edit the current initial condition...")
        act.triggered.connect(lambda checked=False: self._open_ic_dialog(None))

        m = bar.addMenu("&View")
        act = m.addAction("Phase plane and nullclines...")
        act.triggered.connect(self._open_phase)
        act.setEnabled(self.probe is not None)
        if self.probe is None:
            act.setToolTip("pass reaction=reaction to run(...) to enable this")

    def choose_preset(self, name):
        """Menu Presets: parameter values of the preset + its initial condition."""
        self.config = name
        for key, value in self.configs[name].items():
            if key in self.param_rows:
                self.param_rows[key].set_default(value)      # also moves the slider
            else:
                self.sim.set_param(key, value)
                self.sim.request_build()
        self.ic = {"type": "preset"}
        self._update_title()
        self.reset()
        self.show_message(f"Preset '{name}': its parameters and initial condition.")

    def _use_preset_ic(self):
        self.ic = {"type": "preset"}
        self.reset()

    def _steady_near(self, guess):
        """(state, text) for the dialog: a homogeneous steady state near guess."""
        p = dict(self.params)
        s = self.probe.steady_state(guess, p)
        if s is None:
            return None, "No steady state found near these values. Enter another guess and try again."
        stable, ev = self.probe.stable(s, p)
        values = ", ".join(f"{self.names[k]} = {s[k]:.6g}" for k in range(self.n))
        eig = ", ".join(f"{e.real:.3g}{e.imag:+.3g}i" if abs(e.imag) > 1e-12 else f"{e.real:.3g}" for e in ev)
        return s, (f"Steady state {values}. For the reaction ODE (no diffusion) it is "
                   f"{'stable' if stable else 'unstable'}; eigenvalues of the Jacobian: {eig}.")

    def _open_ic_dialog(self, kind):
        if self.ic_dialog is None:
            self.ic_dialog = InitialConditionDialog(self, self.names, self.geom, self._apply_ic,
                                                    self._steady_near if self.probe is not None else None)
        if kind is None and self.ic["type"] != "preset":
            self.ic_dialog.set_spec(self.ic)
        else:
            mean = self.sim.snapshot()[0].mean(axis=1)
            state, text = (self._steady_near(mean) if self.probe is not None else (None, ""))
            if state is None:
                state = mean
                if self.probe is not None:
                    text = "No steady state found near the current mean values; the mean values are used."
            self.ic_dialog.set_spec(default_spec(kind or "constant", state, self.geom))
            self.ic_dialog.steady_label.setText(text)
        self.ic_dialog.show()
        self.ic_dialog.raise_()
        self.ic_dialog.activateWindow()

    def _apply_ic(self, spec):
        self.ic = spec
        self.reset()

    def _open_phase(self):
        if self.probe is None:
            return
        if self.phase is None:
            self.phase = PhasePlaneWindow(self, self.names, self.probe, self.dim)
        self.phase.show()
        self.phase.raise_()
        self._refresh_phase()

    def _refresh_phase(self):
        if self.phase is not None and self.phase.isVisible():
            self.phase.update_state(self.sim.snapshot()[0], dict(self.params))

    # --- control panel -------------------------------------------------------
    def _simulation_box(self):
        box = QtWidgets.QGroupBox("Simulation")
        lay = QtWidgets.QGridLayout(box)
        self.run_button = QtWidgets.QPushButton("Run")
        self.run_button.setCheckable(True)
        self.run_button.toggled.connect(self.set_running)
        step_button = QtWidgets.QPushButton("Step")
        step_button.setToolTip("Compute a single time step")
        step_button.clicked.connect(self.single_step)
        reset_button = QtWidgets.QPushButton("Reset")
        reset_button.setToolTip("Start again from the current initial condition (menu Initial condition)")
        reset_button.clicked.connect(self.reset)
        for b in (self.run_button, step_button, reset_button):
            b.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)
        lay.addWidget(self.run_button, 0, 0)
        lay.addWidget(step_button, 0, 1)
        lay.addWidget(reset_button, 0, 2)

        lay.addWidget(QtWidgets.QLabel("Steps per frame"), 1, 0, 1, 2)
        self.spf_spin = QtWidgets.QSpinBox()
        self.spf_spin.setRange(1, 100000)
        self.spf_spin.setValue(self.steps_per_frame)
        self.spf_spin.valueChanged.connect(self._set_steps_per_frame)
        lay.addWidget(self.spf_spin, 1, 2)

        self.info = QtWidgets.QLabel()
        self.info.setStyleSheet("font-family: monospace;")
        lay.addWidget(self.info, 2, 0, 1, 3)
        return box

    # --- panel "Method": scheme, speed buttons (dt or dt_max), tolerances ---------
    def _is_adaptive(self, name=None):
        name = self.method if name is None else name
        return bool(getattr(self.methods[name][1], "adaptive", False)) if name in self.methods else False

    def _method_box(self):
        box = QtWidgets.QGroupBox("Method (time stepping)")
        lay = QtWidgets.QGridLayout(box)
        n_cols = max(len(self.speed_levels), 1)

        self.method_combo = QtWidgets.QComboBox()
        for name in self.methods:
            self.method_combo.addItem(name + ("   (adaptive dt)" if self._is_adaptive(name) else ""), name)
        self.method_combo.setCurrentIndex(list(self.methods).index(self.method))
        self.method_combo.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)   # keep the space bar for Run
        self.method_combo.setToolTip("Switch the scheme at any time; the state is kept.\n"
                                     "Fixed-step schemes use dt; adaptive schemes choose dt themselves,\n"
                                     "never larger than dt_max, from an estimate of the local error.")
        self.method_combo.currentIndexChanged.connect(self._method_chosen)
        lay.addWidget(QtWidgets.QLabel("Scheme"), 0, 0)
        lay.addWidget(self.method_combo, 0, 1, 1, n_cols)

        self.speed_group = QtWidgets.QButtonGroup(self)
        self.speed_buttons = []
        if self.speed_levels:
            lay.addWidget(QtWidgets.QLabel("Speed"), 1, 0)
            for i, value in enumerate(self.speed_levels):
                b = QtWidgets.QPushButton(str(i + 1))
                b.setCheckable(True)
                b.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)
                b.setMinimumWidth(28)
                self.speed_group.addButton(b, i)
                self.speed_buttons.append(b)
                lay.addWidget(b, 1, 1 + i)
                b.clicked.connect(lambda checked=False, k=i: self._speed_clicked(k))

        self.dt_label = QtWidgets.QLabel("dt")
        self.dt_spin = pg.SpinBox(value=float(self.params["dt"]), dec=True, step=1, decimals=4,
                                  bounds=(1e-12, None), minStep=1e-12, compactHeight=False)
        self.dt_spin.sigValueChanged.connect(lambda *a: self._set_dt(float(self.dt_spin.value())))
        lay.addWidget(self.dt_label, 2, 0)
        lay.addWidget(self.dt_spin, 2, 1, 1, n_cols)

        self.tol_spins = {}
        for row, name, tip in ((3, "rtol", "relative tolerance of the adaptive schemes"),
                               (4, "atol", "absolute tolerance of the adaptive schemes")):
            spin = pg.SpinBox(value=float(self.params[name]), dec=True, step=1, decimals=3,
                              bounds=(1e-14, 1.0), minStep=1e-14, compactHeight=False)
            spin.setToolTip(f"{name}: {tip}.  The local error of every step is kept below\n"
                            "about  atol + rtol * |U|  at every grid point.")
            spin.sigValueChanged.connect(lambda *a, nm=name: self._set_tolerance(nm))
            label = QtWidgets.QLabel(name)
            lay.addWidget(label, row, 0)
            lay.addWidget(spin, row, 1, 1, n_cols)
            self.tol_spins[name] = (label, spin)

        self.method_status = QtWidgets.QLabel()
        self.method_status.setStyleSheet("font-family: monospace;")
        self.method_status.setWordWrap(True)
        lay.addWidget(self.method_status, 5, 0, 1, n_cols + 1)
        self._sync_method_widgets()
        return box

    def _sync_method_widgets(self):
        adaptive = self._is_adaptive()
        what = "dt_max" if adaptive else "dt"
        self.dt_label.setText(what)
        self.dt_spin.setToolTip("largest allowed time step of the adaptive scheme" if adaptive
                                else "the time step of the scheme")
        for label, spin in self.tol_spins.values():
            label.setEnabled(adaptive)
            spin.setEnabled(adaptive)
        dt = float(self.params["dt"])
        self.speed_group.setExclusive(False)
        for i, (b, value) in enumerate(zip(self.speed_buttons, self.speed_levels)):
            b.setToolTip(f"{what} = {value:g}")
            b.setChecked(abs(value - dt) <= 1e-12 * max(abs(value), abs(dt)))
        self.speed_group.setExclusive(True)

    def _speed_clicked(self, k):
        self.dt_spin.setValue(self.speed_levels[k])          # calls _set_dt
        self._sync_method_widgets()

    def _set_dt(self, value):
        adaptive = self._is_adaptive()
        # an adaptive scheme reads dt_max in step(); a fixed-step scheme needs build(p) again
        self.sim.set_param("dt", value, rebuild=not adaptive)
        if not adaptive and not self.running:
            self.sim.request_build()
        self._sync_method_widgets()
        self.show_message(f"{'dt_max' if adaptive else 'dt'} = {value:.6g}")

    def _set_tolerance(self, name):
        value = float(self.tol_spins[name][1].value())
        self.sim.set_param(name, value, rebuild=False)
        self.show_message(f"{name} = {value:.3g}")

    def _method_chosen(self, index):
        name = self.method_combo.itemData(index)
        if name not in self.methods or name == self.method:
            return
        self.method = name
        self.build_fn, self.step_fn = self.methods[name]
        self.sim.set_scheme(self.step_fn, self.build_fn)
        self._sync_method_widgets()
        self.show_message(f"Scheme: {name}" + (" (adaptive time step, dt_max = "
                                               f"{float(self.params['dt']):.4g})" if self._is_adaptive()
                                               else f" (fixed time step dt = {float(self.params['dt']):.4g})"))
        self._render_diagnostics()

    def _method_status_text(self):
        s = self.sim.stats()
        if not self._is_adaptive():
            return f"fixed step: dt = {float(self.params['dt']):.4g}"
        last = f"{s['dt']:.3g}" if s["dt"] is not None else "-"
        text = f"last dt = {last}   rejected: {s['rejected']}"
        if s["newton"] and s["accepted"]:
            text += f"   Newton it./step: {s['newton'] / s['accepted']:.1f}"
        return text

    def _brush_box(self):
        box = QtWidgets.QGroupBox("Brush (mouse perturbations)")
        lay = QtWidgets.QFormLayout(box)

        self.mode_combo = QtWidgets.QComboBox()
        self.mode_combo.addItems(["Add", "Set"])
        self.mode_combo.setCurrentText(self.brush["mode"])
        self.mode_combo.setToolTip("Add: add +strength (left button) or -strength (right button)\n"
                                   "Set: move the values towards 'strength'")
        lay.addRow("Mode", self.mode_combo)

        self.size_spin = pg.SpinBox(value=self.brush["size"], dec=True, step=0.1, decimals=4, compactHeight=False,
                                    bounds=(0.5 * self.h, self.length), minStep=0.1 * self.h)
        self.size_spin.setToolTip("Radius of the brush, in the units of x")
        lay.addRow("Size (radius)", self.size_spin)

        self.strength_spin = pg.SpinBox(value=self.brush["strength"], dec=True, step=0.1,
                                        decimals=4, minStep=1e-6, compactHeight=False)
        self.strength_spin.setToolTip("Add mode: amount added in the centre of the brush\n"
                                      "Set mode: value written into the field")
        lay.addRow("Strength / value", self.strength_spin)

        self.shape_combo = QtWidgets.QComboBox()
        self.shape_combo.addItems(["Smooth", "Flat"])
        self.shape_combo.setToolTip("Smooth: cosine bump, Flat: the same everywhere in the brush")
        lay.addRow("Shape", self.shape_combo)

        self.target_combo = QtWidgets.QComboBox()
        self.target_combo.addItems(["Clicked field only", "All fields"])
        lay.addRow("Apply to", self.target_combo)

        self.height_check = QtWidgets.QCheckBox("Set mode: value = mouse height")
        self.height_check.setChecked(True)
        self.height_check.setToolTip("1D only: in Set mode the curve is pulled to the height "
                                     "of the mouse, so you can draw a profile")
        if self.dim == 1:
            lay.addRow(self.height_check)

        hint = QtWidgets.QLabel("Left button: paint.  Right button: paint with -strength.\n"
                                "Click or drag on any field, also while running.")
        hint.setStyleSheet("color: #666;")
        lay.addRow(hint)
        self.size_spin.sigValueChanged.connect(lambda *a: self._update_cursor())
        self.target_combo.currentIndexChanged.connect(lambda *a: self._update_cursor())
        return box

    def _parameter_box(self, ranges):
        box = QtWidgets.QGroupBox("Parameters")
        lay = QtWidgets.QGridLayout(box)
        self.param_rows = {}
        for i, (name, value) in enumerate(self.params.items()):
            if isinstance(value, bool) or not isinstance(value, (int, float, np.floating, np.integer)):
                continue                            # only numbers get sliders
            if name in self.hidden_params:
                continue                            # dt, rtol, atol: panel "Method"
            row = ParamRow(name, value, ranges.get(name))
            row.changed.connect(self._param_changed)
            lay.addWidget(row.label, i, 0)
            lay.addWidget(row.slider, i, 1)
            lay.addWidget(row.spin, i, 2)
            self.param_rows[name] = row
        restore = QtWidgets.QPushButton("Restore defaults")
        restore.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)
        restore.clicked.connect(self._restore_params)
        lay.addWidget(restore, len(self.params), 0, 1, 3)
        lay.setColumnStretch(1, 1)
        return box

    def _display_box(self):
        box = QtWidgets.QGroupBox("Display")
        lay = QtWidgets.QFormLayout(box)
        self.cmap_combo = QtWidgets.QComboBox()
        self.cmap_combo.addItems(COLORMAPS)
        self.cmap_combo.currentIndexChanged.connect(self._colormap_changed)
        if self.dim == 2:
            lay.addRow("Colour map", self.cmap_combo)
        # per component: automatic range, or fixed min / max
        what = "colour scale" if self.dim == 2 else "y-range"
        grid = QtWidgets.QGridLayout()
        grid.addWidget(QtWidgets.QLabel(f"<b>{what}</b>"), 0, 0)
        grid.addWidget(QtWidgets.QLabel("Auto"), 0, 1)
        grid.addWidget(QtWidgets.QLabel("min"), 0, 2)
        grid.addWidget(QtWidgets.QLabel("max"), 0, 3)
        self.range_rows = []
        for k, name in enumerate(self.names):
            auto = QtWidgets.QCheckBox()
            auto.setChecked(True)
            auto.setToolTip("On: the range follows the solution.  Off: type min and max"
                            + (" (or drag the ends of the colour bar)" if self.dim == 2 else ""))
            lo = pg.SpinBox(value=0.0, dec=True, step=0.1, decimals=4, compactHeight=False)
            hi = pg.SpinBox(value=1.0, dec=True, step=0.1, decimals=4, compactHeight=False)
            for sp in (lo, hi):
                sp.setEnabled(False)
                sp.setMinimumWidth(70)
                sp.sigValueChanged.connect(lambda *a, kk=k: self._range_edited(kk))
            auto.toggled.connect(lambda on, kk=k: self._auto_toggled(kk, on))
            grid.addWidget(QtWidgets.QLabel(name), k + 1, 0)
            grid.addWidget(auto, k + 1, 1)
            grid.addWidget(lo, k + 1, 2)
            grid.addWidget(hi, k + 1, 3)
            self.range_rows.append((auto, lo, hi))
        lay.addRow(grid)
        self.smooth_check = QtWidgets.QCheckBox("Smooth display")
        self.smooth_check.setChecked(True)
        self.smooth_check.setToolTip("2D: colours are interpolated between grid points.\n"
                                     "1D: a smooth monotone curve (PCHIP) is drawn through the grid values.\n"
                                     "Only the picture changes, not the data.")
        self.smooth_check.toggled.connect(self._smooth_changed)
        lay.addRow(self.smooth_check)
        return box

    def _auto(self, k):
        return self.range_rows[k][0].isChecked()

    def _auto_toggled(self, k, on):
        auto, lo, hi = self.range_rows[k]
        lo.setEnabled(not on)
        hi.setEnabled(not on)
        if on:
            self.y_ranges.pop(k, None)
            self.levels.ranges.pop(k, None)
            self.dirty = True
        else:
            self._range_edited(k)

    def _range_edited(self, k):
        auto, lo, hi = self.range_rows[k]
        if auto.isChecked():
            return
        a, b = float(lo.value()), float(hi.value())
        if not b > a:
            self.show_message("min must be smaller than max")
            return
        if self.dim == 1:
            self.plots[k].setYRange(a, b, padding=0)
        else:
            self.bars[k].setLevels((a, b))

    def _bar_dragged(self, k):
        """2D: dragging the colour bar switches this component to a fixed range."""
        auto, lo, hi = self.range_rows[k]
        a, b = self.bars[k].levels()
        auto.blockSignals(True)
        auto.setChecked(False)
        auto.blockSignals(False)
        for sp, v in ((lo, a), (hi, b)):
            sp.setEnabled(True)
            sp.blockSignals(True)
            sp.setValue(float(v))
            sp.blockSignals(False)

    def _sync_range_fields(self):
        """Show the current automatic ranges in the (disabled) min / max fields."""
        for k, (auto, lo, hi) in enumerate(self.range_rows):
            if not auto.isChecked():
                continue
            r = self.y_ranges.get(k) if self.dim == 1 else self.levels.ranges.get(k)
            if r is None:
                continue
            for sp, v in ((lo, r[0]), (hi, r[1])):
                sp.blockSignals(True)
                sp.setValue(float(v))
                sp.blockSignals(False)

    def _file_box(self):
        box = QtWidgets.QGroupBox("Files")
        lay = QtWidgets.QHBoxLayout(box)
        for text, slot in (("Save image", self.save_image), ("Save state", self.save_state),
                           ("Load state", self.load_state)):
            b = QtWidgets.QPushButton(text)
            b.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)
            b.clicked.connect(slot)
            lay.addWidget(b)
        return box

    # --- field plots ---------------------------------------------------------
    def _cmap(self):
        return pg.colormap.get(self.cmap_combo.currentText() if hasattr(self, "cmap_combo") else COLORMAPS[0])

    def _field_view(self):
        self.glw = pg.GraphicsLayoutWidget()
        self.plots, self.vbs, self.cursors = [], [], []
        if self.dim == 1:
            self.curves = []
            for k in range(self.n):
                vb = PaintViewBox(self, k)
                plot = self.glw.addPlot(row=k, col=0, viewBox=vb)
                plain_axes(plot)
                plot.getAxis("left").setWidth(60)   # fixed width: no re-layout when the labels change
                plot.setLabel("left", self.names[k])
                # no grid lines: redrawing them on every frame and mouse move made 1D very slow
                plot.setXRange(0, self.length, padding=0)
                plot.hideButtons()
                if k > 0:
                    plot.setXLink(self.plots[0])
                if k < self.n - 1:
                    plot.getAxis("bottom").setStyle(showValues=False)
                else:
                    plot.setLabel("bottom", "x")
                self.curves.append(plot.plot(pen=pg.mkPen(component_color(k), width=2)))
                cursor = [pg.InfiniteLine(angle=90, movable=False,
                                          pen=pg.mkPen((0, 0, 0, 120), style=QtCore.Qt.PenStyle.DashLine))
                          for _ in range(2)]
                for c in cursor:
                    c.setVisible(False)
                    plot.addItem(c, ignoreBounds=True)
                self.plots.append(plot)
                self.vbs.append(vb)
                self.cursors.append(cursor)
        else:
            cols = self.n if self.n <= 3 else math.ceil(math.sqrt(self.n))
            self.images, self.bars = [], []
            for k in range(self.n):
                vb = PaintViewBox(self, k)
                plot = self.glw.addPlot(row=k // cols, col=k % cols, viewBox=vb, title=self.names[k])
                plain_axes(plot)
                plot.setAspectLocked(True)
                plot.hideButtons()
                plot.setLabel("bottom", "x")
                plot.setLabel("left", "y")
                img = pg.ImageItem()
                plot.addItem(img)
                bar = pg.ColorBarItem(values=(0, 1), colorMap=self._cmap(), width=12, rounding=1e-12,
                                      interactive=True, pen="k")
                bar.setImageItem(img, insert_in=plot)
                bar.sigLevelsChangeFinished.connect(lambda *a, kk=k: self._bar_dragged(kk))
                cursor = QtWidgets.QGraphicsEllipseItem()
                cursor.setPen(pg.mkPen((255, 255, 255, 220), width=1.5, style=QtCore.Qt.PenStyle.DashLine))
                cursor.setZValue(10)
                cursor.setVisible(False)
                plot.addItem(cursor, ignoreBounds=True)
                plot.setRange(xRange=(0, self.length), yRange=(0, self.length), padding=0)
                self.plots.append(plot)
                self.vbs.append(vb)
                self.images.append(img)
                self.bars.append(bar)
                self.cursors.append(cursor)
        self.glw.scene().sigMouseMoved.connect(self._mouse_moved)
        self.mouse_pos = None
        return self.glw

    # -------------------------------------------------------------------------
    # simulation
    # -------------------------------------------------------------------------
    def set_running(self, on):
        self.running = bool(on)
        self.run_button.blockSignals(True)
        self.run_button.setChecked(self.running)
        self.run_button.blockSignals(False)
        self.run_button.setText("Pause" if self.running else "Run")
        self.last_batch_time = time.perf_counter()
        if not self.running:
            self.speed = 0.0
            self.dirty = True

    def _set_steps_per_frame(self, v):
        self.steps_per_frame = int(v)

    def single_step(self):
        self.set_running(False)
        self.sim.request_steps(1)

    def reset(self):
        """Start again from the current initial condition (menu Initial condition)."""
        try:
            if self.ic["type"] == "preset":
                U = self._call_initial(self.config)
                where = "initial(p, config)"
            else:
                U = make_initial(self.ic, self.geom)
                where = "the initial condition"
            U = self._check_shape(self._as_state(U, where))
        except Exception as e:
            self._report_exception("initial(p, config)", e)
            return
        self.sim.set_state(U, 0.0, 0)
        self._clear_history()
        if self.ic["type"] == "preset" and self.config is None:
            self.show_message("Reset to initial(p).")
        elif self.ic["type"] == "preset":
            self.show_message(f"Reset to the initial condition of the preset '{self.config}'.")
        else:
            self.show_message("Reset to the initial condition from the menu Initial condition.")

    def _clear_history(self):
        self.series.clear()
        self.kymo.clear()
        if self.steps_tab is not None:
            self.steps_tab.clear()
        self.levels.reset()
        self.y_ranges.clear()
        self.dirty = True

    def _check_shape(self, U):
        if U.shape != (self.n, self.N**self.dim):
            raise ValueError(f"expected an array of shape {(self.n, self.N**self.dim)}, got {U.shape}")
        return U

    def _tick(self):
        """One frame: collect what the simulation thread computed, ask it for the
        next batch of steps (computed while this frame is drawn) and draw."""
        try:
            result = self.sim.take_result()
            if result is not None:
                self._handle_result(result)
            if self.running and self.sim.idle():
                self.sim.request_steps(self.steps_per_frame)
            M, M_version = self.sim.matrices()
            if M_version != self.shown_M_version:
                self.shown_M_version = M_version
                self.matrices.set_matrices(M)
            if self.dirty or self.sim.version != self.shown_version:
                self._render()
        finally:
            if not self.closed:
                self.timer.start(FRAME_GAP_MS)

    def _handle_result(self, result):
        kind = result[0]
        if kind == "steps":
            U, t, _, _ = self.sim.snapshot()
            self.series.record(t, U)
            self.kymo.record(t, U)
            if self.steps_tab is not None:
                dt = self.sim.stats()["dt"]
                if dt:
                    self.steps_tab.record(t, dt)
            now = time.perf_counter()
            if self.running and self.last_batch_time is not None and now > self.last_batch_time:
                rate = result[1] / (now - self.last_batch_time)
                self.speed = rate if self.speed == 0 else 0.8 * self.speed + 0.2 * rate
            self.last_batch_time = now
        elif kind == "blowup":
            _, bad, t0, t1 = result
            self._error(f"The solution blew up (NaN or inf in {', '.join(self.names[c] for c in bad)}) "
                        f"between t = {t0:.6g} and t = {t1:.6g}. The state was restored to t = {t0:.6g}. "
                        "The scheme may be unstable: try a smaller dt"
                        + (" (a lower speed button) or an implicit / adaptive scheme." if self.methods else "."))
        elif kind == "error":
            self._error(result[1])

    def _param_changed(self, name, value):
        self.sim.set_param(name, value)      # build(p) is called again before the next step
        if not self.running:
            self.sim.request_build()
        if self.phase is not None and self.phase.isVisible():
            self.phase.params_changed()
            QtCore.QTimer.singleShot(500, self._refresh_phase)
        self.show_message(f"{name} = {value:.6g}")

    def _restore_params(self):
        for row in self.param_rows.values():
            row.set_value(row.default)
        self.show_message("Parameters restored to their starting values.")

    # -------------------------------------------------------------------------
    # mouse painting
    # -------------------------------------------------------------------------
    def paint(self, k, px, py, sign, force):
        """Brush at (px, py) in field k.

        One click or one drag is a "stroke".  While dragging, stamps are placed every
        0.35 * radius along the path, so fast mouse movements leave no gaps.  In Add
        mode a stroke adds at most `strength` to every point, however often the
        stamps overlap (it paints a line of constant height)."""
        r = float(self.size_spin.value())
        spacing = 0.35 * r
        if force or self.last_paint is None:
            self.stroke_weight = np.zeros(self.N**self.dim)
            self._stamp(k, px, py, sign, r)
            self.last_paint = (px, py)
            return
        lx, ly = self.last_paint
        dist = math.hypot(px - lx, (py - ly) if self.dim == 2 else 0.0)
        if dist < spacing:
            return
        n_stamps = int(dist // spacing)
        for i in range(1, n_stamps + 1):
            s = i * spacing / dist
            self._stamp(k, lx + s * (px - lx), ly + s * (py - ly), sign, r)
        s = n_stamps * spacing / dist
        self.last_paint = (lx + s * (px - lx), ly + s * (py - ly))

    def _stamp(self, k, px, py, sign, r):
        if self.dim == 1:
            d = np.abs(self.x - px)
        else:
            d = np.hypot(self.X - px, self.Y - py)
        inside = np.flatnonzero(d < r)
        if inside.size == 0:
            return
        if self.shape_combo.currentText() == "Smooth":
            w = 0.5 * (1.0 + np.cos(np.pi * d[inside] / r))
        else:
            w = np.ones(inside.size)
        strength = float(self.strength_spin.value())
        targets = [k] if self.target_combo.currentIndex() == 0 else list(range(self.n))
        if self.mode_combo.currentText() == "Add":
            # only the part of the weight not yet used in this stroke
            old = self.stroke_weight[inside]
            increment = sign * strength * np.maximum(w - old, 0.0)
            self.stroke_weight[inside] = np.maximum(old, w)

            def perturbation(U):
                for c in targets:
                    U[c, inside] += increment
        else:
            value = py if (self.dim == 1 and self.height_check.isChecked()) else strength

            def perturbation(U):
                for c in targets:
                    U[c, inside] += w * (value - U[c, inside])
        # applied by the simulation thread between two time steps (or at once when paused)
        self.sim.perturb(perturbation)
        self.dirty = True

    def end_stroke(self):
        self.last_paint = None

    def _mouse_moved(self, scene_pos):
        self.mouse_pos = None
        for k, vb in enumerate(self.vbs):
            if vb.sceneBoundingRect().contains(scene_pos):
                p = vb.mapSceneToView(scene_pos)
                self.mouse_pos = (k, p.x(), p.y())
        self._update_cursor()

    def _update_cursor(self):
        r = float(self.size_spin.value())
        all_fields = self.target_combo.currentIndex() == 1
        for k, cursor in enumerate(self.cursors):
            show = self.mouse_pos is not None and (all_fields or self.mouse_pos[0] == k)
            if self.dim == 1:
                for c, s in zip(cursor, (-1, 1)):
                    c.setVisible(show)
                    if show:
                        c.setValue(self.mouse_pos[1] + s * r)
            else:
                cursor.setVisible(show)
                if show:
                    _, px, py = self.mouse_pos
                    cursor.setRect(QtCore.QRectF(px - r, py - r, 2 * r, 2 * r))

    # -------------------------------------------------------------------------
    # drawing
    # -------------------------------------------------------------------------
    def _render(self, force=False):
        U, _, _, self.shown_version = self.sim.snapshot()
        if self.dim == 1:
            for k in range(self.n):
                smooth = None
                if self.smooth_check.isChecked():
                    with np.errstate(all="ignore"):
                        smooth = PchipInterpolator(self.x, U[k])(self.x_fine)
                if smooth is not None and np.isfinite(smooth).all():
                    self.curves[k].setData(self.x_fine, smooth)
                else:
                    self.curves[k].setData(self.x, U[k])
                if self._auto(k):
                    self._update_y_range(k, U[k], force)
        else:
            for k in range(self.n):
                self.images[k].setImage(U[k].reshape(self.N, self.N), autoLevels=False)
                if force:
                    self.images[k].setRect(QtCore.QRectF(0, 0, self.length, self.length))
                if self._auto(k):
                    self.bars[k].blockSignals(True)
                    self.bars[k].setLevels(self.levels.update(k, np.nanmin(U[k]), np.nanmax(U[k])))
                    self.bars[k].blockSignals(False)
        self._render_diagnostics(force=force or not self.running)
        self.dirty = False

    def _update_y_range(self, k, u, force=False):
        """1D: change the y-range only when the curve leaves it or fills less than half
        of it.  Changing the range in every frame re-lays out the axes and is slow."""
        lo, hi = float(np.nanmin(u)), float(np.nanmax(u))
        span = max(hi - lo, 1e-3 * max(1.0, abs(lo), abs(hi)))
        current = self.y_ranges.get(k)
        if (force or current is None or lo < current[0] or hi > current[1]
                or span < 0.5 * (current[1] - current[0])):
            new = (lo - 0.15 * span, hi + 0.15 * span)
            self.y_ranges[k] = new
            self.plots[k].setYRange(*new, padding=0)

    def _render_diagnostics(self, force=True):
        # the time label and the bottom tabs are redrawn at most 5 times per second
        # while running, so that they never slow down the simulation or the mouse
        now = time.perf_counter()
        if not force and now - self._last_diagnostics < 0.2:
            return
        self._last_diagnostics = now
        speed = f"   {self.speed:,.0f} steps/s" if self.running else ""
        self.info.setText(f"t = {self.t:.6g}   (step {self.nsteps}){speed}")
        if self.methods:
            self.method_status.setText(self._method_status_text())
        self._sync_range_fields()
        self._refresh_phase()
        w = self.tabs.currentWidget()
        if w is self.series:
            self.series.redraw()
        elif w is self.kymo:
            self.kymo.redraw()
        elif w is not None and w is self.steps_tab:
            self.steps_tab.redraw()

    def _smooth_changed(self, on):
        hint = QtGui.QPainter.RenderHint.SmoothPixmapTransform
        for view in (self.glw, self.kymo.plot):
            view.setRenderHint(hint, bool(on))
            view.viewport().update()
        self.dirty = True

    def _colormap_changed(self, *args):
        cmap = self._cmap()
        if self.dim == 2:
            for bar in self.bars:
                bar.setColorMap(cmap)
        self.kymo.set_colormap(cmap)

    # -------------------------------------------------------------------------
    # files
    # -------------------------------------------------------------------------
    def _default_name(self, ext):
        slug = re.sub(r"[^A-Za-z0-9]+", "_", self.title).strip("_").lower() or "simulation"
        return f"{slug}_t{self.t:.0f}.{ext}"

    def save_image(self):
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save image", self._default_name("png"),
                                                        "PNG image (*.png)")
        if not path:
            return
        if not path.lower().endswith(".png"):
            path += ".png"
        if self.glw.grab().save(path):
            self.show_message(f"Image saved to {path}")
        else:
            self._error(f"Could not write {path}")

    def save_state(self):
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save state", self._default_name("npz"),
                                                        "NumPy archive (*.npz)")
        if not path:
            return
        if not path.lower().endswith(".npz"):
            path += ".npz"
        extra = {f"param_{k}": v for k, v in self.params.items() if k in self.param_rows}
        U, t, _, _ = self.sim.snapshot()
        np.savez(path, U=U, t=t, names=np.array(self.names), dim=self.dim,
                 length=self.length, **extra)
        self.show_message(f"State saved to {path}   (load in Python with np.load(path)['U'])")

    def load_state(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Load state", "", "NumPy archive (*.npz)")
        if not path:
            return
        try:
            data = np.load(path)
            U = self._check_shape(self._as_state(data["U"], os.path.basename(path)))
        except Exception as e:
            self._error(f"Could not load {path}: {e}")
            return
        for key in data.files:
            name = key[len("param_"):]
            if key.startswith("param_") and name in self.param_rows:
                self.param_rows[name].set_value(float(data[key]), emit=False)
                self.sim.set_param(name, float(data[key]))
        self.sim.request_build()
        self.sim.set_state(U, float(data["t"]) if "t" in data.files else 0.0, 0)
        self._clear_history()
        self.show_message(f"State loaded from {path}")

    # -------------------------------------------------------------------------
    # messages
    # -------------------------------------------------------------------------
    def show_message(self, text):
        self.message.setStyleSheet("color: #222;")
        self.message.setText(text)

    def _error(self, text):
        self.set_running(False)
        self.message.setStyleSheet("color: #b00020; font-weight: bold;")
        self.message.setText(text)

    def _report_exception(self, where, e):
        traceback.print_exc()
        self._error(f"Error in {where}: {type(e).__name__}: {e}   (full traceback in the console)")

    def closeEvent(self, ev):
        self.closed = True
        self.timer.stop()
        self.sim.stop()
        super().closeEvent(ev)
