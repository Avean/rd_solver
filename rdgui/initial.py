"""Initial conditions built by the window (menu "Initial condition"), and the dialog
in which they are entered.

A custom initial condition is described by a small dict ("spec"):

    type    "constant" | "bump" | "mode" | "halves"
    values  one constant per component
    noise   amplitude of random noise per component (Gaussian, standard deviation)
    extra   per component: bump height / mode amplitude / value in the right half
    radius, centre         bump: radius and centre
    mode                   (k, l): cos(k pi x / L) * cos(l pi y / L)  (l is ignored in 1D)
"""
import numpy as np
import pyqtgraph as pg
from pyqtgraph.Qt import QtCore, QtWidgets

TYPES = [
    ("constant", "Constant values + noise"),
    ("bump", "Constant values + bump"),
    ("mode", "Constant values + one cosine mode"),
    ("halves", "Two halves (left / right)"),
]
EXTRA_LABEL = {"constant": None, "bump": "Bump height", "mode": "Mode amplitude",
               "halves": "Value (right half)"}


def make_initial(spec, geom, rng=np.random):
    """Build the state (array of shape (n, N**dim)) described by spec."""
    n, N, dim, length = geom["n"], geom["N"], geom["dim"], geom["length"]
    npts = N**dim
    U = np.array([np.full(npts, float(c)) for c in spec["values"]])
    kind = spec["type"]
    if dim == 1:
        x = geom["x"]
        y = np.zeros_like(x)
    else:
        x, y = geom["X"], geom["Y"]
    if kind == "bump":
        x0, y0 = spec["centre"]
        r = np.hypot(x - x0, (y - y0) if dim == 2 else 0.0)
        shape = np.exp(-(r / float(spec["radius"]))**2)
        for k in range(n):
            U[k] += float(spec["extra"][k]) * shape
    elif kind == "mode":
        kx, ky = spec["mode"]
        shape = np.cos(kx * np.pi * x / length)
        if dim == 2:
            shape = shape * np.cos(ky * np.pi * y / length)
        for k in range(n):
            U[k] += float(spec["extra"][k]) * shape
    elif kind == "halves":
        right = x > length / 2
        for k in range(n):
            U[k, right] = float(spec["extra"][k])
    for k in range(n):
        if spec["noise"][k] != 0:
            U[k] += float(spec["noise"][k]) * rng.standard_normal(npts)
    return U


def default_spec(kind, state, geom):
    """Sensible starting values for each type, around the homogeneous state `state`."""
    n, length = geom["n"], geom["length"]
    s = np.asarray(state, float)
    scale = np.maximum(np.abs(s), 0.1)
    spec = {"type": kind, "values": list(s), "noise": [0.0] * n, "extra": [0.0] * n,
            "radius": length / 20, "centre": (length / 2, length / 2), "mode": (4, 0 if geom["dim"] == 1 else 4)}
    if kind == "constant":
        spec["noise"] = list(0.01 * scale)
    elif kind == "bump":
        spec["extra"] = [max(1.0, abs(s[0]))] + [0.0] * (n - 1)
    elif kind == "mode":
        spec["extra"] = list(0.01 * scale)
    elif kind == "halves":
        spec["extra"] = [s[0] + 1.0] + list(s[1:])
    return spec


def _spin(value=0.0):
    return pg.SpinBox(value=float(value), dec=True, step=0.1, decimals=6, minStep=1e-9,
                      compactHeight=False)


class InitialConditionDialog(QtWidgets.QDialog):
    """Window for entering a custom initial condition.  `apply_cb(spec)` resets the
    simulation with it; `steady_cb(guess)` returns (state, text) or (None, text)."""

    def __init__(self, parent, names, geom, apply_cb, steady_cb=None):
        super().__init__(parent)
        self.setWindowTitle("Initial condition")
        self.names, self.geom, self.n = names, geom, len(names)
        self.apply_cb, self.steady_cb = apply_cb, steady_cb
        self.setModal(False)

        lay = QtWidgets.QVBoxLayout(self)
        form = QtWidgets.QFormLayout()
        self.type_combo = QtWidgets.QComboBox()
        for key, label in TYPES:
            self.type_combo.addItem(label, key)
        self.type_combo.currentIndexChanged.connect(self._type_changed)
        form.addRow("Type", self.type_combo)
        lay.addLayout(form)

        # one row per component: value, noise, extra
        grid = QtWidgets.QGridLayout()
        grid.addWidget(QtWidgets.QLabel("<b>Component</b>"), 0, 0)
        grid.addWidget(QtWidgets.QLabel("<b>Value</b>"), 0, 1)
        grid.addWidget(QtWidgets.QLabel("<b>Noise</b>"), 0, 2)
        self.extra_header = QtWidgets.QLabel()
        grid.addWidget(self.extra_header, 0, 3)
        self.value_spins, self.noise_spins, self.extra_spins = [], [], []
        for k, name in enumerate(names):
            grid.addWidget(QtWidgets.QLabel(name), k + 1, 0)
            for col, store in ((1, self.value_spins), (2, self.noise_spins), (3, self.extra_spins)):
                sp = _spin()
                sp.setMinimumWidth(110)
                grid.addWidget(sp, k + 1, col)
                store.append(sp)
        for sp in self.noise_spins:
            sp.setToolTip("Standard deviation of random noise added to this component (0 = none)")
        lay.addLayout(grid)

        steady_row = QtWidgets.QHBoxLayout()
        self.steady_button = QtWidgets.QPushButton("Fill values with a steady state")
        self.steady_button.setToolTip("Solve reaction(u, v, ...) = 0 for a homogeneous state, starting\n"
                                      "from the values in the table (enter a guess to find another one)")
        self.steady_button.clicked.connect(self._fill_steady)
        self.steady_button.setEnabled(steady_cb is not None)
        steady_row.addWidget(self.steady_button)
        steady_row.addStretch(1)
        lay.addLayout(steady_row)
        self.steady_label = QtWidgets.QLabel()
        self.steady_label.setWordWrap(True)
        self.steady_label.setStyleSheet("color: #444;")
        lay.addWidget(self.steady_label)

        # settings of the bump and of the mode
        self.bump_box = QtWidgets.QGroupBox("Bump:  value + height * exp(-(r / radius)^2)")
        bf = QtWidgets.QFormLayout(self.bump_box)
        self.radius_spin = _spin(geom["length"] / 20)
        self.cx_spin = _spin(geom["length"] / 2)
        self.cy_spin = _spin(geom["length"] / 2)
        bf.addRow("Radius", self.radius_spin)
        bf.addRow("Centre x", self.cx_spin)
        if geom["dim"] == 2:
            bf.addRow("Centre y", self.cy_spin)
        lay.addWidget(self.bump_box)

        title = ("Mode:  value + amplitude * cos(k pi x / L)" if geom["dim"] == 1
                 else "Mode:  value + amplitude * cos(k pi x / L) cos(l pi y / L)")
        self.mode_box = QtWidgets.QGroupBox(title)
        mf = QtWidgets.QFormLayout(self.mode_box)
        self.k_spin = QtWidgets.QSpinBox()
        self.k_spin.setRange(0, geom["N"] - 1)
        self.l_spin = QtWidgets.QSpinBox()
        self.l_spin.setRange(0, geom["N"] - 1)
        mf.addRow("k", self.k_spin)
        if geom["dim"] == 2:
            mf.addRow("l", self.l_spin)
        note = QtWidgets.QLabel("These cosines are exactly the eigenvectors of the Neumann Laplacian\n"
                                f"(eigenvalue -(k pi / L)^2 in the continuous problem).")
        note.setStyleSheet("color: #666;")
        mf.addRow(note)
        lay.addWidget(self.mode_box)

        buttons = QtWidgets.QHBoxLayout()
        buttons.addStretch(1)
        apply_button = QtWidgets.QPushButton("Apply (restart)")
        apply_button.setDefault(True)
        apply_button.clicked.connect(self._apply)
        close_button = QtWidgets.QPushButton("Close")
        close_button.clicked.connect(self.close)
        buttons.addWidget(apply_button)
        buttons.addWidget(close_button)
        lay.addLayout(buttons)
        self._type_changed()

    # ------------------------------------------------------------------
    def set_spec(self, spec):
        i = [key for key, _ in TYPES].index(spec["type"])
        self.type_combo.setCurrentIndex(i)
        for k in range(self.n):
            self.value_spins[k].setValue(float(spec["values"][k]))
            self.noise_spins[k].setValue(float(spec["noise"][k]))
            self.extra_spins[k].setValue(float(spec["extra"][k]))
        self.radius_spin.setValue(float(spec["radius"]))
        self.cx_spin.setValue(float(spec["centre"][0]))
        self.cy_spin.setValue(float(spec["centre"][1]))
        self.k_spin.setValue(int(spec["mode"][0]))
        self.l_spin.setValue(int(spec["mode"][1]))
        self.steady_label.setText("")
        self._type_changed()

    def spec(self):
        return {
            "type": self.type_combo.currentData(),
            "values": [float(s.value()) for s in self.value_spins],
            "noise": [float(s.value()) for s in self.noise_spins],
            "extra": [float(s.value()) for s in self.extra_spins],
            "radius": max(float(self.radius_spin.value()), 1e-9),
            "centre": (float(self.cx_spin.value()), float(self.cy_spin.value())),
            "mode": (int(self.k_spin.value()), int(self.l_spin.value())),
        }

    def _type_changed(self, *args):
        kind = self.type_combo.currentData()
        label = EXTRA_LABEL[kind]
        self.extra_header.setText(f"<b>{label}</b>" if label else "")
        for sp in self.extra_spins:
            sp.setVisible(label is not None)
        self.bump_box.setVisible(kind == "bump")
        self.mode_box.setVisible(kind == "mode")
        self.adjustSize()

    def _fill_steady(self):
        guess = [float(s.value()) for s in self.value_spins]
        state, text = self.steady_cb(guess)
        if state is not None:
            for k in range(self.n):
                self.value_spins[k].setValue(float(state[k]))
        self.steady_label.setText(text)

    def _apply(self):
        self.apply_cb(self.spec())
