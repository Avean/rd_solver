"""Phase plane window (menu View): nullclines, directions of the reaction ODE,
homogeneous steady states and the current state as a cloud of points (u(x), v(x))."""
import time

import numpy as np
import pyqtgraph as pg
from pyqtgraph.Qt import QtCore, QtWidgets

from .widgets import component_color, plain_axes

GRID = 160          # resolution of the nullcline computation
ARROWS = 17         # arrows per side of the direction field
MAX_POINTS = 4000   # at most this many points of the state are drawn


class PhasePlaneWindow(QtWidgets.QWidget):

    def __init__(self, parent, names, probe, dim):
        super().__init__(parent, QtCore.Qt.WindowType.Window)
        self.setWindowTitle("Phase plane")
        self.resize(760, 680)
        self.names, self.probe, self.dim, self.n = names, probe, dim, len(names)
        self.key = None             # what the nullclines were computed for
        self.steady_key = None
        self.view_changed_at = None
        self.params_changed_at = time.perf_counter()
        self.fitted = False
        self.U = None
        self.p = None

        top = QtWidgets.QHBoxLayout()
        self.x_combo, self.y_combo = QtWidgets.QComboBox(), QtWidgets.QComboBox()
        self.x_combo.addItems(names)
        self.y_combo.addItems(names)
        self.y_combo.setCurrentIndex(1 if self.n > 1 else 0)
        for c in (self.x_combo, self.y_combo):
            c.currentIndexChanged.connect(self._axes_changed)
        top.addWidget(QtWidgets.QLabel("horizontal:"))
        top.addWidget(self.x_combo)
        top.addWidget(QtWidgets.QLabel("vertical:"))
        top.addWidget(self.y_combo)
        top.addSpacing(12)
        self.dir_check = QtWidgets.QCheckBox("Directions")
        self.dir_check.setChecked(True)
        self.state_check = QtWidgets.QCheckBox("Solution as points")
        self.state_check.setChecked(False)
        self.state_check.setToolTip(
            "Draw every grid point x of the domain as one dot at (u(x), v(x)).\n"
            "The whole spatial pattern is then seen in the phase plane.")
        for c in (self.dir_check, self.state_check):
            c.toggled.connect(self._toggles)
            top.addWidget(c)
        top.addStretch(1)

        # ranges of the two axes: Auto (follow the solution) or fixed min / max
        ranges = QtWidgets.QGridLayout()
        ranges.addWidget(QtWidgets.QLabel("<b>axis</b>"), 0, 0)
        ranges.addWidget(QtWidgets.QLabel("Auto"), 0, 1)
        ranges.addWidget(QtWidgets.QLabel("min"), 0, 2)
        ranges.addWidget(QtWidgets.QLabel("max"), 0, 3)
        self.axis_rows = []
        for a in range(2):
            label = QtWidgets.QLabel()
            auto = QtWidgets.QCheckBox()
            auto.setChecked(True)
            auto.setToolTip("On: the range follows the solution.  Off: type min and max\n"
                            "(zooming or dragging with the mouse also switches it off)")
            lo = pg.SpinBox(value=0.0, dec=True, step=0.1, decimals=4, compactHeight=False)
            hi = pg.SpinBox(value=1.0, dec=True, step=0.1, decimals=4, compactHeight=False)
            for sp in (lo, hi):
                sp.setEnabled(False)
                sp.setMinimumWidth(90)
                sp.sigValueChanged.connect(lambda *args, aa=a: self._axis_edited(aa))
            auto.toggled.connect(lambda on, aa=a: self._axis_auto_toggled(aa, on))
            ranges.addWidget(label, a + 1, 0)
            ranges.addWidget(auto, a + 1, 1)
            ranges.addWidget(lo, a + 1, 2)
            ranges.addWidget(hi, a + 1, 3)
            self.axis_rows.append((label, auto, lo, hi))
        ranges_row = QtWidgets.QHBoxLayout()
        ranges_row.addLayout(ranges)
        ranges_row.addStretch(1)

        self.plot = pg.PlotWidget()
        pi = self.plot.getPlotItem()
        plain_axes(pi)
        self.legend = pi.addLegend(offset=(-10, 10), brush=pg.mkBrush(255, 255, 255, 210))
        self.dirs = pi.plot(pen=pg.mkPen((150, 150, 150), width=1), connect="pairs")
        self.state_line = pi.plot(pen=pg.mkPen((0, 0, 0, 60), width=1))
        self.state_pts = pg.ScatterPlotItem(size=4, pen=None, brush=pg.mkBrush(0, 0, 0, 110))
        pi.addItem(self.state_pts)
        self.state_pts.setVisible(False)
        self.state_line.setVisible(False)
        self.null_x = pi.plot(pen=pg.mkPen(component_color(0), width=2.5))
        self.null_y = pi.plot(pen=pg.mkPen(component_color(1), width=2.5))
        self.stable_pts = pg.ScatterPlotItem(size=12, pen=pg.mkPen("k", width=1.5), brush=pg.mkBrush("k"))
        self.unstable_pts = pg.ScatterPlotItem(size=12, pen=pg.mkPen("k", width=1.5), brush=pg.mkBrush("w"))
        pi.addItem(self.stable_pts)
        pi.addItem(self.unstable_pts)
        pi.getViewBox().sigRangeChangedManually.connect(self._view_moved)

        self.info = QtWidgets.QLabel()
        self.info.setWordWrap(True)
        self.info.setStyleSheet("color: #444;")
        # explanation of the dots, shown only when they are switched on
        self.state_note = QtWidgets.QLabel()
        self.state_note.setWordWrap(True)
        self.state_note.setStyleSheet("background: #f3f3f3; border: 1px solid #ccc; padding: 6px;")
        self.state_note.setVisible(False)

        lay = QtWidgets.QVBoxLayout(self)
        lay.addLayout(top)
        lay.addLayout(ranges_row)
        lay.addWidget(self.plot)
        lay.addWidget(self.state_note)
        lay.addWidget(self.info)
        self._axes_changed()

    # ------------------------------------------------------------------
    def _axes_changed(self, *args):
        ix, iy = self.x_combo.currentIndex(), self.y_combo.currentIndex()
        pi = self.plot.getPlotItem()
        pi.setLabel("bottom", self.names[ix])
        pi.setLabel("left", self.names[iy])
        self.axis_rows[0][0].setText(f"horizontal ({self.names[ix]})")
        self.axis_rows[1][0].setText(f"vertical ({self.names[iy]})")
        self.null_x.setPen(pg.mkPen(component_color(ix), width=2.5))
        self.null_y.setPen(pg.mkPen(component_color(iy), width=2.5))
        self._build_legend()
        self._explain()
        self.key = None
        self.steady_key = None
        self.fitted = False
        if self.U is not None:
            self.update_state(self.U, self.p)

    def _build_legend(self):
        ix, iy = self.x_combo.currentIndex(), self.y_combo.currentIndex()
        self.legend.clear()
        self.legend.addItem(self.null_x, f"{self.names[ix]}-nullcline")
        self.legend.addItem(self.null_y, f"{self.names[iy]}-nullcline")
        if self.state_check.isChecked():
            self.legend.addItem(self.state_pts, f"solution per grid point")
        self.legend.addItem(self.stable_pts, "steady state, stable for the ODE")
        self.legend.addItem(self.unstable_pts, "steady state, unstable for the ODE")

    def _explain(self):
        ix, iy = self.x_combo.currentIndex(), self.y_combo.currentIndex()
        u, v = self.names[ix], self.names[iy]
        line = " In 1D the dots are joined in the order of x, so the whole profile is one curve." if self.dim == 1 else ""
        self.state_note.setText(
            f"<b>Black dots = the solution.</b>")

    def _toggles(self, *args):
        self.dirs.setVisible(self.dir_check.isChecked())
        self.state_pts.setVisible(self.state_check.isChecked())
        self.state_line.setVisible(self.state_check.isChecked() and self.dim == 1)
        self.state_note.setVisible(self.state_check.isChecked())
        self._build_legend()

    def _view_moved(self, *args):
        # zoom / pan with the mouse: both axes switch to fixed ranges (the ones now shown)
        (x0, x1), (y0, y1) = self.plot.getPlotItem().getViewBox().viewRange()
        for (label, auto, lo, hi), (a, b) in zip(self.axis_rows, ((x0, x1), (y0, y1))):
            auto.blockSignals(True)
            auto.setChecked(False)
            auto.blockSignals(False)
            for sp, v in ((lo, a), (hi, b)):
                sp.setEnabled(True)
                sp.blockSignals(True)
                sp.setValue(float(v))
                sp.blockSignals(False)
        self.view_changed_at = time.perf_counter()
        QtCore.QTimer.singleShot(250, self._redraw)

    def _axis_auto(self, a):
        return self.axis_rows[a][1].isChecked()

    def _axis_auto_toggled(self, a, on):
        label, auto, lo, hi = self.axis_rows[a]
        lo.setEnabled(not on)
        hi.setEnabled(not on)
        if on:
            self.fitted = False
            self._redraw()
        else:
            self._axis_edited(a)

    def _axis_edited(self, a):
        label, auto, lo, hi = self.axis_rows[a]
        if auto.isChecked():
            return
        v0, v1 = float(lo.value()), float(hi.value())
        if not v1 > v0:
            return
        vb = self.plot.getPlotItem().getViewBox()
        if a == 0:
            vb.setXRange(v0, v1, padding=0)
        else:
            vb.setYRange(v0, v1, padding=0)
        self.view_changed_at = time.perf_counter()
        QtCore.QTimer.singleShot(250, self._redraw)

    def _sync_axis_fields(self):
        """Show the current ranges of the Auto axes in their (disabled) fields."""
        ranges = self.plot.getPlotItem().getViewBox().viewRange()
        for (label, auto, lo, hi), (a, b) in zip(self.axis_rows, ranges):
            if not auto.isChecked():
                continue
            for sp, v in ((lo, a), (hi, b)):
                sp.blockSignals(True)
                sp.setValue(float(v))
                sp.blockSignals(False)

    def _redraw(self):
        if self.U is not None and self.isVisible():
            self.update_state(self.U, self.p)

    def params_changed(self):
        self.params_changed_at = time.perf_counter()

    # ------------------------------------------------------------------
    def update_state(self, U, p):
        """Called by the main window a few times per second while this window is open."""
        self.U, self.p = U, p
        ix, iy = self.x_combo.currentIndex(), self.y_combo.currentIndex()
        mean = U.mean(axis=1)

        # current state
        sel = np.arange(U.shape[1])
        if sel.size > MAX_POINTS:
            sel = np.linspace(0, U.shape[1] - 1, MAX_POINTS).astype(int)
        self.state_pts.setData(U[ix, sel], U[iy, sel])
        if self.dim == 1:
            self.state_line.setData(U[ix], U[iy])

        vb = self.plot.getPlotItem().getViewBox()
        (x0, x1), (y0, y1) = vb.viewRange()
        if self.fitted:
            # Auto axes: fit again when the solution leaves the view or fills only a
            # small part of it
            for a, comp, (v0, v1) in ((0, ix, (x0, x1)), (1, iy, (y0, y1))):
                if not self._axis_auto(a):
                    continue
                d0, d1 = U[comp].min(), U[comp].max()
                outside = d0 < v0 or d1 > v1
                small = 1e-9 < (d1 - d0) < 0.15 * (v1 - v0)
                if outside or small:
                    self.fitted = False
        if not self.fitted:
            self._fit_view(U, ix, iy)
            self.fitted = True
        (x0, x1), (y0, y1) = vb.viewRange()
        self._sync_axis_fields()

        # nullclines and directions: again when the view, the parameters or (for more
        # than two components) the mean of the other components changed
        others = tuple(np.round(np.delete(mean, [ix, iy]), 3)) if self.n > 2 else ()
        view_settled = self.view_changed_at is None or time.perf_counter() - self.view_changed_at > 0.15
        key = (ix, iy, round(x0, 9), round(x1, 9), round(y0, 9), round(y1, 9),
               tuple(sorted(p.items())), others)
        if key != self.key and view_settled:
            self.key = key
            self._nullclines(p, mean, ix, iy, x0, x1, y0, y1)

        # steady states: only when the parameters have not changed for a moment
        steady_key = (ix, iy, round(x0, 6), round(x1, 6), round(y0, 6), round(y1, 6),
                      tuple(sorted(p.items())))
        if steady_key != self.steady_key and time.perf_counter() - self.params_changed_at > 0.4 and view_settled:
            self.steady_key = steady_key
            self._steady_states(p, mean, ix, iy, x0, x1, y0, y1)

    def _fit_view(self, U, ix, iy):
        lo = np.array([U[ix].min(), U[iy].min()])
        hi = np.array([U[ix].max(), U[iy].max()])
        span = np.maximum(hi - lo, 0.2 * np.maximum(np.abs(hi), 0.5))
        lo, hi = lo - 0.4 * span, hi + 0.4 * span
        vb = self.plot.getPlotItem().getViewBox()
        if self._axis_auto(0):
            vb.setXRange(lo[0], hi[0], padding=0)
        if self._axis_auto(1):
            vb.setYRange(lo[1], hi[1], padding=0)

    def _points(self, mean, ix, iy, a, b):
        pts = np.repeat(mean[:, None], a.size, axis=1)
        pts[ix], pts[iy] = a, b
        return pts

    def _nullclines(self, p, mean, ix, iy, x0, x1, y0, y1):
        a = np.linspace(x0, x1, GRID)
        b = np.linspace(y0, y1, GRID)
        A, B = np.meshgrid(a, b, indexing="ij")
        R = self.probe.evaluate(self._points(mean, ix, iy, A.ravel(), B.ravel()), p, mean)
        da, db = a[1] - a[0], b[1] - b[0]
        for item, comp in ((self.null_x, ix), (self.null_y, iy)):
            F = R[comp].reshape(GRID, GRID)
            xs, ys = [], []
            if np.isfinite(F).any():
                for line in pg.functions.isocurve(F, 0.0, connected=True):
                    line = np.asarray(line)
                    xs.extend(list(x0 + (line[:, 0] - 0.5) * da) + [np.nan])
                    ys.extend(list(y0 + (line[:, 1] - 0.5) * db) + [np.nan])
            item.setData(np.array(xs), np.array(ys), connect="finite")

        # directions of (f_x, f_y), drawn as short arrows of equal length on the screen
        if self.dir_check.isChecked():
            a = np.linspace(x0, x1, ARROWS + 2)[1:-1]
            b = np.linspace(y0, y1, ARROWS + 2)[1:-1]
            A, B = np.meshgrid(a, b, indexing="ij")
            A, B = A.ravel(), B.ravel()
            R = self.probe.evaluate(self._points(mean, ix, iy, A, B), p, mean)
            sx, sy = (x1 - x0), (y1 - y0)
            dx, dy = R[ix] / sx, R[iy] / sy                     # in units of the view size
            norm = np.hypot(dx, dy)
            ok = np.isfinite(norm) & (norm > 0)
            dx, dy = np.where(ok, dx / np.where(ok, norm, 1), 0), np.where(ok, dy / np.where(ok, norm, 1), 0)
            length = 0.35 / ARROWS
            ex, ey = A + length * dx * sx, B + length * dy * sy      # tip
            segs_x, segs_y = [], []
            for c, s in ((np.cos(2.6), np.sin(2.6)), (np.cos(-2.6), np.sin(-2.6))):
                hx = (dx * c - dy * s) * 0.4 * length
                hy = (dx * s + dy * c) * 0.4 * length
                segs_x.append(np.stack([ex, ex + hx * sx], axis=1))
                segs_y.append(np.stack([ey, ey + hy * sy], axis=1))
            X = np.concatenate([np.stack([A, ex], axis=1)] + segs_x)[np.tile(ok, 3)]
            Y = np.concatenate([np.stack([B, ey], axis=1)] + segs_y)[np.tile(ok, 3)]
            self.dirs.setData(X.ravel(), Y.ravel(), connect="pairs")

    def _steady_states(self, p, mean, ix, iy, x0, x1, y0, y1):
        guesses = []
        for a in np.linspace(x0, x1, 6)[1:-1]:
            for b in np.linspace(y0, y1, 6)[1:-1]:
                g = mean.copy()
                g[ix], g[iy] = a, b
                guesses.append(g)
        guesses.append(mean.copy())
        states = self.probe.steady_states(p, guesses)
        stable, unstable, lines = [], [], []
        for s in states:
            is_stable, ev = self.probe.stable(s, p)
            (stable if is_stable else unstable).append(s)
            values = ", ".join(f"{self.names[k]} = {s[k]:.4g}" for k in range(self.n))
            eig = ", ".join(f"{e.real:.3g}{e.imag:+.3g}i" if abs(e.imag) > 1e-12 else f"{e.real:.3g}" for e in ev)
            lines.append(f"{'stable' if is_stable else 'unstable'}:  {values}   (eigenvalues of the Jacobian: {eig})")
        self.stable_pts.setData([s[ix] for s in stable], [s[iy] for s in stable])
        self.unstable_pts.setData([s[ix] for s in unstable], [s[iy] for s in unstable])
        text = "Homogeneous steady states in this view (stability of the reaction ODE, without diffusion):<br>"
        text += "<br>".join(lines) if lines else "none found"
        if self.n > 2:
            fixed = ", ".join(f"{self.names[k]} = {mean[k]:.3g}" for k in range(self.n) if k not in (ix, iy))
            text += f"<br>Nullclines and directions: the other components are fixed at their spatial mean ({fixed})."
        self.info.setText(text)
