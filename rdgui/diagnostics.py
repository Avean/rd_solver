"""Bottom tabs of the window: time series, kymograph, matrix viewer."""
import numpy as np
import scipy.sparse as sp
import pyqtgraph as pg
from pyqtgraph.Qt import QtCore, QtGui, QtWidgets

from .widgets import component_color, plain_axes

QUANTITIES = ["mean", "L2 norm", "max - min", "max", "min"]


# =============================================================================
# Time series of spatial averages / norms
# =============================================================================
class TimeSeriesTab(QtWidgets.QWidget):
    CAPACITY = 4000

    def __init__(self, names, cell_volume):
        super().__init__()
        self.names = names
        self.n = len(names)
        self.cell_volume = cell_volume          # h**dim, for the L2 norm

        self.combo = QtWidgets.QComboBox()
        self.combo.addItems(QUANTITIES)
        self.combo.currentIndexChanged.connect(self.redraw)
        top = QtWidgets.QHBoxLayout()
        top.addWidget(QtWidgets.QLabel("Quantity:"))
        top.addWidget(self.combo)
        top.addStretch(1)

        self.plot = pg.PlotWidget()
        # no grid lines: redrawing them on every frame and mouse move made 1D very slow
        self.plot.setLabel("bottom", "t")
        self.plot.addLegend(offset=(-10, 10))
        plain_axes(self.plot.getPlotItem())
        self.curves = [self.plot.plot(pen=pg.mkPen(component_color(k), width=1.5), name=names[k])
                       for k in range(self.n)]
        # long time series: draw at most about one point per pixel
        self.plot.getPlotItem().setDownsampling(auto=True, mode="peak")
        self.plot.getPlotItem().setClipToView(True)

        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(4, 4, 4, 4)
        lay.addLayout(top)
        lay.addWidget(self.plot)
        self.clear()

    def clear(self):
        self.t = np.empty(self.CAPACITY)
        self.values = np.empty((self.CAPACITY, len(QUANTITIES), self.n))
        self.count = 0
        self.redraw()

    def record(self, t, U):
        if self.count == self.CAPACITY:       # full: keep every second sample
            half = self.CAPACITY // 2
            self.t[:half] = self.t[0:self.CAPACITY:2]
            self.values[:half] = self.values[0:self.CAPACITY:2]
            self.count = half
        with np.errstate(over="ignore", invalid="ignore"):
            mx, mn = U.max(axis=1), U.min(axis=1)
            self.values[self.count] = [U.mean(axis=1),
                                       np.sqrt(self.cell_volume * (U**2).sum(axis=1)),
                                       mx - mn, mx, mn]
        self.t[self.count] = t
        self.count += 1

    def redraw(self):
        q = self.combo.currentIndex()
        self.plot.setLabel("left", QUANTITIES[q])
        t = self.t[:self.count]
        for k, c in enumerate(self.curves):
            c.setData(t, self.values[:self.count, q, k])


# =============================================================================
# Size of the time step (panel "Method"; most useful for the adaptive schemes)
# =============================================================================
class StepSizeTab(QtWidgets.QWidget):
    CAPACITY = 4000

    def __init__(self):
        super().__init__()
        self.plot = pg.PlotWidget()
        self.plot.setLabel("bottom", "t")
        self.plot.setLabel("left", "dt")
        self.plot.setLogMode(x=False, y=True)
        plain_axes(self.plot.getPlotItem())
        self.curve = self.plot.plot(pen=pg.mkPen("k", width=1.5), symbol="o", symbolSize=3,
                                    symbolPen=None, symbolBrush="k")
        self.plot.getPlotItem().setDownsampling(auto=True, mode="peak")
        self.plot.getPlotItem().setClipToView(True)
        hint = QtWidgets.QLabel("Size of the last time step in every frame (log scale).  An adaptive scheme "
                                "takes small steps where the solution changes fast and large steps "
                                "where it is smooth, never larger than dt_max.")
        hint.setWordWrap(True)
        hint.setStyleSheet("color: #666;")
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(4, 4, 4, 4)
        lay.addWidget(hint)
        lay.addWidget(self.plot)
        self.clear()

    def clear(self):
        self.t = np.empty(self.CAPACITY)
        self.dt = np.empty(self.CAPACITY)
        self.count = 0
        self.redraw()

    def record(self, t, dt):
        if self.count == self.CAPACITY:       # full: keep every second sample
            half = self.CAPACITY // 2
            self.t[:half] = self.t[0:self.CAPACITY:2]
            self.dt[:half] = self.dt[0:self.CAPACITY:2]
            self.count = half
        self.t[self.count] = t
        self.dt[self.count] = dt
        self.count += 1

    def redraw(self):
        self.curve.setData(self.t[:self.count], self.dt[:self.count])


# =============================================================================
# Kymograph: space-time picture (1D: the whole field, 2D: the middle row)
# =============================================================================
class KymographTab(QtWidgets.QWidget):
    ROWS = 300

    def __init__(self, names, N, length, dim, cmap):
        super().__init__()
        self.names, self.N, self.length, self.dim = names, N, length, dim

        self.combo = QtWidgets.QComboBox()
        self.combo.addItems(names)
        self.combo.currentIndexChanged.connect(self.redraw)
        top = QtWidgets.QHBoxLayout()
        top.addWidget(QtWidgets.QLabel("Component:"))
        top.addWidget(self.combo)
        note = "" if dim == 1 else "   (2D: values along the middle row y = LENGTH/2)"
        top.addWidget(QtWidgets.QLabel(f"horizontal: x, vertical: t (newest at the top){note}"))
        top.addStretch(1)

        self.plot = pg.PlotWidget()
        self.plot.setLabel("bottom", "x")
        self.plot.setLabel("left", "t")
        plain_axes(self.plot.getPlotItem())
        self.plot.getViewBox().setMouseEnabled(x=False, y=False)
        self.img = pg.ImageItem()
        self.plot.addItem(self.img)
        self.bar = pg.ColorBarItem(values=(0, 1), colorMap=cmap, width=12, rounding=1e-12,
                                   interactive=False, pen="k")
        self.bar.setImageItem(self.img, insert_in=self.plot.getPlotItem())

        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(4, 4, 4, 4)
        lay.addLayout(top)
        lay.addWidget(self.plot)
        self.clear()

    def set_colormap(self, cmap):
        self.bar.setColorMap(cmap)

    def clear(self):
        self.buf = np.full((self.ROWS, len(self.names), self.N), np.nan)
        self.times = np.full(self.ROWS, np.nan)
        self.next = 0
        self.filled = 0
        self.img.clear()

    def record(self, t, U):
        if self.dim == 1:
            line = U
        else:
            line = U.reshape(len(self.names), self.N, self.N)[:, self.N // 2, :]
        self.buf[self.next] = line
        self.times[self.next] = t
        self.next = (self.next + 1) % self.ROWS
        self.filled = min(self.filled + 1, self.ROWS)

    def redraw(self):
        if self.filled < 2:
            return
        order = (np.arange(self.filled) + (self.next - self.filled)) % self.ROWS
        k = self.combo.currentIndex()
        data = self.buf[order, k, :]
        t0, t1 = self.times[order[0]], self.times[order[-1]]
        if t1 <= t0:
            t1 = t0 + 1e-9
        lo, hi = np.nanmin(data), np.nanmax(data)
        if hi - lo < 1e-12:
            hi = lo + 1e-12
        self.img.setImage(data, autoLevels=False)
        self.img.setRect(QtCore.QRectF(0, t0, self.length, t1 - t0))
        self.bar.setLevels((lo, hi))
        self.plot.setXRange(0, self.length, padding=0)
        self.plot.setYRange(t0, t1, padding=0)


# =============================================================================
# Matrix viewer: every matrix in the dict returned by build(p)
# =============================================================================
def _is_matrix(obj):
    return sp.issparse(obj) or (isinstance(obj, np.ndarray) and obj.ndim == 2)


class MatrixTab(QtWidgets.QWidget):
    def __init__(self):
        super().__init__()
        self.matrices = {}

        self.combo = QtWidgets.QComboBox()
        self.combo.currentIndexChanged.connect(self._matrix_selected)
        self.block = QtWidgets.QSpinBox()
        self.block.setRange(1, 10**9)
        self.block.setToolTip("Show only the top-left block of this size, e.g. 3*N in 2D\n"
                              "to see the block structure of the 2D Laplacian.")
        self.block.valueChanged.connect(self.redraw)
        top = QtWidgets.QHBoxLayout()
        top.addWidget(QtWidgets.QLabel("Matrix:"))
        top.addWidget(self.combo)
        top.addSpacing(12)
        top.addWidget(QtWidgets.QLabel("top-left block of size:"))
        top.addWidget(self.block)
        top.addStretch(1)

        self.plot = pg.PlotWidget()
        vb = self.plot.getViewBox()
        vb.invertY(True)
        vb.setAspectLocked(True)
        self.plot.setLabel("bottom", "column")
        self.plot.setLabel("left", "row")
        plain_axes(self.plot.getPlotItem())
        self.img = pg.ImageItem()
        self.plot.addItem(self.img)
        self.bar = pg.ColorBarItem(values=(-1, 1), colorMap=pg.colormap.get("CET-D1"), width=12,
                                   rounding=1e-12, interactive=False, pen="k")
        self.bar.setImageItem(self.img, insert_in=self.plot.getPlotItem())

        self.text = QtWidgets.QPlainTextEdit()
        self.text.setReadOnly(True)
        font = QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.SystemFont.FixedFont)
        self.text.setFont(font)
        self.text.setLineWrapMode(QtWidgets.QPlainTextEdit.LineWrapMode.NoWrap)

        split = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
        split.addWidget(self.plot)
        split.addWidget(self.text)
        split.setSizes([500, 500])

        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(4, 4, 4, 4)
        lay.addLayout(top)
        lay.addWidget(split)

    def set_matrices(self, M):
        """Called after every build(): keep the selected matrix if it still exists."""
        new = {}
        if isinstance(M, dict):
            new = {k: v for k, v in M.items() if _is_matrix(v)}
        old_name = self.combo.currentText()
        self.matrices = new
        self.combo.blockSignals(True)
        self.combo.clear()
        self.combo.addItems(list(new))
        if old_name in new:
            self.combo.setCurrentText(old_name)
        self.combo.blockSignals(False)
        self._matrix_selected(keep_block=old_name in new)

    def _matrix_selected(self, *args, keep_block=False):
        name = self.combo.currentText()
        if name in self.matrices:
            n = max(self.matrices[name].shape)
            self.block.blockSignals(True)
            self.block.setMaximum(n)
            if not keep_block:
                self.block.setValue(n)
            self.block.blockSignals(False)
        self.redraw()

    def redraw(self):
        if not self.isVisible():
            return
        name = self.combo.currentText()
        if name not in self.matrices:
            self.img.clear()
            self.text.setPlainText("build(p) returned no matrices.\n\n"
                                   "Every NumPy array or scipy.sparse matrix in the dict returned "
                                   "by build(p) is listed here.")
            return
        A = self.matrices[name]
        sparse = sp.issparse(A)
        A = A.tocsr() if sparse else np.asarray(A)
        n_rows, n_cols = A.shape
        b = min(self.block.value(), n_rows, n_cols)
        B = A[:b, :b]
        nnz = A.nnz if sparse else int(np.count_nonzero(A))

        # Picture with at most P x P pixels.  When the block is larger, every pixel
        # covers several entries and shows the one with the largest |value|, so that
        # thin diagonals stay visible.
        vb = self.plot.getViewBox()
        P = int(min(b, max(50, min(vb.width(), vb.height()))))
        C = sp.coo_matrix(B)
        keep = C.data != 0
        rows, cols, vals = C.row[keep], C.col[keep], C.data[keep]
        order = np.argsort(np.abs(vals))                 # largest |value| written last
        picture = np.zeros((P, P))
        picture[rows[order] * P // b, cols[order] * P // b] = vals[order]
        vmax = float(np.abs(vals).max()) if vals.size else 1.0
        self.img.setImage(picture, autoLevels=False)
        self.bar.setLevels((-vmax, vmax))
        if P == b:
            mode = "values (blue < 0 < red)"
        else:
            mode = f"values, each pixel = {b / P:.1f} x {b / P:.1f} entries (largest |value| shown)"
        self.img.setRect(QtCore.QRectF(0, 0, b, b))
        self.plot.setRange(xRange=(0, b), yRange=(0, b), padding=0.02)

        lines = [f"{name}:  {n_rows} x {n_cols}  {'sparse' if sparse else 'dense'} matrix",
                 f"non-zero entries: {nnz}  ({100 * nnz / (n_rows * n_cols):.3g} % of all)"]
        if n_rows == n_cols:
            diff = A - A.T
            dmax = abs(diff).max() if sparse else np.abs(diff).max()
            amax = abs(A).max() if sparse else np.abs(A).max()
            lines.append(f"symmetric: {'yes' if dmax <= 1e-12 * max(amax, 1e-300) else 'no'}")
            diag = A.diagonal()
            lines.append(f"diagonal: from {diag.min():.6g} to {diag.max():.6g}")
        lines.append(f"picture: {mode}")
        k = min(b, 10)
        Bk = A[:k, :k]
        Bk = Bk.toarray() if sparse else np.asarray(Bk, dtype=float)
        lines.append(f"\ntop-left {k} x {k} entries:")
        lines.append(np.array2string(Bk, precision=4, suppress_small=True, max_line_width=1000))
        self.text.setPlainText("\n".join(lines))

    def showEvent(self, ev):
        super().showEvent(ev)
        self.redraw()
