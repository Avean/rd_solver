"""Small building blocks of the window: paintable plot area, parameter row, helpers."""
import numpy as np
import pyqtgraph as pg
from pyqtgraph.Qt import QtCore, QtWidgets

LEFT = QtCore.Qt.MouseButton.LeftButton
RIGHT = QtCore.Qt.MouseButton.RightButton

# colours for curves of the individual components (matplotlib "tab10")
COMPONENT_COLORS = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e",
                    "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf"]


def component_color(k):
    return COMPONENT_COLORS[k % len(COMPONENT_COLORS)]


class PaintViewBox(pg.ViewBox):
    """A ViewBox in which mouse clicks and drags are sent to `painter.paint`
    instead of panning/zooming the view."""

    def __init__(self, painter, index):
        super().__init__(enableMenu=False)
        self.painter = painter
        self.index = index
        self.setMouseEnabled(x=False, y=False)

    @staticmethod
    def _sign(ev):
        return 1.0 if ev.button() == LEFT else -1.0

    def mouseClickEvent(self, ev):
        if ev.button() in (LEFT, RIGHT):
            ev.accept()
            p = self.mapSceneToView(ev.scenePos())
            self.painter.paint(self.index, p.x(), p.y(), self._sign(ev), force=True)
            self.painter.end_stroke()
        else:
            super().mouseClickEvent(ev)

    def mouseDragEvent(self, ev, axis=None):
        if ev.button() not in (LEFT, RIGHT):
            ev.ignore()
            return
        ev.accept()
        sign = self._sign(ev)
        if ev.isStart():
            p0 = self.mapSceneToView(ev.buttonDownScenePos())
            self.painter.paint(self.index, p0.x(), p0.y(), sign, force=True)
        p = self.mapSceneToView(ev.scenePos())
        self.painter.paint(self.index, p.x(), p.y(), sign, force=False)
        if ev.isFinish():
            self.painter.end_stroke()

    def wheelEvent(self, ev, axis=None):
        ev.ignore()          # no zooming with the wheel


def plain_axes(plot):
    """Switch off pyqtgraph's automatic rescaling of axis numbers (e.g. "x0.001")."""
    for name in ("left", "bottom", "right", "top"):
        plot.getAxis(name).enableAutoSIPrefix(False)


def default_range(value):
    """Slider range used when the student does not give one."""
    if value > 0:
        return 0.0, 2.0 * value
    if value < 0:
        return 2.0 * value, 0.0
    return -1.0, 1.0


class ParamRow(QtCore.QObject):
    """Label + slider + spin box for one parameter."""

    changed = QtCore.Signal(str, float)
    STEPS = 1000

    def __init__(self, name, value, rng):
        super().__init__()
        self.name = name
        self.default = float(value)
        self.lo, self.hi = (float(rng[0]), float(rng[1])) if rng is not None else default_range(value)
        if self.hi <= self.lo:
            self.hi = self.lo + 1.0

        self.label = QtWidgets.QLabel(name)
        self.label.setToolTip(f"{name}: slider range [{self.lo:g}, {self.hi:g}]; "
                              "any value can be typed in the box")
        self.slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.slider.setRange(0, self.STEPS)
        self.slider.setMinimumWidth(90)
        self.spin = pg.SpinBox(value=self.default, dec=True, step=0.1, decimals=5, compactHeight=False,
                               minStep=max((self.hi - self.lo) / self.STEPS, 1e-12))
        self.spin.setMinimumWidth(80)
        self._set_slider(self.default)

        self.slider.valueChanged.connect(self._slider_moved)
        self.spin.sigValueChanged.connect(self._spin_changed)

    def _set_slider(self, value):
        pos = int(round((value - self.lo) / (self.hi - self.lo) * self.STEPS))
        self.slider.blockSignals(True)
        self.slider.setValue(int(np.clip(pos, 0, self.STEPS)))
        self.slider.blockSignals(False)

    def _slider_moved(self, pos):
        value = self.lo + (self.hi - self.lo) * pos / self.STEPS
        self.spin.blockSignals(True)
        self.spin.setValue(value)
        self.spin.blockSignals(False)
        self.changed.emit(self.name, float(value))

    def _spin_changed(self, *args):
        value = float(self.spin.value())
        self._set_slider(value)
        self.changed.emit(self.name, value)

    def set_value(self, value, emit=True):
        value = float(value)
        self.spin.blockSignals(True)
        self.spin.setValue(value)
        self.spin.blockSignals(False)
        self._set_slider(value)
        if emit:
            self.changed.emit(self.name, value)

    def set_default(self, value):
        """New starting value (another preset); the slider range grows if needed."""
        value = float(value)
        self.default = value
        if value < self.lo or value > self.hi:
            lo, hi = default_range(value)
            self.lo, self.hi = min(self.lo, lo), max(self.hi, hi)
            self.label.setToolTip(f"{self.name}: slider range [{self.lo:g}, {self.hi:g}]; "
                                  "any value can be typed in the box")
        self.set_value(value)


class RangeTracker:
    """Automatic plot ranges that grow at once but shrink slowly (no flicker)."""

    def __init__(self, shrink=0.15):
        self.shrink = shrink
        self.ranges = {}

    def reset(self):
        self.ranges.clear()

    def update(self, key, lo, hi, pad=0.0):
        lo, hi = float(lo), float(hi)
        mid = 0.5 * (lo + hi)
        min_span = 1e-3 * max(1.0, abs(mid))
        if hi - lo < min_span:
            lo, hi = mid - 0.5 * min_span, mid + 0.5 * min_span
        extra = pad * (hi - lo)
        lo, hi = lo - extra, hi + extra
        old = self.ranges.get(key)
        if old is not None:
            olo, ohi = old
            lo = lo if lo < olo else olo + self.shrink * (lo - olo)
            hi = hi if hi > ohi else ohi + self.shrink * (hi - ohi)
        self.ranges[key] = (lo, hi)
        return lo, hi
