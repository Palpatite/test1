"""Physical layout views and sampled S-parameter plots."""
import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QPainter, QPixmap, QPolygonF
from PySide6.QtWidgets import QGraphicsRectItem, QHBoxLayout, QLabel, QWidget

from desktop.session import extrema, traces
from geometry.mom_layout import pad_port_points_mm
from optimization.filter_target import target_from


class LayoutPlot(pg.PlotWidget):
    enlarge_requested = Signal()

    def __init__(self, geometry, title, difference=False, clickable=False):
        super().__init__(background='#f7fafc')
        self.layout_title = title
        self.difference = difference
        self.geometry = geometry
        plot = self.getPlotItem()
        plot.setTitle(title, color='#253850', size='10pt')
        plot.setAspectLocked()
        plot.setLabel('bottom', 'x', units='mm')
        plot.setLabel('left', 'y', units='mm')
        r, f = geometry['optimization_region'], geometry['feed']
        x0, x1, y0, y1 = (r[k] for k in ('x_min', 'x_max', 'y_min', 'y_max'))
        feed, pad, w = (f[k] for k in ('length', 'pad_size', 'width_nominal'))
        self.rect = QRectF(x0, y0, x1-x0, y1-y0)
        self.image = pg.ImageItem(axisOrder='row-major')
        self.colors = np.array([[232, 238, 245], [245, 173, 55], [32, 158, 122], [209, 65, 82]], np.uint8)
        plot.addItem(self.image)
        self.set_mask(None)
        gx = np.linspace(x0, x1, geometry['columns_x']+1)
        gy = np.linspace(y0, y1, geometry['rows_y']+1)
        self.grid_lines = plot.plot(np.r_[np.column_stack((gx, gx)).ravel(), np.tile([x0, x1], len(gy))],
                  np.r_[np.tile([y0, y1], len(gx)), np.column_stack((gy, gy)).ravel()],
                  connect='pairs', pen=pg.mkPen('#9eafc3', width=.45))
        self.feed_shapes = []
        for pos, width, height in ((x0-feed-pad, pad, pad), (x0-feed, feed, w),
                                   (x1, feed, w), (x1+feed, pad, pad)):
            shape = QGraphicsRectItem(pos, -height/2, width, height)
            shape.setBrush(pg.mkBrush('#f5ad37'))
            shape.setPen(pg.mkPen('#986424'))
            plot.addItem(shape)
            self.feed_shapes.append(shape)
        self.port_marks = []
        for i in (1, 2):
            dot = plot.plot(pen=None, symbol='o', symbolSize=7, symbolBrush='#216db1', symbolPen=None)
            edge = plot.plot(pen=pg.mkPen('#216db1', width=3))
            label = pg.TextItem(f'P{i}', color='#216db1', anchor=(.5, 1.))
            plot.addItem(label)
            self.port_marks.append((dot, edge, label))
        self.set_ports(g=geometry)
        self.initial_x = (x0-feed-pad-.15, x1+feed+pad+.15)
        self.initial_y = (y0, y1)
        self.reset_view()
        if clickable:
            self.setToolTip('点击图内打开大图')
            self.scene().sigMouseClicked.connect(self._request_enlarge)

    def set_ports(self, g):
        pad = g['feed']['pad_size']
        centered = g['feed'].get('port_location') == 'pad_center'
        for (dot, edge, label), (x, y) in zip(self.port_marks, pad_port_points_mm(g)):
            if centered:
                dot.setData([x], [y])
                edge.clear()
            else:
                dot.clear()
                edge.setData([x, x], [-pad/2, pad/2])
            label.setPos(x, y+.12)

    def set_geometry(self, g):
        if g == self.geometry:
            return
        self.geometry = g
        r, f = g['optimization_region'], g['feed']
        x0, x1, y0, y1 = (r[k] for k in ('x_min', 'x_max', 'y_min', 'y_max'))
        feed, pad, w = (f[k] for k in ('length', 'pad_size', 'width_nominal'))
        self.rect = QRectF(x0, y0, x1-x0, y1-y0)
        gx, gy = np.linspace(x0, x1, g['columns_x']+1), np.linspace(y0, y1, g['rows_y']+1)
        self.grid_lines.setData(
            np.r_[np.column_stack((gx, gx)).ravel(), np.tile([x0, x1], len(gy))],
            np.r_[np.tile([y0, y1], len(gx)), np.column_stack((gy, gy)).ravel()], connect='pairs')
        for item, (pos, width, height) in zip(self.feed_shapes, (
                (x0-feed-pad, pad, pad), (x0-feed, feed, w), (x1, feed, w), (x1+feed, pad, pad))):
            item.setRect(pos, -height/2, width, height)
        if self.image.image is not None:
            self.image.setRect(self.rect)
        self.set_ports(g)
        self.initial_x, self.initial_y = (x0-feed-pad-.15, x1+feed+pad+.15), (y0, y1)
        self.reset_view()
    def reset_view(self):
        self.getPlotItem().setRange(xRange=self.initial_x, yRange=self.initial_y, padding=.02)

    def _request_enlarge(self, event):
        if (event.button() == Qt.MouseButton.LeftButton
                and self.getViewBox().sceneBoundingRect().contains(event.scenePos())):
            self.enlarge_requested.emit()

    def set_mask(self, current, previous=None):
        if current is None:
            self.image.clear()
            return
        mask = np.asarray(current, bool)
        v = mask.astype(int)
        if self.difference:
            v = np.zeros(mask.shape, int)
            if previous is not None:
                old = np.asarray(previous, bool)
                v[old & mask] = 1
                v[~old & mask] = 2
                v[old & ~mask] = 3
        self.image.setImage(self.colors[v], autoLevels=False, levels=None)
        self.image.setRect(self.rect)


SERIES = (('当前 · PNGF', ('#2459a2', '#087e72')),
          ('上一版 · PNGF', ('#657990', '#929eaa')),
          ('最佳 / 所选 · PNGF', ('#a05a15', '#c18635')),
          ('外部数据', ('#7446a0', '#a063b2')))
LIMIT_COLOR = '#9297a0'
STYLES = (Qt.PenStyle.DashLine, Qt.PenStyle.SolidLine)
SYMBOLS = ('o', 't1')


def _sample(color, channel=None, hollow=False):
    pix = QPixmap(29, 16)
    pix.fill(Qt.GlobalColor.transparent)
    p = QPainter(pix)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    style = STYLES[channel] if channel is not None else Qt.PenStyle.DotLine
    p.setPen(pg.mkPen(color, width=1.6, style=style))
    p.drawLine(1, 8, 28, 8)
    if channel is not None:
        p.setPen(pg.mkPen(color, width=1.2))
        p.setBrush(pg.mkBrush('#f7fafc' if hollow else color))
        if channel == 0:
            p.drawEllipse(QPointF(14, 8), 3.1, 3.1)
        else:
            p.drawPolygon(QPolygonF([QPointF(14, 4), QPointF(10, 11), QPointF(18, 11)]))
    p.end()
    return pix


class CurveLegend(QWidget):
    """Graphical swatches outside the plotting area; hidden curves have no key."""
    def __init__(self):
        super().__init__()
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        channels = QLabel('○ S11   △ S21')
        channels.setToolTip('圆点虚线：S11；三角实线：S21。标记才是实际求解点。')
        layout.addWidget(channels)
        self.keys = []
        for i, (_, colors) in enumerate(SERIES):
            group = QWidget()
            items = QHBoxLayout(group)
            items.setContentsMargins(0, 0, 0, 0)
            items.setSpacing(1)
            label = QLabel()
            for j, color in enumerate(colors):
                sample = QLabel()
                sample.setPixmap(_sample(color, j, hollow=i != 0))
                sample.setToolTip(('S11', 'S21')[j])
                items.addWidget(sample)
            items.addWidget(label)
            layout.addWidget(group)
            self.keys.append((group, label))
        layout.addStretch(1)
        limit = QLabel()
        limit.setPixmap(_sample(LIMIT_COLOR))
        limit.setToolTip('指标线：通带 S11 ≤ −15 dB、S21 ≥ −1.5 dB；阻带 S21 ≤ −20 dB')
        layout.addWidget(limit)
        label = QLabel('指标　× 最差点')
        label.setToolTip(limit.toolTip() + '。× 为当前样点中的带内或阻带最差点。')
        layout.addWidget(label)
        self.limit_label = label
        self.limit_sample = limit

    def set_target(self, target):
        text = (f'通带 S11 ≤ {target.pass_s11_max_db:g} dB，S21 ≥ {target.pass_s21_min_db:g} dB；'
                f'阻带 S21 ≤ {target.stop_s21_max_db:g} dB')
        self.limit_label.setToolTip(text)
        self.limit_sample.setToolTip(text)

    def update_sources(self, previous, best, external):
        labels = ('当前', '上一版' if previous else None, '最佳 / 所选' if best else None,
                  external)
        for (group, label), name in zip(self.keys, labels):
            group.setVisible(name is not None)
            if name is not None:
                label.setText(name)


class CurvePlot(pg.PlotWidget):
    def __init__(self):
        super().__init__(background='#f7fafc')
        self.data, self.hover_pos = [], None
        plot = self.getPlotItem()
        plot.setLabel('left', 'S11 / S21', units='dB')
        plot.setLabel('bottom', '频率', units='GHz')
        plot.showGrid(x=True, y=True, alpha=.15)
        plot.setXRange(0, 20.2, padding=0)
        plot.setYRange(-45, 2, padding=0)
        self.target = None
        self.target_items = []
        self.set_target()
        self.series = []
        for i, (_, colors) in enumerate(SERIES):
            pairs = []
            for j, (color, symbol) in enumerate(zip(colors, SYMBOLS)):
                item = plot.plot(pen=pg.mkPen(color, width=2 if i == 0 else 1.25, style=STYLES[j]),
                                 symbol=symbol, symbolSize=7 if i == 0 else 9,
                                 symbolBrush=color if i == 0 else pg.mkBrush(None),
                                 symbolPen=None if i == 0 else pg.mkPen(color, width=1.2))
                item.setZValue(2 if i == 0 else 1)
                pairs.append(item)
            self.series.append(pairs)
        self.peaks = pg.ScatterPlotItem(symbol='x', size=10, pen=pg.mkPen('#2d4758', width=1.5))
        plot.addItem(self.peaks)
        self.peaks.setZValue(4)
        self.guide = pg.InfiniteLine(angle=90, movable=False, pen=pg.mkPen('#6f8097', width=1))
        plot.addItem(self.guide, ignoreBounds=True)
        self.guide.hide()
        self.tip = pg.TextItem(color='#22364c', fill=pg.mkBrush(249, 252, 255, 246),
                               border=pg.mkPen('#8194aa'))
        self.tip.setZValue(8)
        plot.addItem(self.tip, ignoreBounds=True)
        self.tip.hide()
        self.mouse = pg.SignalProxy(self.scene().sigMouseMoved, rateLimit=25, slot=self._moved)

    def set_target(self, target=None):
        target = target_from(target)
        if self.target == target:
            return
        plot = self.getPlotItem()
        for item in self.target_items:
            plot.removeItem(item)
        self.target_items.clear()
        self.target = target
        colored = [(target.passband, (70, 170, 139, 34))]
        colored.extend((b, (96, 135, 195, 34)) for b in target.stopbands)
        colored.extend((b, (230, 168, 63, 38)) for b in target.transitions)
        for band, shade in colored:
            item = pg.LinearRegionItem(band, movable=False, brush=shade, pen=None)
            item.setZValue(-10)
            plot.addItem(item, ignoreBounds=True)
            self.target_items.append(item)
        limits = [(target.passband, target.pass_s11_max_db), (target.passband, target.pass_s21_min_db)]
        limits.extend((b, target.stop_s21_max_db) for b in target.stopbands)
        for (a, b), level in limits:
            self.target_items.append(plot.plot([a, b], [level, level],
                                               pen=pg.mkPen(LIMIT_COLOR, width=1.15,
                                                             style=Qt.PenStyle.DotLine)))
        lo, hi = target.span
        plot.setXRange(max(0, lo-(hi-lo)*.025), hi+(hi-lo)*.01, padding=0)

    def update_series(self, ghz, current, previous, best, external):
        self.data = []
        for i, sample in enumerate((current, previous, best, external)):
            pairs = self.series[i]
            if sample is None:
                for item in pairs:
                    item.clear()
                continue
            f, s, name = (ghz, sample.scattering, SERIES[i][0]) if i != 3 else sample
            values = traces(s)
            for j, item in enumerate(pairs):
                item.setData(f, values[:, j])
            self.data.append((np.asarray(f), values, name))
        if current is not None:
            points = extrema(ghz, current.scattering, self.target)
            self.peaks.setData([f for _, f in points], [v for v, _ in points])
        else:
            self.peaks.clear()
        if self.data:
            values = np.concatenate([v for _, v, _ in self.data])
            self.setYRange(min(-25, float(values.min())-3), max(2, float(values.max())+3), padding=0)
        else:
            self.setYRange(-45, 2, padding=0)
        if self.hover_pos is not None:
            self._moved((self.hover_pos,))

    def readout(self, x):
        """Snap each source to its own real frequency; never interpolate."""
        readings = []
        for f, values, name in self.data:
            i = int(np.argmin(abs(f-x)))
            readings.append((name, float(f[i]), *map(float, values[i])))
        return readings

    def leaveEvent(self, event):
        self.hover_pos = None
        self.guide.hide()
        self.tip.hide()
        super().leaveEvent(event)

    def _moved(self, event):
        pos = event[0]
        view = self.getViewBox()
        if not view.sceneBoundingRect().contains(pos) or not self.data:
            self.hover_pos = None
            self.guide.hide()
            self.tip.hide()
            return
        self.hover_pos = pos
        cursor = view.mapSceneToView(pos)
        readings = self.readout(cursor.x())
        parts = [f'{name}  |  {f:g} GHz  ·  S11 {a:.2f} dB  ·  S21 {b:.2f} dB'
                 for name, f, a, b in readings]
        f = readings[0][1]
        self.guide.setPos(f)
        self.guide.show()
        (lo, hi), (low, top) = view.viewRange()
        self.tip.setAnchor((int(cursor.x() > (lo+hi)/2), 0))
        self.tip.setText('\n'.join(parts))
        self.tip.setPos(cursor.x(), top-(top-low)*.04)
        self.tip.show()
