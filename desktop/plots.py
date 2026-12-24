"""Physical layout views and sampled S-parameter plots."""
import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QEvent, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QPainter, QPainterPath, QPixmap, QPolygonF
from PySide6.QtWidgets import (QGraphicsRectItem, QGraphicsPathItem, QHBoxLayout, QLabel,
                               QPushButton, QWidget)

from desktop.session import extrema, traces
from geometry.mom_layout import pad_port_points_mm
from optimization.filter_target import target_from


class LayoutPlot(pg.PlotWidget):
    enlarge_requested = Signal()

    def set_bv(self, settings):
        for item in getattr(self,'bv_items',[]):
            self.removeItem(item)
        self.bv_items=[]
        if settings and settings.get('lc_mm') and not self.difference:
            path = QPainterPath()
            path.setFillRule(Qt.FillRule.WindingFill)
            for x0,x1,y0,y1 in settings['lc_mm']:
                path.addRect(QRectF(x0,y0,x1-x0,y1-y0))
            item = QGraphicsPathItem(path)
            item.setBrush(pg.mkBrush('#dd8500'))
            item.setPen(pg.mkPen(None))
            item.setZValue(18)
            self.addItem(item)
            self.bv_items.append(item)
        from simulation.positioned_bv_model import entries
        for number,(spec,centre) in enumerate(entries(settings),1):
            self._add_bv(spec,centre,number)

    def set_lc_difference(self, settings, before, after):
        from geometry.tunable_lc import ELEMENTS, changes
        for item in getattr(self, 'lc_changes', ()):
            self.removeItem(item)
        self.lc_changes = []
        if not settings or before is None or after is None:
            return
        if 'four_corner_lc' in settings.get('features',()):
            from geometry.corner_bank import variant
            def shape(state):
                path = QPainterPath()
                path.setFillRule(Qt.FillRule.WindingFill)
                for a,b,c,d in variant(settings,state)['lc_mm']:
                    path.addRect(QRectF(a,c,b-a,d-c))
                return path
            if before!=after:
                old,new = shape(before),shape(after)
                for path,color in ((old.subtracted(new),'#d14152'),(new.subtracted(old),'#209e7a')):
                    item = QGraphicsPathItem(path)
                    item.setPen(pg.mkPen(None))
                    item.setBrush(pg.mkBrush(color))
                    item.setZValue(18)
                    self.lc_changes.append(item)
                    self.addItem(item)
            return
        base = settings.get('lc_base_mm', settings['lc_mm'])
        for i, (rect, _) in zip(ELEMENTS, changes(base)):
            if (i in before) == (i in after):
                continue
            a,b,c,d = rect
            item = QGraphicsRectItem(a,c,b-a,d-c)
            color = '#d14152' if i in after else '#209e7a'
            item.setPen(pg.mkPen(color, width=1))
            item.setBrush(pg.mkBrush(color))
            item.setZValue(18)
            self.lc_changes.append(item)
            self.addItem(item)

    def _add_bv(self,spec,centre,number):
        cx,cy = centre
        x0,x1,y0,y1 = spec.contact_mm((cx,cy))
        contact = QGraphicsRectItem(x0,y0,x1-x0,y1-y0)
        contact.setBrush(pg.mkBrush('#f5ad37')); contact.setPen(pg.mkPen('#902040',width=1))
        rx,ry = (spec.radius_um/1000,(spec.radius_um+spec.straight_um/2)/1000)
        if spec.axis == 'x': rx,ry=ry,rx
        path=QPainterPath()
        path.addRoundedRect(QRectF(cx-rx,cy-ry,2*rx,2*ry),spec.radius_um/1000,spec.radius_um/1000)
        hole=QGraphicsPathItem(path)
        hole.setBrush(pg.mkBrush('#c66380')); hole.setPen(pg.mkPen('#902040'))
        label=pg.TextItem(f'BV{number}',color='#902040',anchor=(.5,0))
        label.setPos(cx,cy+.09)
        items=[contact,hole,label]
        self.bv_items.extend(items)
        for i,item in enumerate(items):
            item.setZValue(20+i); self.addItem(item)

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
            shape.setVisible(width > 0 and height > 0)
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
            item.setVisible(width > 0 and height > 0)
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

    def set_heat(self, heat=None):
        if not hasattr(self,'heat_image'):
            if heat is None:
                return
            self.heat_image = pg.ImageItem(axisOrder='row-major')
            self.getPlotItem().addItem(self.heat_image)
            self.heat_image.setZValue(.5)
        if heat is None:
            self.heat_image.clear()
            return
        rows,cols = self.geometry['rows_y'],self.geometry['columns_x']
        data = np.asarray(heat)[(np.arange(rows)*5//rows)[:,None],np.arange(cols)*5//cols]
        rgba = np.zeros((rows,cols,4),np.uint8)
        rgba[data>0,:3] = [0,155,104]
        rgba[data<0,:3] = [168,39,110]
        rgba[:,:,3] = np.minimum(150,320*abs(data)).astype(np.uint8)
        self.heat_image.setImage(rgba, autoLevels=False)
        self.heat_image.setRect(self.rect)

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


SERIES = (('#2459a2', '#087e72'), ('#a05a15', '#c18635'))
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
        self.compute_preview = QPushButton('计算所选版图 S 参数')
        self.compute_preview.hide()
        layout.addWidget(self.compute_preview)
        self.keys = []
        for i, colors in enumerate(SERIES):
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

    def update_sources(self, current_name, best_name):
        for (group, label), name in zip(self.keys, (current_name, best_name)):
            group.setVisible(name is not None)
            if name is not None:
                label.setText(name)


class SampledPlot(pg.PlotWidget):
    """Shared RF band overlays and independent nearest-sample readouts."""

    def __init__(self, *, background, bound_readings=False):
        super().__init__(background=background)
        self.data, self.hover_pos = [], None
        self.primary = None
        self.bound_readings = bound_readings
        self.target = None
        self.target_items = []
        plot = self.getPlotItem()
        self.dots = pg.ScatterPlotItem(size=9, brush=pg.mkBrush('#ffffff'),
                                       pen=pg.mkPen('#253850', width=1.8))
        self.dots.setZValue(6)
        plot.vb.addItem(self.dots, ignoreBounds=True)
        self.dots.hide()
        self.guide = pg.InfiniteLine(angle=90, movable=False, pen=pg.mkPen('#6f8097', width=1))
        plot.addItem(self.guide, ignoreBounds=True)
        self.guide.hide()
        self.tip = pg.TextItem(color='#22364c', fill=pg.mkBrush(249, 252, 255, 246),
                               border=pg.mkPen('#8194aa'))
        self.tip.setZValue(8)
        plot.addItem(self.tip, ignoreBounds=True)
        self.tip.hide()
        # The scene already rate-limits mouse moves. A delayed proxy can replay
        # the last point after a viewport leave, making the readout stick.
        self.scene().sigMouseMoved.connect(self._moved)

    def set_bands(self, target):
        if self.target == target:
            return
        plot = self.getPlotItem()
        for item in self.target_items:
            plot.vb.removeItem(item)
        self.target_items.clear()
        self.target = target
        if target is None:
            return
        colored = [(band, (70, 170, 139, 34)) for band in target.pass_intervals]
        colored.extend((b, (96, 135, 195, 34)) for b in target.stopbands)
        colored.extend((b, (230, 168, 63, 38)) for b in target.transitions)
        for band, shade in colored:
            item = pg.LinearRegionItem(band, movable=False, brush=shade, pen=None)
            item.setZValue(-10)
            plot.vb.addItem(item, ignoreBounds=True)
            self.target_items.append(item)
        limits = [(band, value) for band in target.pass_intervals
                  for value in (target.pass_s11_max_db, target.pass_s21_min_db)]
        limits.extend((b, target.stop_s21_max_db) for b in target.stopbands)
        # Keep masks out of the data series and legend.
        pen = pg.mkPen('#a23b44' if self.bound_readings else LIMIT_COLOR,
                       width=1.6 if self.bound_readings else 1.15, style=Qt.PenStyle.DotLine)
        for (a, b), level in limits:
            line = pg.PlotCurveItem([a, b], [level, level], pen=pen)
            line.setZValue(-1)
            plot.vb.addItem(line)
            self.target_items.append(line)

    def readout(self, x):
        """Snap each source to its own real frequency; never interpolate."""
        readings = []
        for f, values, name in self.data:
            if self.bound_readings and (x < f[0]-1e-8 or x > f[-1]+1e-8):
                continue
            i = int(np.argmin(abs(f-x)))
            readings.append((name, float(f[i]), *map(float, values[i])))
        return readings

    def _clear_hover(self):
        self.hover_pos = None
        self.guide.hide()
        self.dots.hide()
        self.tip.hide()

    def viewportEvent(self, event):
        if event.type() in (QEvent.Type.Leave, QEvent.Type.Hide) and getattr(self, 'hover_pos', None) is not None:
            self._clear_hover()
        return super().viewportEvent(event)

    def leaveEvent(self, event):
        self._clear_hover()
        super().leaveEvent(event)

    def _moved(self, pos):
        view = self.getViewBox()
        if not view.sceneBoundingRect().contains(pos) or not self.data:
            self._clear_hover()
            return
        self.hover_pos = pos
        cursor = view.mapSceneToView(pos)
        readings = self.readout(cursor.x())
        if not readings:
            self._clear_hover()
            return
        self.dots.setData([f for _, f, _, _ in readings for _ in range(2)],
                          [value for _, _, a, b in readings for value in (a, b)])
        self.dots.show()
        parts = [f'{name}  |  {f:g} GHz  ·  S11 {a:.2f} dB  ·  S21 {b:.2f} dB'
                 for name, f, a, b in readings]
        f = next((freq for name, freq, _, _ in readings if name == self.primary), readings[0][1])
        self.guide.setPos(f)
        self.guide.show()
        (lo, hi), (low, top) = view.viewRange()
        right = cursor.x() > (lo+hi)/2
        above = cursor.y() < (low+top)/2
        dx, dy = view.viewPixelSize()
        self.tip.setAnchor((int(right), int(above)))
        self.tip.setText('\n'.join(parts))
        self.tip.setPos(cursor.x()+(-12 if right else 12)*dx, cursor.y()+(12 if above else -12)*dy)
        self.tip.show()


class LibraryPlot(SampledPlot):
    def __init__(self):
        super().__init__(background='w', bound_readings=True)
        self.setLabel('bottom', '频率', units='GHz')
        self.setLabel('left', 'S 参数', units='dB')
        self.showGrid(x=True, y=True, alpha=.2)
        self.addLegend(offset=(8, 8), colCount=2, labelTextColor='#264764', brush='#ffffffdf')
        self.series = []

    def set_curves(self, curves):
        self._clear_hover()
        for item in self.series:
            self.removeItem(item)
        self.series.clear()
        self.data = []
        for tag, _, f, db, color in curves:
            self.data.append((f, db, tag))
            for channel, style in enumerate(STYLES):
                item = self.plot(f, db[:, channel], name=f'{tag} S{channel+1}1',
                                 pen=pg.mkPen(color, width=2, style=style),
                                 symbol=('o' if channel else 't') if len(f) < 100 else None,
                                 symbolSize=4, symbolPen=None, symbolBrush=color)
                self.series.append(item)
        self.enableAutoRange()

    def set_reference(self, name, target):
        self._clear_hover()
        self.primary = name
        self.set_bands(target)


class CurvePlot(SampledPlot):
    def __init__(self):
        super().__init__(background='#f7fafc')
        plot = self.getPlotItem()
        plot.setLabel('left', 'S11 / S21', units='dB')
        plot.setLabel('bottom', '频率', units='GHz')
        plot.showGrid(x=True, y=True, alpha=.15)
        plot.setXRange(0, 20.2, padding=0)
        plot.setYRange(-45, 2, padding=0)
        self.set_target()
        self.series = []
        for i, colors in enumerate(SERIES):
            pairs = []
            for j, (color, symbol) in enumerate(zip(colors, SYMBOLS)):
                item = plot.plot(pen=pg.mkPen(color, width=2 if i == 0 else 1.25, style=STYLES[j]),
                                 symbol=symbol, symbolSize=4.5 if i == 0 else 6,
                                 symbolBrush=color if i == 0 else pg.mkBrush(None),
                                 symbolPen=None if i == 0 else pg.mkPen(color, width=1))
                item.setZValue(2 if i == 0 else 1)
                pairs.append(item)
            self.series.append(pairs)
        self.peaks = pg.ScatterPlotItem(symbol='x', size=7, pen=pg.mkPen('#2d4758', width=1.3))
        plot.addItem(self.peaks)
        self.peaks.setZValue(4)

    def set_target(self, target=None):
        target = target_from(target)
        if self.target == target:
            return
        self.set_bands(target)
        lo, hi = target.span
        self.setXRange(max(0, lo-(hi-lo)*.025), hi+(hi-lo)*.01, padding=0)

    def update_series(self, ghz, current, best, *, current_name, best_name, mark_extrema=True):
        self.data = []
        for pairs, sample, name in zip(self.series, (current, best), (current_name, best_name)):
            if sample is None:
                for item in pairs:
                    item.clear()
                continue
            values = traces(sample.scattering)
            for j, item in enumerate(pairs):
                item.setData(sample.metrics.get('sample_ghz',ghz), values[:, j])
            self.data.append((np.asarray(sample.metrics.get('sample_ghz',ghz)), values, name))
        if current is not None and mark_extrema:
            points = extrema(current.metrics.get('sample_ghz',ghz), current.scattering, self.target)
            self.peaks.setData([f for _, f in points], [v for v, _ in points])
        else:
            self.peaks.clear()
        if self.data:
            values = np.concatenate([v for _, v, _ in self.data])
            self.setYRange(min(-25, float(values.min())-3), max(2, float(values.max())+3), padding=0)
        else:
            self.setYRange(-45, 2, padding=0)
        if self.hover_pos is not None:
            self._moved(self.hover_pos)
