"""Desktop monitor for the test1 pixel optimizer. Start is always manual."""
import argparse
import sys
from datetime import datetime
from dataclasses import replace
from pathlib import Path
from time import monotonic
from uuid import uuid4

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QDialog, QFileDialog, QGridLayout,
                               QHBoxLayout, QHeaderView, QInputDialog, QLabel, QLineEdit, QListWidget,
                               QMainWindow, QMessageBox, QPushButton, QSpinBox, QSplitter,
                               QTableWidget, QTableWidgetItem, QTabWidget, QVBoxLayout, QWidget)

from desktop.plots import CurveLegend, CurvePlot, LayoutPlot
from desktop.session import (DEFAULT_FREQS, QUICK_FREQS, DEFAULT_GRID, FIRST_GRID, RANDOM_START_GRID, DISTRIBUTED_GRIDS,
                             SOURCE, Session, extrema, load_mask)
from desktop.session import best_checkpoint, load_touchstone, parse_frequencies, read_finished_run
from desktop.worker import SearchWorker
from desktop.result_files import RESULT_ROOT
from desktop.target_editor import TargetEditor, describe_target
from desktop.presets import save_preset
from optimization.filter_target import FilterTarget
from geometry.pixel_design import load_geometry, geometry_tag
from optimization.mom_search import SearchConfig
from optimization.pixel_topology import PixelTopology
from geometry.mom_layout import build_layout


STOPS = dict(evaluation_budget='达到试算预算', local_minimum='贪心停滞',
             no_admissible_escape='无允许的跳出步', escape_budget='达到跳出步预算',
             user_stop='用户停止', error='运行错误', genetic_budget='达到遗传搜索预算',
             genetic_no_candidates='遗传搜索没有新的可行候选',
             restart_no_admissible='回退扰动未找到符合保护条件的新起点')
PHASES = dict(greedy='贪心', tabu='禁忌搜索', anneal='模拟退火', genetic='遗传变异', refine='局部精修',
              restart='回到最佳 · 随机扰动')
ROWS = (('总分 ↓', 'total', -1), ('电气分 ↓', 'score', -1),
        ('超标代价 ↓', 'violation_cost', -1), ('浮置岛罚分 ↓', 'island_penalty', -1),
        ('通带最差 S11 ↓', 0, -1), ('通带最低 S21 ↑', 1, 1),
        ('阻带最高 S21 ↓', 2, -1), ('金属像素数', 'pixels', 0),
        ('浮置岛数 ↓', 'floating_islands', -1), ('拓扑合法', 'valid', 0),
        ('采样电气达标', 'feasible', 0))


class MainWindow(QMainWindow):
    def __init__(self, geometry=None, worker_factory=SearchWorker, initial_grid=None):
        super().__init__()
        pg.setConfigOption('foreground', '#354860')
        self.geometry = load_geometry() if geometry is None else geometry
        self.settings = SearchConfig()
        self.target = self.settings.target
        self.display_geometry = self.geometry
        self.worker_factory = worker_factory
        self.worker = None
        self.session = Session()
        self.run_directory = None
        self.external = None
        self.selected = None
        self.preview_mask = None
        self._preview_path = None
        self.zoom_views = {}
        self.ghz = DEFAULT_FREQS
        self.started = None
        self.final_elapsed = None
        self.closing = False
        self.setWindowTitle('test1 · 像素滤波器优化')
        self.resize(1390, 880)
        root = QWidget()
        self.setCentralWidget(root)
        v = QVBoxLayout(root)
        v.setContentsMargins(14, 12, 14, 10)
        title = QLabel('像素滤波器优化')
        title.setStyleSheet('font-size:23px; font-weight:600; color:#223952')
        v.addWidget(title)
        v.addWidget(QLabel(f'{SOURCE}  |  只显示实际求解点；用于快速筛选，非 ADS/全波验证'))
        controls = QGridLayout()
        v.addLayout(controls)
        self.path = QLineEdit(str(initial_grid if initial_grid is not None else
                                  FIRST_GRID if FIRST_GRID.is_file() else DEFAULT_GRID))
        self.browse = QPushButton('选择版图')
        self.browse.clicked.connect(self._browse)
        self.defaults = QPushButton('默认基线')
        self.defaults.clicked.connect(lambda: self._set_initial_grid(DEFAULT_GRID))
        self.path.editingFinished.connect(self._preview_initial)
        controls.addWidget(QLabel('初始版图'), 0, 0)
        controls.addWidget(self.path, 0, 1, 1, 5)
        controls.addWidget(self.browse, 0, 6)
        controls.addWidget(self.defaults, 0, 7, Qt.AlignmentFlag.AlignRight)
        self.method = QComboBox()
        for key, label in (('tabu', '贪心 → 禁忌'), ('none', '仅贪心'),
                           ('anneal', '贪心 → 退火'), ('genetic', '直接遗传 + 精修'),
                           ('nsga2', 'NSGA-II 多目标 + 精修'),
                           ('map_elites', 'MAP-Elites 多样性 + 结构重建')):
            self.method.addItem(label, key)
        self.seed = QSpinBox()
        self.seed.setRange(0, 2**31-1)
        self.seed.setValue(SearchConfig.seed)
        self.budget = QSpinBox()
        self.budget.setRange(1, 100000)
        self.budget.setValue(SearchConfig.evaluation_budget)
        self.frequencies = QLineEdit(', '.join(f'{f:g}' for f in DEFAULT_FREQS))
        for i, item in enumerate((QLabel('算法'), self.method, QLabel('种子'), self.seed,
                                  QLabel('试算预算'), self.budget, QLabel('频率 / GHz'), self.frequencies)):
            controls.addWidget(item, 1, i)
        controls.setColumnStretch(1, 2)
        controls.setColumnStretch(7, 4)
        self.quick = QPushButton('快速 9 点')
        self.fine = QPushButton('加密 21 点')
        self.refine = QPushButton('用这一轮最佳加密')
        self.random_start = QPushButton('使用连通起点')
        self.random_start.clicked.connect(lambda: self._set_initial_grid(RANDOM_START_GRID))
        self.generate_start = QPushButton('生成随机起点')
        self.generate_start.setToolTip('按当前目标生成起点：带通两端没有金属直通路径；低通和高通两端连通。保留浮置金属。')
        self.generate_start.clicked.connect(self._generate_start)
        self.distributed = QComboBox()
        self.distributed.addItem('选择全图起点…', None)
        for path in DISTRIBUTED_GRIDS:
            if path.is_file():
                name = '首张：全图随机' if path == FIRST_GRID else f'随机起点 {path.parent.name}'
                self.distributed.addItem(name, path)
        self.distributed.activated.connect(self._choose_distributed_start)
        self.regional = QCheckBox('全图分区 · 组翻转')
        self.regional.setToolTip('轮流探索区域，允许同向翻转 2–4 个共边像素，保留单像素微调。')
        self.genetic = QCheckBox('瓶颈停滞后遗传')
        self.lowband = QCheckBox('先达标 0.5–4 GHz')
        self.lowband.setToolTip('低频达标后转全频段优化，并禁止低频退回不达标。')
        self.genetic.setChecked(True)
        self.genetic.setToolTip('监测当前目标的通带反射和阻带泄漏，停滞后交替遗传与精修；'
                               '预算和停滞阈值可在“目标与算法参数”中设置。')
        self.quick.clicked.connect(lambda: self._sample_plan(QUICK_FREQS))
        self.fine.clicked.connect(lambda: self._sample_plan(DEFAULT_FREQS))
        self.refine.clicked.connect(self._prepare_refinement)
        sampling = QHBoxLayout()
        sampling.addWidget(self.quick)
        sampling.addWidget(self.fine)
        sampling.addWidget(self.refine)
        sampling.addWidget(self.random_start)
        sampling.addWidget(self.generate_start)
        sampling.addWidget(self.distributed)
        sampling.addWidget(self.regional)
        sampling.addWidget(self.genetic)
        sampling.addWidget(self.lowband)
        sampling.addStretch()
        v.addLayout(sampling)
        targets = QHBoxLayout()
        self.target_button = QPushButton('目标与算法参数…')
        self.target_button.clicked.connect(self._edit_target)
        targets.addWidget(self.target_button)
        self.target_label = QLabel(describe_target(self.target))
        self.target_label.setWordWrap(True)
        targets.addWidget(self.target_label, 1)
        self.restart_enabled = QCheckBox('停滞后回退')
        self.restart_enabled.setChecked(self.settings.restart_enabled)
        self.restart_patience = QSpinBox()
        self.restart_patience.setRange(1, 100000)
        self.restart_patience.setValue(self.settings.restart_patience)
        self.restart_patience.setSuffix(' 次')
        self.restart_enabled.setToolTip('默认不勾选，不回退。勾选后，连续指定次数真实试算未刷新历史最佳，才回退并随机扰动。')
        self.restart_patience.setToolTip('连续多少次试算未刷新历史最佳后回退。被拒绝的试算也计数，拓扑淘汰不计数；仅勾选回退时生效。')
        self.restart_enabled.toggled.connect(
            lambda checked: self.restart_patience.setEnabled(self.worker is None and checked))
        targets.addWidget(self.restart_enabled)
        targets.addWidget(QLabel('连续无改善试算'))
        targets.addWidget(self.restart_patience)
        self.genetic_patience = QSpinBox()
        self.genetic_patience.setRange(1, 100000)
        self.genetic_patience.setValue(self.settings.genetic_patience)
        self.genetic_patience.setSuffix(' 次')
        self.genetic_patience.setToolTip('关键频点连续多少次试算没有0.10 dB改善后进入遗传。可在运行中修改，下一候选边界生效并记录；进入遗传后不退回局部搜索。')
        self.genetic_patience.valueChanged.connect(self._change_genetic_patience)
        targets.addWidget(QLabel('遗传停滞阈值'))
        targets.addWidget(self.genetic_patience)
        v.addLayout(targets)
        cfg = SearchConfig()
        self.method.setToolTip(f'禁忌 {cfg.tabu_tenure} 步；跳出预算 {cfg.escape_steps} 步；'
                               f'最大变差 {cfg.max_excursion:g}；浮置岛权重 {cfg.island_weight:g}；'
                               f'退火温度 {cfg.temperature:g} / 冷却 {cfg.cooling:g}')
        actions = QHBoxLayout()
        v.addLayout(actions)
        self.start = QPushButton('开始')
        self.pause = QPushButton('暂停')
        self.resume = QPushButton('继续')
        self.stop = QPushButton('停止（不保存）')
        self.stop.setToolTip('等待当前试算安全结束后停止，并删除本轮版图、曲线及检查点；目标参数预设保留。')
        self.start.clicked.connect(self._start)
        self.pause.clicked.connect(self._pause)
        self.resume.clicked.connect(self._resume)
        self.stop.clicked.connect(self._stop)
        for button in (self.start, self.pause, self.resume, self.stop):
            actions.addWidget(button)
        self.open_run = QPushButton('查看已完成运行')
        self.open_run.clicked.connect(self._browse_run)
        actions.addWidget(self.open_run)
        self.state = QLabel()
        actions.addWidget(self.state, 1)
        self.elapsed = QLabel('用时 0.0 s')
        actions.addWidget(self.elapsed)
        self.counts = QLabel()
        v.addWidget(self.counts)
        self.location = QLabel('运行输出：点击开始后创建独立目录')
        self.location.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        v.addWidget(self.location)

        body = QSplitter(Qt.Orientation.Horizontal)
        v.addWidget(body, 1)
        panels = QSplitter(Qt.Orientation.Vertical)
        body.addWidget(panels)
        indicators = QWidget()
        iv = QVBoxLayout(indicators)
        iv.setContentsMargins(0, 0, 4, 0)
        iv.addWidget(QLabel('指标对照 · 差值 = 当前 − 上一版 · ↑ 越高越好，↓ 越低越好'))
        self.metrics = QTableWidget(len(ROWS), 4)
        self.metrics.setHorizontalHeaderLabels(['上一版', '当前版', '最佳 / 所选', '差值'])
        self.metrics.setVerticalHeaderLabels([x[0] for x in ROWS])
        self.metrics.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.metrics.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.metrics.verticalHeader().setDefaultSectionSize(20)
        iv.addWidget(self.metrics)
        panels.addWidget(indicators)

        self.boards = [LayoutPlot(self.geometry, name, i == 3, clickable=True) for i, name in enumerate(
            ('上一接受版', '当前接受版', '历史最佳 / 所选记录', '变化：当前相对上一版'))]
        for index, plot in enumerate(self.boards):
            plot.enlarge_requested.connect(lambda index=index: self._enlarge(index))

        plots = QWidget()
        pv = QVBoxLayout(plots)
        pv.setContentsMargins(0, 0, 4, 0)
        plot_actions = QHBoxLayout()
        pv.addLayout(plot_actions)
        self.show_best = QCheckBox('叠加最佳 / 所选')
        self.show_best.toggled.connect(self._refresh)
        self.show_previous = QCheckBox('叠加上一版')
        self.show_previous.toggled.connect(self._refresh)
        add_external = QPushButton('叠加 .s2p')
        add_external.clicked.connect(self._browse_external)
        clear_external = QPushButton('清除叠加')
        clear_external.clicked.connect(self._clear_external)
        for item in (self.show_previous, self.show_best, add_external, clear_external):
            plot_actions.addWidget(item)
        plot_actions.addStretch()
        self.legend = CurveLegend()
        pv.addWidget(self.legend)
        self.curve = CurvePlot()
        pv.addWidget(self.curve, 1)
        panels.addWidget(plots)

        side = QWidget()
        sv = QVBoxLayout(side)
        sv.setContentsMargins(4, 0, 0, 0)
        sv.addWidget(QLabel('像素版图 · 点击放大'))
        pair = QSplitter(Qt.Orientation.Horizontal)
        pair.addWidget(self.boards[1])
        pair.addWidget(self.boards[0])
        pair.setSizes([285, 285])
        sv.addWidget(pair, 5)
        tabs = QTabWidget()
        for index, label in ((2, '历史最佳 / 所选'), (3, '像素变化')):
            tabs.addTab(self.boards[index], label)
        tabs.setToolTip('像素变化：绿 = 新增，红 = 移除')
        sv.addWidget(tabs, 5)
        history_header = QHBoxLayout()
        history_header.addWidget(QLabel('已接受历史 · ★ 为历史最佳更新'), 1)
        latest = QPushButton('回到最新最佳')
        latest.clicked.connect(self._latest)
        history_header.addWidget(latest)
        sv.addLayout(history_header)
        self.history = QListWidget()
        self.history.currentRowChanged.connect(self._select)
        sv.addWidget(self.history, 1)
        body.addWidget(side)
        body.setSizes([780, 610])
        panels.setSizes([258, 482])
        root.setStyleSheet('QWidget { font-size: 13px; } QLineEdit, QSpinBox, QComboBox { padding: 3px; }')
        self.timer = QTimer(self)
        self.timer.setInterval(150)
        self.timer.timeout.connect(self._tick)
        self._state('idle')
        self._counts({})
        self._preview_initial()

    @property
    def shape(self):
        return self.geometry['rows_y'], self.geometry['columns_x']

    def _state(self, state, message=None):
        self.run_state = state
        names = dict(idle='待开始', initializing='正在载入全图 PNGF / 初始化',
                     running='运行中', pausing='等待安全暂停点', paused='已暂停',
                     stopping='正在停止', finished='已结束', error='出错')
        self.state.setText(message or names[state])
        free = self.worker is None
        self.start.setEnabled(free)
        self.open_run.setEnabled(free)
        self.refine.setEnabled(free and self.run_directory is not None
                               and best_checkpoint(self.run_directory).is_file())
        self.random_start.setEnabled(free and RANDOM_START_GRID.is_file())
        for widget in (self.path, self.browse, self.defaults, self.method, self.seed,
                       self.budget, self.frequencies, self.quick, self.fine, self.distributed,
                       self.regional, self.genetic, self.lowband, self.target_button, self.generate_start,
                       self.restart_enabled):
            widget.setEnabled(free)
        self.restart_patience.setEnabled(free and self.restart_enabled.isChecked())
        self.genetic_patience.setEnabled(free or state in ('initializing', 'running', 'paused', 'pausing'))
        self.lowband.setEnabled(free and self.target == FilterTarget())
        self.pause.setEnabled(not free and state in ('initializing', 'running'))
        self.resume.setEnabled(not free and state in ('pausing', 'paused'))
        self.stop.setEnabled(not free and state not in ('stopping', 'finished', 'error'))

    def _counts(self, event):
        shown = []
        for label, key in (('接受步数', 'accepted_moves'), ('候选试算', 'evaluations'),
                           ('历史最佳更新', 'best_updates'), ('拓扑淘汰', 'topology_rejections'),
                           ('回退轮数', 'restart_count')):
            shown.append(f'{label} {event.get(key, 0)}')
        for label, snap in (('当前总分', self.session.current), ('历史最佳总分', self.session.best)):
            shown.append(f'{label} {snap.metrics["total"]:.5g}' if snap is not None else f'{label} —')
        if self.session.current is not None and 'objective_stage' in self.session.current.metrics:
            metrics = self.session.current.metrics
            shown.append('低频优先' if metrics['objective_stage'] == 'lowband' else '全频段（守住低频）')
            shown.append(f'低频罚分 {metrics["lowband_cost"]:.4g}')
        self.counts.setText('   |   '.join(shown))

    def _browse(self):
        path, _ = QFileDialog.getOpenFileName(self, '选择版图', str(Path(self.path.text()).parent),
                                              '版图或检查点 (*.json *.npz)')
        if path:
            self._set_initial_grid(Path(path))

    def _set_initial_grid(self, path):
        if self.worker is not None:
            return
        self.path.setText(str(path))
        self._preview_path = None
        self._preview_initial()

    def _generate_start(self):
        if self.worker is not None:
            return
        from optimization.random_seed import generate
        category = '不连通' if self.target.kind == 'bandpass' else '连通'
        out = RESULT_ROOT/'随机初始版图'/category/(
            f'{geometry_tag(self.geometry)}_{self.target.kind}_{datetime.now():%Y%m%d-%H%M%S}-{uuid4().hex[:8]}')
        try:
            generate(self.geometry, self.seed.value(), out, independent=True,
                     bandpass=self.target.kind == 'bandpass')
            self._set_initial_grid(out/'grid.json')
        except (OSError, ValueError, RuntimeError) as exc:
            self._state('error', f'无法生成随机起点：{exc}')

    def _choose_distributed_start(self, index):
        path = self.distributed.itemData(index)
        if path is not None:
            self._set_initial_grid(path)
            self.regional.setChecked(True)

    def _preview_initial(self):
        if self.worker is not None:
            return
        path = self.path.text().strip()
        if path == self._preview_path:
            return
        try:
            mask = load_mask(Path(path), self.shape, self.geometry)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            self._state('error', f'无法预览所选版图：{exc}')
            return
        self.session = Session()
        self.selected = None
        self.history.clear()
        self.run_directory = None
        self.external = None
        self.preview_mask = mask
        self._preview_path = path
        self.started = self.final_elapsed = None
        self._display_ports(self.geometry)
        self.setWindowTitle('test1 · 初始版图预览')
        self.location.setText(f'已选择起点：{path}（尚未仿真）')
        self._counts({})
        self._tick()
        self._refresh()
        self._state('idle', '已更新初始版图；点击开始才运行')

    def _set_frequencies(self, selected):
        self.frequencies.setText(', '.join(str(float(f)) for f in selected))

    def _sample_plan(self, selected):
        a, b = self.target.span
        self._set_frequencies(sorted(set((*self.target.endpoints, *(f for f in selected if a <= f <= b)))))

    def _edit_target(self):
        current = replace(self.settings, restart_enabled=self.restart_enabled.isChecked(),
                          genetic_patience=self.genetic_patience.value(),
                          restart_patience=self.restart_patience.value(), enhancement=self.method.currentData(),
                          seed=self.seed.value(), evaluation_budget=self.budget.value(),
                          regional_groups=self.regional.isChecked(), genetic_on_stall=self.genetic.isChecked(),
                          lowband_first=self.lowband.isChecked())
        try:
            frequencies = parse_frequencies(self.frequencies.text(), self.target)
        except ValueError:
            frequencies = None
        dialog = TargetEditor(current, self, frequencies=frequencies)
        if frequencies is None:
            dialog.preset_status.setText('主界面原采样频率无效，已填入建议频点；请检查后确认。')
        if dialog.exec() == QDialog.DialogCode.Accepted:
            try:
                settings = dialog.config(current)
                frequencies = dialog.frequencies()
                preset = save_preset(settings.target)
            except (OSError, ValueError, TypeError) as exc:
                QMessageBox.warning(self, '无法应用并保存配置', str(exc))
                return
            self.settings = settings
            self.method.setCurrentIndex(self.method.findData(settings.enhancement))
            self.seed.setValue(settings.seed)
            self.budget.setValue(settings.evaluation_budget)
            self.regional.setChecked(settings.regional_groups)
            self.genetic.setChecked(settings.genetic_on_stall)
            self.lowband.setChecked(settings.lowband_first)
            self.restart_enabled.setChecked(self.settings.restart_enabled)
            self.restart_patience.setValue(self.settings.restart_patience)
            self.genetic_patience.setValue(settings.genetic_patience)
            self.target = self.settings.target
            self.target_label.setText(describe_target(self.target))
            if self.target != FilterTarget():
                self.lowband.setChecked(False)
            self._set_frequencies(frequencies)
            self._set_initial_grid(Path(self.path.text().strip()))
            self.location.setText(f'设计目标已保存（不含算法参数）：{preset}')

    def _prepare_refinement(self):
        if self.worker is None and self.run_directory is not None:
            path = best_checkpoint(self.run_directory)
            if path.is_file():
                self._set_initial_grid(path)
                self._sample_plan(DEFAULT_FREQS)
                self._state('finished', '已选历史最佳和 21 点；点击开始才运行')

    def _browse_run(self):
        path = QFileDialog.getExistingDirectory(self, '选择已完成的运行目录',
                                                 str(RESULT_ROOT))
        if path:
            try:
                self.open_finished_run(Path(path))
            except (OSError, ValueError, KeyError, TypeError) as exc:
                QMessageBox.warning(self, '无法查看运行', str(exc))

    def open_finished_run(self, directory):
        if self.worker is not None:
            raise ValueError('请先结束正在运行的优化')
        manifest, summary, self.ghz, self.session = read_finished_run(directory, self.shape, self.geometry)
        self.settings = SearchConfig(**manifest['config'])
        self.settings = replace(self.settings, genetic_patience=summary.get(
            'effective_genetic_patience', self.settings.genetic_patience))
        self.target = self.settings.target
        self.target_label.setText(describe_target(self.target))
        self.method.setCurrentIndex(self.method.findData(self.settings.enhancement))
        self.seed.setValue(self.settings.seed)
        self.budget.setValue(self.settings.evaluation_budget)
        self.lowband.setChecked(self.settings.lowband_first)
        self.genetic.setChecked(self.settings.genetic_on_stall)
        self.regional.setChecked(self.settings.regional_groups)
        self.restart_enabled.setChecked(self.settings.restart_enabled)
        self.restart_patience.setValue(self.settings.restart_patience)
        self.genetic_patience.setValue(self.settings.genetic_patience)
        self._display_ports(manifest['geometry'])
        self._set_frequencies(self.ghz)
        self.run_directory = directory
        self._preview_path = self.path.text().strip()
        self.selected = None
        self.history.clear()
        for snap in self.session.history:
            self._add_history(snap)
        self.location.setText(f'只读回看：{directory}')
        self.setWindowTitle(f'test1 · 已完成运行 · {directory.name}')
        self.final_elapsed = summary.get('elapsed_seconds', 0.)
        self._tick()
        self._counts(summary)
        self._refresh()
        reason = summary['stop_reason']
        self._state('finished', '已完成运行 · ' + STOPS.get(reason, reason))

    def _browse_external(self):
        path, _ = QFileDialog.getOpenFileName(self, '选择外部 S 参数', '', 'Touchstone (*.s2p)')
        if not path:
            return
        source, ok = QInputDialog.getItem(self, '曲线来源', '请选择该文件的实际来源',
                                          ['自研 MoM 加密复算', '细网格复算', 'ADS', '其他外部数据'], editable=False)
        if not ok:
            return
        try:
            f, s = load_touchstone(path)
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, '无法叠加曲线', str(exc))
            return
        self.external = f, s, f'{source} · {Path(path).name} ({len(f)} 点)'
        self._refresh()

    def _clear_external(self):
        self.external = None
        self._refresh()

    def _start(self):
        if self.worker is not None:
            return
        try:
            path = Path(self.path.text().strip())
            mask = load_mask(path, self.shape, self.geometry)
            PixelTopology.from_layout(build_layout(self.geometry),
                                      self.target.kind != 'bandpass').validate(mask)
            self.ghz = parse_frequencies(self.frequencies.text(), self.target)
            if self.genetic.isChecked() or self.method.currentData() in ('genetic', 'nsga2', 'map_elites'):
                self.ghz = tuple(sorted(set((*self.ghz, *self.target.probes[0]))))
                self._set_frequencies(self.ghz)
            if self.lowband.isChecked():
                self.ghz = tuple(sorted(set((*self.ghz, .5, 1., 2., 3., 4.))))
                self._set_frequencies(self.ghz)
            cfg = replace(self.settings, enhancement=self.method.currentData(),
                          seed=self.seed.value(), evaluation_budget=self.budget.value(),
                          regional_groups=self.regional.isChecked(), genetic_on_stall=self.genetic.isChecked(),
                          restart_enabled=self.restart_enabled.isChecked(),
                          restart_patience=self.restart_patience.value(),
                          genetic_patience=self.genetic_patience.value(),
                          lowband_first=self.lowband.isChecked())
        except (OSError, ValueError, KeyError, TypeError) as exc:
            self._state('error', f'无法开始：{exc}')
            return
        self.session = Session()
        self._display_ports(self.geometry)
        self.preview_mask = None
        self.setWindowTitle('test1 · 像素滤波器优化')
        self.selected = None
        self.history.clear()
        self.run_directory = None
        self.location.setText('正在创建运行目录…')
        self._counts({})
        self._refresh()
        self.started, self.final_elapsed = monotonic(), None
        worker = self.worker = self.worker_factory(path, self.ghz, cfg, self)
        worker.event.connect(self._event)
        worker.error.connect(self._error)
        worker.finished.connect(self._thread_finished)
        self._state('initializing')
        self.timer.start()
        worker.start()

    def _pause(self):
        self.worker.control.pause()
        self._state('pausing')

    def _change_genetic_patience(self, value):
        if self.worker is not None:
            self.worker.control.set_genetic_patience(value)

    def _resume(self):
        self.worker.control.resume()
        self._state('running')

    def _stop(self):
        self.worker.control.stop()
        self._state('stopping')

    def _tick(self):
        elapsed = self.final_elapsed if self.final_elapsed is not None else (
            0 if self.started is None else monotonic()-self.started)
        self.elapsed.setText(f'总用时 {elapsed:.1f} s')

    def _event(self, event):
        kind = event['kind']
        if kind == 'created':
            self.run_directory = event['directory']
            self.location.setText(f'本轮临时结果：{self.run_directory}（用户停止时删除）')
            return
        if kind == 'status':
            if self.run_state not in ('stopping', 'finished', 'error'):
                self._state(event['state'])
        elif kind == 'snapshot':
            snap = event['snapshot']
            self.session.add(snap)
            self._add_history(snap)
            self._refresh()
            if self.run_state == 'initializing':
                self._state('running')
        elif kind == 'progress' and self.run_state == 'running':
            phase = ('MAP-Elites 结构探索' if event['phase'] == 'genetic'
                     and event.get('genetic_selection') == 'map_elites' else
                     'NSGA-II 多目标遗传' if event['phase'] == 'genetic'
                     and event.get('genetic_selection') == 'nsga2' else PHASES[event['phase']])
            if event.get('genetic_selection') == 'map_elites':
                phase += f' · 版图库 {event.get("archive_count", 0)}/{event.get("archive_capacity", 0)}'
            self._state('running', f'运行中 · {phase}')
        elif kind == 'warning':
            self.location.setText(f'{event["message"]} · {self.run_directory}')
        elif kind == 'parameter_change':
            self.location.setText(f'遗传停滞阈值已更新为{event["value"]}次（试算{event["evaluation"]}）；{self.run_directory}')
        elif kind == 'finished':
            self.final_elapsed = event['elapsed_seconds']
            if event.get('discarded'):
                self.run_directory = None
                self.location.setText('用户停止：本轮临时结果已删除，未保存；目标参数预设仍保留。')
            self._state('finished', '停止原因：' + STOPS.get(event['stop_reason'], event['stop_reason']))
        self._counts(event)

    def _add_history(self, snap):
        flag = '★ ' if snap.accepted_best else ''
        start = '初始版' if snap.step == 0 else f'接受 {snap.step}'
        if snap.action in ('rollback', 'perturbation'):
            start += ' · ' + dict(rollback='回退至最佳', perturbation='随机扰动起点')[snap.action]
        self.history.addItem(f'{flag}{start} · 试算 {snap.evaluation} · 总分 {snap.metrics["total"]:.5g}')

    def _error(self, message):
        self._state('error', '运行错误：' + message)
        if self.run_directory:
            self.location.setText(f'错误日志：{self.run_directory / "error.log"}')

    def _thread_finished(self):
        self.timer.stop()
        self._tick()
        thread, self.worker = self.worker, None
        thread.deleteLater()
        self._state(self.run_state, self.state.text())
        if self.closing:
            self.close()

    def _select(self, index):
        self.selected = self.session.history[index] if 0 <= index < len(self.session.history) else None
        self._refresh()

    def _latest(self):
        self.history.setCurrentRow(-1)
        self.selected = None
        self._refresh()

    def _enlarge(self, index):
        if index in self.zoom_views:
            dialog, _ = self.zoom_views[index]
            dialog.raise_()
            dialog.activateWindow()
            return
        source = self.boards[index]
        title = ('初始版图预览' if index == 1 and self.session.current is None
                 and self.preview_mask is not None else source.layout_title)
        dialog = QDialog(self)
        dialog.setWindowTitle(f'{title} · 像素大图')
        dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        dialog.setWindowFlag(Qt.WindowType.WindowMaximizeButtonHint, True)
        dialog.resize(740, 700)
        layout = QVBoxLayout(dialog)
        plot = LayoutPlot(self.display_geometry, title, source.difference)
        layout.addWidget(plot, 1)
        bar = QHBoxLayout()
        bar.addWidget(QLabel('滚轮缩放 · 拖动平移 · 橙色 M1 / 蓝色端口'), 1)
        reset = QPushButton('恢复全图')
        reset.clicked.connect(plot.reset_view)
        bar.addWidget(reset)
        layout.addLayout(bar)
        self.zoom_views[index] = dialog, plot
        dialog.finished.connect(lambda _: self.zoom_views.pop(index, None))
        self._set_board_masks()
        dialog.show()

    def _set_board_masks(self):
        previous, current, best = self.session.previous, self.session.current, self.selected or self.session.best
        masks = tuple(None if snap is None else snap.mask for snap in (previous, current, best))
        views = [(i, plot) for i, plot in enumerate(self.boards)]
        views.extend((i, plot) for i, (_, plot) in self.zoom_views.items())
        for i, plot in views:
            if i == 3:
                plot.set_mask(masks[1], masks[0])
            elif i == 1:
                show_preview = current is None and self.preview_mask is not None
                plot.getPlotItem().setTitle('初始版图预览' if show_preview else self.boards[1].layout_title,
                                            color='#253850', size='10pt')
                plot.set_mask(self.preview_mask if show_preview else masks[1])
            else:
                plot.set_mask(masks[i])

    def _display_ports(self, geometry):
        self.display_geometry = geometry
        for plot in self.boards:
            plot.set_geometry(geometry)
        for _, plot in self.zoom_views.values():
            plot.set_geometry(geometry)

    def _refresh(self, *_):
        previous, current, best = self.session.previous, self.session.current, self.selected or self.session.best
        self._set_board_masks()
        self.curve.set_target(self.target)
        self.legend.set_target(self.target)
        self.curve.update_series(self.ghz, current, previous if self.show_previous.isChecked() else None,
                                 best if self.show_best.isChecked() else None,
                                 self.external)
        self.legend.update_sources(previous is not None and self.show_previous.isChecked(),
                                   best is not None and self.show_best.isChecked(),
                                   None if self.external is None else self.external[2].split(' · ')[0])
        samples = (previous, current, best)
        worst = [None if snap is None else extrema(self.ghz, snap.scattering, self.target) for snap in samples]
        for row, (_, key, direction) in enumerate(ROWS):
            values = []
            for col, snap in enumerate(samples):
                value, label = None, '—'
                if snap is not None:
                    if isinstance(key, int):
                        value, f = worst[col][key]
                        label = f'{value:.2f} dB @ {f:g} GHz'
                    elif key in ('valid', 'feasible'):
                        label = '是' if snap.metrics.get(key, True) else '否'
                    else:
                        value = int(snap.mask.sum()) if key == 'pixels' else snap.metrics[key]
                        label = f'{value:.5g}'
                values.append(value)
                self.metrics.setItem(row, col, QTableWidgetItem(label))
            a, b = values[:2]
            delta = None if a is None or b is None else b-a
            item = QTableWidgetItem('—' if delta is None else f'{delta:+.4g}' +
                                    (' dB' if isinstance(key, int) else ''))
            if delta and direction:
                item.setForeground(QColor('#117451' if delta*direction > 0 else '#a93442'))
            self.metrics.setItem(row, 3, item)

    def closeEvent(self, event):
        if self.worker is not None:
            self.closing = True
            self._stop()
            event.ignore()
        else:
            super().closeEvent(event)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, help='Open an existing completed run for review')
    parser.add_argument('--initial-grid', type=Path,
                        help='Preselect a starting layout without beginning optimization')
    parser.add_argument('--regional-groups', action='store_true',
                        help='Preselect the regional group-search mode')
    args = parser.parse_args()
    app = QApplication(sys.argv[:1])
    window = MainWindow(initial_grid=args.initial_grid)
    window.regional.setChecked(args.regional_groups)
    window.show()
    if args.run is not None:
        try:
            window.open_finished_run(args.run)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            window._state('error', f'无法查看运行：{exc}')
    return app.exec()


if __name__ == '__main__':
    sys.exit(main())
