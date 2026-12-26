"""One best layout per run, sampled extrema and optional ADS overlay."""
from pathlib import Path
import sys

from PySide6.QtCore import QFile, QThread, Signal, QSignalBlocker, Qt, QUrl
from PySide6.QtGui import QColor, QDesktopServices
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QFileDialog, QHBoxLayout,
                               QHeaderView, QLabel, QLineEdit, QMainWindow, QMenu, QMessageBox, QPushButton,
                               QSizePolicy, QSplitter, QTableWidget, QTableWidgetItem,
                               QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget)

from desktop.archive import READ_ERRORS, band_extrema, deletion_root, discover, read_frame
from desktop.run_storage import prune_empty_parents, update_catalog, target_description
from desktop.plots import LayoutPlot, LibraryPlot
from desktop.session import load_geometry, load_touchstone, traces


class TrashWorker(QThread):
    moved = Signal(object)

    def __init__(self, record, parent):
        super().__init__(parent)
        self.record = record
        self.failure = None

    def run(self):
        try:
            base = deletion_root(self.record)
            if not QFile.moveToTrash(str(self.record.directory)):
                raise OSError('无法移到系统回收站，请检查文件占用和回收站设置。')
        except Exception as exc:
            self.failure = ('删除失败', str(exc))
            return
        self.moved.emit(self.record)
        if not self.record.random_seed:
            try:
                prune_empty_parents(base, self.record.directory.parent)
                update_catalog(base)
            except Exception as exc:
                self.failure = ('已移到回收站，但索引更新失败', str(exc))


def row(layout, *widgets):
    line = QHBoxLayout()
    for widget in widgets:
        line.addWidget(widget)
    layout.addLayout(line)
    return line


def data_table(headers):
    table = QTableWidget(0, len(headers))
    table.setHorizontalHeaderLabels(headers)
    table.verticalHeader().hide()
    table.verticalHeader().setDefaultSectionSize(29)
    table.setAlternatingRowColors(True)
    table.setShowGrid(False)
    table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
    table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
    table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
    table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
    return table


def target_details(target):
    if target is None:
        return '原记录缺少设计目标，仅展示全频采样极值'
    def bands(intervals):
        return '、'.join(f'{a:g}–{b:g}' for a, b in intervals)
    return (f'通带 {bands(target.pass_intervals)} GHz · S11 ≤ {target.pass_s11_max_db:g} dB'
            f' · S21 ≥ {target.pass_s21_min_db:g} dB\n'
            f'阻带 {bands(target.stopbands)} GHz · S21 ≤ {target.stop_s21_max_db:g} dB')


class Library(QMainWindow):
    def __init__(self):
        super().__init__()
        self.resize(1420, 895)
        self.setWindowTitle('版图库 · 优化结果与随机起点')
        self.windows = []
        self.trash_worker = None
        self.record = self.current = self.pinned = None
        self.imports = {}
        self.curves = []
        self.setStyleSheet("""
            QWidget {font: 13px "Microsoft YaHei UI"; color:#203951;}
            QMainWindow, QWidget#pane {background:#f3f7fc;}
            QHeaderView::section {background:#e1eaf5; border:none; padding:6px;}
            QTreeWidget, QTableWidget {background:white; alternate-background-color:#f6f9fc;
                          selection-background-color:#d4eaff; selection-color:#123e67; border:none;}
            QTreeWidget::item {height:29px; padding:0 3px;}
            QTreeWidget::item:hover {background:#edf5ff;}
            QTreeWidget::item:selected, QTableWidget::item:selected {background:#d4eaff; color:#123e67;}
            QLineEdit, QComboBox, QPushButton {background:white; border:1px solid #c4d2e3;
                                               border-radius:5px; padding:6px;}
            QPushButton:hover {background:#e7f2ff;}
            QPushButton#start:enabled {background:#1564a8; color:white;}
            QPushButton:disabled {color:#899bad;}
        """)
        splitter = QSplitter()
        self.setCentralWidget(splitter)
        left, right = QWidget(), QWidget()
        for part in (left, right):
            part.setObjectName('pane')
            splitter.addWidget(part)
        sidebar, view = QVBoxLayout(left), QVBoxLayout(right)
        self.title = QLabel()
        self.title.setStyleSheet('font-size:18px; font-weight:600')
        self.refresh_button = refresh = QPushButton('刷新')
        refresh.clicked.connect(self.reload)
        row(sidebar, self.title, refresh).setStretch(0, 1)
        random_button = QPushButton('论文式 GA · 全随机新建')
        random_button.clicked.connect(self.new_random)
        sidebar.addWidget(random_button)
        self.target_filter = QComboBox()
        self.target_filter.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        sidebar.addWidget(self.target_filter)
        self.search = QLineEdit()
        self.search.setClearButtonEnabled(True)
        self.search.setPlaceholderText('编号、日期、结构、算法…')
        self.size_filter = QComboBox()
        self.size_filter.addItems(['所有尺寸', '41×40', '51×50'])
        self.status = QComboBox()
        self.status.addItems(['所有状态', '完成', '未完成', '出错', '仅存档', '随机版图'])
        self.substrate_filter = QComboBox()
        self.substrate_filter.setToolTip('按版图几何配置中的衬底材料筛选')
        row(sidebar, self.size_filter, self.substrate_filter, self.status)
        sidebar.addWidget(self.search)
        self.tree = QTreeWidget()
        self.tree.setHeaderHidden(True)
        self.tree.setIndentation(17)
        self.tree.setUniformRowHeights(True)
        self.tree.setExpandsOnDoubleClick(False)
        self.tree.setToolTip('单击展开目标和尺寸，双击打开目录，右击单条记录可移到回收站。* 表示未正常完成或状态未确认。')
        self.tree.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.tree.customContextMenuRequested.connect(self.record_menu)
        self.tree.itemClicked.connect(self.toggle_group)
        self.tree.itemDoubleClicked.connect(self.open_run)
        sidebar.addWidget(self.tree)
        self.parent_button = QPushButton('回到来源')
        self.parent_button.clicked.connect(self.go_parent)
        self.folder = QPushButton('打开本轮目录')
        self.folder.clicked.connect(self.open_folder)
        row(sidebar, self.parent_button, self.folder)

        self.heading = QLabel()
        self.heading.setStyleSheet('font-size:17px; font-weight:600')
        self.heading.setWordWrap(True)
        self.pin = QPushButton('固定为对照')
        self.pin.clicked.connect(self.pin_current)
        self.clear = QPushButton('取消对照')
        self.clear.clicked.connect(self.unpin)
        self.launch = QPushButton('用最优版再优化…')
        self.launch.setObjectName('start')
        self.launch.setToolTip('载入当前最优版和目标，点击开始才会试算。旧几何只可查看。')
        self.launch.clicked.connect(self.reuse)
        self.auto_search = QCheckBox('自动优化')
        self.auto_search.setToolTip('默认手动选择算法。勾选后使用自适应 NSGA-II，仍需点击开始。')
        row(view, self.heading, self.pin, self.clear, self.auto_search, self.launch).setStretch(0, 1)
        self.detail = QLabel()
        self.detail.setWordWrap(True)
        view.addWidget(self.detail)

        upper = QSplitter()
        self.boards = [LayoutPlot(load_geometry(), name) for name in ('本轮最优', '固定对照')]
        for board in self.boards:
            upper.addWidget(board)
        card = self.metrics_card = QWidget()
        panel = QVBoxLayout(card)
        panel.setContentsMargins(6, 0, 0, 0)
        header = QLabel('关键指标 · 采样极值')
        header.setStyleSheet('font-size:15px; font-weight:600')
        self.metric_source = QComboBox()
        self.metric_source.currentIndexChanged.connect(self.show_metrics)
        row(panel, header, self.metric_source).setStretch(0, 1)
        self.metrics = data_table(['指标', '极值 / dB', '频率 / GHz', '目标 / dB'])
        self.metrics.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.metrics.setMinimumWidth(402)
        self.metrics.verticalHeader().setDefaultSectionSize(25)
        self.metrics.setSelectionMode(QTableWidget.SelectionMode.NoSelection)
        panel.addWidget(self.metrics)
        upper.addWidget(card)
        upper.setSizes([525, 400, 490])
        upper.setCollapsible(2, False)
        self.boards[1].hide()
        view.addWidget(upper, 5)

        self.ads = QCheckBox('叠加 ADS')
        self.ads.setToolTip('显示当前最优版手动关联的 ADS 采样。仅本次打开的窗口有效。')
        self.ads.toggled.connect(self.toggle_ads)
        self.load_ads = QPushButton('导入 ADS .s2p')
        self.load_ads.clicked.connect(self.choose_ads)
        self.source = QLabel()
        self.source.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        row(view, self.source, self.ads, self.load_ads).setStretch(0, 1)
        self.plot = LibraryPlot()
        view.addWidget(self.plot, 5)
        self.hover = QLabel()
        self.hover.setWordWrap(True)
        view.addWidget(self.hover)
        splitter.setSizes([310, 1110])
        splitter.setStretchFactor(1, 1)
        self.tree.currentItemChanged.connect(self.select_item)
        self.search.textChanged.connect(self.filter)
        for box in (self.status, self.size_filter, self.substrate_filter, self.target_filter):
            box.currentIndexChanged.connect(self.filter)
        self.reload()

    def reload(self):
        records, errors = discover()
        self._populate(records, errors)
        if errors:
            QMessageBox.warning(self, '部分记录无法读取', '\n'.join(errors))

    def _populate(self, records, errors, preferred=None):
        selected = self.target_filter.currentData()
        self.records = []
        targets = {}
        for record in records:
            try:
                key = (record.target, record.specification)
            except READ_ERRORS as exc:
                errors.append(f'{record.directory}  {exc}')
                continue
            targets[key] = targets.get(key, 0)+1
            self.records.append(record)
        size = self.size_filter.currentText()
        with QSignalBlocker(self.size_filter):
            self.size_filter.clear()
            self.size_filter.addItem('所有尺寸')
            self.size_filter.addItems(sorted({'41×40', '51×50'} | {r.size.split()[0] for r in self.records}))
            self.size_filter.setCurrentIndex(max(0, self.size_filter.findText(size)))
        combo = self.substrate_filter
        material = combo.currentData()
        with QSignalBlocker(combo):
            combo.clear()
            combo.addItem('所有衬底')
            for name in sorted({r.substrate for r in self.records}):
                combo.addItem(name, name)
            combo.setCurrentIndex(max(0, combo.findData(material)))
        self.target_labels = {}
        with QSignalBlocker(self.target_filter):
            self.target_filter.clear()
            self.target_filter.addItem('全部设计目标')
            for i, (key, count) in enumerate(targets.items(), 1):
                label, target = key
                if sum(k[0] == label for k in targets) > 1:
                    peers = [spec for name, spec in targets if name == label and spec]
                    detail = target_description(target, peers) if target else '未记录'
                    if detail:
                        label += ' · '+detail.replace('_', ' · ')
                self.target_labels[key] = label
                self.target_filter.addItem(f'{label}   ({count})', key)
                self.target_filter.setItemData(i, target_details(target), Qt.ItemDataRole.ToolTipRole)
                if selected == key:
                    self.target_filter.setCurrentIndex(i)
        self.filter(preferred=preferred)

    def filter(self, *_, preferred=None):
        query = self.search.text().strip().lower()
        key = self.target_filter.currentData()
        if preferred is None and self.record:
            preferred = self.record.directory
        groups = {}
        seeds = {}
        for r in self.records:
            target = (r.target, r.specification)
            if key and key != target:
                continue
            if self.substrate_filter.currentIndex() and r.substrate != self.substrate_filter.currentData():
                continue
            if self.status.currentIndex() and r.status != self.status.currentText():
                continue
            if self.size_filter.currentIndex() and r.size.split()[0] != self.size_filter.currentText():
                continue
            if query not in ' '.join((r.date, r.code, r.size, r.structure, r.target, r.method, r.source, r.status)).lower():
                continue
            sizes = groups.setdefault(target, {})
            if r.random_seed:
                sizes = seeds.setdefault(target, {})
            sizes.setdefault(r.size, []).append(r)

        expanded = {key for key, item in getattr(self, 'branches', {}).items() if item.isExpanded()}
        self.branches = {}
        with QSignalBlocker(self.tree):
            self.tree.clear()
            leaves = {}
            seed_leaves = {}
            for target, sizes in sorted(groups.items(), key=lambda pair: pair[0][1] is None):
                count = sum(map(len, sizes.values()))
                random_sizes = seeds.get(target, {})
                label = self.target_labels[target]
                root = QTreeWidgetItem(self.tree, [f'{label}    {count} 轮' if count else label])
                self.branches[target] = root
                root.setToolTip(0, target_details(target[1]))
                font = root.font(0)
                font.setBold(True)
                root.setFont(0, font)
                if random_sizes:
                    n = sum(map(len, random_sizes.values()))
                    folder = QTreeWidgetItem(root, [f'随机版图    {n} 张'])
                    self.branches[target, None] = folder
                    folder.setForeground(0, QColor('#087965'))
                    for size, starts in random_sizes.items():
                        branch = QTreeWidgetItem(folder, [f'{size}    {len(starts)} 张'])
                        branch.setForeground(0, QColor('#246499'))
                        self.branches[target, size, True] = branch
                        for r in sorted(starts, key=lambda s: (s.method != '连通', s.structure, s.code)):
                            label = f'{r.code} · {r.method} · {r.structure.removesuffix(" 像素")}'
                            leaf = QTreeWidgetItem(branch, [label])
                            leaf.setData(0, Qt.ItemDataRole.UserRole, r)
                            leaf.setToolTip(0, f'{r.target} · {r.size}\n{r.checkpoint}\n双击打开起点目录')
                            seed_leaves[r.directory] = leaf
                for size, runs in sizes.items():
                    branch = QTreeWidgetItem(root, [f'{size}    {len(runs)} 轮'])
                    branch.setForeground(0, QColor('#246499'))
                    self.branches[target, size, False] = branch
                    for r in sorted(runs, key=lambda run: run.date, reverse=True):
                        date, _, time = r.date.partition('_')
                        when = date+'  '+time.replace('-', ':')
                        marker = '' if r.status == '完成' else ' *'
                        structure = r.structure.removesuffix(' 像素')
                        leaf = QTreeWidgetItem(branch, [f'{when}   {structure}{marker}'])
                        leaf.setData(0, Qt.ItemDataRole.UserRole, r)
                        leaf.setToolTip(0, f'{r.code}  ·  {r.status}  ·  {r.method}\n'
                                        f'{r.target}  ·  {r.size}  ·  {r.structure}\n起点  {r.source}\n'
                                        f'{r.directory}\n双击打开本轮目录')
                        leaves[r.directory] = leaf
            self.title.setText(f'版图库   {len(leaves)} 轮 · {len(seed_leaves)} 张起点')
            leaves.update(seed_leaves)
            self.leaves = leaves
            for key in expanded.intersection(self.branches):
                self.branches[key].setExpanded(True)
            if query and self.sender() is self.search:
                self.tree.expandAll()
            leaf = leaves.get(preferred) or next(iter(leaves.values()), None)
            if leaf is not None:
                parent = leaf.parent()
                while parent is not None:
                    parent.setExpanded(True)
                    parent = parent.parent()
                self.tree.setCurrentItem(leaf)
                self.tree.scrollToItem(leaf)
        self.select_item(leaf)

    def record_menu(self, pos):
        item = self.tree.itemAt(pos)
        record = item.data(0, Qt.ItemDataRole.UserRole) if item else None
        if record is None or self.trash_worker is not None:
            return
        self.tree.setCurrentItem(item)
        menu = QMenu(self.tree)
        menu.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        label = '删除随机起点…' if record.random_seed else '删除本轮结果…'
        menu.addAction(label).triggered.connect(lambda: self.delete_record(record))
        menu.popup(self.tree.viewport().mapToGlobal(pos))

    def delete_record(self, record):
        if self.trash_worker is not None:
            return
        scope = '该随机起点及其配套文件' if record.random_seed else '本轮起点、中间过程、最优版图和 S 参数'
        message = (f'将{scope}移到系统回收站？\n\n'
                   f'{record.target} · {record.size} · {record.code}\n{record.directory}')
        if any(r.origin and record.directory in r.origin.parents for r in self.records):
            message += '\n\n其他轮次引用了此起点。它们会保留，但无法再跳转到此来源。'
        buttons = QMessageBox.StandardButton
        if QMessageBox.question(self, '确认删除', message, buttons.Yes | buttons.No, buttons.No) != buttons.Yes:
            return
        self.refresh_button.setEnabled(False)
        self.statusBar().showMessage('正在移到回收站并更新索引…')
        self.trash_worker = TrashWorker(record, self)
        self.trash_worker.moved.connect(self._remove_record)
        self.trash_worker.finished.connect(self._trash_finished)
        self.trash_worker.start()

    def closeEvent(self, event):
        if self.trash_worker is not None:
            self.statusBar().showMessage('正在完成回收站操作，请稍后关闭。', 3000)
            event.ignore()
            return
        super().closeEvent(event)

    def _trash_finished(self):
        worker, self.trash_worker = self.trash_worker, None
        worker.deleteLater()
        self.refresh_button.setEnabled(True)
        self.statusBar().clearMessage()
        if worker.failure:
            QMessageBox.warning(self, *worker.failure)

    def _remove_record(self, record):
        if self.pinned and self.pinned[0].directory == record.directory:
            self.pinned = None
        self.imports.pop(record.checkpoint, None)
        bar = self.tree.verticalScrollBar()
        scroll = bar.value()
        preferred = self.record.directory if self.record else None
        leaf = self.leaves.get(record.directory)
        if leaf is not None and preferred == record.directory:
            parent = leaf.parent()
            i = parent.indexOfChild(leaf)
            if parent.childCount() > 1:
                sibling = parent.child(i+1 if i+1 < parent.childCount() else i-1)
                preferred = sibling.data(0, Qt.ItemDataRole.UserRole).directory
            else:
                preferred = next((path for path, item in self.leaves.items()
                                  if path != record.directory and item.parent().isExpanded()
                                  and item.parent().parent().isExpanded()), None)
        remaining = [r for r in self.records if r.directory != record.directory]
        self._populate(remaining, [], preferred)
        bar.setValue(scroll)

    def toggle_group(self, item, column):
        if item.childCount():
            item.setExpanded(not item.isExpanded())

    def open_run(self, item, column):
        if not item.childCount():
            self.tree.setCurrentItem(item)
            self.open_folder()

    def select_item(self, item, *_):
        if item is not None and item.childCount():
            return
        self.record = r = item.data(0, Qt.ItemDataRole.UserRole) if item is not None else None
        self.parent_record = r.parent(self.records) if r else None
        self.parent_button.setEnabled(bool(self.parent_record))
        self.parent_button.setToolTip(r.source if r else '')
        self.folder.setEnabled(bool(r))
        self.folder.setText('打开起点目录' if r and r.random_seed else '打开本轮目录')
        self.launch.setText('用随机版图作起点…' if r and r.random_seed else '用最优版再优化…')
        self.heading.setText(f'{r.target}   ·   {r.substrate}   ·   {r.size}   ·   {r.structure}' if r else '没有匹配的记录')
        self.current = None
        self.detail.clear()
        if r:
            try:
                frame = read_frame(r, r.checkpoint)
                self.current = r, frame
                stage = {0: '采样达标', 1: '设计未达标', 2: '保护未满足'}.get(frame.metrics.get('stage'))
                self.detail.setText('   ·   '.join(filter(None, [r.date, r.code, r.status, stage,
                                    f'试算 {r.summary.get("evaluations", "—")} 次', r.method])))
                if r.random_seed:
                    count = int(frame.mask.sum())
                    note = '仅供回看' if not r.compatible else '未载入仿真数据'
                    self.detail.setText(f'{r.code}   ·   {r.method}   ·   金属 {count} 格'
                                        f'（{count/frame.mask.size:.2%}）   ·   {note}')
                self.detail.setToolTip(target_details(r.specification))
            except READ_ERRORS as exc:
                self.detail.setText(f'无法读取版图  {exc}')
        with QSignalBlocker(self.ads):
            self.ads.setChecked(bool(self.current and r.checkpoint in self.imports))
        self.redraw()

    def pin_current(self):
        self.pinned = self.current
        self.redraw()

    def unpin(self):
        self.pinned = None
        self.redraw()

    def choose_ads(self):
        path, _ = QFileDialog.getOpenFileName(self, '为当前最优版选择 ADS 导出文件',
                                              str(self.record.directory), 'Touchstone (*.s2p *.S2P)')
        if path:
            try:
                self.attach_ads(Path(path))
            except READ_ERRORS as exc:
                QMessageBox.warning(self, '无法读取 ADS 数据', str(exc))

    def attach_ads(self, path):
        # Manual association only. Never infer a match from names or other runs.
        f, s = load_touchstone(path)
        self.imports[self.record.checkpoint] = (path, f, traces(s))
        with QSignalBlocker(self.ads):
            self.ads.setChecked(True)
        self.redraw()

    def toggle_ads(self, checked):
        if checked and self.record.checkpoint not in self.imports:
            with QSignalBlocker(self.ads):
                self.ads.setChecked(False)
            self.choose_ads()
        else:
            self.redraw()

    def redraw(self):
        self.curves = []
        for i, pair in enumerate((self.current, self.pinned)):
            panel = self.boards[i]
            panel.setVisible(bool(pair))
            if not pair:
                continue
            record, frame = pair
            tag = '对照' if i else '脚本'
            title = f'{tag} · {record.code}' if not record.random_seed else f'{record.code} · {record.method} · {record.size}'
            panel.setTitle(title, color='#253850', size='10pt')
            panel.set_geometry(record.geometry)
            panel.set_mask(frame.mask)
            panel.set_bv(frame.settings)
            if not frame.frequency.size:
                continue
            self.curves.append((tag, record, frame.frequency, frame.db, ('#1468b4', '#af6817')[i]))
        external = self.imports.get(self.record.checkpoint) if self.current else None
        if external and self.ads.isChecked():
            path, f, db = external
            self.curves.append(('ADS', self.record, f, db, '#ad327b'))
        previous = self.metric_source.currentText()
        with QSignalBlocker(self.metric_source):
            self.metric_source.clear()
            for tag, *_ in self.curves:
                self.metric_source.addItem(tag)
            if previous == 'ADS' and self.ads.isChecked():
                self.metric_source.setCurrentText(previous)
        self.plot.set_curves(self.curves)
        self.show_metrics()
        sources = [f'{tag} PNGF {len(f)} 点' if tag != 'ADS' and 'PNGF' in r.manifest.get('source', '')
                   else f'{tag} {len(f)} 点' for tag, r, f, _, _ in self.curves]
        self.source.setText('   ·   '.join(sources + ([external[0].name] if external else [])))
        self.source.setToolTip('\n'.join(str(external[0]) if tag == 'ADS' else
                                         f'{tag}  {r.manifest.get("source", "来源未记录")}'
                                         for tag, r, *_ in self.curves))
        self.pin.setEnabled(bool(self.current))
        self.clear.setVisible(bool(self.pinned))
        self.launch.setEnabled(bool(self.current and self.record.compatible))
        random = bool(self.current and self.record.random_seed)
        for widget in (self.plot, self.metrics_card, self.hover, self.source, self.ads, self.load_ads):
            widget.setVisible(not random or bool(self.curves))
        self.ads.setEnabled(bool(self.current and not random))
        self.load_ads.setEnabled(bool(self.current and not random))

    def show_metrics(self, *_):
        index = self.metric_source.currentIndex()
        self.metrics.setRowCount(0)
        if index < 0:
            self.plot.set_reference(None, None)
            self.hover.clear()
            return
        tag, record, frequency, db, _ = self.curves[index]
        target = record.specification
        self.plot.set_reference(tag, target)
        note = '悬停查看采样点　·　实线 S21　虚线 S11'
        if target is not None:
            note += (f'　·　<span style="color:#a23b44">┈ {tag}指标</span>　'
                     f'通带 S11 ≤ {target.pass_s11_max_db:g} dB，S21 ≥ {target.pass_s21_min_db:g} dB'
                     f'　阻带 S21 ≤ {target.stop_s21_max_db:g} dB')
        self.hover.setText(note)
        self.hover.setToolTip(target_details(target))
        rows = band_extrema(frequency, db, target)
        self.metrics.setRowCount(len(rows))
        self.metric_source.setToolTip(target_details(record.specification))
        for i, metric in enumerate(rows):
            limit = '—' if metric.limit is None else ('≤ ' if metric.maximum else '≥ ')+f'{metric.limit:g}'
            value = '—' if metric.value is None else f'{metric.value:.2f}'
            freq = '—' if metric.frequency is None else f'{metric.frequency:g}'
            for j, text in enumerate((metric.name, value, freq, limit)):
                item = QTableWidgetItem(text)
                item.setToolTip(metric.name+'   '+metric.band+(' · 无采样点' if metric.value is None else ''))
                if j:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                if j == 1 and metric.value is not None and metric.limit is not None:
                    ok = metric.value <= metric.limit if metric.maximum else metric.value >= metric.limit
                    item.setForeground(QColor('#10745e' if ok else '#bc362b'))
                self.metrics.setItem(i, j, item)
        self.metrics.scrollToTop()

    def go_parent(self):
        target = self.parent_record
        for box in (self.status, self.size_filter, self.substrate_filter, self.target_filter):
            with QSignalBlocker(box):
                box.setCurrentIndex(0)
        with QSignalBlocker(self.search):
            self.search.clear()
        self.filter(preferred=target.directory)

    def open_folder(self):
        if not QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.record.directory))):
            QMessageBox.warning(self, '无法打开目录', str(self.record.directory))

    def new_random(self):
        from desktop.app import MainWindow
        from desktop.random_start import RandomStartDialog
        dialog = RandomStartDialog(self.records, self)
        if dialog.exec():
            window = MainWindow(dialog.size_choice.currentData(), random_start=True)
            window._adopt_model(dialog.bv.currentData())
            window.setWindowTitle(window.window_label)
            window._display_ports(window.geometry)
            window._refresh_choices()
            window._refresh()
            self.show_optimizer(window)

    def reuse(self):
        from desktop.app import MainWindow
        record, frame = self.current
        window = MainWindow(record.geometry, initial_grid=frame.path, automatic=self.auto_search.isChecked())
        self.show_optimizer(window)

    def show_optimizer(self, window):
        window.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.windows.append(window)
        window.destroyed.connect(lambda: self.windows.remove(window))
        window.show()


def main():
    app = QApplication(sys.argv[:1])
    window = Library()
    window.show()
    return app.exec()


if __name__ == '__main__':
    from desktop.launcher import launch
    raise SystemExit(launch(main))
