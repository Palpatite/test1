"""Desktop monitor for the test1 pixel optimizer. Start is always manual."""
import argparse
import json
import re
import sys
from dataclasses import replace
from pathlib import Path
from time import monotonic
from zipfile import BadZipFile

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QSignalBlocker, Qt, QTimer, QUrl
from PySide6.QtGui import QColor, QDesktopServices, QIcon, QPainter, QPalette, QPen, QPixmap
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QDialog, QFileDialog,
                               QHBoxLayout, QHeaderView, QLabel, QLineEdit,
                               QMainWindow, QMessageBox, QPushButton, QSpinBox, QSplitter,
                               QStyle, QStyleOptionFrame, QStyleOptionSpinBox, QStylePainter,
                               QTableWidget, QTableWidgetItem, QTabWidget, QTreeWidget,
                               QTreeWidgetItem, QVBoxLayout, QWidget)

from desktop.plots import CurveLegend, CurvePlot, LayoutPlot
from desktop.session import DEFAULT_FREQS, SOURCE, Session, extrema, load_mask
from desktop.session import (best_checkpoint, population_file, parent_population, parse_frequencies, read_finished_run, read_initial_response,
                             recent_best_checkpoints)
from optimization.pngf_dbs_search import (DBS_METHODS, MULTISCALE, RESTART_METHODS,
                                          SYMMETRIES, SYMMETRY_POLICIES, TEMPLATES, automatic_symmetry, releases_symmetry)
from desktop.session import dbs_start_mask, validate_start
from desktop.worker import InitialResponseWorker, SearchWorker
from desktop.result_files import results_directory
from desktop.run_storage import archive_root, resolve_path
from desktop.initial_target import read_initial_target, align_frequencies
from simulation.mom_global_pngf import TERMS, table_directory
from desktop.target_editor import TargetEditor, set_path_choices
from desktop.presets import PRESET_ROOT, save_preset
from desktop.model_selection import LOCAL_METHODS, resolve_model, model_from_metadata, structure_for
from desktop.profiles import active_geometries, active_substrates
from simulation.positioned_bv_model import entries as bv_entries
from optimization.filter_target import FilterTarget
from optimization.objective import SCORING_MODES
from geometry.pixel_design import load_geometry, baseline_directory
from optimization.mom_search import SearchConfig
from optimization.pixel_topology import PixelTopology, connection_requirement, PATH_POLICIES
from geometry.mom_layout import build_layout


TITLE = '全波逆向'
STOPS = dict(time_limit='达到运行时限', converged='DBS 完整扫描无改善，已收敛', evaluation_budget='达到试算预算', local_minimum='贪心停滞',
             no_admissible_escape='无允许的跳出步', escape_budget='达到跳出步预算',
             user_stop='用户停止', error='运行错误', genetic_budget='达到遗传搜索预算',
             genetic_no_candidates='遗传搜索没有新的可行候选',
             generation_budget='论文式GA计划代数完成', paper_initialization_exhausted='论文GA初始种群未补足',
             paper_no_admissible_offspring='论文GA本代后代未补足',
             restart_no_admissible='回退扰动未找到符合保护条件的新起点')
PHASES = dict(dbs='DBS', adaptive='约束 NSGA-II', greedy='贪心', tabu='禁忌搜索', anneal='模拟退火', genetic='遗传变异', refine='局部精修',
              restart='回到最佳 · 随机扰动', paper_initial='论文GA · 初始种群', paper_generation='论文GA · 整代繁殖')
DBS_MOVE_LABELS = dict(widen='拓宽降损', couple='近距耦合', interdigitate='挖槽插指', remote='远端生长',
                       parallel='平行耦合', parallel_trim='平行耦合+拆旧',
                       interdigitate_trim='挖槽插指+拆旧', remote_trim='远端生长+拆旧',
                       shortcut='绕线截短', random='随机重构', survivor='延续优胜',
                       sector='空白生长', trim='截短支路', extend='延长支路', fold='末端折返',
                       fork='末端分叉', reattach='支路平移', block='分块翻转', blocks='分块试探',
                       paths='路径延伸', rebuild='局部重构', pairs='双点组合')
DBS_STAGE_LABELS = {'单像素': '单像素微调', '双像素': '双像素微调', '对称双组': '对称双像素',
                    '上下对称': '对称微调', '对称精修': '对称微调', '空间探索': '空白区探索',
                    '4×4 粗搜': '4×4分块粗搜', '2×2 粗搜': '2×2分块粗搜'}
DBS_FOCUS_LABELS = {'传输': '传输优先', '匹配': '匹配优先', '综合': '综合均衡', '精修': '达标精修'}
ROWS = (('总分 ↓', 'total', -1), ('电气分 ↓', 'score', -1),
        ('超标代价 ↓', 'violation_cost', -1), ('浮置岛罚分 ↓', 'island_penalty', -1),
        ('通带最差 S11 ↓', 0, -1), ('通带最低 S21 ↑', 1, 1),
        ('阻带最高 S21 ↓', 2, -1), ('金属像素数', 'pixels', 0),
        ('浮置岛数 ↓', 'floating_islands', -1), ('拓扑合法', 'valid', 0),
        ('采样电气达标', 'feasible', 0), ('4 GHz S21 / dB ↓', 's21_4ghz_db', -1),
        ('阻带最低 S11 / dB ↑', 'lowest_stop_s11_db', 1),
        ('S11 谷值频率 / GHz', 'lowest_stop_s11_frequency_ghz', 0),
        ('低侧 S21 峰值 / dB ↓', 'lower_stop_s21_db', -1),
        ('低侧最差频率 / GHz', 'lower_stop_frequency_ghz', 0),
        ('低侧超标代价 ↓', 'lower_stop_violation_cost', -1),
        ('高侧 S21 峰值 / dB ↓', 'upper_stop_s21_db', -1),
        ('高侧最差频率 / GHz', 'upper_stop_frequency_ghz', 0),
        ('高侧超标代价 ↓', 'upper_stop_violation_cost', -1))


class LayoutPathEdit(QLineEdit):
    """Short display only. Editing, clipboard and solver always use the real path."""
    def __init__(self, path):
        super().__init__(str(path))
        self.setMaximumWidth(425)
        self.setMinimumWidth(180)
        self.setToolTip(self.text())
        self.textChanged.connect(self.setToolTip)

    def compact_name(self):
        path = Path(self.text())
        if len(path.parts) <= 2:
            return self.text()
        stamp = next((p for p in path.parts[:-2] if re.fullmatch(r'\d{4}-\d\d-\d\d_\d\d-\d\d-\d\d', p)), '')
        return str(Path(stamp)/'…'/path.parent.name/path.name)

    def paintEvent(self, event):
        if self.hasFocus() or not self.text():
            return super().paintEvent(event)
        option = QStyleOptionFrame()
        self.initStyleOption(option)
        rect = self.style().subElementRect(QStyle.SubElement.SE_LineEditContents, option, self)
        rect.adjust(4, 0, -4, 0)
        name = self.fontMetrics().elidedText(self.compact_name(), Qt.TextElideMode.ElideMiddle, rect.width())
        with QStylePainter(self) as painter:
            painter.drawPrimitive(QStyle.PrimitiveElement.PE_PanelLineEdit, option)
            painter.setPen(option.palette.color(QPalette.ColorRole.Text))
            painter.drawText(rect, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, name)


def action_button(text, callback):
    button = QPushButton(text)
    button.clicked.connect(callback)
    button.setCursor(Qt.CursorShape.PointingHandCursor)
    button.setStyleSheet("""
        QPushButton { padding: 5px 14px; border: 1px solid #9cc8ec; border-radius: 5px;
                      background: #e1f1ff; color: #164e81; font-weight: 600; }
        QPushButton:hover { background: #cde7ff; }
        QPushButton:pressed { background: #b4dafb; }
        QPushButton:disabled { background: #eff1f4; border-color: #d9dfe6; color: #858f9d; }
    """)
    # Draw the disabled icon once, independent of the system's emoji fonts.
    normal = QPixmap(32, 32)
    normal.fill(Qt.GlobalColor.transparent)
    lock = normal.copy()
    with QPainter(normal) as painter:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QPen(QColor('#246299'), 2.5))
        if text == '本轮结果':
            painter.drawRoundedRect(3, 10, 26, 16, 2, 2)
            painter.drawLine(4, 10, 4, 6)
            painter.drawLine(4, 6, 13, 6)
            painter.drawLine(13, 6, 17, 10)
        else:
            for x, y in ((10, 7), (21, 16), (13, 25)):
                painter.drawLine(3, y, x-3, y)
                painter.drawEllipse(x-3, y-3, 6, 6)
                painter.drawLine(x+3, y, 29, y)
    with QPainter(lock) as painter:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QPen(QColor('#7a8796'), 3))
        painter.drawArc(10, 4, 12, 17, 0, 180*16)
        painter.drawRoundedRect(6, 13, 20, 15, 3, 3)
        painter.drawLine(16, 19, 16, 22)
    icon = QIcon(normal)
    icon.addPixmap(lock, QIcon.Mode.Disabled)
    button.setIcon(icon)
    return button


PAPER_PRESET = dict(paper_population=128, paper_generations=100, paper_tournament=8,
                    paper_elites=2, paper_mutation_start=.1, paper_mutation_end=0.,
                    genetic_external_seeds=False)


class MainWindow(QMainWindow):
    def __init__(self, geometry=None, worker_factory=SearchWorker, initial_grid=None, *, output_root=None, table=None, target=None, model=None, automatic=False, random_start=False):
        super().__init__()
        pg.setConfigOption('foreground', '#354860')
        self.geometry = load_geometry() if geometry is None else geometry
        self.model = model
        self.structure = structure_for(model.settings if model is not None else None)
        self.initial_connected = None
        self.automatic = automatic
        self._can_protect = True
        self._plain_controls = None
        self.auto_models = model is None
        self.model_features = () if model is None else model.features
        self.custom_output = output_root is not None
        self.custom_table = table is not None
        self.result_root = Path(output_root) if output_root is not None else results_directory(self.geometry)
        self.table_path = Path(table) if table is not None else (
            table_directory(self.geometry) if model is None else model.table_directory(self.geometry))
        self.preset_root = PRESET_ROOT
        self.plain_result_root = self.result_root
        self.plain_table_path = self.table_path
        self.settings = SearchConfig(target=target if target is not None else SearchConfig().target,
                                     dbs_strategy='auto',dbs_auto_seed=True,dbs_unlimited=True,dbs_s22=True)
        if self.automatic:
            self.settings = replace(self.settings, enhancement='adaptive', genetic_population=12)
        self.settings = replace(self.settings, paper_initial_density=.4, paper_density_max=.7)
        self.target = self.settings.target
        sub_name = (self.geometry.get('substrate') or {}).get('material')
        sub_tag = f' · {sub_name}' if sub_name and sub_name != 'SiC' else ''
        self.window_label = f'{TITLE}{sub_tag} · {self.geometry["rows_y"]}×{self.geometry["columns_x"]}'
        if model is not None:
            self.window_label += ' · BV带通'
        self.display_geometry = self.geometry
        self.worker_factory = worker_factory
        self.worker = None
        self.session = Session()
        self.run_directory = None
        self.selected = None
        self.preview_mask = None
        self.preview_response = None
        self.preview_worker = None
        self._loading_start = True
        self._carry_best = None
        self._preview_path = None
        self.zoom_views = {}
        self.candidate_pool = {}
        self.latest_candidate_key = None
        self.ghz = self.target.sample_plan(DEFAULT_FREQS)
        self.frequency_plan = self.ghz
        self.started = None
        self.final_elapsed = None
        self.closing = False
        self.setWindowTitle(self.window_label)
        self.resize(1390, 880)
        root = QWidget()
        self.setCentralWidget(root)
        v = QVBoxLayout(root)
        v.setContentsMargins(14, 12, 14, 10)
        v.setSpacing(6)
        heading = QHBoxLayout()
        title = QLabel(TITLE)
        title.setStyleSheet('font-size:23px; font-weight:600; color:#223952')
        heading.addWidget(title)
        heading.addSpacing(14)
        self.substrate_label = QLabel('衬底')
        self.substrate_box = QComboBox()
        self.substrate_box.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
        self.substrate_box.setToolTip('切换物理衬底与金属层配置；旧版 SiC 与新版 2026.12.17_SiC 数据及缓存相互独立')
        heading.addWidget(self.substrate_label)
        heading.addWidget(self.substrate_box)
        self.size_label = QLabel('尺寸')
        self.size_box = QComboBox()
        self.size_box.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
        self.size_box.setToolTip('切换当前衬底下的网格行列数与像素边长')
        heading.addWidget(self.size_label)
        heading.addWidget(self.size_box)
        self.custom_size = QPushButton('自定义尺寸…')
        self.custom_size.clicked.connect(self._choose_custom_size)
        heading.addWidget(self.custom_size)
        self._sync_profile_selectors()
        self.substrate_box.currentIndexChanged.connect(self._header_substrate_changed)
        self.size_box.currentIndexChanged.connect(self._header_size_changed)
        self.location = QLabel()
        self.location.setWordWrap(True)
        self.location.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.location.setStyleSheet('color: #506782')
        heading.addWidget(self.location, 1)
        v.addLayout(heading)
        files = QHBoxLayout()
        v.addLayout(files)
        self.path = LayoutPathEdit(initial_grid if initial_grid is not None else '')
        self.browse = QPushButton('选择版图')
        self.browse.clicked.connect(self._browse)
        self.path.returnPressed.connect(self.browse.setFocus)
        self.path.editingFinished.connect(self._preview_initial)
        self.browse.setToolTip('按所选 JSON 或 NPZ 中的结构信息自动匹配模型、采样和优化选项。')
        self.target_button = action_button('目标与算法参数', self._edit_target)
        self.target_button.setToolTip('打开设计目标与算法设置')
        self.result_button = action_button('本轮结果', self._open_result)
        self.result_button.setToolTip('运行结束并保存后，点击打开本轮结果文件夹')
        self.open_run = QPushButton('历史运行')
        self.open_run.clicked.connect(self._browse_run)
        path_label = QLabel('初始版图')
        files.addWidget(path_label)
        self.start_mode = QComboBox()
        self.start_mode.addItems(['全随机', '指定版图', '继承上轮种群'])
        self.start_mode.setToolTip('选择上轮 best.npz。无种群文件时继承起点及已接受历史。128 张含优秀 64、结构差异 32、局部变异 24、随机 8。缺额自动补齐。')
        self.random_hint = QLabel()
        self.random_hint.setToolTip('点击开始才生成随机起点。保留尺寸、馈点及 BV 位置，不继承图案。相同种子和设置可复现。')
        files.addWidget(self.start_mode)
        self.dbs_start = QComboBox()
        self.dbs_start.addItems(['指定版图', '全随机'])
        for key, label in TEMPLATES.items():
            self.dbs_start.addItem(label, key)
        self.dbs_start.addItem('双端随机生长', 'dual')
        self.dbs_start.addItem('双端树状生长', 'tree')
        self.dbs_start.setToolTip('多尺度 DBS 可选双端随机支节或树状主干与分支。网格或馈点不支持树状时回退到双端随机生长。'
                                  '空白只留两端接触格。极简沿中心行等长延伸并留两格缝。含 BV 时补接地支线。')
        files.addWidget(self.dbs_start)
        self.dbs_policy = QComboBox()
        self.dbs_policy.setAccessibleName('对称策略')
        for key, label in SYMMETRY_POLICIES.items():
            self.dbs_policy.addItem(label, key)
        self.dbs_policy.setToolTip('完全自由从第一步独立搜索。自动判断沿用算法原有规则。先对称后自由在镜像收敛后解除，'
                                   '不兼容时直接自由搜索。强制对称要求结构和起点兼容，重启也保持镜像。')
        files.addWidget(self.dbs_policy)
        self.random_size = QPushButton('尺寸与 BV…')
        self.random_size.clicked.connect(self._choose_random_size)
        files.addWidget(self.random_size)
        self.supplement = QCheckBox('用来源种群补足')
        self.supplement.hide()
        self.supplement_path = None
        files.addWidget(self.supplement)
        files.addWidget(self.random_hint, 3)
        files.addWidget(self.path, 3)
        files.addWidget(self.browse)
        files.addSpacing(6)
        files.addWidget(self.target_button)
        files.addWidget(self.result_button)
        files.addStretch(1)
        files.addWidget(self.open_run)
        self.browse.setFocus()

        controls = QHBoxLayout()
        controls.setSpacing(5)
        v.addLayout(controls)
        self.method = QComboBox()
        self.method.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
        for key, label in (('tabu', '贪心 → 禁忌'), ('none', '仅贪心'),
                           ('anneal', '贪心 → 退火'), ('genetic', '直接遗传 + 精修'),
                           ('nsga2', 'NSGA-II 多目标 + 精修'),
                           ('map_elites', 'MAP-Elites 结构探索'),
                           ('dbs', 'PNGF DBS'),
                           ('dbs_two_stage', 'DBS · 先对称后单像素'),
                           ('dbs_restart', 'DBS · 重启扰动跳出'),
                           (MULTISCALE, '自适应多尺度 DBS'),
                           ('paper_ga_128', f"论文式 GA · {PAPER_PRESET['paper_population']} 个体 × {PAPER_PRESET['paper_generations']} 代"),
                           ('paper_ga', '论文式 GA · 自定义')):
            self.method.addItem(label, key)
        self.method.setItemData(self.method.findData(MULTISCALE),
                                '仅支持普通平面像素和综合指标。默认保留指定或模板起点，沿边界分块与生长，精修后补频和重启。',
                                Qt.ItemDataRole.ToolTipRole)
        self.method.setItemData(self.method.findData('dbs_restart'),
                                '对称（若兼容）与单像素 DBS 收敛后，从历史最佳版随机扰动 4–40 格跳出单像素死胡同并再次收敛；'
                                '历史最佳严格保护不退化，连续多轮重启无改善或达安全上限后停止。',
                                Qt.ItemDataRole.ToolTipRole)
        self.method.setItemData(self.method.findData('paper_ga_128'),
                                '8 选 2，保留 2 个精英，按行交叉，全图变异率 10% → 0，三种起点共用繁殖规则。'
                                '默认逐图抽取 40%–70% 的金属概率，按代数结束，试算次数不限。保留设计目标和直通约束。',
                                Qt.ItemDataRole.ToolTipRole)
        self.seed = QSpinBox()
        self.seed.setRange(0, 2**31-1)
        self.seed.setValue(SearchConfig.seed)
        self.budget_label = QLabel('试算预算')
        self.paper_limit = QLabel('按代数结束 · 试算不限')
        self.paper_limit.setToolTip('初始种群为第 0 代。可在目标与算法参数中设置繁殖代数。')
        self.budget = QSpinBox()
        self.budget.setRange(1, 100000)
        self.budget.setValue(SearchConfig.evaluation_budget)
        self.regional = QCheckBox('全图分区 · 组翻转')
        self.regional.setToolTip('轮流探索区域，允许同向翻转 2–4 个共边像素，保留单像素微调。')
        self.genetic = QCheckBox('停滞后遗传')
        self.scoring = QComboBox()
        for key, label in SCORING_MODES.items():
            self.scoring.addItem(label, key)
        self.scoring.setToolTip('通带S21提高最低值；通带S11降低最高值；阻带S21降低最高泄漏；阻带S11提高最低反射。低侧零点探索仅优化带通低侧最高S21，可启用有限退让；不保证实际产生零点。孤岛罚分保留。')
        self.protect = QCheckBox('其他指标不恶化')
        self.protect.setToolTip('以本轮起点最差值为底线。通带单项维持原保护；阻带S21保护通带S11/S21及阻带最低S11；阻带S11保护通带S11/S21及阻带最高S21。不是逐频点或相对上一版保护，不要求先达标。')
        self.bounded = QCheckBox('低侧探索 · 有限退让')
        self.bounded.setToolTip('仅带通低侧S21模式生效；在目标与算法参数中设置通带S21/S11及高侧S21退让量。正式最佳仍不允许其他三项差于起点。')
        self.connection = QComboBox()
        for key, label in PATH_POLICIES.items():
            self.connection.addItem(label, key)
        self.connection.setToolTip('本轮P1–P2的M1直通约束，含BV版图同样适用。按类型默认：低通必须直通，无 BV 带通禁止直通，含 BV 带通、高通及多通带不限；显式选择可覆盖所有类型。起点和优化候选均遵守，两端仍须接触设计区；背面地不算M1直通路径。')
        self.genetic.setChecked(True)
        self.genetic.setToolTip('按评分模式监测：综合模式看关键反射/泄漏；单项模式看通带最差S11或S21。停滞后交替遗传与精修；'
                               '预算和停滞阈值可在“目标与算法参数”中设置。')
        self.lc_priority = QCheckBox('保 4 GHz ≤ −20 dB · 通带优先')
        self.lc_priority.setChecked(True)
        self.lc_priority.setVisible(self._is_lc())
        self.lc_priority.setToolTip('综合评分时，4 GHz 的 S21 超过 −20 dB 就拒绝。优先修复通带内最差反射和插损。只保护单点。')
        self.tune_lc = QCheckBox('联合优化叉指和螺旋')
        self.tune_lc.setVisible(self._is_lc())
        self.tune_lc.setToolTip('左右支路独立调齿，螺旋局部线宽 36 或 18 μm。与像素交替试算。支持贪心、禁忌和退火，关闭遗传接力及停滞回退。')
        self.connection_label = QLabel('直通约束')
        method_label = QLabel('算法')
        method_label.setFixedWidth(path_label.sizeHint().width())
        self.seed_label = QLabel('种子')
        for label, field in ((method_label, self.method), (self.seed_label, self.seed),
                             (self.budget_label, self.budget), (self.connection_label, self.connection)):
            controls.addWidget(label)
            controls.addWidget(field)
            controls.addSpacing(2)
        self.allow_islands = QCheckBox('允许孤岛')
        self.allow_islands.setChecked(self.settings.allow_islands)
        self.allow_islands.setToolTip('孤岛指未通过共边接入任一端口或 BV 接地的金属块，含单格。'
                                     '取消勾选后禁止孤岛，不改写导入版图。')
        controls.addWidget(self.allow_islands)
        self.forbid_diagonal = QCheckBox('禁止对角接触')
        self.forbid_diagonal.setChecked(self.settings.forbid_diagonal)
        self.forbid_diagonal.setToolTip('禁止 2×2 区域仅有两个对角金属像素。允许共边、L 形转角和实心块。'
                                        '与直通、孤岛选项独立，不改写导入版图。')
        controls.addWidget(self.forbid_diagonal)
        controls.addWidget(self.paper_limit)
        self.dbs_cap = QSpinBox()
        self.dbs_cap.setRange(0, 100000000)
        self.dbs_cap.setSpecialValueText('收敛停止')
        self.dbs_cap.setToolTip('DBS 试算安全上限，0 表示不限。拓扑淘汰不占试算数。')
        self.dbs_symmetry = QLabel()
        controls.addWidget(self.dbs_cap)
        controls.addWidget(self.dbs_symmetry)
        controls.addWidget(self.regional)
        controls.addStretch()
        controls.addWidget(self.tune_lc)

        self.restart_enabled = QCheckBox('停滞后回退')
        self.restart_enabled.setChecked(self.settings.restart_enabled)
        self.restart_patience = QSpinBox()
        self.restart_patience.setRange(1, 100000)
        self.restart_patience.setValue(self.settings.restart_patience)
        self.restart_patience.setSuffix(' 次')
        self.restart_enabled.setToolTip('默认不勾选，不回退。勾选后，连续指定次数真实试算未刷新历史最佳，才回退并随机扰动。')
        self.restart_patience.setToolTip('连续多少次试算未刷新历史最佳后回退。被拒绝的试算也计数，拓扑淘汰不计数；仅勾选回退时生效。')
        self.restart_patience.setAccessibleName('回退前无改善试算次数')
        self.genetic_patience = QSpinBox()
        self.genetic_patience.setRange(1, 100000)
        self.genetic_patience.setValue(self.settings.genetic_patience)
        self.genetic_patience.setSuffix(' 次')
        self.genetic_patience.setToolTip('当前评分模式的监测值连续多少次试算没有0.10 dB改善后进入遗传。可在运行中修改，下一候选边界生效并记录；进入遗传后不退回局部搜索。')
        self.genetic_patience.valueChanged.connect(self._change_genetic_patience)
        self.genetic_patience.setAccessibleName('遗传停滞阈值')
        sampling = QHBoxLayout()
        for widget in (self.scoring, self.protect, self.bounded, self.lc_priority):
            sampling.addWidget(widget)
        sampling.addStretch()
        sampling.addWidget(self.genetic)
        sampling.addWidget(self.genetic_patience)
        sampling.addSpacing(8)
        sampling.addWidget(self.restart_enabled)
        sampling.addWidget(self.restart_patience)
        self.reference = QCheckBox('保护原版高侧 · 19c14eaf')
        self.reference.setToolTip('原版 PNGF 分段最差 S21 上限。8.9–10 GHz 前为 −7.754467 dB，10–20 GHz 为 −21.626119 dB。未满足时先修复。')
        self.reference.setChecked(True)
        self.reference.setVisible(automatic and self._is_lc())
        sampling.insertWidget(4, self.reference)
        if automatic:
            self.method.addItem('自适应多目标', 'adaptive')
            self.method.setCurrentIndex(self.method.findData('adaptive'))
            self.genetic.setChecked(False)
            for widget in (self.method, method_label, self.regional, self.scoring, self.bounded,
                           self.genetic, self.genetic_patience, self.restart_enabled, self.restart_patience):
                widget.hide()
            self.protect.setText('保护起点的通带与带通高侧')
            self.protect.setToolTip('锁住每个通带最差 S11 和最低 S21，带通另锁高侧分段最高 S21。')
            self.target_button.setText('目标与约束')
            self.target_button.setToolTip('查看或设置设计目标和采样频率')
            sampling.insertWidget(0, QLabel('自适应多目标 · 在线学习 + NSGA-II + 精修'))
        v.addLayout(sampling)
        actions = QHBoxLayout()
        v.addLayout(actions)
        self.start = QPushButton('开始')
        self.pause = QPushButton('暂停')
        self.resume = QPushButton('继续')
        self.stop = QPushButton('停止并保存最优')
        self.discard_stop = QPushButton('停止且不保存')
        self.discard_stop.setToolTip('等待安全停止后删除本轮结果（初始/中间/最佳、曲线、CSV和日志）；保留历史运行、源版图、目标预设和PNGF表。')
        self.stop.setToolTip('等待安全边界后停止，保留已提交的历史最佳版图、S参数和CSV，将本轮标记为未完成。暂停后关闭窗口也适用。')
        self.start.clicked.connect(self._start)
        self.pause.clicked.connect(self._pause)
        self.resume.clicked.connect(self._resume)
        self.stop.clicked.connect(self._stop)
        self.discard_stop.clicked.connect(lambda: self._stop(discard=True))
        for button in (self.start, self.pause, self.resume, self.stop, self.discard_stop):
            actions.addWidget(button)
        self.state = QLabel()
        self.state.setWordWrap(True)
        self.state.setStyleSheet('color: #254969; padding-left: 8px; font-weight: 600')
        actions.addWidget(self.state, 1)
        self.counts = QLabel()
        self.counts.setWordWrap(True)
        self.counts.setToolTip('平均每版用时按总用时除以候选试算数计算，包含初始化、暂停等开销。'
                               '拒绝的试算也计入，未经试算的拓扑淘汰不计入。')
        self.counts.setStyleSheet('background: #e7eff8; color: #244660; padding: 5px 9px; border-radius: 4px')
        v.addWidget(self.counts)
        self.learning = None
        self.constraint_hint = QLabel()
        self.constraint_hint.setStyleSheet('color:#a04e00; font-weight:600')
        self.constraint_hint.setWordWrap(True)
        self.constraint_hint.hide()
        v.addWidget(self.constraint_hint)
        self.diagnostic = QPushButton()
        self.diagnostic.setStyleSheet('text-align:left; background:#e7f6f2; color:#15564a; padding:5px')
        self.diagnostic.clicked.connect(self._show_learning)
        self.heat = QCheckBox('区域热图')
        self.heat.setToolTip('当前版图上绿色为近期相对父代改善较多，紫红为退化或违反保护。无色表示样本少或收益接近零。')
        self.heat.toggled.connect(self._heat_overlay)
        diagnostics = QHBoxLayout()
        diagnostics.addWidget(self.diagnostic,1)
        diagnostics.addWidget(self.heat)
        v.addLayout(diagnostics)
        self.diagnostic.hide()
        self.heat.hide()

        body = QSplitter(Qt.Orientation.Horizontal)
        v.addWidget(body, 1)
        panels = QSplitter(Qt.Orientation.Vertical)
        body.addWidget(panels)
        self.metrics = QTableWidget(len(ROWS), 4)
        self.metrics.setHorizontalHeaderLabels(['上一版', '当前版', '最佳 / 所选', '差值'])
        self.metrics.setVerticalHeaderLabels([x[0] for x in ROWS])
        header = self.metrics.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(3, QHeaderView.ResizeMode.Fixed)
        header.resizeSection(3, 110)
        header.setMinimumSectionSize(88)
        self.metrics.horizontalHeaderItem(3).setToolTip('当前版减去上一版，绿色表示改善，红色表示退化。')
        self.metrics.setAlternatingRowColors(True)
        self.metrics.setTextElideMode(Qt.TextElideMode.ElideNone)
        self.metrics.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.metrics.verticalHeader().setDefaultSectionSize(23)
        for row, (_, key, _) in enumerate(ROWS):
            if isinstance(key, int):
                self.metrics.verticalHeader().setSectionResizeMode(row, QHeaderView.ResizeMode.ResizeToContents)
        # Reflow dB and GHz together when the splitter changes the column widths.
        header.sectionResized.connect(self.metrics.verticalHeader().resizeSections,
                                      Qt.ConnectionType.QueuedConnection)
        panels.addWidget(self.metrics)

        self.boards = [LayoutPlot(self.geometry, name, i == 3, clickable=True) for i, name in enumerate(
            ('潜力 / 探索版图', '当前接受版', '历史最佳 / 所选记录', '变化：当前相对上一版'))]
        for index, plot in enumerate(self.boards):
            plot.enlarge_requested.connect(lambda index=index: self._enlarge(index))

        plots = QWidget()
        pv = QVBoxLayout(plots)
        pv.setContentsMargins(0, 0, 4, 0)
        self.legend = CurveLegend()
        self.legend.compute_preview.clicked.connect(self._compute_preview)
        pv.addWidget(self.legend)
        self.curve = CurvePlot()
        pv.addWidget(self.curve, 1)
        panels.addWidget(plots)

        side = QWidget()
        sv = QVBoxLayout(side)
        sv.setContentsMargins(4, 0, 0, 0)
        board_header = QHBoxLayout()
        board_header.setContentsMargins(0, 0, 0, 0)
        board_header.addWidget(QLabel('像素版图 · 点击放大'))
        board_header.addStretch(1)
        cand_hint = QLabel('潜力视图')
        cand_hint.setStyleSheet('color: #465d75; font-size: 12px')
        board_header.addWidget(cand_hint)
        self.candidate_box = QComboBox()
        self.candidate_box.setMaximumWidth(240)
        self.candidate_box.addItem('自动跟随当前探索', 'follow')
        self.candidate_box.setToolTip('默认自动跟随后台正在调谐/筛选的潜力版图；也可下拉手动切换查看其他存活分支或多样性候选，不打断后台运行。')
        self.candidate_box.currentIndexChanged.connect(self._refresh_candidate_board)
        board_header.addWidget(self.candidate_box)
        sv.addLayout(board_header)
        pair = QSplitter(Qt.Orientation.Horizontal)
        pair.addWidget(self.boards[1])
        pair.addWidget(self.boards[0])
        pair.setSizes([285, 285])
        sv.addWidget(pair, 1)
        lower = QSplitter(Qt.Orientation.Horizontal)
        lower.setChildrenCollapsible(False)
        tabs = QTabWidget()
        for index, label in ((2, '历史最佳 / 所选'), (3, '像素变化')):
            tabs.addTab(self.boards[index], label)
        tabs.setToolTip('像素变化：绿 = 新增，红 = 移除')
        lower.addWidget(tabs)
        history_panel = QWidget()
        history_layout = QVBoxLayout(history_panel)
        history_layout.setContentsMargins(4, 0, 0, 0)
        history_layout.setSpacing(4)
        history_header = QHBoxLayout()
        history_title = QLabel('已接受历史')
        history_title.setToolTip('★ 表示历史最佳更新。点选记录可查看对应版图和曲线。')
        history_header.addWidget(history_title, 1)
        latest = QPushButton('回到最新最佳')
        latest.clicked.connect(self._latest)
        history_header.addWidget(latest)
        history_layout.addLayout(history_header)
        self.history = QTreeWidget()
        self.history.setHeaderLabels(['接受步', '试算', '总分'])
        self.history.setRootIsDecorated(False)
        self.history.setUniformRowHeights(True)
        self.history.header().setDefaultAlignment(Qt.AlignmentFlag.AlignCenter)
        self.history.header().setSectionsMovable(False)
        self.history.header().setStretchLastSection(False)
        self.history.header().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.history.header().setMinimumSectionSize(55)
        self.history.setAlternatingRowColors(True)
        self.history.currentItemChanged.connect(self._select)
        history_layout.addWidget(self.history, 1)
        lower.addWidget(history_panel)
        lower.setSizes([285, 285])
        sv.addWidget(lower, 1)
        body.addWidget(side)
        body.setSizes([810, 580])
        panels.setStretchFactor(1, 1)
        panels.setSizes([230, 480])
        self.start.setObjectName('start')
        root.setObjectName('workspace')
        root.setStyleSheet("""
            QWidget { font-size: 13px; }
            QWidget#workspace { background: #f5f8fc; }
            QLabel:enabled, QCheckBox:enabled { color: #263d57; }
            QLineEdit, QSpinBox, QComboBox { padding: 3px; min-height: 20px; }
            QPushButton { padding: 4px 10px; min-height: 18px; }
            QPushButton#start:enabled { background: #2169ad; color: white; border: 1px solid #1a588f;
                                         border-radius: 4px; font-weight: 600; padding: 4px 22px; }
            QPushButton#start:hover:enabled { background: #175995; }
            QTableWidget, QTreeWidget { color: #223c56; background: white; alternate-background-color: #f5f9fd;
                                        border: 1px solid #cedae6; gridline-color: #dde6ef; }
            QHeaderView::section { background: #eaf0f7; color: #244462; border: 0;
                                   border-bottom: 1px solid #d7e1ec; padding: 3px 5px; }
            QTreeWidget::item { padding: 3px 0; }
        """)
        for box in (self.seed, self.budget, self.restart_patience, self.genetic_patience):
            box.textChanged.connect(self._size_numbers)
        self._size_numbers()
        self.timer = QTimer(self)
        self.timer.setInterval(150)
        self.timer.timeout.connect(self._tick)
        self._state('idle')
        for signal in (self.method.currentIndexChanged, self.scoring.currentIndexChanged,
                       self.tune_lc.toggled, self.restart_enabled.toggled, self.genetic.toggled):
            signal.connect(self._sync_controls)
        self.start_mode.currentIndexChanged.connect(self._sync_controls)
        self.dbs_start.currentIndexChanged.connect(self._sync_controls)
        self.dbs_policy.currentIndexChanged.connect(self._sync_controls)
        if random_start:
            self.method.setCurrentIndex(self.method.findData('paper_ga_128'))
            self._refresh_choices()
            self.state.setText('点击开始生成随机起点' if self._method_key() in DBS_METHODS else '点击开始生成初始种群')
            self._display_ports(self.geometry)
            self._refresh()
        else:
            self._load_starting_grid(initial_grid, import_target=target is None)
        self._loading_start = False
        self.path.textChanged.connect(self._path_changed)
        self.method.currentIndexChanged.connect(self._continue_best)
        self.method.currentIndexChanged.connect(self._clear_computed_response)
        for signal in (self.allow_islands.toggled, self.forbid_diagonal.toggled,
                       self.connection.currentIndexChanged, self.path.textChanged):
            signal.connect(self._check_start_constraints)
        for signal in (self.method.currentIndexChanged, self.start_mode.currentIndexChanged, self.dbs_start.currentIndexChanged):
            signal.connect(self._start_mode_changed)
        self.genetic.toggled.connect(self._clear_computed_response)

    @property
    def shape(self):
        return self.geometry['rows_y'], self.geometry['columns_x']

    def _size_numbers(self):
        # On Windows the spin buttons may be side by side, consuming two button widths.
        for box, digits, minimum in ((self.seed, 2, 80), (self.budget, 4, 74),
                                     (self.restart_patience, 3, 68), (self.genetic_patience, 3, 68)):
            box.ensurePolished()
            option = QStyleOptionSpinBox()
            box.initStyleOption(option)
            field = box.style().subControlRect(QStyle.ComplexControl.CC_SpinBox, option,
                                               QStyle.SubControl.SC_SpinBoxEditField, box)
            font = box.lineEdit().fontMetrics()
            reserved = font.horizontalAdvance('8' * digits + box.suffix())
            width = max(reserved, font.horizontalAdvance(box.text()))
            box.setFixedWidth(max(minimum, box.width() - field.width() + width + 10))

    def _load_starting_grid(self, initial_grid, *, import_target):
        if initial_grid is None:
            if self.auto_models:
                for checkpoint in recent_best_checkpoints(self.plain_result_root, self.geometry):
                    self.path.setText(str(checkpoint))
                    if self._preview_initial(import_target=import_target):
                        self.state.setText(f'已载入上轮最优 · {self.structure.label} · 待开始')
                        return
                    print(self.state.text())
            if self.geometry.get('custom_grid'):
                from desktop.custom_size import starting_grid
                required = connection_requirement(self.target, self._path_choice())
                try:
                    self.path.setText(str(starting_grid(self.geometry, required is False)))
                except OSError as exc:
                    self._state('error', f'无法生成起点：{exc}')
                    return
            else:
                self.path.setText(str(baseline_directory(self.geometry)/'grid.json'))
        self._preview_initial(import_target=import_target)

    def _state(self, state, message=None):
        self.run_state = state
        names = dict(idle='待开始', initializing='正在载入全图 PNGF / 初始化',
                     running='运行中', pausing='等待安全暂停点', paused='已暂停',
                     stopping='正在停止', finished='已结束', error='出错')
        self.state.setText(message or names[state])
        self._sync_controls()

    def _inherit(self):
        return self._method_key() == 'paper_ga' and not self._is_lc() and self.start_mode.currentIndex() == 2

    def _dbs_template(self):
        if self._method_key() in DBS_METHODS and not self._is_lc():
            return self.dbs_start.currentData() if self.dbs_start.currentData() in TEMPLATES else ''
        return ''

    def _random_start(self):
        if self._method_key() in DBS_METHODS:
            return not self._is_lc() and self.dbs_start.currentIndex() > 0
        return self._method_key() == 'paper_ga' and not self._is_lc() and self.start_mode.currentIndex() == 0

    def _dbs_mode(self, mask=None):
        if self._dbs_template():
            mask = dbs_start_mask(self.geometry, self.model, self._dbs_template())
        elif self._random_start():
            mask = None
        elif mask is None:
            mask = self.preview_mask
            if mask is None and self.session.best is not None:
                mask = self.session.best.mask
            if mask is None:
                self.dbs_symmetry.setText('等待版图')
                self.dbs_symmetry.setToolTip('选择起点后自动判断翻转方式')
                return 'none'
        settings = self.model.settings if self.model is not None else None
        policy = self.dbs_policy.currentData()
        if policy == 'free':
            mode, reason = 'none', '从第一步起独立搜索，不绑定镜像像素。'
        else:
            mode, reason = automatic_symmetry(self.geometry, settings, mask)
        method = self._method_key()
        if policy == 'force' and mode != 'ud':
            label = '强制对称不可用'
        elif policy == 'force':
            label = '全程上下对称'
        else:
            two_stage = mode == 'ud' and releases_symmetry(method, policy)
            if two_stage:
                reason += ' 对称扫描收敛后沿用当前最优版和剩余预算，解除镜像。'
            fine = '单、双像素' if method == MULTISCALE else '单像素'
            label = '上下对称 → ' + fine if two_stage else (fine if mode == 'none' else SYMMETRIES[mode])
        if method == MULTISCALE:
            reason += ' 多起点、分块粗搜和精修共用安全上限。'
        if method in RESTART_METHODS:
            label += ' → 扰动重启'
            reason += (' 不限无改善重启次数。' if method == MULTISCALE and self.settings.dbs_unlimited
                       else f' 连续 {self.settings.dbs_restart_patience} 轮无改善停止。')
        self.dbs_symmetry.setText(label)
        self.dbs_symmetry.setToolTip(reason)
        return mode

    def _sync_controls(self, *_):
        state = self.run_state
        free = (state in ('idle', 'finished', 'error') and self.worker is None
                and self.preview_worker is None)
        local = not self.automatic and self.structure.local_search(self.tune_lc.isChecked())
        for i in range(self.method.count()):
            item = self.method.model().item(i)
            allowed = not local or self.method.itemData(i) in LOCAL_METHODS
            if self.method.itemData(i) == MULTISCALE:
                allowed = self.model is None
            if item.isEnabled() != allowed:
                item.setEnabled(allowed)
        if local and self.method.currentData() not in LOCAL_METHODS:
            self.method.setCurrentIndex(self.method.findData('tabu'))
        method = self._method_key()
        paper = method == 'paper_ga'
        for key in ('dual', 'tree'):
            self.dbs_start.model().item(self.dbs_start.findData(key)).setEnabled(method == MULTISCALE)
        self.dbs_start.setItemText(self.dbs_start.findData('empty'),
                                   '纯空白起点' if method == MULTISCALE else TEMPLATES['empty'])
        self.dbs_cap.setSpecialValueText('不限试算')
        self.method.setToolTip(self.method.currentData(Qt.ItemDataRole.ToolTipRole) or '')
        if method != MULTISCALE and self.dbs_start.currentData() in ('dual', 'tree'):
            with QSignalBlocker(self.dbs_start):
                self.dbs_start.setCurrentIndex(1)
        if method == MULTISCALE:
            self.scoring.setCurrentIndex(self.scoring.findData('all'))
        dbs = method in DBS_METHODS
        if dbs:
            self._dbs_mode()
        relay = not local and not dbs and method in LOCAL_METHODS
        restart = not self.automatic and not local and not paper and not dbs
        self.scoring.setVisible(not self.automatic and method != MULTISCALE)
        self.protect.setVisible(self.automatic or self.scoring.currentData() != 'all')
        self.bounded.setVisible(not self.automatic and not dbs and self.scoring.currentData() == 'lower_stop_s21')
        self.regional.setVisible(not self.automatic and not paper and not dbs)
        self.genetic.setVisible(relay)
        self.genetic_patience.setVisible(relay and self.genetic.isChecked())
        self.restart_enabled.setVisible(restart)
        self.restart_patience.setVisible(restart and self.restart_enabled.isChecked())
        for widget in (self.dbs_start, self.dbs_policy, self.dbs_cap, self.dbs_symmetry):
            widget.setVisible(dbs and (widget is not self.dbs_start or not self._is_lc()))
            widget.setEnabled(dbs and free)
        self.budget_label.setText('安全上限' if dbs else '试算预算')
        if local:
            self.genetic.setChecked(False)
            self.restart_enabled.setChecked(False)
        self.tune_lc.setEnabled(free and self._is_lc() and not dbs)
        self.tune_lc.setVisible(self._is_lc() and not dbs)
        self.lc_priority.setEnabled(free and self._is_lc() and self._can_protect and
                                    self.scoring.currentData() == 'all')
        self.open_run.setEnabled(free)
        self.result_button.setEnabled(free and state in ('finished', 'error') and
                                      self.run_directory is not None and self.run_directory.is_dir())
        self.scoring.setEnabled(free and method != MULTISCALE)
        for widget in (self.path, self.browse, self.method, self.seed, self.budget, self.target_button):
            widget.setEnabled(free)
        random_start = self._random_start()
        self.start_mode.setVisible(paper and not self._is_lc())
        self.start_mode.setEnabled(free)
        self.supplement.setEnabled(free)
        self.supplement.setVisible(self._inherit() and self.supplement_path is not None)
        self.path.setVisible(not random_start)
        self.browse.setVisible(not random_start)
        self.browse.setText('选择上轮最优' if self._inherit() else '选择版图')
        self.random_size.setVisible(random_start)
        can_switch_profile = free and not self.custom_table
        self.random_size.setEnabled(can_switch_profile)
        self.random_size.setToolTip('已指定专用缓存目录，尺寸已锁定' if self.custom_table else '切换随机起点的衬底、网格、像素边长和接地孔')
        for widget in (self.substrate_label, self.substrate_box, self.size_label, self.size_box, self.custom_size):
            widget.setEnabled(can_switch_profile)
        self.random_hint.setVisible(random_start)
        if random_start:
            low = self.settings.paper_initial_density
            high = self.settings.paper_density_max or low
            bv = len(bv_entries(self.model.settings)) if self.model is not None else 0
            detail = f'金属概率 {low:.2%}–{high:.2%}'
            if self.dbs_start.currentData() in ('dual', 'tree') and method == MULTISCALE:
                detail = self.dbs_start.currentText() + ' · 筛选同类起点'
            if self._dbs_template():
                arm = 1 if self._dbs_template() == 'empty' else (self.shape[1]-1)//2
                detail = f'每侧 {arm} 格 · 中间空 {self.shape[1]-2*arm} 格'
            self.random_hint.setText(f"{self.shape[0]}×{self.shape[1]} · {1000*self.geometry['pixel_size']:g} μm"
                                     f" · {bv} BV · {detail}")
            self.random_hint.setToolTip('预览包含固定 BV 接入支线。只规定初始形状，搜索时可继续修改。'
                                        if self._dbs_template() else '点击开始生成随机起点，保留尺寸、馈点及 BV 位置。')
        auto_seed = method == MULTISCALE and self.settings.dbs_auto_seed
        self.seed.setVisible(not auto_seed)
        self.seed_label.setVisible(not auto_seed)
        if auto_seed:
            self.seed.setEnabled(False)
            self.seed.setToolTip('每轮启动时自动更换并记录种子。在目标与算法参数中取消自动种子可手动指定。')
        else:
            self.seed.setToolTip('指定可复现的随机种子')
        self.budget_label.setVisible(not paper)
        self.budget.setVisible(not paper and not dbs)
        self.budget.setEnabled(free and not paper and not dbs)
        self.paper_limit.setVisible(paper)
        if paper:
            preset = self.method.currentData() == 'paper_ga_128'
            generations = PAPER_PRESET['paper_generations'] if preset else self.settings.paper_generations
            self.paper_limit.setText(f'计划 {generations} 代 · 试算不限')
        self.allow_islands.setEnabled(free)
        self.forbid_diagonal.setEnabled(free)
        self.connection.setEnabled(free and not self.structure.connected_only)
        self.regional.setEnabled(free and not paper and not dbs)
        self.genetic.setEnabled(free and relay)
        self.restart_enabled.setEnabled(free and restart)
        self.restart_patience.setEnabled(self.restart_enabled.isEnabled() and self.restart_enabled.isChecked())
        self.genetic_patience.setEnabled(relay and self.genetic.isChecked() and
            (free or state in ('initializing', 'running', 'paused', 'pausing')))
        self.connection_label.setEnabled(self.connection.isEnabled())
        self.protect.setEnabled(free and (self.automatic or self.scoring.currentData() != 'all'))
        self.reference.setEnabled(free)
        self.bounded.setEnabled(free and not dbs and self.scoring.currentData() == 'lower_stop_s21')
        self.legend.compute_preview.setEnabled(free)
        self.pause.setEnabled(self.worker is not None and state in ('initializing', 'running'))
        self.resume.setEnabled(self.worker is not None and state in ('pausing', 'paused'))
        self.stop.setEnabled(self.worker is not None and state not in ('stopping', 'finished', 'error'))
        self.discard_stop.setEnabled(self.stop.isEnabled())
        self.result_button.setVisible(self.result_button.isEnabled() or not dbs)
        self.start.setVisible(self.worker is None)
        for button in (self.pause, self.resume, self.stop, self.discard_stop):
            button.setVisible(button.isEnabled())
        self._check_start_constraints()

    def _continue_best(self, *_):
        if self.run_state != 'finished' or self.worker is not None or self._carry_best is None:
            return
        best = self._carry_best
        if not best.is_file():
            return
        self._carry_best = None
        with QSignalBlocker(self.dbs_start), QSignalBlocker(self.start_mode):
            self.dbs_start.setCurrentIndex(0)
            self.start_mode.setCurrentIndex(1)
        self._set_initial_grid(best, import_target=False)
        if self._preview_path:
            self.location.setText('已切换至上轮最优版图，保留目标及几何约束')

    def _check_start_constraints(self, *_):
        free = (self.run_state in ('idle', 'finished', 'error') and self.worker is None
                and self.preview_worker is None)
        message = ''
        if free:
            try:
                if self._method_key() == MULTISCALE and self.model is not None:
                    raise ValueError('自适应多尺度 DBS 仅支持普通平面像素，请切换算法或版图。')
                mask = None
                if self._dbs_template():
                    mask = dbs_start_mask(self.geometry, self.model, self._dbs_template())
                elif not self._random_start() and self._preview_path == self.path.text().strip():
                    mask = self.preview_mask if self.preview_mask is not None else (
                        self.session.best.mask if self.session.best else None)
                if mask is not None or self._random_start():
                    cfg = self._control_config(mask)
                    if mask is not None:
                        validate_start(self.geometry, self.model, cfg, mask)
            except (ValueError, TypeError, KeyError, OSError) as exc:
                message = str(exc)
        self.constraint_hint.setText(message)
        self.constraint_hint.setVisible(bool(message))
        self.start.setEnabled(free and not message)

    def _open_result(self):
        if not self.result_button.isEnabled() or self.run_directory is None:
            return
        directory = self.run_directory
        if not directory.is_dir():
            self.result_button.setEnabled(False)
            self.location.setText('本轮结果文件夹已移动或删除。')
        elif not QDesktopServices.openUrl(QUrl.fromLocalFile(str(directory.resolve()))):
            self.location.setText('系统未能打开本轮结果文件夹。')

    def _counts(self, event):
        self.evaluations = event.get('evaluations', 0)
        shown = []
        for label, key in (('接受步数', 'accepted_moves'), ('候选试算', 'evaluations'),
                           ('历史最佳更新', 'best_updates'), ('拓扑淘汰', 'topology_rejections'),
                           ('回退轮数', 'restart_count')):
            shown.append(f'{label}&nbsp;<b>{event.get(key, 0)}</b>')
        for label, snap in (('当前总分', self.session.current), ('历史最佳总分', self.session.best)):
            value = f'{snap.metrics["total"]:.5g}' if snap is not None else '—'
            shown.append(f'{label}&nbsp;<b>{value}</b>')
        self._statistics = ' · '.join(shown)
        details = []
        if self.session.current and 'bottleneck' in self.session.current.metrics:
            m = self.session.current.metrics
            key = m['bottleneck'].removeprefix('reference_')
            names = dict(high_edge='高侧带边', high_far='高侧远端', low_rebound='低频回翘',
                         low_edge='低侧带边', notch4='4 GHz', stop_s21='全阻带最高 S21')
            name = names.get(key, key.replace('pass', '通带').replace('_loss', ' 插损')
                             .replace('_s11', ' S11').replace('stop', '阻带'))
            if self.learning and m['stage'] != 2:
                name = self.learning['issue']
            details.append(('采样达标', '设计未达标', '保护未满足')[m['stage']]+' · 当前重点 '+name)
        if (self.session.current is not None and 'four_corner_lc' in self.model_features
                and 'lc_elements' in self.session.current.metrics):
            from geometry.corner_bank import describe
            details.append(describe(self.session.current.metrics['lc_elements']))
            windows = self.session.current.metrics.get('corner_windows')
            if windows:
                from optimization.corner_moves import WINDOWS
                peaks = '　'.join(f"{WINDOWS[key][0]}&nbsp;{w['peak_db']:.2f}" for key, w in windows.items())
                details.append(f'S21 峰值 (dB)  {peaks}')
        elif self.session.current is not None and 'lc_elements' in self.session.current.metrics:
            from geometry.tunable_lc import FINGERS, ARMS
            selected = self.session.current.metrics['lc_elements']
            for label, offset in (('左',0), ('右',69)):
                teeth = 51-sum(i+offset in selected for i in FINGERS)
                slim = sum(i+offset in selected for i in ARMS)
                details.append(f'{label}支路 {teeth} 齿 · {slim} 段收窄')
        if self.session.current is not None and 'objective_stage' in self.session.current.metrics:
            metrics = self.session.current.metrics
            details.append('低频优先' if metrics['objective_stage'] == 'lowband' else '全频段（守住低频）')
            details.append(f'低频罚分 {metrics["lowband_cost"]:.4g}')
        if self.session.current is not None and self.session.current.metrics.get('exploration_only'):
            details.append('当前为有限退让探索版，正式最佳仍受严格保护')
        self._details = ('<br><span style="font-size:12px">' + ' &nbsp; | &nbsp; '.join(details)
                         + '</span>') if details else ''
        self._tick()

    def _browse(self):
        path, _ = QFileDialog.getOpenFileName(self, '选择版图', str(self.result_root),
                                              '版图或检查点 (*.json *.npz)')
        if path:
            chosen = Path(path)
            if self._inherit() and chosen.name == 'paper_population.npz':
                chosen = best_checkpoint(chosen.parent.parent)
            self._set_initial_grid(chosen)

    def _set_initial_grid(self, path, *, import_target=True):
        if self.worker is not None or self.preview_worker is not None:
            return
        self.path.setText(str(path))
        self._preview_path = None
        self._preview_initial(import_target=import_target)

    def _path_choice(self):
        return self.connection.currentData() if hasattr(self, 'connection') else self.settings.dc_path_policy

    def _source_details(self):
        if not self._random_start() and self.preview_response is not None:
            response = self.preview_response
            details = f'{response.source} · {len(response.frequencies)} 个采样点'
            if response.saved_path is not None:
                details += f'\n{response.saved_path}'
            return details
        details = SOURCE if self.model is None else self.model.source
        if 'four_corner_lc' in self.model_features:
            details += '\n左上 3.9–4.1、右上 5–6、左下 11–12、右下 16–17 GHz。曲线为整图 47 点采样。'
        elif self._is_lc():
            details += '\n双支路使用 32 个频点，两角谐振器可选联合调整。'
        return details

    def _is_lc(self):
        return self.structure.resonators

    def _layout_defaults(self, previous):
        if self.automatic and previous.resonators != self._is_lc():
            self.protect.setChecked(self._is_lc())
        # Preserve the ordinary search choices across a switch to a constrained model.
        if self._is_lc() and not previous.resonators:
            self._plain_controls = (self.method.currentData(), self.genetic.isChecked(),
                                    self.restart_enabled.isChecked(), self._path_choice(),
                                    self.scoring.currentData(), self.settings.genetic_external_seeds)
        if self._is_lc():
            self.settings = replace(self.settings, genetic_external_seeds=False)
            self.scoring.setCurrentIndex(self.scoring.findData('all'))
            self.connection.setCurrentIndex(self.connection.findData('connected'))
            self.tune_lc.setChecked(True)
            self.lc_priority.setChecked(True)
        else:
            self.tune_lc.setChecked(False)
            if self._plain_controls is not None:
                method, genetic, restart, policy, scoring, external = self._plain_controls
                self._plain_controls = None
                self.method.setCurrentIndex(self.method.findData(method))
                self.genetic.setChecked(genetic)
                self.restart_enabled.setChecked(restart)
                self.connection.setCurrentIndex(self.connection.findData(policy))
                self.scoring.setCurrentIndex(self.scoring.findData(scoring))
                self.settings = replace(self.settings, genetic_external_seeds=external)

    def _adopt_model(self,model):
        self.model=model
        self.structure = structure_for(model.settings if model is not None else None)
        self.model_features=() if model is None else model.features
        self.table_path=self.plain_table_path if model is None else model.table_directory(self.geometry)
        lc = self._is_lc()
        self.lc_priority.setVisible(lc)
        self.tune_lc.setVisible(lc)
        corner = 'four_corner_lc' in self.model_features
        self.lc_priority.setText('四窗口评分与通带保护' if corner else '保 4 GHz ≤ −20 dB · 通带优先')
        self.lc_priority.setToolTip('综合模式下，分别考核 3.9–4.1、5–6、11–12 和 16–17 GHz。守住起点通带最差 S11、S21 和 12、12.5 GHz 的抑制，已达标项守指标线。4 GHz 须 ≤ −20 dB。'
                                    if corner else '综合评分时保护 4 GHz ≤ −20 dB，优先优化通带。')
        self.tune_lc.setText('联合优化四角与主体' if corner else '联合优化叉指和螺旋')
        self.tune_lc.setToolTip('左上调 4、右上调 5–6、左下调 11–12、右下调 16–17 GHz。上方可调齿，下方可调绕线、接入点和叉指。取消后固定四角，仅调整主体。'
                                if corner else '左右支路独立调齿，螺旋局部线宽 36 或 18 μm。与像素交替试算。')
        if self.automatic:
            self.reference.setVisible(lc)
            self.lc_priority.setText('保护 4 GHz ≤ −20 dB')
            self.lc_priority.setToolTip('要求 4 GHz 的 S21 不超过 −20 dB。')
        self.result_root = Path(str(self.plain_result_root) + self.structure.suffix)
        self.preset_root = PRESET_ROOT
        sub_name = (self.geometry.get('substrate') or {}).get('material')
        sub_tag = f' · {sub_name}' if sub_name and sub_name != 'SiC' else ''
        self.window_label = (f'{TITLE}{sub_tag} · {self.geometry["rows_y"]}×{self.geometry["columns_x"]}'
                             f' · {self.structure.label}')
        if model is not None:
            self.window_label += f' · BV={len(bv_entries(model.settings))}'

    def _sync_profile_selectors(self):
        current_sub = (self.geometry.get('substrate') or {}).get('material') or 'SiC'
        substrates = list(active_substrates(load_geometry))
        if current_sub not in substrates:
            substrates.append(current_sub)
        with QSignalBlocker(self.substrate_box):
            self.substrate_box.clear()
            for name in substrates:
                self.substrate_box.addItem(name, name)
            self.substrate_box.setCurrentIndex(max(0, self.substrate_box.findData(current_sub)))
        profiles = list(active_geometries(load_geometry, substrate=current_sub))
        if self.geometry not in profiles:
            profiles.append(self.geometry)
        with QSignalBlocker(self.size_box):
            self.size_box.clear()
            for index, g in enumerate(profiles):
                self.size_box.addItem(f"{g['rows_y']}×{g['columns_x']} · {g['pixel_size']*1000:g} μm", g)
                if g == self.geometry:
                    self.size_box.setCurrentIndex(index)

    def _header_substrate_changed(self):
        substrate = self.substrate_box.currentData()
        candidates = active_geometries(load_geometry, substrate=substrate)
        if not candidates:
            return
        key = (self.geometry['rows_y'], self.geometry['columns_x'], self.geometry['pixel_size'])
        chosen = next((g for g in candidates if (g['rows_y'], g['columns_x'], g['pixel_size']) == key), candidates[0])
        self._switch_geometry(chosen, None)

    def _header_size_changed(self):
        chosen = self.size_box.currentData()
        if chosen is not None:
            self._switch_geometry(chosen, None)

    def _switch_geometry(self, geometry, model=None):
        if geometry == self.geometry and model == self.model:
            self._sync_profile_selectors()
            return
        self.geometry = geometry
        self.auto_models = True
        self.plain_table_path = table_directory(geometry)
        if not self.custom_output:
            self.plain_result_root = results_directory(geometry)
        self._adopt_model(model)
        self._sync_profile_selectors()
        self.session = Session()
        self.preview_mask = self.preview_response = self.initial_connected = None
        self.selected = self.run_directory = self._preview_path = None
        self.started = self.final_elapsed = None
        self.history.clear()
        self._reset_candidates()
        self.path.clear()
        self.location.clear()
        self._display_ports(geometry)
        self._counts({})
        self._state('idle')
        if not self._random_start():
            self._load_starting_grid(None, import_target=False)
        self._start_mode_changed()

    def _choose_custom_size(self):
        from desktop.custom_size import CustomSizeDialog
        dialog = CustomSizeDialog(self.geometry, self)
        if dialog.exec():
            if self._inherit():
                self.start_mode.setCurrentIndex(1)
            self._switch_geometry(dialog.profile)
            if not (self.table_path/'manifest.json').is_file() and self.run_state == 'idle':
                self.state.setText('待开始 · 首次运行将自动建表并校验 PNGF')

    def _choose_random_size(self):
        from desktop.random_start import RandomStartDialog
        dialog = RandomStartDialog(None, self, geometry=self.geometry, model=self.model)
        if not dialog.exec():
            return
        self._switch_geometry(dialog.size_choice.currentData(), dialog.bv.currentData())

    def _start_mode_changed(self):
        if (self.geometry.get('custom_grid') and not self._random_start() and not self.path.text()
                and self.worker is None and self.preview_worker is None and self.run_state == 'idle'):
            self._load_starting_grid(None, import_target=False)
        self._refresh_choices()
        if self.run_state == 'idle':
            if self._random_start():
                self.setWindowTitle(self.window_label + ' · ' + (self.dbs_start.currentText() if self._method_key() in DBS_METHODS else '全随机'))
                self.state.setText('起点预览 · 两端断开' if self._dbs_template() else
                                   '点击开始生成随机起点' if self._method_key() in DBS_METHODS else '点击开始生成初始种群')
            else:
                self.setWindowTitle(self.window_label)
                self.state.setText('待开始' if self.path.text().strip() else '请选择版图')
                self._show_inheritance_source()
        self._refresh()

    def _show_inheritance_source(self):
        self.supplement_path = None
        self.supplement.hide()
        if self._inherit() and self.path.text().strip():
            try:
                origin = population_file(Path(self.path.text().strip()))
            except (OSError, ValueError) as exc:
                self.state.setText(str(exc))
            else:
                if origin.name == 'accepted.jsonl':
                    self.supplement_path = parent_population(origin)
                    if self.supplement_path:
                        self.supplement.setToolTip(str(self.supplement_path))
                        self.supplement.show()
                    self.state.setText('继承已接受历史 · 缺额自动补齐')

    def _refresh_choices(self):
        index = self.scoring.findData('lower_stop_s21')
        self.scoring.model().item(index).setEnabled(self.target.kind == 'bandpass')
        if self.target.kind != 'bandpass' and self.scoring.currentData() == 'lower_stop_s21':
            self.scoring.setCurrentIndex(self.scoring.findData('all'))
            self.bounded.setChecked(False)
        set_path_choices(self.connection, self.target.kind, None if self._random_start() else self.initial_connected, self.structure)

    def _preview_initial(self, *, import_target=True):
        if self.worker is not None or self.preview_worker is not None:
            return False
        path = self.path.text().strip()
        if path == self._preview_path:
            return True
        try:
            selected_model=resolve_model(Path(path),self.geometry) if self.auto_models else self.model
            selected_features=() if selected_model is None else selected_model.features
            mask = load_mask(Path(path), self.shape, self.geometry, supported_model_features=selected_features)
            topology = (selected_model.topology(self.geometry) if selected_model is not None
                        else PixelTopology.from_layout(build_layout(self.geometry), None))
            connected = topology.inspect(mask).connected
            structure = structure_for(selected_model.settings if selected_model is not None else None)
            origin = read_initial_target(Path(path)) if import_target else None
            message = ''
            target = origin.target if origin is not None else None
            if structure.resonators:
                from simulation.branch_trial_41x40 import TARGET
                if target is not None and target != TARGET:
                    raise ValueError(f'{structure.label}的来源目标与固定带通缓存不一致')
                if self.target != TARGET or target is not None:
                    target = TARGET
            if target is not None:
                frequencies, reset = align_frequencies(','.join(map(str, self.frequency_plan)), target)
                special = target == FilterTarget()
                settings = replace(self.settings, target=target,
                                   scoring_mode='all' if target.kind != 'bandpass' and
                                   self.settings.scoring_mode == 'lower_stop_s21' else self.settings.scoring_mode,
                                   bounded_exploration=self.settings.bounded_exploration and target.kind == 'bandpass',
                                   matching_focus=self.settings.matching_focus if special else False)
                disabled = not special and self.settings.matching_focus
                self.settings, self.target = settings, target
                self.ghz = frequencies
                self._set_frequencies(frequencies)
                message = '已自动导入设计目标' if origin and origin.target else '已匹配结构固定目标'
                if disabled:
                    message += '；已关闭不适用于该目标的低通专项模式'
                if reset:
                    message += '；原采样无效，已使用建议采样并补齐边界'
            elif origin is not None and origin.is_result:
                message = '来源未记录明确目标，保留当前目标，请检查'
        except (OSError, BadZipFile, EOFError, ValueError, KeyError, TypeError) as exc:
            self._preview_path = None
            self._update_learning(None)
            self.run_directory = None
            self.preview_mask = self.preview_response = self.selected = None
            self.session = Session()
            self.history.clear()
            self.started = self.final_elapsed = None
            self._counts({})
            self._refresh()
            self.location.clear()
            self._state('error', f'无法预览所选版图：{exc}')
            return False
        self.initial_connected = connected
        self._can_protect = True
        if self.auto_models:
            previous = self.structure
            self._adopt_model(selected_model)
            if import_target or self.structure != previous:
                self._layout_defaults(previous)
        # On first load only. Later choices belong to the user, not the source run.
        if self._loading_start and origin and origin.is_result and not structure.resonators:
            inherited = False
            for box, value in ((self.allow_islands, origin.allow_islands),
                               (self.forbid_diagonal, origin.forbid_diagonal)):
                if value is not None:
                    box.setChecked(value)
                    inherited = True
            if origin.dc_path_policy is not None:
                self.connection.setCurrentIndex(self.connection.findData(origin.dc_path_policy))
                inherited = True
            if inherited:
                message += ' · 已沿用来源版图的几何约束'
        previous_policy = self._path_choice()
        self._refresh_choices()
        if self._path_choice() != previous_policy:
            message = f'已按起点匹配「{self.connection.currentText()}」'
        self.session = Session()
        self.selected = None
        self.preview_response = None
        self.history.clear()
        self.run_directory = None
        self.preview_mask = mask
        self.legend.compute_preview.setToolTip('未找到配套曲线。按本轮频点计算当前选中的版图，不启动优化。')
        try:
            self.preview_response = read_initial_response(Path(path), mask, self.geometry, self.model)
        except (OSError, BadZipFile, ValueError, KeyError, TypeError) as exc:
            message = f'无法使用随版图保存的曲线，可重新计算。{exc}'
            self.legend.compute_preview.setToolTip(message)
        if self.preview_response is not None:
            self._check_protection(self.preview_response)
        self._preview_path = path
        self.started = self.final_elapsed = None
        self._display_ports(self.geometry)
        self.setWindowTitle(self.window_label + ' · 初始版图预览')
        self.location.setText(message if self._can_protect else '起点 4 GHz S21 高于 −20 dB，已关闭保护。')
        self._counts({})
        self._refresh()
        self._state('idle', f'已识别{self.structure.label} · 待开始')
        self._show_inheritance_source()
        return True

    def _search_frequencies(self):
        if 'four_corner_lc' in self.model_features:
            from simulation.corner_bank import FREQ
            return tuple(FREQ)
        if self._is_lc():
            from simulation.hybrid_pngf import plan
            return plan()
        frequencies = parse_frequencies(','.join(map(str, self.frequency_plan)), self.target)
        method = self._method_key()
        if (self.genetic.isChecked() and method not in ('paper_ga', *DBS_METHODS)) or method in ('genetic', 'nsga2', 'map_elites'):
            frequencies = tuple(sorted(set((*frequencies, *self.target.probes[0]))))
        return frequencies

    def _path_changed(self):
        self._carry_best = None
        if self.path.text().strip() != self._preview_path:
            self._preview_path = None
            self.legend.compute_preview.hide()
            if self.preview_response is not None:
                self.preview_response = None
                self._refresh()

    def _clear_computed_response(self):
        # Saved curves use their own frequencies, independent of the next search.
        if self.preview_response is not None and self.preview_response.saved_path is None:
            self.preview_response = None
            self._refresh()

    def _compute_preview(self):
        if (self.worker is not None or self.preview_worker is not None or self.session.history
                or self.preview_response is not None or self.preview_mask is None
                or self.path.text().strip() != self._preview_path):
            return
        try:
            frequencies = self._search_frequencies()
        except (OSError, ValueError, KeyError, TypeError) as exc:
            self._preview_response_error(str(exc))
            return
        worker = self.preview_worker = InitialResponseWorker(
            self.preview_mask, frequencies, self.geometry, self.table_path, self.model, self)
        worker.prepare_pngf = (self.geometry.get('custom_grid') and not self.custom_table
                               and self.model is None and not (self.table_path/'manifest.json').is_file())
        worker.ready.connect(self._preview_response_ready)
        worker.error.connect(self._preview_response_error)
        worker.finished.connect(self._preview_response_finished)
        self.legend.compute_preview.setText('正在建表并校验…' if worker.prepare_pngf else '正在计算 S 参数…')
        self._sync_controls()
        worker.start()

    def _check_protection(self, response):
        if self._is_lc() and 4. in response.frequencies:
            i = response.frequencies.index(4.)
            s21 = abs(response.snapshot.scattering[i, 1, 0])
            self._can_protect = s21 <= 10**((-20.+1e-8)/20)
            if not self._can_protect:
                self.lc_priority.setChecked(False)
                self.lc_priority.setToolTip('当前起点在 4 GHz 未达到 −20 dB，不能启用保护。')

    def _preview_response_ready(self, response):
        self.preview_response = response
        self._check_protection(response)
        self._refresh()

    def _preview_response_error(self, message):
        if not self.closing:
            QMessageBox.warning(self, '无法计算所选版图 S 参数', message)

    def _preview_response_finished(self):
        thread, self.preview_worker = self.preview_worker, None
        thread.deleteLater()
        self.legend.compute_preview.setText('计算所选版图 S 参数')
        self._sync_controls()
        if self.closing:
            self.close()

    def _set_frequencies(self, selected):
        selected = tuple(selected)
        if selected != self.frequency_plan:
            self.frequency_plan = selected
            self._clear_computed_response()

    def _method_key(self):
        key = self.method.currentData()
        return 'paper_ga' if key == 'paper_ga_128' else key

    def _control_config(self, mask=None):
        geometry_rules = dict(allow_islands=self.allow_islands.isChecked(),
                              forbid_diagonal=self.forbid_diagonal.isChecked())
        if self.automatic:
            lc = self._is_lc()
            return replace(self.settings, enhancement='adaptive', seed=self.seed.value(), **geometry_rules,
                           dbs_template='', dbs_random_start=False, dbs_dual_growth=False,
                           dbs_tree_growth=False, dbs_symmetry='none',
                           dbs_symmetry_policy='free', paper_inherit=False, paper_random_start=False,
                           evaluation_budget=self.budget.value(), dc_path_policy=self._path_choice(),
                           scoring_mode='all', bounded_exploration=False, genetic_selection='nsga2',
                           genetic_population=12, regional_groups=True, hybrid_refinement=True,
                           tune_lc=lc and self.tune_lc.isChecked(),
                           lc_pass_priority=lc and self._can_protect and self.lc_priority.isChecked(),
                           protect_other_metrics=self.protect.isChecked(),
                           reference_high_db=(-7.754467, -21.626119) if lc and self.reference.isChecked() else ())
        scoring = self.scoring.currentData()
        method = self._method_key()
        preset = PAPER_PRESET if self.method.currentData() == 'paper_ga_128' else {}
        growth = self.dbs_start.currentData() if method == MULTISCALE and not self._is_lc() else None
        if self._random_start():
            preset = dict(preset, genetic_external_seeds=False)
        return replace(self.settings, **preset, **geometry_rules, paper_inherit=self._inherit(),
                       matching_focus=method != MULTISCALE and self.settings.matching_focus,
                       paper_random_start=method == 'paper_ga' and self._random_start(),
                       dbs_template=self._dbs_template(),
                       dbs_dual_growth=growth in ('dual', 'tree'), dbs_tree_growth=growth == 'tree',
                       dbs_random_start=method in DBS_METHODS and self._random_start() and not self._dbs_template(),
                       dbs_symmetry_policy=self.dbs_policy.currentData() if method in DBS_METHODS else 'free',
                       dbs_symmetry=self._dbs_mode(mask) if method in DBS_METHODS else 'none',
                       restart_enabled=self.restart_enabled.isChecked(),
                       genetic_patience=self.genetic_patience.value(), restart_patience=self.restart_patience.value(),
                       enhancement=method, seed=self.seed.value(),
                       evaluation_budget=(self.dbs_cap.value() or None) if method in DBS_METHODS else self.budget.value(),
                       regional_groups=self.regional.isChecked(),
                       genetic_on_stall=method in LOCAL_METHODS and self.genetic.isChecked(),
                       scoring_mode=scoring, dc_path_policy=self._path_choice(),
                       tune_lc=self._is_lc() and self.tune_lc.isChecked(),
                       lc_pass_priority=method != MULTISCALE and self._is_lc() and self._can_protect and
                                        scoring == 'all' and self.lc_priority.isChecked(),
                       protect_other_metrics=scoring != 'all' and self.protect.isChecked(),
                       bounded_exploration=scoring == 'lower_stop_s21' and self.bounded.isChecked())

    def _edit_target(self):
        if not self.target_button.isEnabled():
            return
        try:
            current = self._control_config()
        except ValueError as exc:
            self._state('error', f'无法配置：{exc}')
            return
        lc = self._is_lc()
        dialog = TargetEditor(current, self, frequencies=self._search_frequencies() if lc else self.frequency_plan,
                              preset_root=self.preset_root, structure=self.structure,
                              connected=None if self._random_start() else self.initial_connected)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            try:
                settings = dialog.config(current)
                frequencies = dialog.frequencies()
                if lc:
                    self.model.validate_config(settings)
                    if frequencies != self._search_frequencies():
                        raise ValueError('本轮谐振器实验使用固定采样，请重新打开参数窗口')
                save_preset(settings.target, self.preset_root)
            except (OSError, ValueError, TypeError) as exc:
                QMessageBox.warning(self, '无法应用并保存配置', str(exc))
                return
            keep_preset = (self.method.currentData() == 'paper_ga_128' and
                           all(getattr(settings, k) == v for k, v in PAPER_PRESET.items()))
            if keep_preset:
                # Target-only edits must not replace the user's custom GA settings.
                settings = replace(settings, **{k: getattr(self.settings, k) for k in PAPER_PRESET})
            self.settings = settings
            if not keep_preset:
                self.method.setCurrentIndex(self.method.findData(settings.enhancement))
            self.seed.setValue(settings.seed)
            if settings.enhancement not in DBS_METHODS and settings.evaluation_budget is not None:
                self.budget.setValue(settings.evaluation_budget)
            self.regional.setChecked(settings.regional_groups)
            self.genetic.setChecked(settings.genetic_on_stall)
            self.scoring.setCurrentIndex(self.scoring.findData(settings.scoring_mode))
            self.protect.setChecked(settings.protect_other_metrics)
            self.bounded.setChecked(settings.bounded_exploration)
            self.connection.setCurrentIndex(self.connection.findData(settings.dc_path_policy))
            self.restart_enabled.setChecked(self.settings.restart_enabled)
            self.restart_patience.setValue(self.settings.restart_patience)
            self.genetic_patience.setValue(settings.genetic_patience)
            self.target = self.settings.target
            self._refresh_choices()
            self._set_frequencies(frequencies)
            previous_result = self.run_directory if self.run_state == 'finished' else None
            if self._random_start() or not self.path.text().strip():
                self._sync_controls()
                self._refresh()
            else:
                path = Path(self.path.text().strip())
                if (self.geometry.get('custom_grid') and path.parent.parent == baseline_directory(self.geometry)
                        and path.name == 'grid.json'):
                    from desktop.custom_size import starting_grid
                    required = connection_requirement(self.target, self._path_choice())
                    try:
                        path = starting_grid(self.geometry, required is False)
                    except OSError as exc:
                        self._state('error', f'无法生成起点：{exc}')
                        return
                self._set_initial_grid(path, import_target=False)
            if previous_result is not None and self.run_state == 'idle':
                self.run_directory = previous_result
                self._state('finished', '已结束 · 下次开始使用新设置')
            self.location.setText('已保存设计目标，算法设置仅用于本次配置。')

    def _browse_run(self):
        path = QFileDialog.getExistingDirectory(self, '选择已完成的运行目录',
                                                 str(archive_root(self.result_root)))
        if path:
            try:
                self.open_finished_run(Path(path))
            except (OSError, ValueError, KeyError, TypeError) as exc:
                QMessageBox.warning(self, '无法查看运行', str(exc))

    def open_finished_run(self, directory):
        directory = resolve_path(directory)
        if self.worker is not None or self.preview_worker is not None:
            raise ValueError('请先结束正在运行的优化')
        self._carry_best = None
        stored = json.loads((directory/'manifest.json').read_text(encoding='utf-8'))
        if (self.auto_models and not self.custom_table
                and stored.get('geometry') in active_geometries(load_geometry)
                and stored['geometry'] != self.geometry):
            self.geometry = stored['geometry']
            self.plain_table_path = table_directory(self.geometry)
            if not self.custom_output:
                self.plain_result_root = results_directory(self.geometry)
            self._display_ports(self.geometry)
            self._sync_profile_selectors()
        if self.auto_models:
            selected_model=model_from_metadata(stored,self.geometry)
        elif stored.get('model_settings') != (None if self.model is None else self.model.settings):
            raise ValueError('该运行的物理模型/BV设置与当前入口不一致，请使用对应入口回看')
        manifest, summary, self.ghz, self.session = read_finished_run(directory, self.shape, self.geometry)
        self.preview_response = None
        self.preview_mask = None
        if self.auto_models:
            self._adopt_model(selected_model)
        saved_config = dict(manifest['config'])
        if saved_config.get('enhancement') == MULTISCALE:
            saved_config.setdefault('dbs_active', False)
            saved_config.setdefault('dbs_structural', False)
        self.settings = SearchConfig(**saved_config)
        self.allow_islands.setChecked(self.settings.allow_islands)
        self.forbid_diagonal.setChecked(self.settings.forbid_diagonal)
        self.settings = replace(self.settings, genetic_patience=(
            summary.get('effective_genetic_patience') or self.settings.genetic_patience))
        self.target = self.settings.target
        self._can_protect = True
        self.tune_lc.setChecked(self.settings.tune_lc)
        self.start_mode.setCurrentIndex(2 if self.settings.paper_inherit else 0 if self.settings.paper_random_start else 1)
        method_index = self.method.findData('adaptive' if self.automatic else self.settings.enhancement)
        self.method.setCurrentIndex(method_index if method_index >= 0 else self.method.findData('none'))
        self.seed.setValue(self.settings.seed)
        self.dbs_policy.setCurrentIndex(self.dbs_policy.findData(self.settings.dbs_symmetry_policy))
        self.dbs_start.setCurrentIndex(self.dbs_start.findData('tree') if self.settings.dbs_tree_growth else
                                       self.dbs_start.findData('dual') if self.settings.dbs_dual_growth else
                                       self.dbs_start.findData(self.settings.dbs_template)
                                       if self.settings.dbs_template else int(self.settings.dbs_random_start))
        if self.settings.enhancement in DBS_METHODS:
            self.dbs_cap.setValue(self.settings.evaluation_budget or 0)
        elif self.settings.evaluation_budget is not None:
            self.budget.setValue(self.settings.evaluation_budget)
        self.scoring.setCurrentIndex(self.scoring.findData(self.settings.scoring_mode))
        self.lc_priority.setChecked(self.settings.lc_pass_priority)
        self.protect.setChecked(self.settings.protect_other_metrics)
        self.reference.setChecked(bool(self.settings.reference_high_db))
        self.bounded.setChecked(self.settings.bounded_exploration)
        self.connection.setCurrentIndex(self.connection.findData(self.settings.dc_path_policy))
        self.genetic.setChecked(self.settings.genetic_on_stall)
        self.regional.setChecked(self.settings.regional_groups)
        self.restart_enabled.setChecked(self.settings.restart_enabled)
        self.restart_patience.setValue(self.settings.restart_patience)
        self.genetic_patience.setValue(self.settings.genetic_patience)
        self.initial_connected = self.session.best.metrics.get('connected') if self.session.best else None
        self._refresh_choices()
        self._display_ports(manifest['geometry'])
        self._set_frequencies(self.ghz)
        self.run_directory = directory
        best = best_checkpoint(directory)
        self.path.setText(str(best if best.is_file() else manifest.get('initial_grid', '')))
        self._carry_best = best if best.is_file() else None
        self._preview_path = self.path.text().strip()
        self.selected = None
        self.history.clear()
        self._reset_candidates()
        archive_file = directory/'中间过程'/'diversity_archive.npz'
        if archive_file.is_file():
            try:
                with np.load(archive_file, allow_pickle=False) as arc:
                    arc_masks = arc['masks']
                    arc_metrics = json.loads(str(arc['metrics']))
                for idx, (arc_mask, arc_m) in enumerate(zip(arc_masks, arc_metrics), 1):
                    if arc_mask.shape == (manifest['geometry']['rows_y'], manifest['geometry']['columns_x']):
                        self._record_candidate(dict(
                            key=f'archive:{idx}', stage='多样性档案', index=idx,
                            action=f'候选{idx}', score=arc_m.get('total'), mask=arc_mask.astype(bool),
                        ), refresh=False)
            except (OSError, ValueError, KeyError, TypeError):
                pass
        for snap in self.session.history:
            self._add_history(snap)
        self.history.scrollToBottom()
        self._update_learning(summary.get('learning'))
        self.location.setText('历史运行回看')
        label = '未完成运行' if summary.get('incomplete') or summary['stop_reason'] == 'user_stop' else '已结束运行'
        self.setWindowTitle(f'{self.window_label} · {label}')
        self.started = None
        self.final_elapsed = summary.get('elapsed_seconds', 0.)
        self._counts(summary)
        self._refresh()
        self._state('finished', label + ' · ' + self._stop_description(summary))

    def _stop_description(self, summary):
        reason = summary['stop_reason']
        message = STOPS.get(reason, reason)
        method = self._method_key()
        if method in RESTART_METHODS and reason == 'converged':
            stale = summary.get('dbs_stale_restarts')
            if stale:
                message = f'连续 {stale} 轮扰动未刷新最佳，已收敛'
        if method in DBS_METHODS and 'feasible' in (summary.get('best') or {}):
            message += ' · 采样达标' if summary['best']['feasible'] else ' · 采样未达标'
        return message

    def _start(self):
        if self.worker is not None or self.preview_worker is not None:
            return
        random_start = self._random_start()
        if not random_start and self.path.text().strip() != self._preview_path and not self._preview_initial():
            return
        try:
            path = None if random_start else Path(self.path.text().strip())
            if self._inherit():
                population_file(path)
            preview_table = self.table_path
            if self.auto_models and not random_start:
                self._adopt_model(resolve_model(path,self.geometry))
            if self._method_key() == MULTISCALE and self.model is not None:
                raise ValueError('自适应多尺度 DBS 仅支持普通平面像素，请选择无 BV、无固定支路的版图。')
            if self.model is None and self.worker_factory is SearchWorker:
                files = ['manifest.json', *(name+'.npy' for name in TERMS)]
                missing = [name for name in files if not (self.table_path/name).is_file()]
                if missing and (self.custom_table or 'manifest.json' not in missing):
                    raise ValueError(f'当前尺寸的 PNGF 缓存不完整，请先建表。缺少 {self.table_path/missing[0]}')
            if self.model is not None and hasattr(self.model,'check_cache'):
                self.model.check_cache(self.geometry,self.table_path)
            mask = None
            if not random_start:
                mask = load_mask(path, self.shape, self.geometry, supported_model_features=self.model_features)
            frequencies = self._search_frequencies()
            cfg = self._control_config(mask)
            if cfg.enhancement in DBS_METHODS and cfg.dbs_template:
                validate_start(self.geometry, self.model, cfg, dbs_start_mask(self.geometry, self.model, cfg.dbs_template))
            elif mask is not None:
                validate_start(self.geometry, self.model, cfg, mask)
            if self.model is not None:
                self.model.validate_config(cfg)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            self._state('error', f'无法开始：{exc}')
            return
        if cfg.enhancement == MULTISCALE and cfg.dbs_auto_seed:
            from secrets import randbelow
            seed = (cfg.seed + 1 + randbelow(2**31-1)) % (2**31)
            cfg = replace(cfg,seed=seed)
            self.seed.setValue(seed)
        self.ghz = frequencies
        self.frequency_plan = frequencies
        self.session = Session()
        self._display_ports(self.geometry)
        self.preview_mask = mask
        if self.preview_response is not None:
            if (self.preview_response.frequencies != self.ghz or preview_table != self.table_path
                    or not np.array_equal(self.preview_response.snapshot.mask, mask)):
                self.preview_response = None
        self.setWindowTitle(self.window_label)
        self.selected = None
        self.history.clear()
        self._reset_candidates()
        self.run_directory = None
        self.location.clear()
        self.started, self.final_elapsed = monotonic(), None
        self._counts({})
        self._refresh()
        options = dict(geometry=self.geometry, table=self.table_path, output_root=self.result_root) if self.worker_factory is SearchWorker else {}
        if (self.worker_factory is SearchWorker and self.model is None and not self.custom_table
                and not (self.table_path/'manifest.json').is_file()):
            options['prepare_pngf'] = True
        if self._inherit() and self.supplement.isChecked() and self.supplement_path is not None:
            options['supplement'] = self.supplement_path
        if self.model is not None and self.worker_factory is SearchWorker:
            options['model'] = self.model
        worker = self.worker = self.worker_factory(path, self.ghz, cfg, self, **options)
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

    def _stop(self, discard=False):
        if self.worker is None:
            return
        if discard:
            answer = QMessageBox.question(
                self, '确认停止且不保存',
                '确定要停止本轮优化并删除本轮结果吗？\n\n'
                '将删除本轮已产生的初始/中间/最佳版图、曲线、CSV 和日志；\n'
                '历史运行、源版图、目标预设和 PNGF 表仍会保留。',
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                return
        self.worker.control.stop(save=not discard)
        self._state('stopping', '正在安全停止；本轮不保存' if self.worker.control.discard_requested else '正在安全停止并保存最优')

    def _tick(self):
        elapsed = self.final_elapsed if self.final_elapsed is not None else (
            0 if self.started is None else monotonic()-self.started)
        average = f'{elapsed / self.evaluations:.3f}&nbsp;s/版' if self.evaluations else '—'
        self.counts.setText(f'{self._statistics} · 总用时&nbsp;<b>{elapsed:.1f}&nbsp;s</b>'
                            f' · 平均&nbsp;<b>{average}</b>{self._details}')

    def _heat_overlay(self):
        data = self.learning['heat'] if self.learning and self.heat.isChecked() else None
        self.boards[1].set_heat(data)
        if 1 in self.zoom_views:
            self.zoom_views[1][1].set_heat(data)

    def _show_learning(self):
        if not hasattr(self,'learning_dialog'):
            self.learning_dialog = QDialog(self)
            self.learning_dialog.setWindowTitle('在线诊断 · 当前接受版')
            panel = QVBoxLayout(self.learning_dialog)
            self.learning_detail = QLabel()
            self.learning_detail.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            panel.addWidget(self.learning_detail)
        self.learning_dialog.show()
        self._update_learning(self.learning)
        self.learning_dialog.raise_()

    def _update_learning(self, data):
        self.learning = data
        self.diagnostic.setVisible(bool(data))
        self.heat.setVisible(bool(data))
        self._heat_overlay()
        if not data:
            if hasattr(self,'learning_dialog'):
                self.learning_dialog.hide()
            return
        line = (f"{data['phase']}  ·  {data['issue']}  {data['db']:.2f} dB @ {data['ghz']:g} GHz"
                f"  ·  {data['action']}  ·  近百次改善 {data['hit_rate']:.0%}  ·  {data['samples']} 点   详情 ›")
        coop = data.get('cooperation')
        if coop:
            district = data['focus'] if data['focus'] in ('A','B','C','D') else ''
            line = f"{coop['task']}{district}  ·  "+line
        self.diagnostic.setText(line)
        if not hasattr(self,'learning_dialog') or not self.learning_dialog.isVisible():
            return
        from optimization.online_learning import ACTIONS
        heat = np.asarray(data['heat'])
        y,x = np.unravel_index(heat.argmax(),heat.shape)
        region = f'自左向右第 {x+1} 列，自下向上第 {y+1} 行' if heat.max()>0 else '暂无正收益区域'
        added = '、'.join(f'{f:g}' for f in data['added'])
        lines = [line.split('详情')[0], f"连续未改善 {data['stale']} 次    优先区域（5×5）   {region}",
                 '新增采样 / GHz    '+(added or ('暂无' if data['dynamic'] else '固定频点模型')),
                 '', '自动保护界限（探索种群可以暂时超限）']
        if coop:
            from optimization.cooperative import LABELS
            lines[-1:-1] = ['候选次数    '+'    '.join(f'{LABELS[k]} {n}' for k,n in coop['counts'].items()),
                            f"精英交换 {coop['exchanges']} 次    低侧各区实算峰值与估计超标面积"]
            for k in 'ABCD':
                b = coop['profile']['bands'][k]
                lo,hi = b['range_ghz']
                peak = '缺采样' if b['worst_db'] is None else f"{b['worst_db']:.2f} dB @ {b['worst_ghz']:g} GHz"
                lines.insert(-1,f"{k}   {lo:g}–{hi:g} GHz    {peak}    {b['area_db_ghz']:.2f} dB·GHz")
            lines.insert(-1,'')
        for k,v in data['protection'].items():
            name = {'s11':'通带 S11','loss':'通带 S21'}.get(k)
            if not name:
                a,b = self.target.stopbands[int(k[4:])]
                name = f'{a:g}–{b:g} GHz 阻带 S21'
            lines.append(name + (f' ≥ {-v:.2f} dB' if k=='loss' else f' ≤ {v:.2f} dB'))
        lines += ['', '带边斜率 / dB·GHz⁻¹    首次达到阈值的实算点 / GHz（— 表示未达到）']
        for e in data['edges']:
            hits = '    '.join(k+' dB  '+('—' if v is None else f'{v:g}') for k,v in e['crossings'].items())
            lines.append(f"{e['ghz']:g} GHz    {e['slope']:.2f}    {hits}")
        lines += ['', '阻带局部峰值（最多五个）', '    '.join(
            f"{p['ghz']:g} GHz  {p['db']:.2f} dB" for p in data['peaks']) or '采样点中未发现局部峰值',
            '', '当前重点下各操作的折算次数 / 平均收益（含拒绝的候选）']
        for k,(count,reward) in data['operators'].items():
            if count:
                lines.append(f'{ACTIONS[k]}    {count:.1f} / {reward/count:+.3f}')
        self.learning_detail.setText('\n'.join(lines))
        self.learning_dialog.adjustSize()

    def _progress_text(self, event):
        if event.get('learning'):
            return f"在线学习 · {event['learning']['phase']}"
        if screen := event.get('dbs_screen'):
            text = (f"起点筛选 · 第{screen['round']}轮 {screen['index']}/{screen['count']} "
                    f"{screen['style']} · {screen['done']}/{screen['budget']}步")
            initial, current = screen['initial'], screen['current']
            if initial is not None and current is not None:
                text += f' · {initial:.4g}→{current:.4g}'
                if initial:
                    text += f' 改善{(initial-current)/abs(initial):.0%}'
            return text
        if act := event.get('dbs_activity'):
            kind = act['kind']
            if kind == 'macro':
                text = f"宏观调谐 · 第{act['round']}轮"
                if act.get('level'):
                    text += f" 第{act['level']}阶段"
                move = DBS_MOVE_LABELS.get(act.get('source'), act.get('source', ''))
                tag = f'（{move}）' if move else ''
                if act.get('count'):
                    if act['count'] > 1:
                        text += f" · 分支 {act['index']}/{act['count']}{tag}"
                    else:
                        label = '破局深挖' if act.get('level') == 5 else '优胜深挖'
                        text += f' · {label}{tag}'
                if act.get('budget'):
                    text += f" · {act.get('done', 0)}/{act['budget']}步"
                return text
            if kind == 'active':
                text = f"主动探索 · 第{act['round']}轮"
                if move := DBS_MOVE_LABELS.get(act.get('branch'), ''):
                    text += f'（{move}）'
                if act.get('budget'):
                    text += f" · {act.get('done', 0)}/{act['budget']}步"
                return text
            if kind == 'coarse':
                move = DBS_MOVE_LABELS.get(act.get('action'), act.get('action', ''))
                tag = f'（{move}）' if move else ''
                return (f"{act['stage']} · 候选 {act['index']}/{act['count']}{tag}"
                        f" · {act.get('done', 0)}/{act['budget']}步")
            if kind == 'probe':
                return f"补频检查 · 频点 {act.get('done', 0)}/{act['budget']}" if act.get('budget') else '补频检查'
            if kind == 'probe_add':
                return f"补频检查 · 载入新增 {act['count']} 个频点"
            if kind == 'perturb':
                return f"扰动重启 · 第{act['restart']}次 · 选点 {act.get('done', 0)}/{act['budget']}"
            if kind == 'independent':
                return f"独立起点重启 · 第{act['restart']}次 · {act.get('done', 0)}/{act['budget']}步"
            if kind == 'starts':
                return f"起点筛选 · 候选 {act.get('done', 0)}/{act['budget']}"
        if event['phase'] == 'dbs':
            raw = event.get('dbs_stage') or SYMMETRIES[event.get('dbs_active_symmetry', 'none')]
            base, _, focus = raw.partition(' · ')
            text = DBS_STAGE_LABELS.get(base, base)
            if focus:
                text += f"（{DBS_FOCUS_LABELS.get(focus, focus)}）"
            if base == '主动探索' and event.get('dbs_active_cycle'):
                text += f" · 第{event['dbs_active_cycle']}轮"
            elif event.get('dbs_groups'):
                if event.get('dbs_sweep'):
                    text += f" · 第{event['dbs_sweep']}轮 {event['dbs_scanned']}/{event['dbs_groups']}"
                else:
                    text += f" · {event['dbs_scanned']}/{event['dbs_groups']}"
            if restarts := event.get('dbs_restarts'):
                unlimited = self._method_key() == MULTISCALE and self.settings.dbs_unlimited
                stale = event.get('dbs_stale_restarts', 0)
                text += f' · 重启{restarts}' + ('' if unlimited or not stale
                                               else f'（未刷{stale}/{self.settings.dbs_restart_patience}）')
            return text
        if event['phase'] == 'genetic' and event.get('genetic_selection') == 'map_elites':
            return f"MAP-Elites · 版图库 {event.get('archive_count', 0)}/{event.get('archive_capacity', 0)}"
        if event['phase'] == 'genetic' and event.get('genetic_selection') == 'nsga2':
            return 'NSGA-II 多目标遗传'
        if event.get('genetic_selection') == 'paper_ga':
            if event['phase'] == 'paper_initial':
                return '论文GA · 生成初始种群'
            text = f"论文GA · 第{event.get('paper_generation', 0)}/{event.get('paper_generations', 0)}代"
            if (rate := event.get('paper_mutation_probability')) is not None:
                text += f' · 变异率 {rate:.3g}'
            return text
        return PHASES[event['phase']]

    def _event(self, event):
        if event.get('learning'):
            self._update_learning(event['learning'])
        kind = event['kind']
        if kind == 'preparation':
            if self.run_state == 'initializing':
                self.state.setText(event['message'])
            return
        if kind == 'cancelled_preparation':
            self._state('finished', '建表阶段已停止，未启动优化')
            return
        if kind == 'created':
            self.run_directory = Path(event['directory'])
            return
        if kind == 'initial_progress' and self.run_state == 'initializing':
            self.state.setText(f"四角初始化 · 已载入 {event['done']}/{event['total']} 个频点")
        elif kind == 'status':
            if self.run_state not in ('stopping', 'finished', 'error'):
                self._state(event['state'])
        elif kind == 'recheck':
            snap = event['snapshot']
            if self.selected is self.session.current:
                self.selected = snap
            self.session.resampled(snap)
            self.ghz = tuple(snap.metrics['sample_ghz'])
            item = self.history.topLevelItem(snap.step)
            item.setText(2,f'{snap.metrics["total"]:.5g}')
            for col in range(3):
                item.setToolTip(col,f'第 {snap.step} 步 · 补频复算 {len(self.ghz)} 点 · 总分 {snap.metrics["total"]:.5g}')
            self._refresh()
        elif kind == 'snapshot':
            snap = event['snapshot']
            if snap.step == 0:
                self.preview_response = None
            self.session.add(snap)
            scroll = self.history.verticalScrollBar()
            follow = self.selected is None and scroll.value() == scroll.maximum()
            self._add_history(snap)
            if follow:
                self.history.scrollToBottom()
            self._refresh()
            if self.run_state == 'initializing':
                self._state('running')
        elif kind == 'progress' and self.run_state == 'running':
            if cand := event.get('dbs_candidate'):
                self._record_candidate(cand)
            self._state('running', self._progress_text(event))
        elif kind == 'warning':
            self.location.setText(event['message'])
        elif kind == 'parameter_change':
            self.location.setText(f'遗传停滞阈值已更新为{event["value"]}次（试算{event["evaluation"]}）')
        elif kind == 'finished':
            self.final_elapsed = event['elapsed_seconds']
            if event.get('directory'):
                self.run_directory = Path(event['directory'])
            self._carry_best = None
            if self.run_directory and self.session.best and not event.get('discarded'):
                self._carry_best = best_checkpoint(self.run_directory, summary=event)
            if event.get('discarded'):
                self.run_directory = None
                self.location.setText('用户停止：本轮临时结果已删除，未保存；目标参数预设仍保留。')
            elif event.get('incomplete'):
                self.location.setText('本轮未完成，已保留结果。')
            message = ('已停止 · 本轮未保存' if event.get('discarded') else
                       ('未完成 · ' if event.get('incomplete') else '') +
                       '停止原因：' + self._stop_description(event))
            if self.automatic and self.session.best:
                message += {0: ' · 采样达标', 1: ' · 设计未达标', 2: ' · 保护未满足'}.get(
                    self.session.best.metrics.get('stage'), '')
            self._state('finished', message)
        self._counts(event)

    def _add_history(self, snap):
        flag = '★ ' if snap.accepted_best else ''
        start = '初始版' if snap.step == 0 else f'接受 {snap.step}'
        if snap.action=='resample_best':
            start += ' · 补频后重新择优'
        if snap.action == 'active_exploration':
            start += ' · 主动探索刷新最佳'
        if snap.action == 'macro_hop':
            start += ' · 迁入潜力新结构'
        if snap.action == 'screen_start':
            start += ' · 多起点筛选'
        if snap.action in ('resonator', 'lc', 'lc_pixel'):
            start += ' · 谐振器'
        if snap.action in ('rollback', 'perturbation'):
            start += ' · ' + dict(rollback='回退至最佳', perturbation='随机扰动起点')[snap.action]
        step = '初始' if not snap.step else str(snap.step)
        score = f'{snap.metrics["total"]:.5g}'
        item = QTreeWidgetItem([flag + step, str(snap.evaluation), score])
        for col in range(3):
            item.setTextAlignment(col, Qt.AlignmentFlag.AlignCenter)
            item.setToolTip(col, f'{flag}{start} · 试算 {snap.evaluation} · 总分 {score}')
        self.history.addTopLevelItem(item)

    def _error(self, message):
        self._state('error', '运行错误：' + message)
        if self.run_directory:
            self.location.setText('可在本轮结果文件夹查看 error.log。')

    def _thread_finished(self):
        self.timer.stop()
        self._tick()
        thread, self.worker = self.worker, None
        thread.deleteLater()
        self._state(self.run_state, self.state.text())
        if self.closing:
            self.close()

    def _select(self, item):
        index = self.history.indexOfTopLevelItem(item) if item is not None else -1
        self.selected = self.session.history[index] if 0 <= index < len(self.session.history) else None
        self._refresh()

    def _latest(self):
        self.history.setCurrentItem(None)
        self.history.scrollToBottom()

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
        plot.set_bv(None if self.model is None else self.model.settings)
        layout.addWidget(plot, 1)
        bar = QHBoxLayout()
        bar.addWidget(QLabel('滚轮缩放 · 拖动平移 · 橙色 M1 / 蓝色端口'), 1)
        reset = QPushButton('恢复全图')
        reset.clicked.connect(plot.reset_view)
        bar.addWidget(reset)
        layout.addLayout(bar)
        self.zoom_views[index] = dialog, plot
        if index==1:
            self._heat_overlay()
        dialog.finished.connect(lambda _: self.zoom_views.pop(index, None))
        self._set_board_masks()
        dialog.show()

    def _reset_candidates(self):
        self.candidate_pool.clear()
        self.latest_candidate_key = None
        if hasattr(self, 'candidate_box'):
            with QSignalBlocker(self.candidate_box):
                self.candidate_box.clear()
                self.candidate_box.addItem('自动跟随当前探索', 'follow')

    def _record_candidate(self, cand, *, refresh=True):
        mask = cand.get('mask')
        key = cand.get('key')
        if mask is None or not key:
            return
        move = DBS_MOVE_LABELS.get(cand.get('action'), cand.get('action') or '')
        score = cand.get('score')
        score_str = f' · {score:.4g}' if score is not None else ''
        idx_str = f" #{cand['index']}" if cand.get('index') is not None else ''
        stage = cand.get('stage') or '探索'
        label = f'{stage}{idx_str} {move}{score_str}'.strip()
        summary = f'{stage} · {move}{score_str}' if move else f'{stage}{score_str}'
        self.candidate_pool[key] = dict(key=key, mask=np.asarray(mask, dtype=bool).copy(),
                                        label=label, summary=summary, score=score)
        self.latest_candidate_key = key
        with QSignalBlocker(self.candidate_box):
            pos = self.candidate_box.findData(key)
            if pos >= 0:
                self.candidate_box.setItemText(pos, label)
            else:
                if len(self.candidate_pool) > 18:
                    pinned = self.candidate_box.currentData()
                    victim = next((k for k in self.candidate_pool if k != pinned and k != key), None)
                    if victim is not None:
                        self.candidate_pool.pop(victim, None)
                        old_pos = self.candidate_box.findData(victim)
                        if old_pos >= 0:
                            self.candidate_box.removeItem(old_pos)
                self.candidate_box.addItem(label, key)
        if refresh:
            self._refresh_candidate_board()

    def _active_candidate_view(self, previous=None):
        if previous is None:
            previous = self.session.previous
        choice = self.candidate_box.currentData() if hasattr(self, 'candidate_box') else 'follow'
        if choice != 'follow' and choice in self.candidate_pool:
            entry = self.candidate_pool[choice]
            return entry['mask'], f"潜力查看 · {entry['summary']}"
        if self.latest_candidate_key in self.candidate_pool:
            entry = self.candidate_pool[self.latest_candidate_key]
            return entry['mask'], f"潜力探索 · {entry['summary']}"
        if previous is not None:
            tot = previous.metrics.get('total')
            score_str = f' · {tot:.4g}' if tot is not None else ''
            return previous.mask, f'探索记录 · 接受 {previous.step}{score_str}'
        return None, '潜力 / 探索版图'

    def _refresh_candidate_board(self, *_):
        mask, title = self._active_candidate_view()
        targets = [self.boards[0]]
        if 0 in self.zoom_views:
            targets.append(self.zoom_views[0][1])
        for plot in targets:
            plot.layout_title = title
            plot.getPlotItem().setTitle(title, color='#253850', size='9.5pt')
            plot.set_mask(mask)
        if 0 in self.zoom_views:
            self.zoom_views[0][0].setWindowTitle(f'{title} · 像素大图')

    def _set_board_masks(self):
        previous, current, best = self.session.previous, self.session.current, self.selected or self.session.best
        masks = tuple(None if snap is None else snap.mask for snap in (previous, current, best))
        cand_mask, cand_title = self._active_candidate_view(previous)
        views = [(i, plot) for i, plot in enumerate(self.boards)]
        views.extend((i, plot) for i, (_, plot) in self.zoom_views.items())
        for i, plot in views:
            if i != 3 and self._is_lc():
                from geometry.tunable_lc import variant
                snap = (previous, current, best)[i]
                settings = self.model.settings
                selected = tuple((snap.metrics if snap else {}).get('lc_elements', settings.get('lc_elements', ())))
                if getattr(plot,'lc_selection', None) != selected:
                    plot.set_bv(variant(settings, selected))
                    plot.lc_selection = selected
            if i == 3:
                before = None if previous is None else previous.metrics.get('lc_elements')
                after = None if current is None else current.metrics.get('lc_elements')
                plot.set_lc_difference(None if self.model is None else self.model.settings, before, after)
                plot.set_mask(masks[1], masks[0])
            elif i == 0:
                plot.layout_title = cand_title
                plot.getPlotItem().setTitle(cand_title, color='#253850', size='9.5pt')
                plot.set_mask(cand_mask)
            elif i == 1:
                if self._dbs_template() and current is None:
                    plot.getPlotItem().setTitle('初始版图预览', color='#253850', size='10pt')
                    plot.set_mask(dbs_start_mask(self.geometry, self.model, self._dbs_template()))
                    continue
                show_preview = not self._random_start() and current is None and self.preview_mask is not None
                plot.getPlotItem().setTitle('初始版图预览' if show_preview else self.boards[1].layout_title,
                                            color='#253850', size='10pt')
                plot.set_mask(self.preview_mask if show_preview else masks[1])
            else:
                plot.set_mask(masks[i])

    def _display_ports(self, geometry):
        self._update_learning(None)
        self.display_geometry = geometry
        for plot in self.boards:
            plot.set_geometry(geometry)
            plot.set_bv(None if self.model is None else self.model.settings)
            plot.lc_selection = None
        for _, plot in self.zoom_views.values():
            plot.set_geometry(geometry)
            plot.set_bv(None if self.model is None else self.model.settings)
            plot.lc_selection = None

    def _refresh(self, *_):
        previous, current, best = self.session.previous, self.session.current, self.selected or self.session.best
        self._set_board_masks()
        self.curve.set_target(self.target)
        self.legend.set_target(self.target)
        frequency, curve_snapshot = self.ghz, self.selected or current
        saved = False
        if not self._random_start() and curve_snapshot is None and self.preview_response is not None:
            frequency = self.preview_response.frequencies
            curve_snapshot = self.preview_response.snapshot
            saved = self.preview_response.saved_path is not None
        label = '初始版图' if curve_snapshot is not None and curve_snapshot.step == 0 else (
            f'接受 {self.selected.step}' if self.selected is not None else '当前')
        if saved:
            label += ' · 历史采样'
        if curve_snapshot and 'sample_ghz' in curve_snapshot.metrics:
            label += f" · {len(curve_snapshot.metrics['sample_ghz'])} 点"
        prior_best = None
        if curve_snapshot is not None and curve_snapshot.step > 0:
            prior_best = self.session.best_before(curve_snapshot.step)
        compare_label = None if prior_best is None else f'上次最优（第 {prior_best.step} 步）'
        if prior_best and 'sample_ghz' in prior_best.metrics:
            compare_label += f" · {len(prior_best.metrics['sample_ghz'])} 点"
        source = self.preview_response.source if saved else 'PNGF'
        self.legend.setToolTip(self._source_details())
        self.legend.compute_preview.setVisible(
            not self._random_start() and curve_snapshot is None and self.started is None and self.preview_mask is not None
            and self.path.text().strip() == self._preview_path)
        name = f'{label} · {source}' if curve_snapshot is not None else None
        self.curve.update_series(frequency, curve_snapshot, prior_best,
                                 current_name=name,
                                 best_name=f'{compare_label} · PNGF' if prior_best is not None else None,
                                 mark_extrema=not saved)
        self.legend.update_sources(name, compare_label)
        samples = (previous, current, best)
        worst = [None if snap is None else extrema(snap.metrics.get('sample_ghz',self.ghz), snap.scattering, self.target) for snap in samples]
        automatic_rows = {'score': ('最大相对超标 ↓', 'max_gap'),
                          'violation_cost': ('保护超限比例 ↓', 'guard_violation'),
                          'island_penalty': ('平均相对超标 ↓', 'mean_excess')}
        for row, (heading, key, direction) in enumerate(ROWS):
            if self.automatic and key in automatic_rows:
                if current is not None and 'stage' in current.metrics:
                    heading, key = automatic_rows[key]
                self.metrics.verticalHeaderItem(row).setText(heading)
            values = []
            for col, snap in enumerate(samples):
                value, label = None, '—'
                if snap is not None:
                    if isinstance(key, int):
                        value, f = worst[col][key]
                        label = f'{value:.2f}\u00a0dB @\u00a0{f:g}\u00a0GHz'
                    elif key in ('valid', 'feasible'):
                        label = '是' if snap.metrics.get(key, True) else '否'
                    else:
                        value = int(snap.mask.sum()) if key == 'pixels' else snap.metrics.get(key)
                        label = '—' if value is None else f'{value:.5g}'
                values.append(value)
                item = QTableWidgetItem(label)
                item.setToolTip(label)
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.metrics.setItem(row, col, item)
            a, b = values[:2]
            delta = None if a is None or b is None else b-a
            item = QTableWidgetItem('—' if delta is None else f'{delta:+.4g}' +
                                    (' dB' if isinstance(key, int) else ''))
            if delta and direction:
                item.setForeground(QColor('#117451' if delta*direction > 0 else '#a93442'))
            item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            self.metrics.setItem(row, 3, item)

    def closeEvent(self, event):
        if self.preview_worker is not None:
            self.closing = True
            self.preview_worker.requestInterruption()
            event.ignore()
        elif self.worker is not None:
            self.closing = True
            self._stop()
            event.ignore()
        else:
            super().closeEvent(event)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, help='Open an existing completed run for review')
    parser.add_argument('--geometry', type=Path, help='Independent geometry profile; original default remains unchanged')
    parser.add_argument('--output-root', type=Path, help='Independent optimization result root')
    parser.add_argument('--table', type=Path, help='Matching PNGF table for the selected geometry')
    parser.add_argument('--target-file', type=Path, help='Design target only; no algorithm import')
    parser.add_argument('--initial-grid', type=Path,
                        help='Preselect a starting layout without beginning optimization')
    parser.add_argument('--regional-groups', action='store_true',
                        help='Preselect the regional group-search mode')
    parser.add_argument('--algorithm', choices=('none', 'tabu', 'anneal', 'genetic', 'nsga2', 'map_elites', 'paper_ga', 'adaptive', *DBS_METHODS),
                        help='Preselect a search algorithm')
    parser.add_argument('--budget', type=int, help='Candidate evaluation budget (ignored for paper_ga)')
    parser.add_argument('--seed', type=int, help='Preselect the search random seed')
    parser.add_argument('--freqs', help='Explicit actual sample frequencies in GHz, separated by commas')
    parser.add_argument('--start', action='store_true',
                        help='Explicitly begin the configured run; without this flag startup remains idle')
    args = parser.parse_args()
    if args.start and args.run:
        parser.error('--start cannot be combined with read-only --run')
    if args.algorithm == 'paper_ga':
        args.budget = None
    if args.budget is not None and not 1 <= args.budget <= 100000:
        parser.error('--budget must be from 1 to 100000')
    if args.seed is not None and not 0 <= args.seed < 2**31:
        parser.error('--seed must be from 0 to 2147483647')
    app = QApplication(sys.argv[:1])
    from desktop.presets import load_preset
    geometry = load_geometry(args.geometry) if args.geometry else None
    if geometry and not geometry.get('custom_grid') and (geometry['rows_y'], geometry['columns_x']) in ((31, 30), (25, 25)):
        parser.error('该尺寸已停用，请使用 51×50 或 41×40')
    automatic = args.algorithm == 'adaptive' or (args.algorithm is None and (args.start or bool(args.run)))
    window = MainWindow(geometry, initial_grid=args.initial_grid, output_root=args.output_root, table=args.table,
                        random_start=args.algorithm in ('paper_ga', *DBS_METHODS) and not args.initial_grid and not args.run,
                        automatic=automatic, target=load_preset(args.target_file) if args.target_file else None)
    if args.algorithm == 'paper_ga' and args.initial_grid:
        window.start_mode.setCurrentIndex(1)
    window.regional.setChecked(args.regional_groups)
    if args.algorithm is not None and not automatic:
        window.settings = replace(window.settings, enhancement=args.algorithm)
        window.method.setCurrentIndex(window.method.findData(args.algorithm))
    if args.algorithm in DBS_METHODS and not args.initial_grid and not args.run:
        window.dbs_start.setCurrentIndex(1)
    if args.budget is not None:
        (window.dbs_cap if args.algorithm in DBS_METHODS else window.budget).setValue(args.budget)
    if args.seed is not None:
        window.seed.setValue(args.seed)
    if args.freqs is not None:
        try:
            window._set_frequencies(parse_frequencies(args.freqs, window.target))
        except ValueError as exc:
            parser.error(str(exc))
    window.show()
    if args.run is not None:
        try:
            window.open_finished_run(args.run)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            window._state('error', f'无法查看运行：{exc}')
    if args.start:
        QTimer.singleShot(0, window._start)
    return app.exec()


if __name__ == '__main__':
    sys.exit(main())
