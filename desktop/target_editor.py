"""Filter-band and search-parameter editor, with transition widths in GHz."""
from dataclasses import replace
from html import escape
from pathlib import Path
import re
from PySide6.QtCore import QEvent, Qt

from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFormLayout,
                               QGroupBox, QHBoxLayout, QLabel, QSpinBox, QTextBrowser, QVBoxLayout,
                               QFileDialog, QLineEdit, QMessageBox, QPushButton)
from PySide6.QtWidgets import QScrollArea

from optimization.pngf_dbs_search import DBS_METHODS, MULTISCALE, RESTART_METHODS
from optimization.filter_target import FilterTarget
from optimization.objective import SCORING_MODES
from optimization.pixel_topology import PATH_POLICIES, path_policy, connection_requirement
from desktop.model_selection import LOCAL_METHODS, PLANAR
from desktop import presets


def set_path_choices(combo, kind, connected, structure):
    """Only offer policies compatible with the actual starting metal path."""
    planar_bandpass = kind == 'bandpass' and structure == PLANAR
    combo.setItemText(combo.findData('auto'), '默认禁止直通' if planar_bandpass else PATH_POLICIES['auto'])
    for i in range(combo.count()):
        policy = combo.itemData(i)
        required = connection_requirement(kind, policy, has_bv=structure != PLANAR)
        allowed = (policy == 'connected' if structure.connected_only else
                   (planar_bandpass and policy == 'auto') or
                   connected is None or required is None or required == connected)
        combo.model().item(i).setEnabled(allowed)
    if not combo.model().item(combo.currentIndex()).isEnabled():
        policy = 'connected' if structure.connected_only or connected else 'disconnected'
        combo.setCurrentIndex(combo.findData('auto' if planar_bandpass else policy))


PARAMETER_HELP = {
    'dbs_active': ('主动探索', '精修时定期开辟短分支。与空间探索同时开启可向空白区生长并局部调谐。', '宏观调谐允许新结构单独优化，只有刷新最佳才提交。退让设为 0 时仍严格限制。'),
    'dbs_interval': ('主动探索间隔 / 接受步', '精修累计接受指定步数后探索。连续 40 次精修试算或 50 步改善不足 3% 也会触发。', '调小可更频繁地切换到分块、路径、重建和联合翻转。'),
    'dbs_strict_start': ('严格使用起点', '指定版图、空白和极简起点直接进入搜索。', '关闭后按起点数筛选。全随机始终允许筛选。'),
    'dbs_structural': ('支路与耦合区粗搜', '按支路和耦合区调整版图。', '取消勾选后使用原有 4×4、2×2 分块粗搜。'),
    'dbs_spatial': ('空间探索', '从两端金属边界生成滑动区块、连续路径和联合候选。', '优先试算较少访问的区域，不改变评分或放宽拓扑限制。'),
    'dbs_s22': ('通带 S22', '输出端反射使用与 S11 相同的通带上限。', '同时加入超标评分、达标判断和补频筛选。'),
    'dbs_loss_pct': ('重启最大退让 / %', '按历史最佳总分绝对值计算，基数最小为 1。', '0 严格限制，-1 不限。正值约束重启及短分支初始退让，宏观调谐使用独立起点分数，仍遵守指标保护。'),
    'dbs_starts': ('多尺度起点数', '含原始起点，逐一比较合法候选，择优进入粗搜。',
                   '设为 1 只用原始起点。额外候选占用总试算预算。'),
    'dbs_pairs': ('双像素候选上限', '限制每轮双像素扫描的候选组数。',
                  '上限越大，单像素停滞后可尝试的组合越多，扫描也越慢。'),
    'dbs_refine_points': ('补频点数上限', '在通带或阻带内部探测相邻采样点的中点，优先补入风险高的频点。',
                          '设为 0 关闭补频。补频后在新频率集合上重算排名，后续每次试算的开销会增加。'),
    'dbs_workers': ('DBS 频点线程数', '1 为串行。其他值在同一张版图上并行计算不同频点。',
                    '线程会增加调度和内存开销。小网格建议保留 1。'),
    'dbs_restart_patience': ('DBS 连续无改善重启上限', '局部搜索停滞后，连续多少轮扰动重启与精修仍未刷新历史最佳才停止。',
                             '默认 5 轮。调大可尝试更多不同局部极小盆地，但总试算时间更长；历史最佳始终严格保护不退化。'),
    'dbs_restart_candidates': ('DBS 每次重启扰动候选数', '每次重启从历史最佳生成并评估多像素扰动候选，择优进入下一轮精修。',
                               '默认 4 张。增加候选可扩大选择范围，也会消耗更多试算预算。多尺度模式利用近期试算收益引导扰动。'),
    'bounded_exploration': ('有限退让探索', '仅用于带通低侧阻带S21。候选允许其他三项在起点基础上有限退让；正式最佳仍使用零余量保护。', '不改变最终指标。NSGA-II保留低侧、通带与高侧之间的折中候选；预算结束时可能仍返回起点。'),
    'explore_pass_s21_db': ('通带S21退让 / dB', '相对起点的通带最低S21最多允许下降多少。', '越大越容易探索，但候选插损可能更差；正式最佳不使用此余量。'),
    'explore_pass_s11_db': ('通带S11退让 / dB', '相对起点的通带最差S11最多允许升高多少。', '越大越允许暂时失配；正式最佳不使用此余量。'),
    'explore_upper_stop_db': ('高侧阻带退让 / dB', '相对起点的高侧最高S21最多允许升高多少。', '越大越允许暂时削弱高侧抑制；正式最佳不使用此余量。'),
    'multi_pass': ('多通带区间', '填入至少两段通带，单位GHz，用分号分开，例如0-2.4;7-8。',
                   '每段通带都检查同一组S11/S21阈值。0 GHz只表示目标边界，实际模型从正频率采样；各段之间不能重叠。'),
    'multi_stop': ('多通带阻带区间', '分别填写需要抑制的频段，例如3.4-6;9-20。',
                   '未被通带或阻带覆盖的间隙就是不评分的过渡带。移动阻带端点可调整各侧过渡带宽；每两个通带之间需有一个阻带。'),
    'paper_workers': ('论文式GA候选进程数', '普通像素专用。选择 1 时按频点并行，选择 2 以上时每个子进程计算一张候选版图。',
                      '进程越多越占内存，吞吐量未必更高。每个子进程内部按单线程求解。'),
    'paper_population': ('论文式GA种群规模', '初始种群含选定起点，其余为全图独立随机版图；每代保持此个体数。',
                         '默认64；论文4096。增大可增加同时保留的结构数量，但逐候选PNGF计算会明显变慢。'),
    'paper_generations': ('论文式GA繁殖代数', '初始种群为第0代，此后整代繁殖的计划次数。',
                          '默认15，论文100。按计划代数结束，试算次数不限，不含局部精修。'),
    'paper_tournament': ('论文式GA锦标赛规模', '从上一完整代随机抽取这些个体，选最好的两个作父代。',
                         '默认4，论文256；必须为2至种群规模。越大选择压力通常越强。'),
    'paper_elites': ('论文式GA精英数', '上一代最好的这些个体原样进入下一代。',
                     '默认2，论文8；至少1且最多种群规模减2。其他位置由交叉和变异填充。'),
    'paper_mutation_start': ('论文式GA起始变异概率', '每个允许像素独立翻转的概率，从此值随代数线性递减。',
                             '三种起点共用变异设置，默认 0.1。数值越小，越容易保留已有结构。'),
    'paper_mutation_end': ('论文式GA最终变异概率', '最后一计划代的逐像素翻转概率。',
                           '默认0，与论文一致；不得高于起始概率。'),
    'paper_initial_density': ('初始金属概率下限', '每张随机图先在上下限之间均匀抽一个概率，再逐格独立抽取金属。',
                              '0.4 表示 40%。下限越高，稀疏图越少。拓扑不合格会重抽。'),
    'paper_density_max': ('初始金属概率上限', '上限越高，越容易产生密集图和直通路径。',
                          '0.7 表示 70%。上下限相同即固定概率，实际金属占比可波动，后续代不受限。'),
    'protect_other_metrics': ('单项优化保护其他指标', '勾选后，其他电气指标的最差值不可差于本轮起始版图；综合模式不使用此开关。',
                              '通带单项保留原保护。优化阻带S21时保护通带S11/S21及阻带最低S11；优化阻带S11时保护通带S11/S21及阻带最高S21。以起点最差值为固定底线，不要求先达标，不保证逐频点不变差。'),
    'dc_path_policy': ('两端直通约束', '每轮独立选择必须直通、禁止直通或两者均可，含BV版图同样适用。',
                       '按类型默认：低通必须直通，无 BV 带通禁止直通，含 BV 带通、高通及多通带不限。显式选择可覆盖任何类型；起点和所有候选均遵守。禁止直通仍允许射频耦合传输，两端必须接触设计区。'),
    'scoring_mode': ('评分模式', '综合指标、单独优化通带/阻带的S11、S21，或带通低侧阻带S21探索。',
                     '通带S11降低最高值，通带S21提高最低值；阻带S21降低最高泄漏；阻带S11提高最低反射至更接近0 dB。覆盖所有对应频段，孤岛罚分保留；可保护其他指标。'),
    'map_bins': ('多样性地图每轴格数', '按金属占比和上下分布跨度分组，每组保留原评分最好的版图。',
                 '默认6×6，最多36张。格数越多可保留更多结构，也需要更多试算填充；只对MAP-Elites生效，普通种群上限不控制此地图。'),
    'restart_batches': ('回退最大重试批数', '一批扰动全被拒绝后，换操作或缩小改动继续尝试的批数。',
                        '默认4批：原扰动、小步翻转、片区平移、局部重生成。遗传接力开启时，多批失败还会交给遗传继续搜索；不放宽电气指标。'),
    'genetic_selection': ('接力遗传选择方式', '普通遗传按分数和几何差异选父代；NSGA-II保留电气权衡；MAP-Elites按金属占比和上下分布分组保留不同结构。',
                          '默认NSGA-II接力。最终最佳仍按原评分。直接算法选项使用各自方法；MAP-Elites加入多尺度重画、槽线和支路等改动，普通种群上限不控制其地图容量。'),
    'restart_enabled': ('停滞回退扰动', '连续试算不刷新历史最佳时，回到最佳并随机扰动后继续搜索。',
                        '默认不勾选，不回退。勾选后仅下一轮生效；保留历史最佳、原拓扑和电气保护，扰动仿真计入总预算。'),
    'restart_patience': ('回退前停滞试算数', '多少次真实候选试算没有刷新历史最佳，就触发回退。',
                         '默认150。调小更频繁跳出，调大更充分搜索当前结构；拓扑淘汰不计入。'),
    'restart_candidates': ('每次回退扰动候选数', '从同一历史最佳生成多少张合法不重复的扰动图，再选符合保护条件的最好一张。',
                           '默认5。调大更费试算预算；不足剩余预算时只试算剩余次数。扰动允许暂时变差。'),
    'genetic_external_seeds': ('加入其他初始版图', '是否允许遗传阶段加入项目预设的其他起点作父代。',
                               '默认关闭：只从你选定的版图逐步产生变异。打开后，其他起点若评分更好，可能被直接选成当前最佳，形状会明显跳变。'),
    'kind': ('目标类型', '低通让低频通过，带通让一段频率通过，高通让高频通过，多通带让多段频率分别通过。',
             '切换类型会加载示例指标。直通约束按本轮选项执行；按类型默认时低通必须直通，无 BV 带通禁止直通，含 BV 带通、高通及多通带不限。'),
    'start': ('频率范围下限', '本轮设计要求从多低的频率开始检查，不是电路尺寸。',
              '调低会增加需要照顾的低频范围；调高会不再约束被移出范围的低频。当前不能设为 0 GHz。'),
    'end': ('频率范围上限', '本轮设计要求检查到多高的频率。',
            '调高会扩大高频要求，可能更难达标；调低不再约束被移出的高频。当前最高 20 GHz。'),
    'pass_low': ('通带下限', '希望信号开始通过的最低频率。',
                 '调高会让通带的低频端右移；调低会扩大通带。低通用整个频率范围下限作为通带起点。'),
    'pass_high': ('通带上限', '希望信号一直能通过到哪个频率。',
                  '调高会扩大通带；调低会缩小通带。高通用整个频率范围上限作为通带终点。'),
    'width_low': ('低频侧过渡带宽', '带通或高通的低端，从阻带到通带留出的滚降空间。',
                  '保持通带不动时，调大使低侧阻带结束位置左移，留给滚降更多空间，通常更容易；调小要求变化更陡。内部不评分。'),
    'width_high': ('高频侧过渡带宽', '低通或带通的高端，从通带到阻带留出的滚降空间。',
                   '保持通带不动时，调大使高侧阻带开始位置右移，通常更容易；调小要求变化更陡。内部不评分。'),
    's11': ('通带 S11 上限', '限制通带里反射回输入端的信号。数字越负，要求反射越少。',
            '例如从 −15 改成 −20 dB 更严格、更难匹配；改成 −10 dB 更宽松。这个值是达标阈值，不是算法权重。'),
    'pass21': ('通带 S21 下限', '限制信号经过滤波器后的最低传输水平，越接近 0 dB，允许的损耗越小。',
               '例如从 −1.5 改成 −1 dB 更严格；改成 −3 dB 允许更大损耗、更宽松。'),
    'stop21': ('阻带 S21 上限', '限制阻带里最多能漏过去多少信号，越负说明要求压得越深。',
               '例如 −30 dB 比 −20 dB 更严格。达标后还会继续降低整个阻带中漏得最多的那个点。带通两侧一起检查。'),
    'genetic_population': ('遗传种群上限', '最多保留多少张版图作父代，其中既保留最优也保留结构不同的图案。',
                           '调大有机会维持更多结构，但不保证更好；调小更快集中到少数结构。它不是总共计算多少张版图。'),
    'genetic_trials': ('每批遗传试算', '每一批交叉、变异最多实际计算多少个候选，之后转入局部精修。',
                       '调大会给遗传更多试算机会；调小会更频繁进入精修。混合模式下它是每批额度，不是整轮结束条件；仍受主界面总预算限制。'),
    'genetic_patience': ('瓶颈停滞试算数', '局部搜索的关键频点连续多少次试算没有明显改善后，转入遗传探索。',
                         '调小更早跳出局部搜索；调大更愿意继续微调。直接遗传模式不等待这个阈值。明显改善当前按 0.10 dB 计。'),
    'refinement_trials': ('每批精修候选数', '遗传发现新结构后，附近局部微调的候选机会数。',
                          '调大更充分修整新结构，但挤占探索机会；调小更快回到遗传。拓扑淘汰或重复候选不一定形成电磁试算。'),
    'tabu_tenure': ('禁忌期限', '刚翻过的像素在多少个接受步内不能立刻翻回。',
                    '调大可减少来回反复，也可能挡住有用改动；调小更灵活但易兜圈。单位是接受步，不是所有试算次数；刷新历史最佳可提前解禁。'),
    'escape_steps': ('跳出接受步预算', '禁忌或退火阶段累计最多接受多少步探索改动。',
                     '调大允许多绕几步，调小更保守；设 0 不进入该跳出阶段。这不是遗传预算，只有禁忌或退火会使用。'),
    'island_weight': ('每个浮置岛罚分', '未接到馈电网络的金属岛（包括单格），每个给总分增加多少。',
                      '调大更倾向减少岛的数量；调小容许保留更多岛。设0取消罚分。单格和多格孤岛均允许，不自动删除金属。'),
    'max_excursion': ('最大允许变差', '禁忌、退火及回退探索时，候选相对历史最佳允许差多少评分单位。',
                      '调大敢走更差的中间状态，调小更保守。单位是当前评分，不是 dB，也不是允许放宽多少电气指标；低频达标锁仍然生效。'),
    'temperature': ('退火初温', '退火开始时接受暂时变差候选的意愿。',
                    '调大更可能接受变差、探索更广；调小更像贪心。只有退火模式使用，也不会越过硬拓扑约束。'),
    'cooling': ('退火冷却比例', '每个退火探索步后，温度乘以这个比例，范围为大于 0 到 1。',
                '越接近 1，降温越慢、探索更久；越小降温越快；等于 1 不降温。只有退火模式使用。'),
}


def describe_target(t, policy='auto', *, has_bv=False):
    kind = dict(lowpass='低通', bandpass='带通', highpass='高通', multiband='多通带')[t.kind]
    band = lambda b: f'{b[0]:g}–{b[1]:g}'
    stop = ' / '.join(band(b) for b in t.stopbands)
    passed = ' / '.join(band(b) for b in t.pass_intervals)
    return (f'{kind} · 通带 {passed} GHz · 阻带 {stop} GHz · '
            f'通带 S11≤{t.pass_s11_max_db:g} / S21≥{t.pass_s21_min_db:g} dB · '
            f'阻带 S21≤{t.stop_s21_max_db:g} dB · '
            + '拓扑：' + PATH_POLICIES[path_policy(t, policy, has_bv=has_bv)]
            + (' · 0 GHz仅目标边界，不计算直流' if t.span[0] == 0 else ''))


def parse_intervals(text):
    """Read explicit GHz intervals; do not silently reorder overlapping targets."""
    result = []
    for value in re.split(r'[;；,\n]+', text.strip()):
        match = re.fullmatch(r'\s*(\d+(?:\.\d*)?|\.\d+)\s*[-–~]\s*(\d+(?:\.\d*)?|\.\d+)\s*', value)
        if match is None:
            raise ValueError('频段请按0-2.4;7-8填写，使用分号分隔，单位GHz')
        result.append(tuple(map(float, match.groups())))
    return tuple(result)


class TargetEditor(QDialog):
    def __init__(self, config, parent=None, *, frequencies=None, preset_root=None,
                 structure=PLANAR, connected=None):
        super().__init__(parent)
        self.structure = structure
        self.connected = connected
        self.preset_root = preset_root
        self._sample_target = config.target
        self._frequencies = tuple(frequencies) if frequencies is not None else config.target.sample_plan()
        self.setWindowTitle('滤波目标与算法参数')
        self.resize(1030, 620)
        layout = QVBoxLayout(self)
        files = QHBoxLayout()
        self.import_preset = QPushButton('导入设计目标…')
        self.save_preset = QPushButton('保存设计目标')
        self.import_preset.clicked.connect(self._import_file)
        self.save_preset.clicked.connect(self._save_file)
        files.addWidget(self.import_preset)
        files.addWidget(self.save_preset)
        layout.addLayout(files)
        self.preset_status = QLabel('文件只导入/保存设计目标；算法设置保持当前值。确认时自动保存目标，不会开始优化。')
        self.preset_status.setWordWrap(True)
        layout.addWidget(self.preset_status)
        columns = QHBoxLayout()
        layout.addLayout(columns)
        bands = QGroupBox('滤波指标 · GHz / dB')
        form = QFormLayout(bands)
        columns.addWidget(bands)
        self.kind = QComboBox()
        for key, name in (('lowpass', '低通'), ('bandpass', '带通'), ('highpass', '高通'), ('multiband', '多通带')):
            self.kind.addItem(name, key)
        form.addRow('目标类型', self.kind)
        self.multi_pass = QLineEdit('0-2.4;7-8')
        self.multi_stop = QLineEdit('3.4-6;9-20')
        for label, widget in (('多通带 / GHz', self.multi_pass), ('多通带阻带 / GHz', self.multi_stop)):
            widget.textChanged.connect(self._validate)
            form.addRow(label, widget)
        self.boxes = {}
        for name, label, lo, hi in (
                ('start', '频率范围下限 / GHz', 0, 19.999),
                ('end', '频率范围上限 / GHz', .002, 20),
                ('pass_low', '通带下限 / GHz', 0, 20),
                ('pass_high', '通带上限 / GHz', .001, 20),
                ('width_low', '低频侧过渡带宽 / GHz', .001, 20),
                ('width_high', '高频侧过渡带宽 / GHz', .001, 20),
                ('s11', '通带 S11 上限 / dB', -120, 0),
                ('pass21', '通带 S21 下限 / dB', -120, 0),
                ('stop21', '阻带 S21 上限 / dB', -160, 0)):
            box = QDoubleSpinBox()
            box.setRange(lo, hi)
            box.setDecimals(3)
            box.setSingleStep(.1)
            box.valueChanged.connect(self._validate)
            self.boxes[name] = box
            form.addRow(label, box)
        self.info = QLabel()
        self.info.setWordWrap(True)
        layout.addWidget(self.info)
        self.sampling = QLineEdit(', '.join(str(float(f)) for f in self._frequencies))
        self.sampling.setToolTip('本轮实际采样频率，单位GHz，不存入设计目标文件；导入目标时保留范围内原频点并补齐频带边界。')
        layout.addWidget(QLabel('本轮采样频率 / GHz'))
        layout.addWidget(self.sampling)
        group = QGroupBox('算法参数')
        fields = QFormLayout(group)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(320)
        scroll.setWidget(group)
        columns.addWidget(scroll)
        self.scoring = QComboBox()
        for key, label in SCORING_MODES.items():
            self.scoring.addItem(label, key)
        self.scoring.setCurrentIndex(self.scoring.findData(config.scoring_mode))
        fields.addRow('评分模式', self.scoring)
        self.protect = QCheckBox('其他指标不差于本轮起点')
        self.protect.setChecked(config.protect_other_metrics)
        self.protect.setEnabled(config.scoring_mode != 'all')
        self.scoring.currentIndexChanged.connect(lambda: self.protect.setEnabled(self.scoring.currentData() != 'all'))
        self.scoring.currentIndexChanged.connect(self._validate)
        fields.addRow('单项优化保护', self.protect)
        self.bounded = QCheckBox('允许候选有限退让，最佳仍严格保护')
        self.bounded.setChecked(config.bounded_exploration)
        fields.addRow('低侧零点探索', self.bounded)
        self.connection = QComboBox()
        for key, label in PATH_POLICIES.items():
            self.connection.addItem(label, key)
        self.connection.setCurrentIndex(self.connection.findData(config.dc_path_policy))
        self.connection.currentIndexChanged.connect(self._validate)
        fields.addRow('两端直通约束', self.connection)
        self.selection = QComboBox()
        self.selection.addItem('NSGA-II 多目标', 'nsga2')
        self.selection.addItem('普通遗传', 'scalar')
        self.selection.addItem('MAP-Elites 结构多样性', 'map_elites')
        self.selection.setCurrentIndex(self.selection.findData(config.genetic_selection))
        fields.addRow('接力遗传选择', self.selection)
        self.params = {}
        self.multiscale_options = {}
        self.dbs = config.enhancement in DBS_METHODS
        if self.dbs:
            limits = [('dbs_workers', 1, 64), ('dbs_restart_patience', 1, 100),
                      ('dbs_restart_candidates', 1, 32)]
            if config.enhancement == MULTISCALE:
                self.scoring.setEnabled(False)
                self.strategy = QComboBox()
                for key,label in [('auto','全自动'),('quick','快速验证'),('balanced','均衡优化'),
                                  ('deep','深度探索'),('fine','精细收敛'),('legacy','原有手动策略')]:
                    self.strategy.addItem(label,key)
                self.strategy.setCurrentIndex(self.strategy.findData(config.dbs_strategy))
                fields.addRow('优化策略',self.strategy)
                self.auto_seed = QCheckBox('每次启动自动更换种子')
                self.auto_seed.setChecked(config.dbs_auto_seed)
                fields.addRow(self.auto_seed)
                self.unlimited = QCheckBox('不限无改善重启次数')
                self.unlimited.setChecked(config.dbs_unlimited)
                fields.addRow(self.unlimited)
                self.seconds = QSpinBox()
                self.seconds.setRange(0,31536000)
                self.seconds.setSpecialValueText('不限')
                self.seconds.setValue(config.dbs_time_limit)
                fields.addRow('搜索时限 / 秒',self.seconds)
                self.advanced = QCheckBox('展开高级参数')
                self.advanced.setChecked(config.dbs_strategy == 'legacy')
                fields.addRow(self.advanced)
                for key in ('dbs_strict_start', 'dbs_structural', 'dbs_spatial', 'dbs_s22', 'dbs_active'):
                    option = QCheckBox(PARAMETER_HELP[key][0])
                    option.setChecked(getattr(config, key))
                    self.multiscale_options[key] = option
                    fields.addRow(option)
                limits.extend([('dbs_interval', 1, 500), ('dbs_loss_pct', -1, 100), ('dbs_starts', 1, 32), ('dbs_pairs', 1, 10000), ('dbs_refine_points', 0, 16)])
            for key, lo, hi in limits:
                box = QSpinBox()
                box.setRange(lo, hi)
                box.setValue(getattr(config, key))
                if key == 'dbs_loss_pct':
                    box.setSpecialValueText('不限制')
                box.setEnabled(key == 'dbs_workers' or config.enhancement in RESTART_METHODS)
                self.params[key] = box
                fields.addRow(PARAMETER_HELP[key][0], box)
            if config.enhancement == MULTISCALE:
                active = self.multiscale_options['dbs_active']
                active.toggled.connect(self.params['dbs_interval'].setEnabled)
                self.params['dbs_interval'].setEnabled(active.isChecked())
                strict = self.multiscale_options['dbs_strict_start']
                strict.setEnabled(not config.dbs_random_start)
                if not config.dbs_random_start:
                    strict.toggled.connect(self.params['dbs_starts'].setDisabled)
                    self.params['dbs_starts'].setDisabled(strict.isChecked())
        for key, name in (('explore_pass_s21_db', '通带S21最多下降 / dB'),
                          ('explore_pass_s11_db', '通带S11最多升高 / dB'),
                          ('explore_upper_stop_db', '高侧S21最多升高 / dB')):
            box = QDoubleSpinBox()
            box.setRange(0, 30)
            box.setDecimals(2)
            box.setValue(getattr(config, key))
            self.params[key] = box
            fields.addRow(name, box)
        self.external_seeds = QCheckBox('允许加入项目预设起点')
        self.external_seeds.setChecked(config.genetic_external_seeds)
        fields.addRow('遗传父代来源', self.external_seeds)
        self.restarts = QCheckBox('启用停滞回退与随机扰动')
        self.restarts.setChecked(config.restart_enabled)
        fields.addRow('回退探索', self.restarts)
        for key, name in (
                ('genetic_population', '遗传种群上限'), ('map_bins', '多样性地图每轴格数'), ('genetic_trials', '每批遗传试算'),
                ('genetic_patience', '瓶颈停滞试算数'), ('refinement_trials', '每批精修候选数'),
                ('tabu_tenure', '禁忌期限 / 接受步'), ('escape_steps', '跳出接受步预算'),
                ('restart_patience', '回退前停滞试算数'), ('restart_candidates', '每次回退扰动候选数'),
                ('restart_batches', '回退最大重试批数')):
            box = QSpinBox()
            box.setRange(2 if key in ('genetic_population', 'map_bins') else 0 if key == 'escape_steps' else 1,
                         20 if key == 'map_bins' else 100000 if key in ('restart_patience', 'genetic_patience') else 10000)
            box.setValue(getattr(config, key))
            self.params[key] = box
            fields.addRow(name, box)
        for key, name, minimum in (('paper_workers', '论文GA · 候选进程', 1),
                                    ('paper_population', '论文GA · 种群数', 4),
                                    ('paper_generations', '论文GA · 代数', 1),
                                    ('paper_tournament', '论文GA · 锦标赛规模', 2),
                                    ('paper_elites', '论文GA · 精英数', 1)):
            box = QSpinBox()
            box.setRange(minimum, 61 if key == 'paper_workers' else 16384)
            box.setValue(getattr(config, key))
            box.setEnabled(config.enhancement == 'paper_ga' and (key != 'paper_workers' or structure == PLANAR))
            self.params[key] = box
            fields.addRow(name, box)
        for key in ('restart_patience', 'restart_candidates', 'restart_batches'):
            self.params[key].setEnabled(self.restarts.isChecked())
            self.restarts.toggled.connect(self.params[key].setEnabled)
        for key, name in (('island_weight', '每个浮置岛罚分'), ('max_excursion', '最大允许变差'),
                          ('temperature', '退火初温'), ('cooling', '退火冷却比例'),
                          ('paper_mutation_start', '论文GA · 起始变异率'),
                          ('paper_mutation_end', '论文GA · 最终变异率'),
                          ('paper_initial_density', '论文GA · 金属概率下限'),
                          ('paper_density_max', '论文GA · 金属概率上限')):
            box = QDoubleSpinBox()
            box.setDecimals(4)
            if key == 'island_weight':
                box.setEnabled(config.allow_islands)
            box.setRange(.0001 if key in ('temperature', 'cooling', 'paper_initial_density') else 0,
                         1 if key == 'cooling' or key.startswith('paper_') else 1000)
            value = getattr(config, key)
            box.setValue(config.paper_initial_density if value is None else value)
            self.params[key] = box
            fields.addRow(name, box)
            if key.startswith('paper_'):
                density = key in ('paper_initial_density', 'paper_density_max')
                box.setEnabled(config.enhancement == 'paper_ga' or (self.dbs and density and config.dbs_random_start and not config.dbs_dual_growth))
                if self.dbs and density:
                    fields.labelForField(box).setText(name.replace('论文GA', '随机起点'))
        local = structure.local_search(config.tune_lc)
        method = config.enhancement
        relay = not local and method in LOCAL_METHODS and config.genetic_on_stall
        genetic = relay or (not local and method in ('genetic', 'nsga2', 'map_elites'))
        self.selection.setEnabled(relay)
        self.external_seeds.setEnabled(not structure.resonators and (genetic or (method == 'paper_ga' and not (config.paper_random_start or config.paper_inherit))))
        self.restarts.setEnabled(not local and method not in ('paper_ga', *DBS_METHODS))
        if not self.restarts.isEnabled():
            self.restarts.setChecked(False)
        self.connection.setEnabled(not structure.connected_only)
        self.params['genetic_patience'].setEnabled(relay)
        for key in ('genetic_population', 'genetic_trials', 'refinement_trials'):
            self.params[key].setEnabled(genetic)

        def update_bins():
            self.params['map_bins'].setEnabled(method == 'map_elites' or
                                                (relay and self.selection.currentData() == 'map_elites'))
        self.selection.currentIndexChanged.connect(update_bins)
        update_bins()
        self.params['tabu_tenure'].setEnabled(method == 'tabu')
        for key in ('escape_steps', 'max_excursion'):
            self.params[key].setEnabled(method in ('tabu', 'anneal'))
        for key in ('temperature', 'cooling'):
            self.params[key].setEnabled(method == 'anneal')
        if structure.resonators:
            self.external_seeds.setChecked(False)
            self.import_preset.setEnabled(False)
            bands.setEnabled(False)
            self.sampling.setReadOnly(True)
            self.sampling.setEnabled(False)
            self.preset_status.setText(f'{structure.label}使用固定带通目标和 {len(self._frequencies)} 个采样点。'
                                       '灰色选项不适用于当前结构或算法。')
        if method == MULTISCALE:
            def refresh_multiscale():
                visible = self.advanced.isChecked()
                for key, option in self.multiscale_options.items():
                    fields.setRowVisible(option, visible and (key != 'dbs_structural' or self.strategy.currentData() != 'legacy'))
                for key, field in self.params.items():
                    applicable = (key.startswith('dbs_')
                                  or (key == 'island_weight' and config.allow_islands)
                                  or (key in ('paper_initial_density', 'paper_density_max') and field.isEnabled()))
                    if key == 'dbs_restart_patience' and self.unlimited.isChecked():
                        applicable = False
                    fields.setRowVisible(field, visible and applicable)
                for field in (self.selection, self.restarts, self.external_seeds,
                              self.scoring, self.protect, self.bounded):
                    fields.setRowVisible(field, False)
            self.advanced.toggled.connect(lambda _: refresh_multiscale())
            self.strategy.currentIndexChanged.connect(lambda _: refresh_multiscale())
            self.unlimited.toggled.connect(lambda _: refresh_multiscale())
            refresh_multiscale()
        else:
            for key in ('tabu_tenure', 'escape_steps', 'max_excursion', 'temperature', 'cooling'):
                fields.setRowVisible(self.params[key], self.params[key].isEnabled())
            for key, field in self.params.items():
                if key.startswith('paper_'):
                    fields.setRowVisible(field, field.isEnabled())
        note = QLabel('支持贪心、禁忌、退火和固定支路 DBS。' if local else
                      '论文式 GA 单独使用专属参数，按繁殖代数结束，试算次数不限。')
        if self.dbs:
            note.setText('DBS 每次只接受严格改善，随后重新随机扫描。安全上限为 0 时运行至收敛。镜像组触及锁定区时整组跳过。')
        if method == 'dbs_two_stage':
            note.setText('上下对称搜索收敛后沿用最优版继续单像素 DBS。不满足对称条件时直接单像素。两阶段共用安全上限，0 表示不限。')
        if method == 'dbs_restart':
            note.setText('单像素 DBS 收敛后不立即停止：从历史最佳版做多像素成块/平移扰动跳出死胡同并再次运行单像素 DBS，连续指定轮数未刷新最佳或达到安全上限才停止。')
        if method == MULTISCALE:
            note.setText('全自动按传输、匹配和达标程度切换评分与批量，历史最佳固定评分。深度探索会延长分支调谐。'
                         '不限重启且无时限和预算时需手动停止。原有手动策略保留单次补频与首次改善。')
        if self.dbs:
            if config.dbs_symmetry_policy == 'force':
                note.setText('全程上下对称。镜像组触及锁定区时整组跳过，联合搜索和重启也保持对称。')
            elif config.dbs_symmetry_policy == 'staged' and method == 'dbs':
                note.setText('兼容时先上下对称扫描，整轮无改善后解除镜像。两阶段共用安全上限。')
            elif config.dbs_symmetry == 'none' and method == 'dbs_two_stage':
                note.setText('当前直接进行自由单像素搜索。如需先对称再解除，请选择“先对称后自由”和兼容起点。')
        if method == 'adaptive':
            scroll.hide()
            self.setWindowTitle('设计目标与采样')
            note.setText('普通及 BV 版从所设频点起步，自动补算最多 6 点。谐振器使用固定表。直通与保护在主窗口设置。')
        note.setWordWrap(True)
        layout.addWidget(note)
        self.buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        layout.addWidget(self.buttons)
        help_group = QGroupBox('参数说明 · 鼠标移到参数上查看')
        help_layout = QVBoxLayout(help_group)
        self.help = QTextBrowser()
        self.help.setMinimumWidth(270)
        self.help.setMaximumWidth(360)
        self.help.setOpenExternalLinks(False)
        help_layout.addWidget(self.help)
        columns.addWidget(help_group)
        self.help_keys = {}
        for key, widget in dict(kind=self.kind, multi_pass=self.multi_pass, multi_stop=self.multi_stop,
                                genetic_external_seeds=self.external_seeds,
                                scoring_mode=self.scoring,
                                protect_other_metrics=self.protect,
                                bounded_exploration=self.bounded,
                                dc_path_policy=self.connection,
                                genetic_selection=self.selection,
                                restart_enabled=self.restarts,
                                **self.boxes, **self.params, **self.multiscale_options).items():
            self.help_keys[widget] = key
            title, meaning, effect = PARAMETER_HELP[key]
            widget.setToolTip(f'{title}\n{meaning}\n\n{effect}')
            widget.setToolTipDuration(30000)
            widget.setAttribute(Qt.WidgetAttribute.WA_AlwaysShowToolTips)
            widget.installEventFilter(self)
            parent_form = form if key in ('kind', 'multi_pass', 'multi_stop') or key in self.boxes else fields
            text_label = parent_form.labelForField(widget)
            if text_label is not None:
                self.help_keys[text_label] = key
                text_label.setToolTip(widget.toolTip())
                text_label.setToolTipDuration(30000)
                text_label.installEventFilter(self)
        self.show_help('kind')
        for key in ('paper_initial_density', 'paper_density_max'):
            self.params[key].valueChanged.connect(self._validate)
        self.kind.currentIndexChanged.connect(self._preset)
        self._loading = True
        self.set_target(config.target)
        self._loading = False
        self._validate()

    def show_help(self, key):
        title, meaning, effect = PARAMETER_HELP[key]
        self.help.setHtml(f'<h3>{escape(title)}</h3><p>{escape(meaning)}</p>'
                          f'<h4>值变化会怎样？</h4><p>{escape(effect)}</p>')

    def eventFilter(self, obj, event):
        if event.type() in (QEvent.Type.Enter, QEvent.Type.FocusIn) and obj in self.help_keys:
            self.show_help(self.help_keys[obj])
        return super().eventFilter(obj, event)

    def set_target(self, target):
        self._loading = True
        self.kind.setCurrentIndex(self.kind.findData(target.kind))
        format_bands = lambda bands: ';'.join(f'{a:g}-{b:g}' for a, b in bands)
        self.multi_pass.setText(format_bands(target.pass_intervals))
        self.multi_stop.setText(format_bands(target.stopbands))
        a, b = target.span
        lo, hi = target.passband
        widths = [e-s for s, e in target.transitions]
        vals = dict(start=a, end=b, pass_low=lo, pass_high=hi,
                    width_low=widths[0], width_high=widths[-1],
                    s11=target.pass_s11_max_db, pass21=target.pass_s21_min_db, stop21=target.stop_s21_max_db)
        for key, value in vals.items():
            self.boxes[key].setValue(value)
        self._loading = False
        self._validate()

    def frequencies(self):
        from desktop.session import parse_frequencies
        if self.target() != self._sample_target:
            a, b = self.target().span
            values = self.target().sample_plan()
            self.sampling.setText(', '.join(f'{f:g}' for f in values))
            self._sample_target = self.target()
        return parse_frequencies(self.sampling.text(), self.target())

    def import_file(self, path):
        if self.structure.resonators:
            raise ValueError('当前谐振结构使用固定目标，不能替换。')
        t = presets.load_preset(path)
        # Validate before changing widgets; algorithm controls are untouched.
        widths = [b-a for a, b in t.transitions]
        values = dict(start=t.span[0], end=t.span[1], pass_low=t.passband[0], pass_high=t.passband[1],
                      width_low=widths[0], width_high=widths[-1], s11=t.pass_s11_max_db,
                      pass21=t.pass_s21_min_db, stop21=t.stop_s21_max_db)
        for key, value in values.items():
            if t.kind == 'multiband' and key in ('start', 'end', 'pass_low', 'pass_high', 'width_low', 'width_high'):
                continue
            box = self.boxes[key]
            if not box.minimum() <= value <= box.maximum() or abs(value-round(value, box.decimals())) > 1e-9:
                raise ValueError(f'预设目标 {key} 超出当前编辑器的范围或精度')
        from desktop.initial_target import align_frequencies
        # Import must also work while the currently edited bands are invalid.
        frequencies, _ = align_frequencies(self.sampling.text(), t)
        self.set_target(t)
        self._sample_target = t
        self.sampling.setText(', '.join(str(float(f)) for f in frequencies))
        self.preset_status.setText(f'已导入设计目标：{Path(path).name}\n算法、预算、种子及回退/遗传参数未导入；沿用当前采样并补齐频带边界。')

    def _import_file(self):
        path, _ = QFileDialog.getOpenFileName(self, '导入设计目标', str(self.preset_root or presets.PRESET_ROOT), '设计目标 (*.json)')
        if path:
            try:
                self.import_file(path)
            except (OSError, ValueError, TypeError) as exc:
                QMessageBox.warning(self, '无法导入预设', str(exc))

    def _save_file(self):
        try:
            path = presets.save_preset(self.target(), self.preset_root)
            self.preset_status.setText(f'已保存：{path}')
        except (OSError, ValueError, TypeError) as exc:
            QMessageBox.warning(self, '无法保存预设', str(exc))

    def _preset(self, *_):
        if getattr(self, '_loading', True):
            return
        kind = self.kind.currentData()
        preset = (FilterTarget('multiband', (0, 2.4), ((3.4, 6), (9, 20)),
                               passbands=((0, 2.4), (7, 8))) if kind == 'multiband' else
                  FilterTarget() if kind == 'lowpass' else
                  FilterTarget('highpass', (10, 20), ((.5, 8),)) if kind == 'highpass' else
                  FilterTarget('bandpass', (6, 10), ((.5, 4), (12, 20))))
        self.set_target(preset)

    def target(self):
        values = {key: box.value() for key, box in self.boxes.items()}
        a, b, lo, hi, wl, wh = (values[k] for k in ('start', 'end', 'pass_low', 'pass_high',
                                                    'width_low', 'width_high'))
        kind = self.kind.currentData()
        if kind == 'multiband':
            passed = parse_intervals(self.multi_pass.text())
            return FilterTarget(kind, passed[0], parse_intervals(self.multi_stop.text()),
                                values['s11'], values['pass21'], values['stop21'], passed)
        if kind == 'lowpass':
            pb, sb = (a, hi), ((hi+wh, b),)
        elif kind == 'highpass':
            pb, sb = (lo, b), ((a, lo-wl),)
        else:
            pb, sb = (lo, hi), ((a, lo-wl), (hi+wh, b))
        return FilterTarget(kind, pb, sb, values['s11'], values['pass21'], values['stop21'])

    def config(self, original):
        base = original
        params = {key: box.value() for key, box in self.params.items()}
        if original.enhancement == MULTISCALE:
            params.update(dbs_strategy=self.strategy.currentData(), dbs_auto_seed=self.auto_seed.isChecked(),
                          dbs_unlimited=self.unlimited.isChecked(), dbs_time_limit=self.seconds.value())
        params.update({key: box.isChecked() for key, box in self.multiscale_options.items()})
        if original.paper_density_max is None and params['paper_density_max'] == params['paper_initial_density']:
            params['paper_density_max'] = None
        keep_special = self.target() == FilterTarget()
        return replace(base, target=self.target(), scoring_mode=self.scoring.currentData(),
                       protect_other_metrics=self.protect.isChecked(),
                       bounded_exploration=self.bounded.isChecked() and self.scoring.currentData() == 'lower_stop_s21',
                       dc_path_policy=self.connection.currentData(),
                       matching_focus=base.matching_focus if keep_special else False,
                       genetic_external_seeds=self.external_seeds.isChecked(),
                       restart_enabled=self.restarts.isChecked(),
                       genetic_selection=self.selection.currentData(),
                       **params)

    def _validate(self, *_):
        if getattr(self, '_loading', True):
            return
        kind = self.kind.currentData()
        set_path_choices(self.connection, kind, self.connected, self.structure)
        lower = self.scoring.findData('lower_stop_s21')
        self.scoring.model().item(lower).setEnabled(kind == 'bandpass')
        if kind != 'bandpass' and self.scoring.currentIndex() == lower:
            self.scoring.setCurrentIndex(self.scoring.findData('all'))
        exploring = not self.dbs and kind == 'bandpass' and self.scoring.currentData() == 'lower_stop_s21'
        self.bounded.setEnabled(exploring)
        for key in ('explore_pass_s21_db', 'explore_pass_s11_db', 'explore_upper_stop_db'):
            self.params[key].setEnabled(exploring)
        multi = kind == 'multiband'
        self.multi_pass.setEnabled(multi)
        self.multi_stop.setEnabled(multi)
        for key in ('start', 'end'):
            self.boxes[key].setEnabled(not multi)
        for key, enabled in (('pass_low', kind != 'lowpass'), ('pass_high', kind != 'highpass'),
                              ('width_low', kind != 'lowpass'), ('width_high', kind != 'highpass')):
            self.boxes[key].setEnabled(enabled and not multi)
        try:
            target = self.target()
            if not 0 < self.params['paper_initial_density'].value() <= self.params['paper_density_max'].value() < 1:
                raise ValueError('初始金属概率须满足 0 < 下限 ≤ 上限 < 1')
            if self.scoring.currentData() == 'lower_stop_s21' and target.kind != 'bandpass':
                raise ValueError('低侧零点探索仅适用于带通；请切换评分模式或目标类型')
            text = describe_target(target, self.connection.currentData(), has_bv=self.structure != PLANAR) + '\n过渡带宽：' + ' / '.join(
                f'{b-a:g} GHz' for a, b in target.transitions)
            good = True
        except ValueError as exc:
            text, good = str(exc), False
        self.info.setText(text)
        self.info.setStyleSheet('color:#264d44' if good else 'color:#a83242')
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setEnabled(good)
