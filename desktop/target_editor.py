"""Filter-band and search-parameter editor, with transition widths in GHz."""
from dataclasses import replace
from html import escape
from pathlib import Path
from PySide6.QtCore import QEvent, Qt

from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFormLayout,
                               QGroupBox, QHBoxLayout, QLabel, QSpinBox, QTextBrowser, QVBoxLayout,
                               QFileDialog, QLineEdit, QMessageBox, QPushButton)

from optimization.filter_target import FilterTarget
from desktop import presets


PARAMETER_HELP = {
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
    'kind': ('目标类型', '低通让低频通过，带通只让中间一段通过，高通让高频通过。',
             '切换类型会加载示例指标。仅带通禁止输入输出之间的连续金属直通路径，通过耦合传输；低通和高通保留两端连通约束。'),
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
    'island_weight': ('每个浮置岛罚分', '未接到馈电网络的多格金属岛，每个给总分增加多少。',
                      '调大更倾向减少岛的数量；调小容许保留更多岛。设 0 只取消罚分，不取消单格孤岛禁令，也不自动删除金属。'),
    'max_excursion': ('最大允许变差', '禁忌、退火及回退探索时，候选相对历史最佳允许差多少评分单位。',
                      '调大敢走更差的中间状态，调小更保守。单位是当前评分，不是 dB，也不是允许放宽多少电气指标；低频达标锁仍然生效。'),
    'temperature': ('退火初温', '退火开始时接受暂时变差候选的意愿。',
                    '调大更可能接受变差、探索更广；调小更像贪心。只有退火模式使用，也不会越过硬拓扑约束。'),
    'cooling': ('退火冷却比例', '每个退火探索步后，温度乘以这个比例，范围为大于 0 到 1。',
                '越接近 1，降温越慢、探索更久；越小降温越快；等于 1 不降温。只有退火模式使用。'),
}


def describe_target(t):
    kind = dict(lowpass='低通', bandpass='带通', highpass='高通')[t.kind]
    band = lambda b: f'{b[0]:g}–{b[1]:g}'
    stop = ' / '.join(band(b) for b in t.stopbands)
    return (f'{kind} · 通带 {band(t.passband)} GHz · 阻带 {stop} GHz · '
            f'通带 S11≤{t.pass_s11_max_db:g} / S21≥{t.pass_s21_min_db:g} dB · '
            f'阻带 S21≤{t.stop_s21_max_db:g} dB · '
            + ('拓扑：两端无金属直通路径' if t.kind == 'bandpass' else '拓扑：两端金属连通'))


class TargetEditor(QDialog):
    def __init__(self, config, parent=None, *, frequencies=None):
        super().__init__(parent)
        self._sample_target = config.target
        self._frequencies = tuple(frequencies) if frequencies is not None else tuple(
            sorted(set((.5, *range(1, 21), *config.target.endpoints))))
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
        for key, name in (('lowpass', '低通'), ('bandpass', '带通'), ('highpass', '高通')):
            self.kind.addItem(name, key)
        form.addRow('目标类型', self.kind)
        self.boxes = {}
        for name, label, lo, hi in (
                ('start', '频率范围下限 / GHz', .001, 19.999),
                ('end', '频率范围上限 / GHz', .002, 20),
                ('pass_low', '通带下限 / GHz', .001, 20),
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
        columns.addWidget(group)
        self.selection = QComboBox()
        self.selection.addItem('NSGA-II 多目标', 'nsga2')
        self.selection.addItem('普通遗传', 'scalar')
        self.selection.addItem('MAP-Elites 结构多样性', 'map_elites')
        self.selection.setCurrentIndex(self.selection.findData(config.genetic_selection))
        fields.addRow('接力遗传选择', self.selection)
        self.params = {}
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
        for key in ('restart_patience', 'restart_candidates'):
            self.params[key].setEnabled(self.restarts.isChecked())
            self.restarts.toggled.connect(self.params[key].setEnabled)
        for key, name in (('island_weight', '每个浮置岛罚分'), ('max_excursion', '最大允许变差'),
                          ('temperature', '退火初温'), ('cooling', '退火冷却比例')):
            box = QDoubleSpinBox()
            box.setDecimals(4)
            box.setRange(.0001 if key in ('temperature', 'cooling') else 0, 1 if key == 'cooling' else 1000)
            box.setValue(getattr(config, key))
            self.params[key] = box
            fields.addRow(name, box)
        note = QLabel('仅设置目标和搜索参数，不改材料、端口或 PNGF 表。\n'
                      '带通同时约束两侧阻带；过渡带不评分。')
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
        for key, widget in dict(kind=self.kind, genetic_external_seeds=self.external_seeds,
                                genetic_selection=self.selection,
                                restart_enabled=self.restarts,
                                **self.boxes, **self.params).items():
            self.help_keys[widget] = key
            title, meaning, effect = PARAMETER_HELP[key]
            widget.setToolTip(f'{title}\n{meaning}\n\n{effect}')
            widget.setToolTipDuration(30000)
            widget.setAttribute(Qt.WidgetAttribute.WA_AlwaysShowToolTips)
            widget.installEventFilter(self)
            parent_form = form if key == 'kind' or key in self.boxes else fields
            text_label = parent_form.labelForField(widget)
            if text_label is not None:
                self.help_keys[text_label] = key
                text_label.setToolTip(widget.toolTip())
                text_label.setToolTipDuration(30000)
                text_label.installEventFilter(self)
        self.show_help('kind')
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
            values = sorted(set((*self.target().endpoints, *(f for f in (.5, *range(1, 21)) if a <= f <= b))))
            self.sampling.setText(', '.join(f'{f:g}' for f in values))
            self._sample_target = self.target()
        return parse_frequencies(self.sampling.text(), self.target())

    def import_file(self, path):
        t = presets.load_preset(path)
        # Validate before changing widgets; algorithm controls are untouched.
        widths = [b-a for a, b in t.transitions]
        values = dict(start=t.span[0], end=t.span[1], pass_low=t.passband[0], pass_high=t.passband[1],
                      width_low=widths[0], width_high=widths[-1], s11=t.pass_s11_max_db,
                      pass21=t.pass_s21_min_db, stop21=t.stop_s21_max_db)
        for key, value in values.items():
            box = self.boxes[key]
            if not box.minimum() <= value <= box.maximum() or abs(value-round(value, box.decimals())) > 1e-9:
                raise ValueError(f'预设目标 {key} 超出当前编辑器的范围或精度')
        frequencies = self.frequencies()
        a, b = t.span
        frequencies = sorted(set((*t.endpoints, *(f for f in frequencies if a <= f <= b))))
        self.set_target(t)
        self._sample_target = t
        self.sampling.setText(', '.join(str(float(f)) for f in frequencies))
        self.preset_status.setText(f'已导入设计目标：{Path(path).name}\n算法、预算、种子及回退/遗传参数未导入；沿用当前采样并补齐频带边界。')

    def _import_file(self):
        path, _ = QFileDialog.getOpenFileName(self, '导入设计目标', str(presets.PRESET_ROOT), '设计目标 (*.json)')
        if path:
            try:
                self.import_file(path)
            except (OSError, ValueError, TypeError) as exc:
                QMessageBox.warning(self, '无法导入预设', str(exc))

    def _save_file(self):
        try:
            path = presets.save_preset(self.target())
            self.preset_status.setText(f'已保存：{path}')
        except (OSError, ValueError, TypeError) as exc:
            QMessageBox.warning(self, '无法保存预设', str(exc))

    def _preset(self, *_):
        if getattr(self, '_loading', True):
            return
        kind = self.kind.currentData()
        preset = (FilterTarget() if kind == 'lowpass' else
                  FilterTarget('highpass', (10, 20), ((.5, 8),)) if kind == 'highpass' else
                  FilterTarget('bandpass', (6, 10), ((.5, 4), (12, 20))))
        self.set_target(preset)

    def target(self):
        values = {key: box.value() for key, box in self.boxes.items()}
        a, b, lo, hi, wl, wh = (values[k] for k in ('start', 'end', 'pass_low', 'pass_high',
                                                    'width_low', 'width_high'))
        kind = self.kind.currentData()
        if kind == 'lowpass':
            pb, sb = (a, hi), ((hi+wh, b),)
        elif kind == 'highpass':
            pb, sb = (lo, b), ((a, lo-wl),)
        else:
            pb, sb = (lo, hi), ((a, lo-wl), (hi+wh, b))
        return FilterTarget(kind, pb, sb, values['s11'], values['pass21'], values['stop21'])

    def config(self, original):
        base = original
        keep_special = self.target() == FilterTarget()
        return replace(base, target=self.target(), lowband_first=base.lowband_first if keep_special else False,
                       matching_focus=base.matching_focus if keep_special else False,
                       genetic_external_seeds=self.external_seeds.isChecked(),
                       restart_enabled=self.restarts.isChecked(),
                       genetic_selection=self.selection.currentData(),
                       **{key: box.value() for key, box in self.params.items()})

    def _validate(self, *_):
        if getattr(self, '_loading', True):
            return
        kind = self.kind.currentData()
        for key, enabled in (('pass_low', kind != 'lowpass'), ('pass_high', kind != 'highpass'),
                              ('width_low', kind != 'lowpass'), ('width_high', kind != 'highpass')):
            self.boxes[key].setEnabled(enabled)
        try:
            target = self.target()
            text = describe_target(target) + '\n过渡带宽：' + ' / '.join(
                f'{b-a:g} GHz' for a, b in target.transitions)
            good = True
        except ValueError as exc:
            text, good = str(exc), False
        self.info.setText(text)
        self.info.setStyleSheet('color:#264d44' if good else 'color:#a83242')
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setEnabled(good)
