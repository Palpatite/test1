"""Choose only the physical geometry and verified BV placement, never a mask."""
from pathlib import Path

from PySide6.QtCore import QSignalBlocker
from PySide6.QtWidgets import QComboBox, QDialog, QDialogButtonBox, QFormLayout, QLabel, QPushButton

from desktop.model_selection import resolve_model
from desktop.profiles import active_geometries, active_substrates
from geometry.pixel_design import load_geometry


class RandomStartDialog(QDialog):
    def __init__(self, records, parent=None, *, geometry=None, model=None):
        super().__init__(parent)
        self.setWindowTitle('起点 · 衬底、尺寸与 BV' if geometry else '论文式 GA · 全随机新建')
        self.initial_geometry = geometry
        self.initial_model = model
        self.records = records
        form = QFormLayout(self)
        self.substrate_choice = QComboBox()
        current_sub = ((geometry or {}).get('substrate') or {}).get('material') or 'SiC'
        for name in active_substrates(load_geometry):
            self.substrate_choice.addItem(name, name)
            if name == current_sub:
                self.substrate_choice.setCurrentIndex(self.substrate_choice.count()-1)
        self.size_choice = QComboBox()
        self.bv = QComboBox()
        form.addRow('衬底工艺', self.substrate_choice)
        self.custom_size = QPushButton('自定义尺寸…')
        self.custom_size.clicked.connect(self.choose_custom)
        form.addRow('行列数与像素边长', self.size_choice)
        form.addRow('', self.custom_size)
        form.addRow('接地孔', self.bv)
        form.addRow(QLabel('仅复用已验证的 BV 孔位。点击开始后进行优化。'))
        self.notice = QLabel()
        form.addRow(self.notice)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)
        self._populate_sizes(geometry)
        self.substrate_choice.currentIndexChanged.connect(self._substrate_changed)
        self.size_choice.currentIndexChanged.connect(self.refresh)
        self.refresh()

    def choose_custom(self):
        from desktop.custom_size import CustomSizeDialog
        dialog = CustomSizeDialog(self.size_choice.currentData(), self)
        if dialog.exec():
            self._populate_sizes(dialog.profile)
            self.refresh()

    def _populate_sizes(self, preferred=None):
        key = (preferred['rows_y'], preferred['columns_x'], preferred['pixel_size']) if preferred else None
        substrate = self.substrate_choice.currentData()
        with QSignalBlocker(self.size_choice):
            self.size_choice.clear()
            for g in active_geometries(load_geometry, substrate=substrate):
                self.size_choice.addItem(f"{g['rows_y']}×{g['columns_x']} · {g['pixel_size']*1000:g} μm", g)
                if g == preferred or (key and (g['rows_y'], g['columns_x'], g['pixel_size']) == key):
                    self.size_choice.setCurrentIndex(self.size_choice.count()-1)

    def _substrate_changed(self):
        self._populate_sizes(self.size_choice.currentData())
        self.refresh()

    def refresh(self):
        g = self.size_choice.currentData()
        self.bv.clear()
        self.bv.addItem('无 BV')
        if g is None:
            self.notice.clear()
            return
        errors, seen = [], set()
        records = self.records
        if records is None:
            from desktop.archive import random_records
            from desktop.result_files import results_directory
            bv_root = Path(str(results_directory(g)) + '_BV')
            records = random_records(bv_root, [g], errors) if bv_root.is_dir() else ()
        if self.initial_model is not None and self.initial_geometry == g:
            self.bv.addItem('当前 BV 孔位', self.initial_model)
            self.bv.setCurrentIndex(1)
        for record in records:
            if not (record.random_seed and record.compatible and record.geometry == g
                    and record.structure.endswith(' BV') and record.structure not in seen):
                continue
            try:
                model = resolve_model(record.checkpoint, g)
                model.check_cache(g)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                errors.append(str(exc))
                continue
            seen.add(record.structure)
            if self.initial_model and model.settings == self.initial_model.settings:
                self.bv.setItemText(1, f'{record.structure} · 当前孔位')
                continue
            self.bv.addItem(f'{record.structure} · 固定孔位', model)
        self.notice.setText('部分孔位未通过缓存检查，悬停查看详情' if errors else '')
        self.notice.setToolTip(chr(10).join(errors))
