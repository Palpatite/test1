"""Choose only the physical geometry and verified BV placement, never a mask."""
from pathlib import Path

from PySide6.QtWidgets import QComboBox, QDialog, QDialogButtonBox, QFormLayout, QLabel

from desktop.model_selection import resolve_model
from desktop.profiles import active_geometries
from geometry.pixel_design import load_geometry


class RandomStartDialog(QDialog):
    def __init__(self, records, parent=None, *, geometry=None, model=None):
        super().__init__(parent)
        self.setWindowTitle('起点 · 尺寸与 BV' if geometry else '论文式 GA · 全随机新建')
        self.initial_geometry = geometry
        self.initial_model = model
        self.records = records
        form = QFormLayout(self)
        self.size_choice = QComboBox()
        for g in active_geometries(load_geometry):
            self.size_choice.addItem(f"{g['rows_y']}×{g['columns_x']} · {g['pixel_size']*1000:g} μm", g)
            if g == geometry:
                self.size_choice.setCurrentIndex(self.size_choice.count()-1)
        self.bv = QComboBox()
        form.addRow('行列数与像素边长', self.size_choice)
        form.addRow('接地孔', self.bv)
        form.addRow(QLabel('仅复用已验证的 BV 孔位。点击开始后进行优化。'))
        self.notice = QLabel()
        form.addRow(self.notice)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)
        self.size_choice.currentIndexChanged.connect(self.refresh)
        self.refresh()

    def refresh(self):
        g = self.size_choice.currentData()
        self.bv.clear()
        self.bv.addItem('无 BV')
        errors, seen = [], set()
        records = self.records
        if records is None:
            from desktop.archive import random_records
            from desktop.result_files import results_directory
            records = random_records(Path(str(results_directory(g)) + '_BV'), [g], errors)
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
