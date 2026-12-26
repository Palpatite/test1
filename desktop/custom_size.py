"""Manual plain-grid profiles and verified first-use PNGF preparation."""
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PySide6.QtWidgets import QDialog, QDialogButtonBox, QFormLayout, QLabel, QSpinBox

from desktop.profiles import custom_geometry, save_custom
from geometry.pixel_design import initial_grid, baseline_directory, export
from simulation.mom_global_pngf import Store, build, table_directory


def table_bytes(g):
    rows, cols = g['rows_y'], g['columns_x']
    branches = 2*rows*cols - rows - cols + (6 if g['feed']['length'] else 0) + (2 if rows%2 else 4)
    # Three NumPy files, each with a 128-byte header.
    return 3*128 + 16*(branches+2)**2 + 8*branches**2 + 8*(branches+2)


def check_capacity(g, directory):
    size = table_bytes(g)
    if size > shutil.disk_usage(directory).free:
        raise ValueError('磁盘空间不足，请减小网格或释放空间')
    # The dense matrices alone must fit in physical memory.
    import sys
    if sys.platform == 'win32':
        import ctypes
        status = (ctypes.c_ulonglong * 8)()
        status[0] = ctypes.sizeof(status)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(status) and size > status[2]:
            raise ValueError('仅物理表已超过当前可用内存，请减小网格或释放内存')


class CustomSizeDialog(QDialog):
    def __init__(self, current, parent=None):
        super().__init__(parent)
        self.setWindowTitle('自定义尺寸 · 普通像素版图')
        form = QFormLayout(self)
        self.material = current['substrate']['material']
        form.addRow('衬底', QLabel(self.material + '   ·   无 BV / 无固定支路'))
        self.rows, self.cols, self.pitch = QSpinBox(), QSpinBox(), QSpinBox()
        for label, box, minimum, maximum, value in (
                ('行数 Y', self.rows, 2, 10000, current['rows_y']),
                ('列数 X', self.cols, 4, 14000, current['columns_x']),
                ('像素边长', self.pitch, 1, 999, round(current['pixel_size']*1000))):
            box.setRange(minimum, maximum)
            box.setValue(value)
            form.addRow(label, box)
            box.valueChanged.connect(self.update_size)
        self.pitch.setSuffix(' μm')
        self.dimensions, self.info = QLabel(), QLabel()
        form.addRow('设计区宽 × 高', self.dimensions)
        form.addRow(self.info)
        self.buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        self.ok = self.buttons.button(QDialogButtonBox.StandardButton.Ok)
        self.ok.setText('应用尺寸')
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        form.addRow(self.buttons)
        self.setMinimumWidth(410)
        self.update_size()

    def update_size(self):
        r, c, p = self.rows.value(), self.cols.value(), self.pitch.value()
        self.dimensions.setText(f'{c*p/1000:g} × {r*p/1000:g} mm   ·   {r*c:,} 格')
        try:
            g = self.profile = custom_geometry(self.material, r, c, p)
            table = table_directory(g)
            feed = g['feed']
            detail = (f"馈宽 {feed['width_nominal']*1000:g} μm · 馈长 {feed['length']*1000:g} μm"
                      f" · 焊盘 {feed['pad_size']*1000:g} μm")
            if (table/'manifest.json').is_file():
                action = '开始时核对已有 PNGF'
            else:
                check_capacity(g, table.parent.parent)
                action = '点击「开始」后自动建表、校验并优化'
            self.info.setText(f'{detail}\nPNGF 约 {table_bytes(g)/2**20:,.1f} MiB，求解另需内存。\n{action}')
            self.ok.setEnabled(True)
        except (OSError, ValueError) as exc:
            self.info.setText(str(exc))
            self.ok.setEnabled(False)

    def accept(self):
        try:
            save_custom(self.profile)
        except (OSError, ValueError) as exc:
            self.info.setText(str(exc))
            return
        super().accept()


def starting_grid(g, disconnected):
    folder = baseline_directory(g)/('gap' if disconnected else 'straight')
    path = folder/'grid.json'
    if not path.exists():
        grid = initial_grid(g)
        if disconnected:
            from optimization.pngf_dbs_search import template_mask
            grid = template_mask(g, 'gap').astype(int).tolist()
        export(g, grid, folder)
    return path


def prepare_table(g, table, report, stopped):
    from desktop.prepare_experiment import validate_sample
    if stopped():
        return
    table = Path(table)
    if (table/'manifest.json').is_file():
        Store(table, g)
        return
    if table.exists() and any(table.iterdir()):
        raise ValueError(f'PNGF 目录缺少 manifest.json，请检查已有文件：{table}')
    table.parent.mkdir(parents=True, exist_ok=True)
    check_capacity(g, table.parent)
    report('正在构建全域 PNGF · 停止请求将在建表后生效')
    with TemporaryDirectory(dir=table.parent, prefix='building_') as tmp:
        staged = Path(tmp)/'table'
        manifest = build(staged, g)
        if stopped():
            return
        report('正在校验 PNGF · 三频点直接求解与局部翻转')
        check, _, _ = validate_sample(Store(staged, g), g, np.array(initial_grid(g), bool),
                                      np.array([.5, 8., 20.]), 'straight_baseline', True)
        check['identity'] = manifest['identity']
        (staged/'validation.json').write_text(json.dumps(check, indent=2), encoding='utf8')
        if table.is_dir() and not any(table.iterdir()):
            table.rmdir()
        if not table.exists():
            staged.rename(table)
        Store(table, g)
