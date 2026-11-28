"""Windowless desktop entry point with persistent startup diagnostics."""
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime
import importlib
import os
from pathlib import Path
import traceback


def show_error(message):
    import ctypes
    ctypes.windll.user32.MessageBoxW(None, message, 'test1 启动失败', 0x10)


def launch(main=None, log_root=None, report=show_error):
    root = Path(log_root) if log_root is not None else Path(__file__).resolve().parents[1]/'output'/'startup'
    root.mkdir(parents=True, exist_ok=True)
    path = root/f'startup-{datetime.now():%Y%m%d-%H%M%S-%f}-{os.getpid()}.log'
    with path.open('w', encoding='utf-8', buffering=1) as stream:
        with redirect_stdout(stream), redirect_stderr(stream):
            print(f'test1 startup PID={os.getpid()}')
            try:
                entry = main if main is not None else importlib.import_module('desktop.app').main
                return entry()
            except Exception as exc:
                traceback.print_exc()
                stream.flush()
                report(f'界面启动失败：{type(exc).__name__}: {exc}\n\n错误日志：{path}')
                return 1


if __name__ == '__main__':
    raise SystemExit(launch())
