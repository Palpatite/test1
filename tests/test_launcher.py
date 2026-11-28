"""Startup failures must produce a readable log and an explicit notification."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from desktop.launcher import launch


class LauncherTests(unittest.TestCase):
    def test_missing_dependency_is_logged_and_reported(self):
        with TemporaryDirectory() as tmp:
            notices = []
            with patch('desktop.launcher.importlib.import_module', side_effect=ImportError('missing dependency')):
                self.assertEqual(launch(log_root=tmp, report=notices.append), 1)
            log, = Path(tmp).glob('*.log')
            self.assertIn('ImportError: missing dependency', log.read_text(encoding='utf-8'))
            self.assertEqual(len(notices), 1)
            self.assertIn(str(log), notices[0])

    def test_success_calls_entry_once_and_captures_output(self):
        with TemporaryDirectory() as tmp:
            calls, notices = [], []

            def entry():
                calls.append(True)
                print('entry ready')
                return 0

            self.assertEqual(launch(entry, tmp, notices.append), 0)
            self.assertEqual(calls, [True])
            self.assertFalse(notices)
            log, = Path(tmp).glob('*.log')
            self.assertIn('entry ready', log.read_text(encoding='utf-8'))
