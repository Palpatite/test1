"""Saved reports must name the right S entry, frequency, band and provenance."""
import csv
from dataclasses import asdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from desktop.sparameter_report import summarize, export_report
from optimization.filter_target import FilterTarget


class SParameterReportTests(unittest.TestCase):
    def samples(self):
        f = np.array([20, .5, 8, 10, 4.])
        s = np.zeros((len(f), 2, 2), complex)
        s[:, 0, 0] = 10**(np.array([-8, -18, -12, -9, -20])/20)
        s[:, 1, 0] = 10**(np.array([-25, -.5, -2, -17, -1])/20)
        s[:, 0, 1] = .123+.234j
        s[:, 1, 1] = -.31+.11j
        return f, s

    def test_worst_points_use_correct_entry_band_and_actual_frequency(self):
        f, s = self.samples()
        report = summarize(f, s, FilterTarget(), 'PNGF samples')
        for row, value, freq in zip(report['metrics'], (-12, -2, -17), (8, 8, 10)):
            self.assertAlmostEqual(row['value_db'], value)
            self.assertEqual(row['frequency_ghz'], freq)
            self.assertFalse(row['passed'])
            self.assertLess(row['margin_db'], 0)
        self.assertFalse(report['sampled_requirements_passed'])

    def test_bandpass_checks_both_stopbands_and_missing_samples_are_not_pass(self):
        t = FilterTarget('bandpass', (6, 8), ((.5, 4), (10, 20)))
        f, s = self.samples()
        r = summarize(f, s, t)
        self.assertEqual(len(r['metrics']), 4)
        self.assertEqual(r['metrics'][2]['frequency_ghz'], .5)
        self.assertEqual(r['metrics'][3]['frequency_ghz'], 10)
        missing = summarize([8], s[2:3], t)
        self.assertIsNone(missing['metrics'][2]['passed'])
        self.assertIsNone(missing['sampled_requirements_passed'])

    def test_all_complex_entries_csv_sorted_and_human_report_agree(self):
        f, s = self.samples()
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            report = export_report(out, f, s, asdict(FilterTarget()), 'PNGF optimization samples', 'test snapshot', 50)
            self.assertGreater((out/'s_parameters.png').stat().st_size, 10000)
            with (out/'s_parameters.csv').open(encoding='utf-8-sig', newline='') as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([float(r['frequency_GHz']) for r in rows], sorted(f))
            for r in rows:
                i = list(f).index(float(r['frequency_GHz']))
                for name, a, b in [('S11', 0, 0), ('S21', 1, 0), ('S12', 0, 1), ('S22', 1, 1)]:
                    value = complex(float(r[name+'_real']), float(r[name+'_imag']))
                    self.assertEqual(value, s[i, a, b])
                    self.assertAlmostEqual(float(r[name+'_dB']), 20*np.log10(abs(value)))
                    self.assertAlmostEqual(float(r[name+'_phase_deg']), np.angle(value, deg=True))
            saved = json.loads((out/'s_parameters_summary.json').read_text(encoding='utf-8'))
            self.assertEqual(saved, json.loads(json.dumps(report)))
            note = (out/'S参数说明.md').read_text(encoding='utf-8')
            self.assertIn('S11', note)
            self.assertIn('未达标', note)
            self.assertIn('不等于全频带或ADS验证达标', note)

    def test_highpass_keeps_pass_and_stop_directions(self):
        f, s = self.samples()
        t = FilterTarget('highpass', (10, 20), ((.5, 8),))
        r = summarize(f, s, t)
        self.assertEqual([x['requirement'] for x in r['metrics']], ['<=', '>=', '<='])
        self.assertEqual(r['metrics'][1]['frequency_ghz'], 20)
        self.assertEqual(r['metrics'][2]['frequency_ghz'], .5)

    def test_invalid_samples_rejected(self):
        f, s = self.samples()
        for bad in ([1]*5, [0, 1, 2, 3, 4], [np.nan, 1, 2, 3, 4]):
            with self.assertRaises(ValueError):
                summarize(bad, s)
        s[0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            summarize(f, s)
