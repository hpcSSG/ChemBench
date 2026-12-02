"""Verify the vendored upstream snapshot without optional GPU dependencies."""
import ast
import hashlib
import json
from pathlib import Path
import unittest
import sys

ROOT = Path(__file__).resolve().parents[1] / 'third_party' / 'nvalchemi-toolkit-ops'


class NvalchemiSnapshotTests(unittest.TestCase):
    def test_snapshot_files_match_manifest(self):
        manifest = json.loads((ROOT / 'UPSTREAM.json').read_text(encoding='utf-8'))
        self.assertEqual(manifest['commit'], '834ba91060b51aa944571a5f84c7321dfd915cfd')
        self.assertGreater(len(manifest['files']), 40)
        for path, expected in manifest['files'].items():
            with self.subTest(path=path):
                self.assertEqual(hashlib.sha256((ROOT / path).read_bytes()).hexdigest(), expected)

    @unittest.skipUnless(sys.version_info >= (3, 11), 'upstream requires Python 3.11+')
    def test_python_sources_parse(self):
        for path in (ROOT / 'benchmarks').rglob('*.py'):
            with self.subTest(path=path):
                ast.parse(path.read_text(encoding='utf-8'), filename=str(path))

    def test_runtime_helper_and_license_are_present(self):
        self.assertTrue((ROOT / 'examples/dispersion/utils.py').is_file())
        self.assertIn('Apache License', (ROOT / 'LICENSE').read_text(encoding='utf-8'))
        for entry in ('benchmark_suite.py', 'neighborlist/benchmark_neighborlist.py',
                      'interactions/electrostatics/benchmark_electrostatics.py',
                      'dynamics/benchmark_md_single.py', 'segment_ops/benchmark_segment_ops.py'):
            self.assertTrue((ROOT / 'benchmarks' / entry).is_file())
