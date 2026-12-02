import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class CLITests(unittest.TestCase):
    def call(self, *args):
        return subprocess.run([sys.executable, '-m', 'chembench', *args], capture_output=True, text=True)

    def test_list_works_without_gpu_dependencies(self):
        p = self.call('list', '--json')
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(len(json.loads(p.stdout)), 26)

    def test_unknown_operator_fails(self):
        p = self.call('run', '--operators', 'made_up')
        self.assertNotEqual(p.returncode, 0)

    def test_reject_invalid_config_before_loading_gpu(self):
        with tempfile.TemporaryDirectory() as d:
            c = Path(d) / 'config.json'
            c.write_text(json.dumps({'repeats': 0}))
            p = self.call('run', '--config', str(c))
            self.assertNotEqual(p.returncode, 0)
            self.assertIn('repeats', p.stderr)

    def test_empty_selection_is_not_success(self):
        p = self.call('run', '--suite', 'est', '--operators', 'rotation')
        self.assertNotEqual(p.returncode, 0)

    def test_reject_csv_output_that_would_overwrite_json(self):
        p = self.call('run', '--operators', 'linear', '--output', 'results/collision.csv')
        self.assertNotEqual(p.returncode, 0)
        self.assertIn('output', p.stderr)

    def test_seed_type_is_validated(self):
        with tempfile.TemporaryDirectory() as d:
            c = Path(d) / 'bad.json'
            c.write_text(json.dumps({'seed': True}))
            p = self.call('run', '--config', str(c))
            self.assertNotEqual(p.returncode, 0)
            self.assertIn('seed', p.stderr)


if __name__ == '__main__': unittest.main()
