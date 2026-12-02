from pathlib import Path
import tempfile
import unittest
from chembench.application import command, load_lock
from unittest.mock import patch


class ApplicationTests(unittest.TestCase):
    def test_lock_pins_full_commits(self):
        lock = load_lock()
        self.assertEqual(set(lock), {'fastpo', 'fastest', 'fasteq'})
        for row in lock.values():
            self.assertRegex(row['commit'], r'^[0-9a-f]{40}$')

    def test_forwarded_arguments_remain_literal(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            folder = root / 'fastest' / 'benchmark' / 'cuest'
            folder.mkdir(parents=True)
            (folder / 'run_suite.py').touch()
            with patch('chembench.application.verify'):
                args, cwd = command('fastest', root, 'python', ['--out', 'literal;name'])
            self.assertEqual(args[-1], 'literal;name')
            self.assertEqual(cwd, folder)

    def test_missing_checkout_has_actionable_error(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaisesRegex(FileNotFoundError, 'fetch'):
                command('fastpo', Path(d), 'python', [])

    def test_application_checks_pin_again_before_execution(self):
        with tempfile.TemporaryDirectory() as d:
            entry = Path(d) / 'fastest' / 'benchmark' / 'cuest' / 'run_suite.py'
            entry.parent.mkdir(parents=True)
            entry.touch()
            with patch('chembench.application.verify', side_effect=ValueError('source drift')):
                with self.assertRaisesRegex(ValueError, 'source drift'):
                    command('fastest', Path(d), 'python', [])


if __name__ == '__main__': unittest.main()
