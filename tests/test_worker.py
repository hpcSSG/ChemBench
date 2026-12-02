import unittest
from unittest.mock import patch
import subprocess
from chembench.worker import isolated


class WorkerTests(unittest.TestCase):
    def test_timeout_has_separate_status(self):
        with patch('chembench.worker.subprocess.run', side_effect=subprocess.TimeoutExpired('worker', 1)):
            self.assertEqual(isolated({'suite': 'est', 'operator': 'overlap'}, {}, 1)['status'], 'timeout')

    def test_native_crash_not_marked_unavailable(self):
        with patch('chembench.worker.subprocess.run', return_value=subprocess.CompletedProcess([], -11, '', 'segfault')):
            result = isolated({'suite': 'est', 'operator': 'overlap'}, {}, 1)
            self.assertEqual(result['status'], 'error')
            self.assertEqual(result['returncode'], -11)


if __name__ == '__main__': unittest.main()
