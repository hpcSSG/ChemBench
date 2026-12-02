"""A fresh process per operator contains native crashes and backend state."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile


def isolated(entry, config, timeout):
    with tempfile.TemporaryDirectory(prefix='chembench-') as folder:
        request = Path(folder) / 'request.json'
        result = Path(folder) / 'result.json'
        request.write_text(json.dumps({'entry': entry, 'config': config}), encoding='utf-8')
        try:
            process = subprocess.run([sys.executable, '-m', 'chembench.worker', str(request), str(result)],
                                     capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return {'status': 'timeout', 'error': f'operator exceeded {timeout} seconds'}
        if process.returncode or not result.exists():
            return {'status': 'error', 'returncode': process.returncode,
                    'error': 'operator process failed', 'stderr': process.stderr[-16000:],
                    'stdout': process.stdout[-4000:]}
        row = json.loads(result.read_text(encoding='utf-8'))
        if process.stderr:
            row['diagnostic_stderr'] = process.stderr[-16000:]
        return row


def main():
    from .catalog import build
    from .runner import execute
    request = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))
    config = request['config']
    row = execute(lambda: build(request['entry'], config),
                  **{k: config[k] for k in ('warmup', 'repeats', 'atol', 'rtol')})
    Path(sys.argv[2]).write_text(json.dumps(row, allow_nan=False), encoding='utf-8')


if __name__ == '__main__': main()
