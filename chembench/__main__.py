import argparse
import csv
from datetime import datetime, timezone
import importlib.metadata
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
from . import __version__
from .catalog import OPERATORS, select
from .worker import isolated


def environment():
    packages = {}
    for name in ('numpy', 'torch', 'cuequivariance', 'cuequivariance-torch',
                 'cuequivariance-ops-torch-cu12', 'openmm', 'nv-openmm-plugin',
                 'cupy-cuda12x', 'cupy-cuda13x', 'pyscf', 'gpu4pyscf', 'cuest'):
        try: packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError: pass
    root = Path(__file__).parent
    fingerprints = {str(p.relative_to(root)).replace('\\', '/'): hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in sorted(root.rglob('*.py'))}
    info = dict(chembench=__version__, python=sys.version, platform=platform.platform(), packages=packages,
                source_sha256=fingerprints, cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'))
    try:
        gpu = subprocess.run(['nvidia-smi', '--query-gpu=index,name,uuid,driver_version,memory.total',
                              '--format=csv,noheader'], capture_output=True, text=True, timeout=10)
        if gpu.returncode == 0: info['gpu_inventory'] = gpu.stdout.strip().splitlines()
    except (FileNotFoundError, subprocess.TimeoutExpired): pass
    return info


def write_results(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows, indent=2, allow_nan=False), encoding='utf-8')
    with path.with_suffix('.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=('id', 'status', 'median_ms', 'min_ms', 'max_ms', 'error'))
        writer.writeheader()
        writer.writerows({k: row.get(k, '') for k in writer.fieldnames} for row in rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description='ChemBench GPU operator and application benchmarks')
    sub = parser.add_subparsers(dest='command', required=True)
    listing = sub.add_parser('list', help='list operator inventory without importing GPU libraries')
    listing.add_argument('--json', action='store_true')
    run = sub.add_parser('run', help='validate and measure individual operators')
    run.add_argument('--config', type=Path)
    run.add_argument('--suite', choices=('all', 'equivariance', 'potential', 'est'), default=None)
    run.add_argument('--operators', nargs='+')
    for key in ('size', 'seed', 'warmup', 'repeats', 'derivative'):
        run.add_argument('--' + key, type=int)
    run.add_argument('--dtype', choices=('auto', 'float32', 'float64'))
    run.add_argument('--device')
    run.add_argument('--basis')
    run.add_argument('--atol', type=float)
    run.add_argument('--rtol', type=float)
    run.add_argument('--timeout', type=float)
    run.add_argument('--output', type=Path)
    run.add_argument('--allow-incomplete', action='store_true', help='allow unavailable/unsupported rows; errors and numerical failures still fail')
    for action in ('fetch', 'application'):
        p = sub.add_parser(action)
        p.add_argument('name', choices=('fastpo', 'fastest', 'fasteq'))
        p.add_argument('--source-root', type=Path, default=Path('.sources/applications'))
        if action == 'application':
            p.add_argument('--python', default=sys.executable)
            p.add_argument('arguments', nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    if args.command == 'list':
        print(json.dumps(OPERATORS, indent=2) if args.json else '\n'.join(x['id'] for x in OPERATORS))
        return 0
    if args.command in ('fetch', 'application'):
        from .application import fetch, command
        try:
            if args.command == 'fetch':
                print(fetch(args.name, args.source_root))
                return 0
            forwarded = args.arguments[1:] if args.arguments[:1] == ['--'] else args.arguments
            cmd, cwd = command(args.name, args.source_root, args.python, forwarded)
            return subprocess.run(cmd, cwd=cwd).returncode
        except (ValueError, FileNotFoundError, NotImplementedError, subprocess.CalledProcessError) as exc:
            parser.error(str(exc))
    try:
        config = json.loads(args.config.read_text(encoding='utf-8')) if args.config else {}
        if not isinstance(config, dict): raise ValueError('config must be a JSON object')
        allowed = {'suite', 'operators', 'size', 'seed', 'warmup', 'repeats', 'dtype', 'device',
                   'atol', 'rtol', 'timeout', 'output', 'basis', 'derivative', 'irreps', 'degree', 'lmax', 'mesh', 'method'}
        if set(config) - allowed: raise ValueError('unknown config keys: ' + ', '.join(sorted(set(config) - allowed)))
        config.update({k: v for k, v in vars(args).items() if k in allowed and v is not None})
        config = dict({'suite': 'all', 'size': 4, 'seed': 2026, 'dtype': 'auto',
                       'device': 'cuda:0', 'warmup': 3, 'repeats': 10, 'atol': None, 'rtol': None,
                       'timeout': 300}, **config)
        for key, minimum in (('size', 1), ('warmup', 0), ('repeats', 1), ('derivative', 0)):
            value = config.get(key, 0)
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise ValueError(f'{key} must be an integer >= {minimum}')
        for key in ('atol', 'rtol'):
            if config[key] is not None and (isinstance(config[key], bool) or not isinstance(config[key], (float, int)) or not math.isfinite(config[key]) or config[key] < 0):
                raise ValueError(f'{key} must be finite and nonnegative')
        if config['dtype'] not in ('auto', 'float32', 'float64'): raise ValueError('invalid dtype')
        if isinstance(config['seed'], bool) or not isinstance(config['seed'], int) or config['seed'] < 0:
            raise ValueError('seed must be a nonnegative integer')
        if isinstance(config['timeout'], bool) or not isinstance(config['timeout'], (int, float)) or not math.isfinite(config['timeout']) or config['timeout'] <= 0:
            raise ValueError('timeout must be finite and positive')
        if config['suite'] not in ('all', 'equivariance', 'potential', 'est'): raise ValueError('invalid suite')
        if not isinstance(config.get('operators', []), list): raise ValueError('operators must be a list')
        if any(not isinstance(x, str) for x in config.get('operators', [])): raise ValueError('operators must contain strings')
        if 'mesh' in config and (isinstance(config['mesh'], bool) or not isinstance(config['mesh'], int) or config['mesh'] < 5):
            raise ValueError('mesh must be an integer >= 5')
        if 'output' in config and Path(config['output']).suffix.lower() != '.json':
            raise ValueError('output must end in .json')
        rows = select(config['suite'], config.get('operators'))
        if not rows: raise ValueError('empty operator selection')
    except (ValueError, TypeError, OSError) as exc:
        parser.error(str(exc))
    output = config.pop('output', None) or 'results/operators.json'
    metadata = environment()
    results = []
    for entry in rows:
        print(f"Running {entry['id']}...", file=sys.stderr, flush=True)
        effective = dict(config)
        if effective['dtype'] == 'auto': effective['dtype'] = 'float64' if entry['suite'] == 'est' else 'float32'
        if effective['atol'] is None: effective['atol'] = {'est': 1e-6, 'potential': .01, 'equivariance': 3e-5}[entry['suite']]
        if effective['rtol'] is None: effective['rtol'] = {'est': 1e-6, 'potential': 1e-3, 'equivariance': 2e-4}[entry['suite']]
        row = isolated(entry, effective, effective['timeout'])
        row.update(id=entry['id'], config=effective, environment=metadata,
                   timestamp_utc=datetime.now(timezone.utc).isoformat())
        results.append(row)
        write_results(output, results)
        print(f"{entry['id']}: {row['status']}", flush=True)
    accepted = {'passed', 'unavailable', 'unsupported'} if args.allow_incomplete else {'passed'}
    return 0 if all(row['status'] in accepted for row in results) else 1


if __name__ == '__main__': sys.exit(main())
