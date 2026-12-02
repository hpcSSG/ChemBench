"""Pinned upstream application suite integration. No implicit shell execution."""
import json
from pathlib import Path
import subprocess


def load_lock():
    return json.loads(Path(__file__).with_name('sources.lock.json').read_text(encoding='utf-8'))


def verify(name, folder):
    expected = load_lock()[name]['commit']
    actual = subprocess.check_output(['git', '-C', str(folder), 'rev-parse', 'HEAD'], text=True).strip()
    # Generated outputs/untracked runtime caches do not alter pinned source.
    dirty = subprocess.check_output(['git', '-C', str(folder), 'status', '--porcelain', '--untracked-files=no'], text=True).strip()
    if actual != expected or dirty:
        raise ValueError(f'{folder} does not match clean pinned source; use a new --source-root')


def fetch(name, root):
    row = load_lock()[name]
    folder = Path(root).resolve() / name
    if folder.exists():
        verify(name, folder)
        return folder
    folder.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(['git', 'clone', '--no-checkout', row['url'], str(folder)], check=True)
    subprocess.run(['git', '-C', str(folder), 'checkout', '--detach', row['commit']], check=True)
    return folder


def command(name, root, python, arguments):
    row = load_lock()[name]
    entry = Path(root).resolve() / name / row['entry']
    if not entry.is_file():
        raise FileNotFoundError(f'Run chembench fetch {name} first; missing {entry}')
    verify(name, Path(root).resolve() / name)
    if name == 'fasteq' and not (entry.parent / '_operator_sweep.py').exists():
        raise NotImplementedError(row['known_limit'])
    return [python, str(entry), *arguments], entry.parent
