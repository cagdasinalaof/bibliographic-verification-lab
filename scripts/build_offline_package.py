"""Build the deliberately small public offline comparator from an exact Git revision."""
import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path

SOURCE_FILES = {
    'benchmark_core.py': (None, None),
    'benchmark_v2.py': ('from benchmark_core import LABELS, reference as reference_v1', 'from .benchmark_core import LABELS, reference as reference_v1'),
    'batch_runner_v2.py': ('from benchmark_v2 import (', 'from .benchmark_v2 import ('),
}
TEMPLATE_FILES = ('pyproject.toml', 'README.md', 'src/bvl_offline/__init__.py', 'src/bvl_offline/cli.py')


def git_bytes(repo, *args):
    return subprocess.check_output(['git', '-C', str(repo), *args])


def sha(data):
    return hashlib.sha256(data).hexdigest()


def prepare(repo, commit, dest):
    if not re.fullmatch(r'[0-9a-f]{40}', commit) or git_bytes(repo, 'rev-parse', commit + '^{commit}').decode().strip() != commit:
        raise ValueError('An exact commit SHA is required')
    # Fail closed if there is any existing destination. No recursive source copy.
    dest.mkdir(parents=True, exist_ok=False)
    for name in TEMPLATE_FILES:
        target = dest / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(git_bytes(repo, 'show', commit + ':offline-package/' + name))
    (dest / 'LICENSE').write_bytes(git_bytes(repo, 'show', commit + ':LICENSE'))
    pkg = dest / 'src/bvl_offline'
    manifest = {}
    for name, (before, after) in SOURCE_FILES.items():
        original = git_bytes(repo, 'show', commit + ':' + name)
        out = original
        if before:
            old, new = before.encode(), after.encode()
            if original.count(old) != 1:
                raise ValueError('Expected exactly one documented import change')
            out = original.replace(old, new)
        (pkg / name).write_bytes(out)
        manifest[name] = {'upstream_sha256': sha(original), 'packaged_sha256': sha(out), 'import_only_change': bool(before)}
    (pkg / '_source.json').write_bytes((json.dumps({'source_commit': commit, 'modules': manifest}, indent=2, sort_keys=True) + '\n').encode('utf-8'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=Path('.'))
    parser.add_argument('--commit', required=True)
    parser.add_argument('--dest', type=Path, required=True)
    args = parser.parse_args()
    prepare(args.repo, args.commit, args.dest)
