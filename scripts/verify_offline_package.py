"""Verify an installed wheel against upstream tests and a clean synthetic CLI run."""
import argparse
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', default='.')
    parser.add_argument('--commit', required=True)
    parser.add_argument('--python', required=True)
    a = parser.parse_args()
    if not re.fullmatch(r'[0-9a-f]{40}', a.commit):
        raise ValueError('Exact commit required')
    test_files = ('test_benchmark_v2.py', 'test_batch_runner_v2.py', 'test_parser_properties.py')
    repo = str(Path(a.repo).resolve())
    python = os.path.abspath(a.python)  # Preserve the virtual-environment executable path.
    # Read installed module hashes with the installed interpreter, isolated from the checkout.
    probe = """import hashlib, importlib.resources, json
p = importlib.resources.files('bvl_offline')
manifest = json.loads(p.joinpath('_source.json').read_bytes())
for name, entry in manifest['modules'].items():
    assert hashlib.sha256(p.joinpath(name).read_bytes()).hexdigest() == entry['packaged_sha256']
print(json.dumps(manifest))
"""
    installed = json.loads(subprocess.check_output([python, '-I', '-c', probe]))
    if installed['source_commit'] != a.commit or set(installed['modules']) != {'benchmark_core.py', 'benchmark_v2.py', 'batch_runner_v2.py'}:
        raise ValueError('Installed source manifest revision or scope mismatch')
    import hashlib
    for name, entry in installed['modules'].items():
        original = subprocess.check_output(['git', '-C', repo, 'show', a.commit + ':' + name])
        if hashlib.sha256(original).hexdigest() != entry['upstream_sha256']:
            raise ValueError('Installed upstream digest mismatch')
    with tempfile.TemporaryDirectory(prefix='bvl-offline-package-tests-') as directory:
        d = Path(directory)
        for name in test_files:
            source = subprocess.check_output(['git', '-C', repo, 'show', a.commit + ':' + name]).decode('utf-8')
            source = re.sub(r'(?m)^from (benchmark_core|benchmark_v2|batch_runner_v2) import ', r'from bvl_offline.\1 import ', source)
            (d / name).write_text(source, encoding='utf-8')
        subprocess.run([python, '-I', '-m', 'unittest', 'discover', '-s', str(d), '-v'], cwd=d, check=True)
        result = json.loads(subprocess.check_output([python, '-I', '-m', 'bvl_offline.cli', 'demo'], cwd=d))
        if len(result['rows']) != 24 or 'no model' not in result['scope']:
            raise ValueError('Unexpected fictional reference output')
        result = json.loads(subprocess.check_output([python, '-I', '-m', 'bvl_offline.cli', 'compare', '--comparator', 'bvl-comparator-nfc-v2.0', '--candidate', '{"title":"Paper Lantern Atlas","year":2024,"pages":116}', '--evidence', '{"title":"paper lantern atlas","year":2024,"pages":116}'], cwd=d))
        if result['reference'] != 'MATCH':
            raise ValueError('Unexpected deterministic comparison')
        subprocess.run([python, '-I', '-m', 'pip', 'check'], cwd=d, check=True)


if __name__ == '__main__':
    main()
