"""Verify anonymous Wiki downloads, saved evidence and a relocated CUDA runtime."""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
from urllib.request import urlopen


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu-python', type=Path, required=True)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    r = Path(__file__).resolve().parent
    aid = 'consumer-layout-issue269-2026-11-09-v1'
    base = 'https://raw.githubusercontent.com/wiki/JueonPark/sym/'
    url = base + 'artifacts/' + aid + '/manifest.json'
    manifest = json.load(urlopen(url))
    assert manifest['sha256'] == '65a412945300825929c82022620ebbee88cd2449a7882439b95761d655ac52f9'
    (r / 'download-manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    (r / 'fetch_artifact.py').write_bytes(urlopen(base + 'scripts/fetch_artifact.py').read())

    def run(command, log, cwd=None, env=None):
        with (r / log).open('w') as output:
            subprocess.run(command, cwd=cwd, env=env, stdout=output,
                           stderr=subprocess.STDOUT, check=True)
        print(log + ': passed', flush=True)

    def fetch_extract(manifest_url, destination, log):
        destination.mkdir(exist_ok=True)
        info = json.load(urlopen(manifest_url))
        root = destination / info['extracted_directory']
        archive = destination / info['name']
        if root.exists() and args.resume:
            assert sha(archive) == info['sha256']
            return root, archive  # Inventory and every reproduction check run again below.
        run([sys.executable, '-B', '-S', str(r / 'fetch_artifact.py'), manifest_url,
             '--output', str(destination)], log)
        assert sha(archive) == info['sha256']
        assert not root.exists(), 'Use a new directory for public verification'
        with tarfile.open(archive) as stream:
            stream.extractall(destination, filter='data')
        return root, archive

    root, archive = fetch_extract(url, r, 'download.log')
    assert (root / 'SOURCE_REVISION').read_text().strip() == manifest['source_commit']
    compiler_root, compiler_archive = fetch_extract(
        base + 'artifacts/automatic-prepared-issue265-2026-11-07-v1/manifest.json',
        r / 'compiler', 'compiler-download.log')
    assert sha(compiler_archive) == '6b115c6a6aa7aff1b03191bf9e383a5ceb9849ffe3e7bac5e5a2ed130704e0e9'
    compiler = compiler_root / 'runtime/reviewed/sym/tools/sym-reloc-export'
    run([sys.executable, '-B', '-S', 'scripts/verify.py', '.', '--compiler', str(compiler)],
        'inventory.log', root)
    repro = r / 'reproduced'
    run([sys.executable, '-B', '-S', 'source/bench/issue269/analyze.py',
         'evidence/qualification', '--output', str(repro)], 'analysis.log', root)
    run([sys.executable, '-B', '-S', 'scripts/profile_summary.py', 'evidence/diagnostics',
         str(repro / 'profile-summary.json')], 'profiles.log', root)
    run([sys.executable, '-B', '-S', 'scripts/render_tables.py', str(repro),
         str(repro / 'TABLES.md')], 'tables.log', root)
    run([sys.executable, '-B', '-S', 'scripts/render_results.py', str(repro),
         str(repro / 'profile-summary.json'), str(repro / 'RESULTS.md')], 'results.log', root)
    checks = {}
    for name in ('measurements.json', 'supplements.json', 'comparisons.json',
                 'parent-targets.json', 'profile-summary.json', 'TABLES.md', 'RESULTS.md'):
        folder = 'source/bench/issue269' if name.endswith('.md') else (
            'evidence' if name == 'profile-summary.json' else 'evidence/analysis')
        actual, expected = repro / name, root / folder / name
        assert actual.read_bytes() == expected.read_bytes(), name
        checks[name] = sha(actual)
    print('Seven analysis/profile/report files reproduce byte-for-byte', flush=True)
    env = dict(os.environ)
    env.pop('PYTHONPATH', None)
    env['LD_LIBRARY_PATH'] = str(root / 'runtime/libreloc')
    env['CUDA_VISIBLE_DEVICES'] = '0'
    run([str(args.gpu_python.absolute()), '-B', str(root / 'scripts/verify_runtime.py'),
         str(root), '--compiler', str(compiler), '--receipt', str(r / 'runtime-verification.json')],
        'runtime.log', '/tmp', env)
    receipt = dict(schema=1, verified_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        artifact_id=aid, manifest_url=url, archive_sha256=sha(archive),
        archive_bytes=archive.stat().st_size, source_revision=manifest['source_commit'],
        measurement_revision=(root / 'MEASUREMENT_REVISION').read_text().strip(),
        anonymous_download=True,
        inventory_files=len(json.loads((root / 'SHA256-MANIFEST.json').read_text())['files']),
        canonical_python=list(sys.version_info[:3]), byte_identical_files=checks,
        runtime=json.loads((r / 'runtime-verification.json').read_text()),
        compiler_dependency_sha256=sha(compiler_archive),
        scope='Published-byte integrity, saved-data reproduction and relocated functional checks; not a new timing campaign')
    (r / 'verification.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print('Public verification complete', flush=True)


if __name__ == '__main__':
    main()
