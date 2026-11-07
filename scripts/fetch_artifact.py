#!/usr/bin/env python3
"""Download one Wiki artifact, verify its parts and atomically assemble it."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
from urllib.parse import urljoin, urlparse
from urllib.request import urlopen


CHUNK = 1 << 20
MAX_PART = 32 << 20


def digest(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(CHUNK), b''):
            value.update(chunk)
    return value.hexdigest()


def validate_item(item):
    name = item['name']
    if not isinstance(name, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]*', name):
        raise ValueError('invalid filename in manifest')
    if type(item['bytes']) is not int or item['bytes'] <= 0:
        raise ValueError('invalid size in manifest')
    if not isinstance(item['sha256'], str) or not re.fullmatch(r'[0-9a-f]{64}', item['sha256']):
        raise ValueError('invalid SHA-256 in manifest')


def download(manifest_url, destination):
    """Return a verified archive path; never overwrite different existing bytes."""
    if urlparse(manifest_url).scheme not in ('https', 'file'):
        raise ValueError('use an HTTPS manifest URL or local file URI')
    with urlopen(manifest_url, timeout=120) as stream:
        manifest = json.load(stream)
    if manifest.get('schema') != 1:
        raise ValueError('unsupported manifest schema')
    validate_item(manifest)
    parts = manifest['parts']
    if not parts or not isinstance(parts, list):
        raise ValueError('manifest has no parts')
    for part in parts:
        validate_item(part)
        if part['bytes'] > MAX_PART:
            raise ValueError('part exceeds 32 MiB')
    if len({p['name'] for p in parts}) != len(parts) or sum(p['bytes'] for p in parts) != manifest['bytes']:
        raise ValueError('inconsistent part inventory')
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    target = destination / manifest['name']
    if target.exists():
        if target.is_file() and target.stat().st_size == manifest['bytes'] and digest(target) == manifest['sha256']:
            return target
        raise FileExistsError(f'refusing to replace existing file: {target}')
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=destination, prefix=manifest['name'] + '.', suffix='.partial', delete=False) as output:
            temporary = Path(output.name)
            whole = hashlib.sha256()
            for part in parts:
                count = 0
                checksum = hashlib.sha256()
                with urlopen(urljoin(manifest_url, part['name']), timeout=120) as source:
                    for block in iter(lambda: source.read(CHUNK), b''):
                        count += len(block)
                        if count > part['bytes']:
                            raise ValueError('part exceeds recorded size: ' + part['name'])
                        checksum.update(block)
                        whole.update(block)
                        output.write(block)
                if count != part['bytes'] or checksum.hexdigest() != part['sha256']:
                    raise ValueError('part verification failed: ' + part['name'])
            if whole.hexdigest() != manifest['sha256']:
                raise ValueError('complete archive SHA-256 mismatch')
            output.flush()
            os.fsync(output.fileno())
        # A same-directory hard link publishes complete bytes without clobbering
        # a destination another process may have created while downloading.
        os.link(temporary, target)
        return target
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', help='HTTPS manifest URL (or file URI for offline use)')
    parser.add_argument('--output', type=Path, default=Path('.'))
    args = parser.parse_args()
    path = download(args.manifest, args.output)
    print(f'Verified {path}: {digest(path)}', flush=True)


if __name__ == '__main__':
    main()
