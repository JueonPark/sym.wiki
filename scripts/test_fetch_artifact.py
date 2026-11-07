"""Reader-facing download integrity tests; standard library only."""
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest


class DownloadTests(unittest.TestCase):
    def setUp(self):
        path = Path(__file__).with_name('fetch_artifact.py')
        self.assertTrue(path.is_file(), 'download helper is missing')
        spec = importlib.util.spec_from_file_location('fetch_artifact', path)
        self.module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.module)
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / 'source'
        self.source.mkdir()
        self.output = self.root / 'download'
        self.data = [b'first part\0\xff', b'second part\xfe']
        parts = []
        for i, value in enumerate(self.data):
            name = f'archive.tar.gz.part-{i:03d}'
            (self.source / name).write_bytes(value)
            parts.append(dict(name=name, bytes=len(value), sha256=hashlib.sha256(value).hexdigest()))
        whole = b''.join(self.data)
        self.manifest = dict(schema=1, name='archive.tar.gz', bytes=len(whole),
                             sha256=hashlib.sha256(whole).hexdigest(), parts=parts)
        self.url = (self.source / 'manifest.json').as_uri()
        self.save()

    def save(self):
        (self.source / 'manifest.json').write_text(json.dumps(self.manifest))

    def test_reassembles_in_manifest_order(self):
        result = self.module.download(self.url, self.output)
        self.assertEqual(result.read_bytes(), b''.join(self.data))
        self.assertEqual(list(self.output.iterdir()), [result])

    def test_corrupt_part_leaves_no_archive_or_partial(self):
        (self.source / self.manifest['parts'][1]['name']).write_bytes(b'wrong part!!!!')
        with self.assertRaises(ValueError):
            self.module.download(self.url, self.output)
        self.assertEqual(list(self.output.iterdir()), [])

    def test_truncated_part_leaves_no_archive_or_partial(self):
        (self.source / self.manifest['parts'][0]['name']).write_bytes(self.data[0][:-1])
        with self.assertRaises(ValueError):
            self.module.download(self.url, self.output)
        self.assertEqual(list(self.output.iterdir()), [])

    def test_existing_different_file_is_preserved(self):
        self.output.mkdir()
        target = self.output / self.manifest['name']
        target.write_bytes(b'my existing data')
        with self.assertRaises(FileExistsError):
            self.module.download(self.url, self.output)
        self.assertEqual(target.read_bytes(), b'my existing data')
        self.assertEqual(list(self.output.iterdir()), [target])

    def test_existing_verified_file_needs_no_part_download(self):
        self.output.mkdir()
        target = self.output / self.manifest['name']
        target.write_bytes(b''.join(self.data))
        for part in self.manifest['parts']:
            (self.source / part['name']).unlink()
        self.assertEqual(self.module.download(self.url, self.output), target)

    def test_archive_path_cannot_escape_destination(self):
        self.manifest['name'] = '../escape.tar.gz'
        self.save()
        with self.assertRaises(ValueError):
            self.module.download(self.url, self.output)
        self.assertFalse((self.root / 'escape.tar.gz').exists())

    def test_final_hash_is_checked_independently(self):
        self.manifest['sha256'] = '0' * 64
        self.save()
        with self.assertRaises(ValueError):
            self.module.download(self.url, self.output)
        self.assertEqual(list(self.output.iterdir()), [])


if __name__ == '__main__':
    unittest.main()
