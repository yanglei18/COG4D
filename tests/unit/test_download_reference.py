"""Offline tests for the Multi-Object evaluation data installer."""

import hashlib
import io
import json
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
try:
    import download_reference as reference
finally:
    sys.path.pop(0)


class TestDownloadReference(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.target = Path(temp.name) / "resources"
        self.archive = Path(temp.name) / "sample.tar.gz"
        data = b"x" * 512
        manifest = json.dumps({
            "version": reference.VERSION,
            "files": {"a/b": {"size": len(data), "sha256": hashlib.sha256(data).hexdigest()}},
        }).encode()
        self.files = [("README.md", b"test"), ("a/b", data), (reference.MANIFEST, manifest)]
        self.enterContext(patch.multiple(
            reference, COUNT=1, SIZE=len(data), PIN=hashlib.sha256(manifest).hexdigest(),
            README_PIN=hashlib.sha256(b"test").hexdigest(),
        ))

    def write(self, files, root=reference.VERSION):
        with tarfile.open(self.archive, "w:gz") as tar:
            for name, data in files:
                item = tarfile.TarInfo(f"COG4D-{root}/{name}")
                if data is None:
                    item.type = tarfile.SYMTYPE
                    item.linkname = "../outside"
                    tar.addfile(item)
                else:
                    item.size = len(data)
                    tar.addfile(item, io.BytesIO(data))

    def test_install_and_verify(self):
        self.write(self.files, reference.REVISION)
        self.target.mkdir()
        reference.install(self.target, self.archive)
        reference.install(self.target, check_only=True)
        with patch.object(reference, "download") as download:
            reference.install(self.target)
            download.assert_not_called()
        path = self.target / "a/b"
        path.write_bytes(b"y" * 512)
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            reference.install(self.target, self.archive)
        self.assertEqual(path.read_bytes(), b"y" * 512)

    def test_bad_archives_do_not_publish(self):
        for extra in ("../outside", "/absolute", "a/b", "unexpected", "link", "large"):
            with self.subTest(extra=extra):
                data = {"link": None, "large": b"x" * 513}.get(extra, b"x")
                self.write(self.files + [(extra, data)])
                with self.assertRaises((ValueError, FileExistsError)):
                    reference.install(self.target, self.archive)
                self.assertEqual(list(self.target.parent.iterdir()), [self.archive])
        self.write(self.files[:-1] + [(reference.MANIFEST, b"{}")])
        with self.assertRaisesRegex(ValueError, "manifest SHA-256"):
            reference.install(self.target, self.archive)
        self.assertFalse(self.target.exists())

    def test_fallback(self):
        with patch.object(reference.subprocess, "run") as run:
            run.side_effect = [reference.subprocess.CompletedProcess([], code) for code in (22, 0)]
            reference.download(self.archive)
            self.assertEqual(tuple(call.args[0][-1] for call in run.call_args_list), reference.URLS)
