"""Test which Multi-Object evaluation files go into the public archive."""

import hashlib
import io
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
try:
    import package_reference as reference
finally:
    sys.path.pop(0)


class TestPackageReference(unittest.TestCase):
    def test_unsafe_input(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "secret").write_bytes(b"private")
            (root / "link").symlink_to(root / "secret")
            for name in ("../secret", "/etc/passwd", "link", "a//b", "a\\b"):
                with self.assertRaises(ValueError):
                    reference.read(root, name)
            with self.assertRaises(ValueError):
                reference.read(root, "secret", "0" * 64)
        for data in (b'{"v":["/home/private"]}', b'{"api_key":"example"}'):
            with self.assertRaises(ValueError):
                reference.check_json(data)

    def test_unexpected_array(self):
        data = io.BytesIO()
        with zipfile.ZipFile(data, "w") as archive:
            archive.writestr("rgb.npy", b"invalid")
        with self.assertRaises(ValueError):
            reference.check_npz(data.getvalue())

    def test_compact_camera(self):
        import numpy as np

        data = io.BytesIO()
        poses = np.repeat(np.eye(4, dtype="<f4")[None], 4, axis=0)
        poses[0, 0, 3] = 1.25
        np.savez(data, poses=poses, xyz=np.zeros(1))
        compact = reference.compact_camera(data.getvalue(), {"poses": np.eye(4).tolist()}, 2.0)
        with np.load(io.BytesIO(compact), allow_pickle=False) as archive:
            self.assertEqual(archive.files, ["poses"])
            self.assertEqual(archive["poses"].dtype, poses.dtype)
            self.assertEqual(archive["poses"].tobytes(), poses.tobytes())

    def test_export_only_pinned_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "export"
            (root / "unrelated").write_bytes(b"private")
            (root / "a").write_bytes(b"original")
            (root / "b").write_bytes(b"b")
            files = {s: dict(size=1, sha256=hashlib.sha256(s.encode()).hexdigest())
                     for s in ("a", "b")}
            with self.assertRaisesRegex(ValueError, "manifest"):
                reference.package(root, output, files, {})
            self.assertFalse(output.exists())
            pin = hashlib.sha256(reference.manifest(files)).hexdigest()
            with patch.object(reference, "PIN", pin):
                reference.package(root, output, files, {"a": b"a"})
                with self.assertRaises(FileExistsError):
                    reference.package(root, output, files, {"a": b"a"})
            self.assertEqual({p.name for p in output.iterdir()}, {"a", "b", reference.MANIFEST})
            self.assertEqual((output / "a").read_bytes(), b"a")
            self.assertEqual((output / "b").read_bytes(), b"b")
