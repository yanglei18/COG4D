"""Download or verify the Multi-Object evaluation data (Python 3.11+)."""

import argparse
import gzip
import hashlib
import json
import os
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path


REVISION = "1d6cbbb26d423a438871ccc61704006ca74f9baa"
VERSION = "multi-object-evaluation-v1.0"
MANIFEST = "multi-object-evaluation.json"
PIN = "77873b26f643628e9f7ba1065ccdf4dc0a3170d976b894e6ee32385ab64c326e"
README_PIN = "4d9b64cc8e2c77763b4f7025811be00c3157dd9c4c62d6c8ad95ddee6195df8c"

# Existing installations and cached archives contain the same evaluation files
# with a different manifest and README. Verify each pair against its own pins.
LEGACY_REVISION = "8afa41a1969d42b65adeced9488773288412fae8"
LEGACY_VERSION = "reference-a-v1"
LEGACY_MANIFEST = "reference-a.json"
LEGACY_PIN = "44ad5101d171d4056b9618cd2376e04d58391f351b049805ee185d500117cb24"
LEGACY_README_PIN = "52fd45bf4f1437f14a6ce2c22398dac64ffcf2b10d6e798b74484a23dc434724"
ARCHIVE_ROOTS = {f"COG4D-{ref}" for ref in (VERSION, REVISION, LEGACY_VERSION, LEGACY_REVISION)}
COUNT, SIZE = 10173, 364622296
URLS = (
    f"https://github.com/yanglei18/COG4D/archive/refs/tags/{VERSION}.tar.gz",
    f"https://codeload.github.com/yanglei18/COG4D/tar.gz/{REVISION}",
)


def download(path):
    for url in URLS:
        result = subprocess.run([
            "curl", "-q", "--proto", "=https", "--fail", "--location",
            "--connect-timeout", "30", "--max-filesize", "200000000",
            "--output", str(path), url,
        ])
        if result.returncode == 0:
            return
    result.check_returncode()


class BoundedGzip(gzip.GzipFile):
    # Include tar headers, padding and metadata in the decompression limit.
    remaining = SIZE + 32_000_000

    def read(self, size=-1):
        data = super().read(min(size, self.remaining + 1) if size >= 0 else self.remaining + 1)
        self.remaining -= len(data)
        if self.remaining < 0:
            raise ValueError("Archive too large")
        return data


def unpack(path, target):
    seen = set()
    root = None
    with BoundedGzip(path, "rb") as stream, tarfile.open(
        fileobj=stream, mode="r|", bufsize=512
    ) as tar:
        for member in tar:
            name = member.name
            prefix, _, rel = name.partition("/")
            if root is None:
                root = prefix
            if (root not in ARCHIVE_ROOTS or prefix != root
                    or "\\" in name or set(name.split("/")) & {"", ".", ".."}
                    or name in seen or len(seen) >= 15000):
                raise ValueError(f"Invalid archive path: {name}")
            seen.add(name)
            if member.isdir() and member.size == 0:
                continue
            if (member.type not in (tarfile.REGTYPE, tarfile.AREGTYPE)
                    or member.issparse() or not 0 <= member.size <= SIZE):
                raise ValueError(f"Invalid archive entry: {name}")
            dest = target / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            with tar.extractfile(member) as src, dest.open("xb") as out:
                shutil.copyfileobj(src, out)
        # Finish gzip CRC validation and reject a second payload.
        while chunk := stream.read(1024 * 1024):
            if chunk.strip(b"\x00"):
                raise ValueError("Unexpected trailing data")


def verify(target):
    paths = {}
    if target.is_symlink() or not target.is_dir():
        raise ValueError(f"Invalid resources directory: {target}")
    for base, dirs, files in os.walk(target, onerror=raise_error):
        for name in dirs + files:
            path = Path(base) / name
            if path.is_symlink() or not (path.is_dir() or path.is_file()):
                raise ValueError(f"Invalid resource: {path}")
            if path.is_file():
                paths[path.relative_to(target).as_posix()] = path
    if LEGACY_MANIFEST in paths:
        name, version, digest, readme = LEGACY_MANIFEST, LEGACY_VERSION, LEGACY_PIN, LEGACY_README_PIN
    else:
        name, version, digest, readme = MANIFEST, VERSION, PIN, README_PIN
    manifest = paths.pop(name, None)
    if manifest is None or manifest.stat().st_size > 3_000_000:
        raise ValueError("Missing or oversized manifest")
    data = manifest.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("Evaluation data manifest SHA-256 mismatch")
    info = json.loads(data)
    expected = info["files"]
    if (info["version"] != version or len(expected) != COUNT
            or sum(item["size"] for item in expected.values()) != SIZE
            or paths.keys() != set(expected) | {"README.md"}):
        raise ValueError("Unexpected Multi-Object evaluation data inventory")
    for name, path in paths.items():
        if name in expected and path.stat().st_size != expected[name]["size"]:
            raise ValueError(f"Size mismatch: {name}")
        pin = readme if name == "README.md" else expected[name]["sha256"]
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != pin:
                raise ValueError(f"SHA-256 mismatch: {name}")


def raise_error(error):
    raise error


def install(target, archive=None, check_only=False):
    if check_only or target.is_symlink() or (target.exists() and any(target.iterdir())):
        return verify(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as temp:
        if archive is None:
            archive = Path(temp) / "reference.tar.gz"
            download(archive)
        stage = Path(temp) / "resources"
        stage.mkdir()
        unpack(archive, stage)
        verify(stage)
        stage.rename(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    work = Path(os.environ.get("WORK") or Path.home() / "cog4d-run")
    parser.add_argument("--resources", type=Path,
                        default=os.environ.get("EVAL_DATA") or os.environ.get("REFERENCE_A")
                        or work / "multi-object-eval",
                        help="Evaluation data directory (default: EVAL_DATA or WORK/multi-object-eval)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--archive", type=Path, help="Use a local GitHub tar.gz")
    mode.add_argument("--check-only", action="store_true", help="Verify existing files offline")
    args = parser.parse_args()
    try:
        install(args.resources, args.archive, args.check_only)
    except (OSError, EOFError, ValueError, tarfile.TarError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Multi-Object evaluation data: {error}\n")
    print(f"Verified {COUNT:,} Multi-Object evaluation files ({SIZE:,} bytes) in {args.resources}")


if __name__ == "__main__":
    main()
