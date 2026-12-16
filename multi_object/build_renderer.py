"""Build the original rasterizer locally and record the actual binary digest."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess
import json

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "goal44_20261216/synthetic/render.cpp"
TARGET = ROOT / "goal46_20261216/shape/draw.so"
SOURCE_SHA = "4ef81bdfb6e8b675416f764b0794040584e72a4ccc5b4a99f986938868ad0348"

def main():
    if sha256(SOURCE.read_bytes()).hexdigest() != SOURCE_SHA:
        raise SystemExit("Unexpected renderer source digest")
    with TemporaryDirectory(dir=TARGET.parent) as d:
        output = Path(d) / TARGET.name
        subprocess.run(["g++", "-O3", "-std=c++14", "-fPIC", "-shared",
                        SOURCE.name, "-o", str(output)], cwd=SOURCE.parent, check=True)
        digest = sha256(output.read_bytes()).hexdigest()
        output.replace(TARGET)
        TARGET.with_suffix(".sha256").write_text(digest + "\n")
    frozen = json.loads((ROOT / "goal50_20261216/frozen.json").read_bytes())
    expected = frozen["files"][TARGET.relative_to(ROOT).as_posix()]
    print("Renderer SHA-256", digest)
    print("Matches original Linux build:", digest == expected)

if __name__ == "__main__":
    main()
