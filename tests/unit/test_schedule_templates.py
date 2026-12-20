"""Check launcher generation against disposable copies of the frozen drivers."""

import shlex
import subprocess
import sys
from pathlib import Path

import pytest

from cog4d.runtime import g49_bundle, g49_parallel, g49_schedule


def test_swapped_pair_preserves_unrelated_arguments(tmp_path: Path) -> None:
    code = g49_bundle.extract(tmp_path / "out")
    driver = code / g49_bundle.DRIVER
    comment = '# GPU0 GPU1 "$t" 0 1 bottle 0 book 1 retry 0\n'
    with (driver / "run_after.sh").open("a") as stream:
        stream.write(comment)
    g49_schedule.install(code, "1,0", 3)
    after = (driver / "parallel_after.sh").read_text()
    assert after.endswith(comment)
    assert 'base/parallel_retry.sh "$t" retry 1\n' in after
    assert 'bridge/parallel.sh "$t" 1 0\n' in after
    assert 'lineage/parallel.sh "$t" 1 0\n' in after
    assert 'stamp pi3 gpu "$g6/geometry" 1 pi3' in after
    assert 'stamp mono gpu "$g6/geometry" 0 moge' in after


@pytest.mark.parametrize(
    "script, marker, replacement, error",
    [
        ("run_after.sh", "book 1;", "book 10;", "found 0"),
        ("run_after.sh", "pro7(){", "pro7(){\npro7(){", "found 2"),
        ("geometry/match.sh", 'for scene in "$@"; do', "while true; do", "found 0"),
    ],
)
def test_reject_template_drift_before_writing_launchers(
    tmp_path: Path, script: str, marker: str, replacement: str, error: str
) -> None:
    code = g49_bundle.extract(tmp_path / "out")
    driver = code / g49_bundle.DRIVER
    template = driver / script
    template.write_text(template.read_text().replace(marker, replacement))
    with pytest.raises(ValueError, match=error):
        g49_schedule.install(code, "3,2,1,0", 1)
    assert not (code / "parallel_predict.sh").exists()
    assert not (driver / "g49_parallel.py").exists()


@pytest.mark.parametrize("count", [0, 5, 7])
def test_resume_verified_front_scenes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, count: int
) -> None:
    code = g49_bundle.extract(tmp_path / "out")
    g49_schedule.install(code, "3,2,1,0")
    original = (code / "parallel_predict.sh").read_text()
    completed = g49_parallel.SCENES[:count]
    command = g49_schedule.resume_command(code, "r2", completed)
    script = command[2]
    assert command == ["bash", "-c", script, "parallel_predict.sh", "r2"]
    subprocess.run(["bash", "-n", "-c", script], check=True)
    assert f"[[ -d {g49_bundle.DRIVER}/$trial ]]" in script
    assert 'mkdir "$trial"' not in script
    assert "check.py --inputs" in script
    assert script.endswith(original[original.index("bash parallel_after.sh") :])
    assert (code / "parallel_predict.sh").read_text() == original
    if completed == g49_parallel.SCENES:
        assert "g49_parallel.py" not in script
        return

    # Exercise the generated scheduler arguments with a CPU-only stub worker.
    line = next(line for line in script.splitlines() if "g49_parallel.py" in line)
    assert "--gpus 3,2,1,0" in line and "--jobs 2" in line
    monkeypatch.chdir(tmp_path)
    (tmp_path / "r2").mkdir()
    (tmp_path / "raw").mkdir()
    (tmp_path / "raw/start.sh").write_text('mkdir "$1/$4"\n')
    monkeypatch.setattr(sys, "argv", shlex.split(line.replace('"$trial"', "r2"))[2:])
    monkeypatch.setattr(g49_parallel, "_available", lambda: 160 * g49_parallel.GIB)
    assert g49_parallel.main() == 0
    assert {p.name for p in (tmp_path / "r2").iterdir()} == set(
        g49_parallel.SCENES[count:]
    )


def test_reject_unknown_resume_scene(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Unknown completed"):
        g49_schedule.resume_command(tmp_path, "r1", ("ball; exit 0",))
