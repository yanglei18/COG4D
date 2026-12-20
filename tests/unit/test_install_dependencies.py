"""Keep the worker requirements reproducible without installing GPU packages."""

from pathlib import Path

import pytest
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

CONFIG = Path(__file__).resolve().parents[2] / "configs/multi-object"


def entries(path: Path) -> list[str]:
    return [
        line
        for line in map(str.strip, path.read_text().splitlines())
        if line and not line.startswith("#")
    ]


@pytest.mark.parametrize("worker", ["main", "sam3d"])
def test_worker_dependencies_are_pinned(worker: str) -> None:
    constraint, *dependencies = entries(CONFIG / f"{worker}.txt")
    assert constraint == f"-c installed/{worker}.txt"
    pins = {
        canonicalize_name(req.name): req
        for req in map(Requirement, entries(CONFIG / "installed" / f"{worker}.txt"))
    }
    seen = set()
    for req in map(Requirement, dependencies):
        name = canonicalize_name(req.name)
        assert name not in seen
        seen.add(name)
        pin = pins[name]
        assert req.url == pin.url
        if not req.url:
            (version,) = pin.specifier
            assert version.operator == "==" and version.version in req.specifier
