"""Load a named evaluation protocol; keep OA1/SG5 as the legacy default."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import cast

from omegaconf import OmegaConf

from cog4d.config import default_config_dir
from cog4d.contracts import EvaluationProtocol


def default_evaluation_config_path() -> Path:
    return default_config_dir() / "evaluation" / "oa1_sg5.yaml"


def load_evaluation_protocol(path: Path | None = None) -> EvaluationProtocol:
    source = (path or default_evaluation_config_path()).resolve()
    payload = OmegaConf.to_container(OmegaConf.load(source), resolve=True)
    if not isinstance(payload, Mapping):
        raise TypeError("evaluation configuration root must be a mapping")
    return EvaluationProtocol.from_dict(cast(Mapping[str, object], payload))
