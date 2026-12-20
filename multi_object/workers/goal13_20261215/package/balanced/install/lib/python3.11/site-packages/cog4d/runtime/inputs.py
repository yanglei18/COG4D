"""Normalize and verify external sequence inputs before model execution."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from cog4d.contracts import SequenceManifest
from cog4d.io.artifacts import sha256_file


def normalize_sequence_inputs(
    sequence: SequenceManifest,
    *,
    base_dir: Path | None = None,
) -> SequenceManifest:
    """Resolve RGB paths and require every declared content hash to match."""

    root = (base_dir or Path.cwd()).expanduser().resolve()
    normalized_frames = []
    for frame in sequence.frames:
        source = Path(frame.rgb_path).expanduser()
        if not source.is_absolute():
            source = root / source
        source = source.resolve()
        if not source.is_file():
            raise FileNotFoundError(
                f"RGB input for frame {frame.frame_id!r} is missing: {source}"
            )
        actual_sha256 = sha256_file(source)
        if actual_sha256 != frame.sha256:
            raise ValueError(
                f"RGB input hash mismatch for frame {frame.frame_id!r}: {source}"
            )
        normalized_frames.append(replace(frame, rgb_path=str(source)))
    return replace(sequence, frames=tuple(normalized_frames))
