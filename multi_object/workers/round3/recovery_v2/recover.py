"""Read verified Pi3X and SAM3 artifacts. Regenerate downstream stages separately."""
import argparse
import json
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np

from cog4d.cli import _with_full_output, load_full_config
from cog4d.config import config_hash
from cog4d.decomposition.reference_selection import (
    ReferenceCandidateInput, ReferenceSelectionConfig, mask_border_statistics, select_reference
)
from cog4d.io.artifacts import atomic_write_json, sha256_file
from cog4d.pipeline.full import run_full
from cog4d.pipeline.v1 import FoundationBackendResult
from cog4d.runtime.foundation_resume import _restore_geometry, _restore_tracks
from cog4d.runtime.verify import verify_run
from cog4d.visualization.artifacts import load_visualization_source


def inspect(source, policy):
    summary = []
    for track in source.tracks.tracks:
        rows = []
        for o in track.observations:
            raw = source.loader.array(o.raw_mask)
            border = mask_border_statistics(raw)
            matching = None
            if o.matching_support is not None:
                mask = source.loader.array(o.matching_support)
                owned = source.loader.array(o.owned_mask)
                if mask.dtype != np.bool_ or (mask & ~(owned & raw)).any():
                    raise ValueError("bad matching mask")
                matching = int(mask.sum())
                if matching < policy.min_support:
                    raise ValueError("matching support below required minimum")
            rows.append(ReferenceCandidateInput(
                frame_id=o.frame_id,frame_index=o.frame_index,mask_pixels=o.mask_pixel_count,
                geometry_valid_support=o.mask_pixel_count,
                confidence_valid_support=o.valid_point_count,matching_valid_support=matching,
                border_band_ratio=border.border_band_ratio,bbox_touched_sides=border.touched_sides,
            ))
        selection = select_reference(rows, policy=policy.reference_policy,
            track_label=track.semantic_label,reference_fallback=policy.reference_fallback,
            config=ReferenceSelectionConfig(min_valid_support=policy.min_support,
                min_track_frames=policy.min_track_frames,
                min_track_consecutive_frames=policy.min_consecutive_frames))
        selected = next((r for r in selection.evaluations
                         if r.candidate.frame_id == selection.preferred_frame_id),None)
        summary.append(dict(track=track.track_uid,label=track.semantic_label,
            status=selection.status,reason=selection.reason,frames=len(rows),
            max_strict=max((x.confidence_valid_support for x in rows),default=0),
            strict_count=sum(x.confidence_valid_support>=policy.min_support for x in rows),
            matching_count=sum(x.matching_valid_support is not None for x in rows),
            eligible=len(selection.ordered_eligible_frame_ids),
            selected=selection.preferred_frame_id,
            selected_support=selected.valid_support if selected else None,
            selected_strict=selected.candidate.confidence_valid_support if selected else None))
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("--config-dir",type=Path,required=True)
    parser.add_argument("--output",type=Path,help="Omit for CPU dry run")
    args=parser.parse_args()
    root=args.source.resolve()
    config=load_full_config("full_reference_recovery",args.config_dir.resolve())
    policy=config.foundation.pipeline
    report=verify_run(root,require_complete=True)
    if not report.ok:
        raise ValueError(report.errors)
    source=load_visualization_source(root,stage="decomposition")
    for recorded,backend in [(source.geometry.backend,config.foundation.geometry),
                             (source.tracks.backend,config.foundation.tracking)]:
        if (recorded.name!=backend.name or recorded.checkpoint_sha256!=backend.checkpoint_sha256
            or (backend.source_commit and recorded.source_commit!=backend.source_commit)):
            raise ValueError("source backend version mismatch")
    if any(g.confidence_threshold!=policy.min_confidence for g in source.geometry.frames):
        raise ValueError("strict confidence differs from source")
    summary=inspect(source,policy)
    receipt=dict(source=str(root),source_sha256=sha256_file(root/"run_manifest.json"),
        source_config_hash=source.run_manifest.config_hash,source_artifacts=report.checked_artifacts,
        mode="reuse_pi3x_sam3",selection_from_saved_masks=summary)
    print(json.dumps(receipt),flush=True)
    if args.output is None:
        return
    output=args.output.resolve()
    if output.is_relative_to(root) or output.exists():
        raise ValueError("use a separate new output directory")
    output.mkdir(parents=True)
    config=_with_full_output(config,output)
    receipt["new_config_hash"]=config_hash(config.foundation)
    atomic_write_json(output/"reuse.json",receipt)
    geometry=_restore_geometry(source.loader,source.geometry)
    tracks=_restore_tracks(source.loader,source.tracks)
    threshold=config.foundation.geometry.options["confidence_threshold"]
    def original_validity(frame):
        # Scene validity was saved after the strict gate. Rebuild the upstream
        # Pi3X validity mask from its raw local, world and probability arrays.
        raw=(np.isfinite(frame.pointmap).all(axis=2)
             &np.isfinite(frame.world_points).all(axis=2)
             &(frame.pointmap[...,2]>0)&(frame.confidence>=threshold))
        if not np.array_equal(frame.validity,raw&(frame.confidence>=policy.min_confidence)):
            raise ValueError("Pi3X validity reconstruction differs from source")
        return replace(frame,validity=raw)
    geometry=replace(geometry,frames=tuple(original_validity(f) for f in geometry.frames),
        backend=replace(geometry.backend,config_hash=receipt["new_config_hash"]))
    tracks=replace(tracks,backend=replace(tracks.backend,config_hash=receipt["new_config_hash"]))
    cached=FoundationBackendResult(geometry,tracks,0.,0.,0.)
    with patch("cog4d.pipeline.v1._run_foundation_backends",return_value=cached) as reused:
        result=run_full(sequence=source.sequence,queries=source.queries,config=config,
            output_root=output,input_base_dir=root/"inputs")
        reused.assert_called_once()
    print(json.dumps(result.verification.to_dict()),flush=True)
    if not result.verification.ok:
        raise RuntimeError("full output verification failed")


if __name__=="__main__":
    main()
