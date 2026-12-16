"""Compatibility helpers for audited SAM3 predictor APIs."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any, Protocol


class Sam3PredictorLike(Protocol):
    """Minimal predictor surface used by the imported SAM4D tracker."""

    def handle_request(self, request: Mapping[str, Any]) -> Any:
        """Handle one non-streaming predictor request."""

    def handle_stream_request(
        self, request: Mapping[str, Any]
    ) -> Iterable[Mapping[str, Any]]:
        """Handle one streaming predictor request."""


class PointPromptCacheWarmup:
    """Prime SAM3 frame features before tracker-native point refinement.

    The pinned SAM3 predictor treats point prompts as refinements of an already
    processed video frame.  A fresh/reset session therefore needs one normal
    propagation request for the requested tracking interval before
    ``add_prompt``. Text and box prompts retain the predictor's native behavior.
    """

    def __init__(self, delegate: Sam3PredictorLike, *, last_frame_index: int) -> None:
        if last_frame_index < 0:
            raise ValueError("last_frame_index must be non-negative")
        self._delegate = delegate
        self._last_frame_index = last_frame_index
        self._warmed_frames: set[tuple[str, int]] = set()

    def __getattr__(self, name: str) -> Any:
        """Forward lifecycle and implementation-specific predictor methods."""
        return getattr(self._delegate, name)

    def handle_request(self, request: Mapping[str, Any]) -> Any:
        request_copy = dict(request)
        request_type = str(request_copy.get("type", ""))
        session_id = str(request_copy.get("session_id", ""))

        if request_type == "reset_session":
            result = self._delegate.handle_request(request=request_copy)
            self._warmed_frames = {
                key for key in self._warmed_frames if key[0] != session_id
            }
            return result

        if request_type == "add_prompt" and request_copy.get("points") is not None:
            frame_index = int(request_copy["frame_index"])
            cache_key = (session_id, frame_index)
            if cache_key not in self._warmed_frames:
                self._warm_frame(session_id=session_id, frame_index=frame_index)
                result = self._delegate.handle_request(request=request_copy)
                self._warmed_frames.add(cache_key)
                return result

        return self._delegate.handle_request(request=request_copy)

    def handle_stream_request(
        self, request: Mapping[str, Any]
    ) -> Iterable[Mapping[str, Any]]:
        return self._delegate.handle_stream_request(request=dict(request))

    def _warm_frame(self, *, session_id: str, frame_index: int) -> None:
        if frame_index < 0 or frame_index > self._last_frame_index:
            raise ValueError(
                "point prompt frame_index is outside the configured video: "
                f"{frame_index} not in [0, {self._last_frame_index}]"
            )
        warmup_request = {
            "type": "propagate_in_video",
            "session_id": session_id,
            "propagation_direction": "forward",
            "start_frame_index": frame_index,
            "max_frame_num_to_track": self._last_frame_index - frame_index,
        }
        for _response in self._delegate.handle_stream_request(request=warmup_request):
            pass
