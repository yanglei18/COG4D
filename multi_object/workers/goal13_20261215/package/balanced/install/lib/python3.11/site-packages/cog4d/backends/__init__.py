"""Public backend interfaces, factory, and lightweight mock implementations."""

from cog4d.backends.base import (
    DenseMatcherBackend,
    ObjectCompletionBackend,
    ObjectPoseInitializerBackend,
    SceneGeometryBackend,
    VideoTrackerBackend,
)
from cog4d.backends.lifecycle import BackendLifecycle, close_backend, managed_backend
from cog4d.backends.mast3r import Mast3RDenseMatcherBackend
from cog4d.backends.mock import (
    MockDenseMatcherBackend,
    MockObjectCompletionBackend,
    MockSceneGeometryBackend,
    MockVideoTrackerBackend,
)
from cog4d.backends.pi3x import Pi3SceneGeometryBackend, Pi3XSceneGeometryBackend
from cog4d.backends.registry import (
    BackendKind,
    BackendRegistry,
    available_backends,
    create_backend,
    register_backend,
)
from cog4d.backends.sam3 import Sam3VideoTrackerBackend
from cog4d.backends.sam3d import Sam3DObjectCompletionBackend

MockGeometryBackend = MockSceneGeometryBackend
MockTrackerBackend = MockVideoTrackerBackend
MockCompletionBackend = MockObjectCompletionBackend
MockMatcherBackend = MockDenseMatcherBackend

__all__ = [
    "BackendKind",
    "BackendLifecycle",
    "BackendRegistry",
    "DenseMatcherBackend",
    "MockCompletionBackend",
    "MockDenseMatcherBackend",
    "MockGeometryBackend",
    "MockObjectCompletionBackend",
    "MockSceneGeometryBackend",
    "MockTrackerBackend",
    "MockMatcherBackend",
    "MockVideoTrackerBackend",
    "Mast3RDenseMatcherBackend",
    "ObjectCompletionBackend",
    "ObjectPoseInitializerBackend",
    "Pi3SceneGeometryBackend",
    "Pi3XSceneGeometryBackend",
    "Sam3DObjectCompletionBackend",
    "Sam3VideoTrackerBackend",
    "SceneGeometryBackend",
    "VideoTrackerBackend",
    "available_backends",
    "close_backend",
    "create_backend",
    "managed_backend",
    "register_backend",
]
