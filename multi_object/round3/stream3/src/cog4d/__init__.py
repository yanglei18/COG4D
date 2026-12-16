"""COG4D package foundation with no eager model imports."""

from cog4d.config import (
    BackendConfig,
    BackendSelection,
    Cog4DConfig,
    PipelineConfig,
    default_config_dir,
)

__all__ = [
    "BackendConfig",
    "BackendSelection",
    "Cog4DConfig",
    "PipelineConfig",
    "default_config_dir",
]

__version__ = "0.1.0"
