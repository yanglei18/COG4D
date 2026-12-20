# Configuration

For the seven Multi-Object sequences, start with the
[environment guide](../docs/environment.md). The [launcher](../scripts/run_multi_object.sh)
selects the reconstruction settings and GPU dependencies automatically.
After setup, set the [dataset path](../docs/multi-object.md#prepare-the-inputs)
in the active `cog4d` environment.

| Files | Purpose |
| --- | --- |
| [backends.json](multi-object/backends.json) | Source revisions and checks for the model repositories |
| [weights.json](multi-object/weights.json) | Model filenames and checksums. See the [model guide](../docs/models.md) for downloads. |
| [main.txt](multi-object/main.txt) and [sam3d.txt](multi-object/sam3d.txt) | Dependencies installed automatically for each group of models |
| [extensions.txt](multi-object/extensions.txt) | Additional compiled dependencies |
| [installed/](multi-object/installed) | Version constraints for the driver and both model environments |

Each worker requirements file includes its own constraints from `installed/`.
Keep a package's exact version in that file when updating the environment.

The YAML files configure the general COG4D pipeline and its tests. You can
explore the [backend options](backends) and [path settings](paths/default.yaml)
there. Reproducing Multi-Object requires no YAML edits.
