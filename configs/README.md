# Configuration

For the seven Multi-Object sequences, start with the
[environment guide](../docs/environment.md). The [launcher](../scripts/run_multi_object.sh)
selects the reconstruction settings for you. Set your local paths in the shell
as shown in the [run guide](../docs/multi-object.md#prepare-the-inputs).

| Files | Purpose |
| --- | --- |
| [backends.json](multi-object/backends.json) | Source revisions and checks for the model repositories |
| [weights.json](multi-object/weights.json) | Model filenames and checksums. See the [model guide](../docs/models.md) for downloads. |
| [main.txt](multi-object/main.txt) and [sam3d.txt](multi-object/sam3d.txt) | Python dependencies for the two worker environments |
| [extensions.txt](multi-object/extensions.txt) | Additional compiled dependencies |
| [installed/](multi-object/installed) | Package versions recorded for each environment |

The YAML files configure the general COG4D pipeline and its tests. You can
explore the [backend options](backends) and [path settings](paths/default.yaml)
there. Reproducing Multi-Object requires no YAML edits.
