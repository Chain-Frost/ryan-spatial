# ryan-spatial

Raster and vector processing, terrain analysis, LiDAR and QGIS project inspection.

[Install](#install-from-pypi) · [Example](#list-qgis-layer-sources) ·
[Extras](#optional-features) · [Offline install](#install-offline) ·
[Validation and related projects](#validation-and-related-projects)

## Install from PyPI

Use Python 3.11 or later. The CI runtime matrix covers Python 3.11, 3.13 and 3.15.

```console
python -m pip install ryan-spatial
```

See [ryan-spatial on PyPI](https://pypi.org/project/ryan-spatial/) for release files and metadata.

## List QGIS layer sources

```python
from pathlib import Path

from ryan_spatial.functions.qgis_project import project_layer_sources

for layer in project_layer_sources(Path("catchment.qgz")):
    print(layer.name, layer.provider, layer.uri)
```

Use a local `.qgs` or `.qgz` project. This reads the declared source URIs
without opening layer data or launching QGIS. Check source accessibility,
coordinate reference systems and layer contents separately.

## Optional features

| Extra | Adds |
| --- | --- |
| `raster` | Grid, vector and terrain processing |
| `lidar` | LAS and LAZ point cloud reads |
| `full` | All package-managed extras |

For example, install all package-managed features with
`python -m pip install "ryan-spatial[full]"`. Choose an individual extra for a
smaller environment. Ryan Tools installs the `full` profiles.

## Native GDAL

The base package supports QGIS project inspection without GDAL. Raster or vector
operations that import `osgeo` require compatible GDAL native libraries and
matching Python bindings. OpenFileGDB tests also require that driver.

On Windows, see the [GIS bootstrap script](https://github.com/Chain-Frost/ryan-tools/blob/28ea377ac759845e9d0ec039b5754648ad40224e/repo-scripts/ci_gis_bootstrap.py)
used by CI. On Ubuntu, the workflow installs `libgdal-dev`, then builds Python
bindings matching `gdal-config --version`. See the
[CI workflow](.github/workflows/ryan-spatial-ci.yml) for both setups.

## Install offline

Put the selected wheel and its Python dependencies for your platform and
Python version in `wheelhouse`. Provision any native or separately managed
requirements for the features you use.

```console
python -m pip install --no-index --find-links ./wheelhouse "ryan-spatial"
```

Add an extra inside the package requirement when needed, for example
`ryan-spatial[full]`.

## Validation and related projects

Before combining rasters, check the CRS and its units, affine transform,
grid alignment and NoData mask. Check projected linear units before deriving
areas or volumes. See the [QGIS project API](src/ryan_spatial/functions/qgis_project.py)
and [raster grid checks](src/ryan_spatial/functions/gdal/raster_grid.py).

[ryan-tuflow](https://github.com/Chain-Frost/ryan-tuflow) owns TUFLOW-specific grid and model workflows.
[Ryan Tools](https://github.com/Chain-Frost/ryan-tools) owns full workflows, scripts, MCP integration and
legacy import compatibility. See the [compatibility map](https://github.com/Chain-Frost/ryan-tools/blob/main/repo-scripts/migration/compatibility-map.tsv)
for existing imports and their owners.

See [AGENTS.md](AGENTS.md) for installed-wheel validation and the
[CI workflow](.github/workflows/ryan-spatial-ci.yml) for exact job setup.
See [LICENSE](LICENSE) and [NOTICES.md](NOTICES.md) before redistribution.
