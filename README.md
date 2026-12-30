# Ryan Spatial

Use Ryan Spatial to audit QGIS projects, process terrain grids and work with point clouds.
You can inspect a project's layer references without opening QGIS or installing GDAL.

| Task | Start here | Install |
| --- | --- | --- |
| Check where a QGIS project looks for its data | [Layer source example](#list-qgis-layer-sources) | Base |
| Compare two project files | [Project comparison](src/ryan_spatial/functions/qgis_project_comparison.py) | Base |
| Check grid alignment before combining rasters | [Grid checks](src/ryan_spatial/functions/gdal/raster_grid.py) | `raster` and [GDAL](#native-gdal) |
| Convert LAZ point clouds to LAS | [LiDAR functions](src/ryan_spatial/functions/lidar_processing.py) | `lidar` |

The base wheel includes a tested offline example in [capabilities.json](src/ryan_spatial/capabilities.json).
With Ryan Tools installed, use `ryan-tools guide spatial.local_source_path` to inspect its assumptions and expected result.

## Install from PyPI

Use Python 3.11 or later. The first example uses the base package.

```console
python -m pip install ryan-spatial
```

[Optional features](#optional-features) · [Offline installation](#install-offline) ·
[PyPI releases](https://pypi.org/project/ryan-spatial/) · [Validation](#validation-and-related-projects)

## List QGIS layer sources

After moving a project, check which layers still refer to the old directory.
Run this beside your `.qgs` or `.qgz` file and substitute its name below.

```python
from pathlib import Path

from ryan_spatial.functions.qgis_project import local_source_path, project_layer_sources

project = Path("catchment.qgz")
for layer in project_layer_sources(project):
    path = local_source_path(project, layer.uri, provider=layer.provider)
    print(layer.name, layer.provider, path if path is not None else "Check provider")
```

For a layer pointing to `./water.gpkg|layername=streams`, the output identifies the
GeoPackage relative to the project folder. **Check provider** means the source could
not be resolved as a local path, as with a web service. It does not imply a broken layer.

The example reads the declared source URIs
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
[Terrain evidence](docs/TERRAIN_EVIDENCE.md) records grid, resampling and crop checks.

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
