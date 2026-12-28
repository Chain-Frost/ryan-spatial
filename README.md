# ryan-spatial

Raster and vector processing, terrain analysis, LiDAR and QGIS project inspection.

## Install from PyPI

Use Python 3.11 or later. The CI runtime matrix covers Python 3.11, 3.13 and 3.15.

```console
python -m pip install ryan-spatial
```

See [release 26.12.28.1 on PyPI](https://pypi.org/project/ryan-spatial/26.12.28.1/) for release files and metadata.

```python
from ryan_spatial.functions.qgis_project import find_qgis_projects

assert callable(find_qgis_projects)
```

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
python -m pip install --no-index --find-links ./wheelhouse "ryan-spatial==26.12.28.1"
```

Add an extra inside the package requirement when needed, for example
`ryan-spatial[full]==26.12.28.1`.

## API and development

This repository owns reusable geospatial operations. TUFLOW-specific grid and model workflows belong in [ryan-tuflow](https://github.com/Chain-Frost/ryan-tuflow). The [source API](src/ryan_spatial/functions/qgis_project.py) uses the `ryan_spatial` namespace.
[Ryan Tools](https://github.com/Chain-Frost/ryan-tools) owns full workflows, scripts, MCP integration and
legacy import compatibility. See the [compatibility map](https://github.com/Chain-Frost/ryan-tools/blob/main/repo-scripts/migration/compatibility-map.tsv)
for existing imports and their owners.

See [AGENTS.md](AGENTS.md) for installed-wheel validation and the
[CI workflow](.github/workflows/ryan-spatial-ci.yml) for exact job setup.
See [LICENSE](LICENSE) and [NOTICES.md](NOTICES.md) before redistribution.
