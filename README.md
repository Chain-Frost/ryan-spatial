# ryan-spatial

Raster and vector processing, terrain analysis, LiDAR and QGIS project inspection.

This package is staged with the Ryan Tools migration.
[Architecture and rollout status](https://github.com/Chain-Frost/ryan-tools/issues/449)

## Install from a local wheelhouse

Use Python 3.11 through 3.15. Put the reviewed wheel and its dependencies for
your platform and Python version in `wheelhouse`. The five Ryan specialist
packages in this migration use version `26.12.28.1`.

```console
python -m pip install --no-index --find-links ./wheelhouse "ryan-spatial==26.12.28.1"
```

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

To select an extra, use `ryan-spatial[full]==26.12.28.1` or replace `full` with the
extra you need. Ryan Tools installs `[full]` for the specialist packages.

## Validate the installed wheel

Run these commands from the repository root in a clean environment with the base
wheel installed.

```console
python -m pip check
python -I ci/smoke.py
```

Install `pytest` alongside the wheel with `[full]` and run
`python -m pytest -q tests` from the repository root. Install compatible GDAL
native libraries and Python bindings for the `osgeo` tests. The vector conversion
tests use the OpenFileGDB driver.

See [LICENSE](LICENSE) and [NOTICES.md](NOTICES.md) before redistribution.
