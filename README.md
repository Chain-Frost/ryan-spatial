# ryan-spatial

Raster and vector processing, terrain, LiDAR and QGIS project inspection. This is an isolated migration candidate for [Ryan Tools #449](https://github.com/Chain-Frost/ryan-tools/issues/449). It has no authorised public release.

## Use the local wheel

With Python 3.11–3.15, place the five trial wheels and their third-party dependencies in a local wheelhouse. Select only the features you need. Ryan Tools selects all package-managed features.

```console
python -m pip install --no-index --find-links ./wheelhouse "ryan-spatial==26.12.28.1"
```

```python
from ryan_spatial.functions.qgis_project import find_qgis_projects
assert callable(find_qgis_projects)
```

The base dependencies are ryan-core==26.12.28.1, loguru, numpy. Install `ryan-spatial[full]` for all package-managed profiles.

| Profile | Requirements |
|---|---|
| `raster` | `affine`, `fiona`, `geopandas`, `pandas`, `pyproj`, `rasterio`, `scipy`, `shapely>=2`, `tqdm`, `typing_extensions>=4.12` |
| `lidar` | `laspy>=2.7`, `lazrs>=0.9` |
| `full` | `ryan-spatial[raster,lidar]` |

Preserve CRS, affine transforms, NoData and cell orientation. GDAL code needs matching native bindings. Importing the QGIS inspection API must not initialise GDAL.

## Validation and ownership

Run `python -m pytest tests` with the full installed wheel and pytest. Use the shared test-data checkout at revision `b7fca6986abb870564452c6ed8f886461e2e8a10` under `tests/test_data` for file discovery tests. Core tests also need psutil. GIS tests may require external GDAL bindings. Native tools are qualified separately. The complete installer, copied wrappers, MCP, embedded initialiser and orchestration remain with Ryan Tools.

See [LICENSE](LICENSE) and [NOTICES.md](NOTICES.md) before redistribution.
