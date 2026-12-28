# ryan-spatial

Raster and vector processing, terrain, LiDAR and QGIS project inspection. This is a local migration rehearsal derived from Chain-Frost/ryan-tools at 28ea377a. It has no supported public release.

Import `ryan_spatial` from Python 3.11 or later. Install the local wheel with its declared dependencies in a clean environment. Run `python -m pytest --import-mode=importlib tests` against the installed package. GDAL features require the corresponding native runtime and Python bindings. Ryan Tools owns the end-user scripts, orchestration and complete installation.

## Included modules

- `ryan_spatial.functions.gdal.physical_band`
- `ryan_spatial.functions.gdal.profiling`
- `ryan_spatial.functions.gdal.raster_grid`
- `ryan_spatial.functions.gdal.raster_processing`
- `ryan_spatial.functions.gdal.raster_recompression`
- `ryan_spatial.functions.gdal.stage_storage`
- `ryan_spatial.functions.gdal.terrain_crop`
- `ryan_spatial.functions.gdal.terrain_mosaic`
- `ryan_spatial.functions.gdal.vector_conversion`
- `ryan_spatial.functions.geometry.raster_coordinates`
- `ryan_spatial.functions.lidar_processing`
- `ryan_spatial.functions.qgis_auxiliary`
- `ryan_spatial.functions.qgis_project`
- `ryan_spatial.functions.qgis_project_comparison`
- `ryan_spatial.functions.terrain_processing`

## Reproducing the trial

Use the accepted PyTUFLOW build from Ryan Tools at revision 14b4bc08fe016c1f5af28be49954008a56d23e64 for integration tests that exercise the batch validation API. Some tests require the shared Ryan Tools test data at commit b7fca6986abb870564452c6ed8f886461e2e8a10 under tests/test_data. Keep that data outside distributions. Native ASC_to_ASC and Windows-only checks remain separate.
