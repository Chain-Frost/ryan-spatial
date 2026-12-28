# ryan-spatial development

## Package requirements

- Preserve CRS, affine transforms, NoData handling, cell orientation and numerical tolerances.
- Keep QGIS project inspection usable from the base wheel without initialising GDAL. Qualify workflows that import `osgeo` with matching native libraries and Python bindings.
- Test changes to raster and vector operations using fixtures that exercise the affected metadata and data values.

## Shared development requirements

- Write Python 3.11-compatible code. Use built-in generics, explicit units and typed public functions.
- Keep imports independent of `ryan_library`. Put shared primitives in `ryan_core` and check the Ryan Tools legacy import map when changing an API.
- Keep diagnostics and provenance. Document changes to invalid-input behavior, output schemas or ordering.
- Validate the built wheel in clean environments. Run `python -m pip check`, `python -I ci/smoke.py` and the relevant installed-wheel and consumer compatibility tests.
- Use the checked-in Ruff configuration and run `pyright --project ci/pyrightconfig.json` with the CI typing dependencies. Validate runtime behavior on Windows Python 3.11 and 3.15 and on Linux as configured in CI.
- Preserve imported history and use squash merges for subsequent pull requests. Publication requires explicit authorization.
