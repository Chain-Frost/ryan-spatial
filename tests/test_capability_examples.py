"""Replay the raster capability examples using the installed package resources."""

import json
from importlib.resources import files

import pytest


@pytest.mark.parametrize(
    ("capability_id", "required_module"),
    [
        ("spatial.sample_raster_along_line", "rasterio"),
        ("spatial.validate_same_grid", "osgeo.gdal"),
    ],
)
def test_raster_capability_example(capability_id: str, required_module: str) -> None:
    pytest.importorskip(required_module)
    recipes = json.loads(files("ryan_spatial").joinpath("capabilities.json").read_text(encoding="utf-8"))
    (recipe,) = [recipe for recipe in recipes if recipe["id"] == capability_id]
    exec(recipe["example"], {})  # noqa: S102 - trusted wheel example only
