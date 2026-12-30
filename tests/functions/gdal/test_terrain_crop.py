"""Native-grid terrain crop coverage, priority and output integrity."""

from dataclasses import replace
from pathlib import Path

import fiona
import numpy as np
import pytest
import rasterio
from affine import Affine
from numpy.typing import NDArray
from rasterio.crs import CRS
from shapely.geometry import box, mapping

pytest.importorskip("osgeo.gdal")

from ryan_spatial.functions.gdal.terrain_crop import (
    AnalysisBounds,
    TerrainLayer,
    build_plan,
    write_coverage_qa,
    write_layer,
)

SOURCE_CRS = "EPSG:7850"
NODATA = -9999.0
X = 450000.0
Y = 6500000.0
BOUNDS = AnalysisBounds(X, Y, X + 4.0, Y + 4.0)


def _terrain(
    path: Path,
    values: NDArray[np.float32],
    *,
    order: int = 1,
    x_offset: float = 0.0,
    crs: str = SOURCE_CRS,
    nodata: float | None = NODATA,
) -> TerrainLayer:
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=values.shape[1],
        height=values.shape[0],
        count=1,
        dtype="float32",
        transform=Affine(1.0, 0.0, X + x_offset, 0.0, -1.0, Y + 4.0),
        crs=crs,
        nodata=nodata,
    ) as dataset:
        dataset.write(values, 1)
        dataset.update_tags(1, SOURCE=path.stem)
    return TerrainLayer(order, order, path, None, path.name, f"Read GRID Zpts == {path.name}")


def test_native_crop_retains_precedence_fallback_and_writes_coverage_qa(tmp_path: Path) -> None:
    lower = np.arange(16, dtype=np.float32).reshape(4, 4) + np.float32(10)
    upper = np.arange(8, dtype=np.float32).reshape(4, 2) + np.float32(100)
    upper[0, 0] = NODATA
    output = tmp_path / "products"
    layers = (
        _terrain(tmp_path / "background.tif", lower),
        _terrain(tmp_path / "survey.tif", upper, order=2, x_offset=2.0),
    )
    source_bytes = [layer.source.read_bytes() for layer in layers]
    grid, plan = build_plan(layers, output, BOUNDS, SOURCE_CRS, 2.0, 0.0)

    assert grid.shape == (2, 2)
    np.testing.assert_array_equal(plan[0].retained_mask, [[True, True], [True, False]])
    np.testing.assert_array_equal(plan[1].retained_mask, [[False, True], [False, True]])
    assert [(item.active_cells, item.responsibility_cells, item.retained_cells) for item in plan] == [
        (4, 3, 3),
        (2, 2, 2),
    ]
    for item in plan:
        write_layer(item, grid, BOUNDS, conservative_native=True)
    assert [layer.source.read_bytes() for layer in layers] == source_bytes

    expected_lower = lower.copy()
    expected_lower[2:, 2:] = NODATA
    for item, expected, west in ((plan[0], expected_lower, X), (plan[1], upper, X + 2.0)):
        with rasterio.open(item.output) as actual:
            assert actual.transform == Affine(1.0, 0.0, west, 0.0, -1.0, Y + 4.0)
            assert actual.crs == CRS.from_string(SOURCE_CRS)
            assert actual.nodata == NODATA
            assert actual.dtypes == ("float32",)
            assert actual.tags(1)["SOURCE"] == item.layer.source.stem
            np.testing.assert_array_equal(actual.read(1), expected)
            np.testing.assert_array_equal(actual.read_masks(1) != 0, expected != NODATA)

    output_bytes = plan[0].output.read_bytes()
    with pytest.raises(FileExistsError):
        write_layer(plan[0], grid, BOUNDS, conservative_native=True)
    assert plan[0].output.read_bytes() == output_bytes

    report = write_coverage_qa(output, grid, BOUNDS, plan, certify_native=True, relative_to=output)
    assert report["gpkg"] == "terrain_coverage_qa.gpkg"
    assert report["final_uncovered_planning_cells"] == 0
    assert report["lost_original_planning_cells"] == 0
    assert report["uncertified_native_planning_cells"] == 0
    assert report["unpreserved_priority_source_cells"] == 0
    assert (output / "terrain_coverage_qa.gpkg").is_file()


@pytest.mark.parametrize(
    ("crs", "nodata", "message"),
    [("EPSG:28350", NODATA, "Terrain CRS must be"), (SOURCE_CRS, None, "must declare NoData")],
)
def test_planner_refuses_incompatible_native_terrain(
    tmp_path: Path, crs: str, nodata: float | None, message: str
) -> None:
    layer = _terrain(tmp_path / "terrain.tif", np.ones((4, 4), dtype=np.float32), crs=crs, nodata=nodata)
    destination = tmp_path / "products"
    with pytest.raises(ValueError, match=message):
        build_plan([layer], destination, BOUNDS, SOURCE_CRS, 2.0, 0.0)
    assert not destination.exists()


def test_planner_refuses_oversize_grid_before_opening_sources(tmp_path: Path) -> None:
    missing = tmp_path / "missing.tif"
    layer = TerrainLayer(1, 1, missing, None, missing.name, "Read GRID Zpts == missing.tif")
    with pytest.raises(ValueError, match="Unsafe terrain planning grid size 4x4"):
        build_plan([layer], tmp_path / "products", BOUNDS, SOURCE_CRS, 1.0, 0.0, max_cells=8)


def test_polygon_clip_requires_full_planning_cell_coverage_to_remove_fallback(tmp_path: Path) -> None:
    fallback = _terrain(tmp_path / "fallback.tif", np.full((4, 4), 10.0, dtype=np.float32))
    survey = _terrain(tmp_path / "survey.tif", np.full((4, 4), 20.0, dtype=np.float32), order=2)
    clip = tmp_path / "survey_clip.gpkg"
    with fiona.open(
        clip,
        "w",
        driver="GPKG",
        crs=SOURCE_CRS,
        schema={"geometry": "Polygon", "properties": {}},
    ) as vector:
        vector.write({"geometry": mapping(box(X + 1.25, Y, X + 4.0, Y + 4.0)), "properties": {}})

    output = tmp_path / "products"
    grid, plan = build_plan([fallback, replace(survey, mask=clip)], output, BOUNDS, SOURCE_CRS, 2.0, 0.0)
    assert plan[1].active_cells == 4
    assert plan[0].responsibility_cells == 2
    np.testing.assert_array_equal(plan[0].retained_mask, [[True, False], [True, False]])
    for item in plan:
        write_layer(item, grid, BOUNDS, conservative_native=True)
    with rasterio.open(plan[0].output) as result:
        assert result.transform == Affine(1.0, 0.0, X, 0.0, -1.0, Y + 4.0)
        np.testing.assert_array_equal(result.read(1), np.full((4, 2), 10.0, dtype=np.float32))

    qa = write_coverage_qa(output, grid, BOUNDS, plan, certify_native=True)
    assert qa["uncertified_native_planning_cells"] == 0
    assert qa["unpreserved_priority_source_cells"] == 0


def test_failed_native_verification_removes_crop_and_preserves_source(tmp_path: Path) -> None:
    values = np.ones((4, 4), dtype=np.float32)
    values[0, 0] = NODATA
    layer = _terrain(tmp_path / "terrain.tif", values)
    with rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True), rasterio.open(layer.source, "r+") as source:
        # The explicit validity mask takes precedence over the declared NoData value.
        source.write_mask(np.full(values.shape, 255, dtype=np.uint8))
    with rasterio.open(layer.source) as source:
        assert source.read_masks(1)[0, 0] == 255
    source_bytes = layer.source.read_bytes()

    output = tmp_path / "products"
    grid, (planned,) = build_plan([layer], output, BOUNDS, SOURCE_CRS, 2.0, 0.0)
    with pytest.raises(ValueError, match="Prepared terrain lost native priority coverage or values"):
        write_layer(planned, grid, BOUNDS, conservative_native=True)

    assert list(output.iterdir()) == []
    assert layer.source.read_bytes() == source_bytes


@pytest.mark.parametrize("conservative", [False, True])
def test_crop_centres_and_touched_boundary_preserve_native_values(tmp_path: Path, conservative: bool) -> None:
    values = np.arange(16, dtype=np.float32).reshape(4, 4)
    layer = _terrain(tmp_path / "terrain.tif", values)
    # The western native pixel is touched from x=0.75 to 1, but its centre is x=0.5.
    bounds = AnalysisBounds(X + 0.75, Y, X + 4.0, Y + 4.0)
    grid, (planned,) = build_plan([layer], tmp_path / "crop", bounds, SOURCE_CRS, 2.0, 0.0)
    if conservative:
        write_layer(planned, grid, bounds, conservative_native=True)
    else:
        write_layer(planned, grid, bounds)

    expected = values.copy()
    if not conservative:
        expected[:, 0] = NODATA
    with rasterio.open(planned.output) as result:
        assert result.transform == Affine(1, 0, X, 0, -1, Y + 4)
        np.testing.assert_array_equal(result.read(1), expected)
        np.testing.assert_array_equal(result.read_masks(1) != 0, expected != NODATA)
