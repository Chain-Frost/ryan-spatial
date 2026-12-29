"""Native-grid terrain crops preserve fallbacks where later coverage is incomplete."""

from pathlib import Path

import numpy as np
import pytest
import rasterio
from affine import Affine
from numpy.typing import NDArray
from rasterio.crs import CRS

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
