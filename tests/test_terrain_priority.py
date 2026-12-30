"""Synthetic co-located horizontal CRS tests; not a field qualification."""

import hashlib
from pathlib import Path
from typing import TypedDict

import numpy as np
import pytest
import rasterio
from affine import Affine
from numpy.typing import NDArray
from rasterio.crs import CRS
from rasterio.warp import transform_bounds

from ryan_spatial.functions.gdal.terrain_crop import allocate_retained_coverage
from ryan_spatial.functions.gdal.terrain_mosaic import compose_terrain, require_horizontal_crs


class _ResolutionOverride(TypedDict, total=False):
    resolution_m: float


def _write(path: Path, values: NDArray[np.float64], crs: CRS, transform: Affine) -> None:
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=values.shape[0],
        width=values.shape[1],
        count=1,
        dtype="float32",
        crs=crs,
        transform=transform,
        nodata=-9999,
    ) as dst:
        dst.write(values.astype(np.float32), 1)


def test_colocated_horizontal_mixed_crs_priority_and_elevations(tmp_path: Path) -> None:
    projected, geographic = CRS.from_epsg(28350), CRS.from_epsg(4326)
    fine, coarse = tmp_path / "fine.tif", tmp_path / "coarse.tif"
    _write(coarse, np.full((100, 100), 123.0), geographic, Affine(0.0003, 0, 115.0, 0, -0.0003, -31.0))
    west, south, east, north = transform_bounds(geographic, projected, 115.0, -31.03, 115.03, -31.0)
    x, y = round((west + east) / 2) - 50, round((south + north) / 2) + 50
    fine_values = np.full((100, 100), 200.0)
    fine_values[45:55, 45:55] = -9999
    _write(fine, fine_values, projected, Affine(1, 0, x, 0, -1, y))
    sources = [fine, coarse]
    before = [hashlib.sha256(path.read_bytes()).hexdigest() for path in sources]
    result = compose_terrain(
        sources,
        target_crs=projected,
        directory=tmp_path / "out",
        resolution_m=1,
        bounds=(x, y - 100, x + 100, y),
    )
    with rasterio.open(result.dem) as dem, rasterio.open(result.source_index) as index:
        assert dem.shape == index.shape == (100, 100)
        assert dem.crs == index.crs == projected
        np.testing.assert_array_equal(index.read(1), np.where(fine_values == -9999, 2, 1))
        np.testing.assert_allclose(dem.read(1), np.where(fine_values == -9999, 123, 200), rtol=0, atol=1e-5)
    assert before == [hashlib.sha256(path.read_bytes()).hexdigest() for path in sources]


@pytest.mark.parametrize("epsg", [4979, 9518])
def test_vertical_or_three_dimensional_crs_requires_explicit_review(epsg: int) -> None:
    with pytest.raises(ValueError, match="two-dimensional horizontal CRS"):
        require_horizontal_crs(CRS.from_epsg(epsg))


def _raster(path: Path, pixels: NDArray[np.generic], *, west: float, north: float) -> None:
    with rasterio.open(
        path,
        mode="w",
        driver="GTiff",
        count=1,
        width=pixels.shape[1],
        height=pixels.shape[0],
        crs="EPSG:28350",
        transform=Affine(1, 0, west, 0, -1, north),
        dtype="float32",
        nodata=-9999,
    ) as output:
        output.write(pixels.astype("float32"), 1)


def test_lidar_overrides_srtm_and_srtm_fills_void(tmp_path: Path) -> None:
    coarse = tmp_path / "srtm.tif"
    lidar = tmp_path / "lidar.tif"
    _raster(coarse, np.full((10, 10), 100), west=0, north=10)
    pixels = np.full((2, 2), 200.0)
    pixels[0, 0] = -9999
    _raster(lidar, pixels, west=4, north=6)
    merged = compose_terrain(
        [lidar, coarse],
        target_crs=CRS.from_epsg(28350),
        directory=tmp_path / "outputs",
        resolution_m=1,
    )
    with rasterio.open(merged.dem) as dataset, rasterio.open(merged.source_index) as source_index:
        elev = dataset.read(1)
        source = source_index.read(1)
    assert elev[4, 4] == 100.0
    assert np.all(elev[4:6, 4:6][pixels != -9999] == 200)
    assert source[4, 4] == 2
    assert np.all(source[4:6, 4:6][pixels != -9999] == 1)


def test_reverse_terrain_priority(tmp_path: Path) -> None:
    a, b = tmp_path / "a.tif", tmp_path / "b.tif"
    _raster(a, np.full((5, 5), 1), west=0, north=5)
    _raster(b, np.full((5, 5), 2), west=0, north=5)
    first = compose_terrain([a, b], target_crs=CRS.from_epsg(28350), directory=tmp_path / "first")
    last = compose_terrain([b, a], target_crs=CRS.from_epsg(28350), directory=tmp_path / "last")
    with rasterio.open(first.dem) as f, rasterio.open(last.dem) as last_dem:
        assert np.all(f.read(1) == 1)
        assert np.all(last_dem.read(1) == 2)


def test_reject_unbounded_fine_grid(tmp_path: Path) -> None:
    a = tmp_path / "a.tif"
    _raster(a, np.ones((5, 5)), west=0, north=5)
    with pytest.raises(ValueError, match="Unsafe"):
        compose_terrain([a], target_crs=CRS.from_epsg(28350), directory=tmp_path / "out", max_cells=5)


def test_retained_coverage_includes_requested_seam_buffer() -> None:
    lower = np.ones((15, 15), dtype=bool)
    higher = np.zeros((15, 15), dtype=bool)
    higher[4:11, 4:11] = True

    allocated = allocate_retained_coverage((lower, higher), buffer_cells=2)
    retained_lower, lower_responsibility = allocated[0]
    retained_higher, higher_responsibility = allocated[1]

    assert lower_responsibility == lower.size - np.count_nonzero(higher)
    assert higher_responsibility == np.count_nonzero(higher)
    assert retained_higher[7, 7]
    assert retained_lower[4, 7]  # two-cell seam allowance beneath the higher layer
    assert not retained_lower[7, 7]  # deep redundant overlap is removed


@pytest.mark.parametrize(
    ("resolution", "expected_transform", "shape", "cell", "elevation"),
    [
        (None, Affine(2, 0, 100, 0, -2, 208), (4, 5), (1, 1), 19.0),
        (1.0, Affine(1, 0, 101, 0, -1, 208), (8, 8), (2, 2), 21.5),
    ],
)
def test_bilinear_mosaic_preserves_plane_on_snapped_grid(
    tmp_path: Path,
    resolution: float | None,
    expected_transform: Affine,
    shape: tuple[int, int],
    cell: tuple[int, int],
    elevation: float,
) -> None:
    crs = CRS.from_epsg(28350)
    transform = Affine(2, 0, 101, 0, -2, 209)
    src = tmp_path / "plane.tif"
    # Centres are x = 102, 104, ... and y = 208, 206, ... .
    # z = 3(x - 100) + 2(y - 200), with 22 m at the first centre.
    plane = 22.0 + 6.0 * np.arange(5)[None, :] - 4.0 * np.arange(5)[:, None]
    _write(src, plane, crs, transform)
    resolution_options: _ResolutionOverride = {} if resolution is None else {"resolution_m": resolution}
    mosaic = compose_terrain(
        [src],
        target_crs=crs,
        directory=tmp_path / "base",
        bounds=(101.25, 200.25, 108.75, 207.75),
        **resolution_options,
    )
    shifted_src = tmp_path / "shifted.tif"
    _write(shifted_src, plane + 16.0, crs, transform)
    shifted = compose_terrain(
        [shifted_src],
        target_crs=crs,
        directory=tmp_path / "shifted",
        bounds=(101.25, 200.25, 108.75, 207.75),
        **resolution_options,
    )

    assert mosaic.resolution_m == expected_transform.a
    with rasterio.open(mosaic.dem) as base, rasterio.open(shifted.dem) as offset:
        assert base.shape == offset.shape == shape
        assert base.transform == offset.transform == expected_transform
        assert base.crs == offset.crs == crs
        np.testing.assert_array_equal(base.read_masks(1), offset.read_masks(1))
        assert base.read_masks(1)[cell] == 255
        assert base.read(1)[cell] == pytest.approx(elevation, abs=0.0, rel=0.0)
        assert offset.read(1)[cell] == pytest.approx(elevation + 16.0, abs=0.0, rel=0.0)
    with rasterio.open(mosaic.source_index) as source:
        assert source.read(1)[cell] == 1
