from __future__ import annotations

# pyright: reportPrivateUsage=false
from pathlib import Path
from typing import Protocol, cast

import numpy as np
import numpy.typing as npt
import pytest
import rasterio
from affine import Affine
from loguru import logger

from ryan_spatial.functions.gdal.stage_storage import compute_stage_storage, find_elevation_bounds
from ryan_spatial.functions.terrain_processing import read_geotiff


class _RasterWriter(Protocol):
    scales: tuple[float, ...]
    offsets: tuple[float, ...]

    def set_band_unit(self, index: int, unit: str) -> None: ...

    def write(self, data: npt.NDArray[np.float32 | np.int64 | np.uint64], indexes: int) -> None: ...

    def write_mask(self, mask: npt.NDArray[np.uint8]) -> None: ...

    def close(self) -> None: ...


def _write_dem(
    dem_path: Path,
    data: npt.NDArray[np.float32 | np.int64 | np.uint64],
    crs: str | None = "EPSG:32750",
    *,
    mask: npt.NDArray[np.uint8] | None = None,
    unit: str | None = None,
    scale: float = 1,
    offset: float = 0,
    nodata: int | float | None = -9999.0,
) -> None:
    destination = cast(
        "_RasterWriter",
        rasterio.open(
            dem_path,
            "w",
            driver="GTiff",
            height=data.shape[0],
            width=data.shape[1],
            count=1,
            dtype=data.dtype,
            crs=crs,
            transform=Affine(1.0, 0, 0.0, 0, -1.0, 10.0),
            nodata=nodata,
        ),
    )
    try:
        destination.write(data, 1)
        if unit is not None:
            destination.set_band_unit(1, unit)
        destination.scales = (scale,)
        destination.offsets = (offset,)
        if mask is not None:
            destination.write_mask(mask)
    finally:
        destination.close()


def test_compute_stage_storage_for_known_cells(tmp_path: Path) -> None:
    dem_path = tmp_path / "bowl.tif"
    data = np.full((4, 10), -9999.0, dtype=np.float32)
    data[0, 0:5] = 1.0
    data[1, 0:10] = 2.0
    data[2:4, 0:10] = 3.0
    _write_dem(dem_path, data)

    volumes = compute_stage_storage(dem_path, levels=[0.5, 1.5, 2.5, 3.5])

    assert volumes == {0.5: 0.0, 1.5: 2.5, 2.5: 12.5, 3.5: 37.5}
    assert compute_stage_storage(dem_path, levels=[50, 150, 250, 350], level_unit="cm") == volumes
    with pytest.raises(ValueError, match="Incompatible units"):
        compute_stage_storage(dem_path, levels=[1, 2], level_unit="m²")


@pytest.mark.parametrize(
    ("unit", "scale", "offset", "message"),
    [
        ("m", 0.01, 0, "scale 0.01"),
        (None, 1, 1, "offset 1"),
        ("ft", 1, 0, "unit .*received 'ft'"),
        ("cm", 1, 0, "unit .*received 'cm'"),
    ],
)
def test_stage_storage_rejects_incompatible_elevation_metadata(
    tmp_path: Path, unit: str | None, scale: float, offset: float, message: str
) -> None:
    dem_path = tmp_path / "metadata.tif"
    _write_dem(dem_path, np.array([[100]], dtype=np.float32), "EPSG:28350", unit=unit, scale=scale, offset=offset)

    with pytest.raises(ValueError, match=rf"metadata\.tif: band 1.*{message}"):
        find_elevation_bounds(dem_path)
    with pytest.raises(ValueError, match=rf"metadata\.tif: band 1.*{message}"):
        compute_stage_storage(dem_path, [2])

    _write_dem(dem_path, np.array([[1]], dtype=np.float32), "EPSG:28350", unit="metre")
    assert find_elevation_bounds(dem_path) == (1, 1)
    assert compute_stage_storage(dem_path, [2]) == {2: 1}


def test_stage_storage_respects_mask_and_effective_nodata(tmp_path: Path) -> None:
    dem_path = tmp_path / "masked.tif"
    data = np.array([[99, 100, 101, -9999]], dtype=np.float32)
    _write_dem(dem_path, data, mask=np.array([[0, 255, 255, 255]], dtype=np.uint8))

    assert find_elevation_bounds(dem_path) == (100, 101)
    assert compute_stage_storage(dem_path, [102]) == {102: 3}
    # The override replaces the numeric sentinel but cannot restore the masked 99.
    assert find_elevation_bounds(dem_path, nodata_value=101) == (-9999, 100)
    assert compute_stage_storage(dem_path, [102], nodata_value=101) == {102: 10103}


def test_stage_storage_override_replaces_metadata_only_mask(tmp_path: Path) -> None:
    dem_path = tmp_path / "override.tif"
    _write_dem(dem_path, np.array([[-9999, 100]], dtype=np.float32))

    assert find_elevation_bounds(dem_path, nodata_value=100) == (-9999, -9999)
    assert compute_stage_storage(dem_path, [-9998], nodata_value=100) == {-9998: 1}


@pytest.mark.parametrize("value", [-9999, np.nan, 99])
def test_stage_storage_rejects_empty_coverage(tmp_path: Path, value: float) -> None:
    dem_path = tmp_path / "empty.tif"
    mask = np.zeros((2, 2), dtype=np.uint8) if value == 99 else None
    _write_dem(dem_path, np.full((2, 2), value, dtype=np.float32), mask=mask)

    with pytest.raises(ValueError, match="no finite data cells"):
        find_elevation_bounds(dem_path)
    with pytest.raises(ValueError, match="no finite data cells"):
        compute_stage_storage(dem_path, [102])


def test_stage_storage_accepts_valid_dry_dem(tmp_path: Path) -> None:
    dem_path = tmp_path / "dry.tif"
    _write_dem(dem_path, np.full((2, 2), 103, dtype=np.float32))

    assert compute_stage_storage(dem_path, [102]) == {102: 0}


def test_compute_stage_storage_rejects_unsorted_or_duplicate_levels(tmp_path: Path) -> None:
    dem_path = tmp_path / "dem.tif"
    _write_dem(dem_path, np.ones((2, 2), dtype=np.float32))

    with pytest.raises(ValueError, match="strictly increasing"):
        compute_stage_storage(dem_path, levels=[1.0, 1.0])


@pytest.mark.parametrize(
    ("crs", "message"),
    [(None, "CRS metadata"), ("EPSG:4326", "projected metre-based"), ("EPSG:2277", "metre-based DEM coordinates")],
)
def test_compute_stage_storage_rejects_crs_that_cannot_produce_cubic_metres(
    tmp_path: Path, crs: str | None, message: str
) -> None:
    dem_path = tmp_path / "dem.tif"
    _write_dem(dem_path, np.ones((2, 2), dtype=np.float32), crs)

    with pytest.raises(ValueError, match=message):
        compute_stage_storage(dem_path, levels=[1.0, 2.0])


@pytest.mark.parametrize(
    ("dtype", "large"),
    [(np.int64, -(2**53)), (np.uint64, 2**53)],
)
def test_raster_readers_match_integer_sentinels_before_float64_conversion(
    tmp_path: Path, dtype: type[np.int64] | type[np.uint64], large: int
) -> None:
    dem_path = tmp_path / "integer.tif"
    sentinel = large - 1 if large < 0 else large + 1
    _write_dem(dem_path, np.array([[large, sentinel, 42]], dtype=dtype), nodata=42)

    terrain = read_geotiff(dem_path, [sentinel, -9999, 0.5])
    assert terrain["X"].tolist() == [0.5, 2.5]
    assert terrain["Y"].tolist() == [9.5, 9.5]
    assert terrain["Z"].tolist() == [float(large), 42.0]
    assert terrain["Z"].dtype == np.dtype(np.float64)
    assert find_elevation_bounds(dem_path, sentinel) == (min(42.0, float(large)), max(42.0, float(large)))
    stage = max(float(large), 42.0)
    expected_storage = stage - min(float(large), 42.0)
    assert compute_stage_storage(dem_path, [stage], sentinel) == {stage: expected_storage}


@pytest.mark.parametrize(
    ("dtype", "large"),
    [(np.int64, 2**63 - 1), (np.uint64, 2**64 - 1)],
)
def test_raster_readers_reject_retained_inexact_integers(
    tmp_path: Path, dtype: type[np.int64] | type[np.uint64], large: int
) -> None:
    dem_path = tmp_path / "out-of-precision.tif"
    _write_dem(dem_path, np.array([[large, 42]], dtype=dtype), nodata=None)

    messages: list[str] = []
    handler = logger.add(messages.append, format="{message}", level="ERROR")
    try:
        assert read_geotiff(dem_path).empty
    finally:
        logger.remove(handler)
    assert any("cannot be represented exactly as float64" in message for message in messages)
    with pytest.raises(ValueError, match="cannot be represented exactly as float64"):
        find_elevation_bounds(dem_path)
    with pytest.raises(ValueError, match="cannot be represented exactly as float64"):
        compute_stage_storage(dem_path, [43])
    assert read_geotiff(dem_path, large)["Z"].tolist() == [42.0]
    assert find_elevation_bounds(dem_path, large) == (42.0, 42.0)


def test_raster_readers_reject_potentially_rounded_integer_nodata_metadata(tmp_path: Path) -> None:
    dem_path = tmp_path / "ambiguous-nodata.tif"
    large = 2**53
    _write_dem(dem_path, np.array([[large, large + 2]], dtype=np.uint64), nodata=large)

    assert read_geotiff(dem_path).empty
    with pytest.raises(ValueError, match="supply the exact integer sentinel"):
        find_elevation_bounds(dem_path)
    assert read_geotiff(dem_path, large)["Z"].tolist() == [float(large + 2)]
    assert find_elevation_bounds(dem_path, large) == (float(large + 2), float(large + 2))


def test_raster_readers_exclude_nonfinite_float_elevations(tmp_path: Path) -> None:
    dem_path = tmp_path / "nonfinite.tif"
    _write_dem(dem_path, np.array([[1.25, np.nan, np.inf, -np.inf, -9999.0, 2.5]], dtype=np.float32))

    assert read_geotiff(dem_path)["Z"].tolist() == [1.25, 2.5]
    assert read_geotiff(dem_path, 2.5)["Z"].tolist() == [1.25, -9999.0]
    assert find_elevation_bounds(dem_path) == (1.25, 2.5)
    assert find_elevation_bounds(dem_path, 2.5) == (-9999.0, 1.25)


def test_stage_storage_ignores_inexact_cells_excluded_by_independent_mask(tmp_path: Path) -> None:
    dem_path = tmp_path / "masked-inexact.tif"
    _write_dem(
        dem_path,
        np.array([[2**53 + 1, 42]], dtype=np.uint64),
        mask=np.array([[0, 255]], dtype=np.uint8),
        nodata=None,
    )

    assert find_elevation_bounds(dem_path) == (42.0, 42.0)
    assert compute_stage_storage(dem_path, [43.0]) == {43.0: 1.0}
