"""Exercise lossless GeoTIFF recompression against real decoded raster data."""

# pyright: reportMissingTypeStubs=false, reportUnknownMemberType=false, reportUnknownVariableType=false

from pathlib import Path

import numpy as np
import pytest
import rasterio
from numpy.typing import NDArray
from rasterio.transform import from_origin
from rasterio.windows import Window

from ryan_spatial.functions.gdal.raster_recompression import (
    compare_raster_metadata,
    inspect_geotiff,
    raster_has_external_dependencies,
    snapshot_is_unchanged,
    stage_raster_with_dependencies,
    stream_copy_float32_geotiff,
    verify_rasters_exact,
    verify_stream_copy_output,
)

TRANSFORM = from_origin(411000.0, 6500000.0, 2.0, 3.0)
NODATA = -9999.0
WIDTH = 7
HEIGHT = 5
WINDOW_CELLS = 2 * WIDTH


@pytest.fixture
def source_raster(tmp_path: Path) -> tuple[Path, NDArray[np.float32]]:
    source = tmp_path / "depth.tif"
    values = np.arange(WIDTH * HEIGHT, dtype=np.float32).reshape(HEIGHT, WIDTH) / np.float32(8)
    values[0, 0] = -0.0
    values[2, 4] = NODATA
    with rasterio.open(
        source,
        "w",
        driver="GTiff",
        width=WIDTH,
        height=HEIGHT,
        count=1,
        dtype="float32",
        crs="EPSG:7850",
        transform=TRANSFORM,
        nodata=NODATA,
    ) as dataset:
        dataset.write(values, 1)
        dataset.scales = (0.5,)
        dataset.offsets = (-1.25,)
        dataset.units = ("m",)
        dataset.descriptions = ("Water depth",)
        dataset.update_tags(SIMULATION="storm")
        dataset.update_tags(ns="model", EVENT="storm")
        dataset.update_tags(1, ROLE="depth")
        dataset.update_tags(1, ns="model", GRID="depth")
    return source, values


def test_lossless_stream_reopens_all_windows_with_exact_bytes_and_metadata(
    source_raster: tuple[Path, NDArray[np.float32]], tmp_path: Path
) -> None:
    source, values = source_raster
    original = inspect_geotiff(source)
    assert original.stream_eligible
    assert original.compression == "NONE"
    assert original.driver == "GTiff"
    assert (original.width, original.height, original.band_count) == (WIDTH, HEIGHT, 1)

    output = tmp_path / "output" / "compressed.tif"
    evidence = stream_copy_float32_geotiff(source, output, threads="1", max_window_cells=WINDOW_CELLS)

    assert [(window.row_offset, window.row_count) for window in evidence.windows] == [(0, 2), (2, 2), (4, 1)]
    assert inspect_geotiff(output).compression == "DEFLATE"
    assert verify_stream_copy_output(output, evidence) is None
    assert verify_rasters_exact(source, output, max_window_cells=WINDOW_CELLS) is None
    assert snapshot_is_unchanged(original.snapshot)

    with rasterio.open(output) as actual:
        np.testing.assert_array_equal(actual.read(1).view(np.uint32), values.view(np.uint32))
        np.testing.assert_array_equal(actual.read_masks(1), np.where(values == NODATA, 0, 255))
        assert actual.crs.to_epsg() == 7850
        assert actual.transform == TRANSFORM
        assert actual.nodatavals == (NODATA,)
        assert actual.scales == (0.5,)
        assert actual.offsets == (-1.25,)
        assert actual.units == ("m",)
        assert actual.descriptions == ("Water depth",)
        assert actual.tags()["SIMULATION"] == "storm"
        assert actual.tags(ns="model") == {"EVENT": "storm"}
        assert actual.tags(1)["ROLE"] == "depth"
        assert actual.tags(1, ns="model") == {"GRID": "depth"}


def test_verifiers_distinguish_storage_pixel_and_metadata_changes(
    source_raster: tuple[Path, NDArray[np.float32]], tmp_path: Path
) -> None:
    source, _ = source_raster
    output = tmp_path / "compressed.tif"
    evidence = stream_copy_float32_geotiff(source, output, threads="1", max_window_cells=WINDOW_CELLS)
    assert verify_stream_copy_output(source, evidence) == "compression is NONE, expected DEFLATE"

    with rasterio.open(output, "r+") as dataset:
        dataset.write(np.array([[2.25]], dtype=np.float32), 1, window=Window(0, 4, 1, 1))
    assert verify_stream_copy_output(output, evidence) == "decoded pixel bytes differ at rows 4-4"
    assert verify_rasters_exact(source, output, max_window_cells=WINDOW_CELLS) == (
        "band 1 decoded pixel bytes differ at row 4"
    )

    with rasterio.open(output, "r+") as dataset:
        dataset.update_tags(SIMULATION="different")
    assert verify_stream_copy_output(output, evidence) == "dataset metadata differs"
    assert compare_raster_metadata(source, output) == "dataset metadata differs"


def test_rejects_explicit_mask_without_creating_stream_output(
    source_raster: tuple[Path, NDArray[np.float32]], tmp_path: Path
) -> None:
    source, values = source_raster
    with rasterio.Env(GDAL_TIFF_INTERNAL_MASK=False), rasterio.open(source, "r+") as dataset:
        dataset.write_mask(np.where(values == NODATA, 0, 255).astype(np.uint8))
    inspection = inspect_geotiff(source)
    assert not inspection.stream_eligible
    assert "explicit mask copying" in inspection.stream_ineligible_reason
    assert raster_has_external_dependencies(source)

    output = tmp_path / "rejected.tif"
    with pytest.raises(ValueError, match="explicit mask copying"):
        stream_copy_float32_geotiff(source, output)
    assert not output.exists()

    staged = stage_raster_with_dependencies(source, tmp_path / "stage")
    assert staged.read_bytes() == source.read_bytes()
    assert raster_has_external_dependencies(staged)
    assert compare_raster_metadata(source, staged) is None
    with rasterio.open(staged) as dataset:
        np.testing.assert_array_equal(dataset.read_masks(1), np.where(values == NODATA, 0, 255))


def test_exact_verification_detects_changed_mask_with_identical_pixels(
    source_raster: tuple[Path, NDArray[np.float32]], tmp_path: Path
) -> None:
    source, values = source_raster
    output = tmp_path / "compressed.tif"
    stream_copy_float32_geotiff(source, output, threads="1")
    original_mask = np.where(values == NODATA, 0, 255).astype(np.uint8)
    changed_mask = original_mask.copy()
    changed_mask[2, 3] = 0

    for path, mask in ((source, original_mask), (output, changed_mask)):
        with rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True), rasterio.open(path, "r+") as dataset:
            dataset.write_mask(mask)

    assert compare_raster_metadata(source, output) is None
    assert verify_rasters_exact(source, output, max_window_cells=WINDOW_CELLS) == (
        "band 1 validity mask differs at row 2"
    )


def test_changed_source_snapshot_and_existing_destination(
    source_raster: tuple[Path, NDArray[np.float32]], tmp_path: Path
) -> None:
    source, _ = source_raster
    snapshot = inspect_geotiff(source).snapshot
    assert snapshot_is_unchanged(snapshot)

    output = tmp_path / "existing.tif"
    output.write_bytes(b"existing destination")
    with pytest.raises(FileExistsError, match="already exists"):
        stream_copy_float32_geotiff(source, output)
    assert output.read_bytes() == b"existing destination"
    assert snapshot_is_unchanged(snapshot)

    with source.open("ab") as handle:
        handle.write(b"changed")
    assert not snapshot_is_unchanged(snapshot)
    assert snapshot_is_unchanged(inspect_geotiff(source).snapshot)
