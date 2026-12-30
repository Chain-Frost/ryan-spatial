"""Real GDAL raster I/O, flood masks and output protection."""

from pathlib import Path

import fiona
import numpy as np
import pytest
import rasterio
from affine import Affine
from rasterio.crs import CRS
from rasterio.enums import Compression
from shapely.geometry import shape

gdal = pytest.importorskip("osgeo.gdal")

from ryan_spatial.functions.gdal.raster_processing import (
    build_external_overviews,
    calculate_flood_extent,
    create_raster_footprint,
    polygonize_flood_extent,
    read_masked_raster_band,
    read_raster_band,
    translate_to_geotiff,
)
from ryan_spatial.functions.gdal.vector_conversion import VectorFormat

TRANSFORM = Affine(2.0, 0.0, 450000.0, 0.0, -3.0, 6500000.0)
SOURCE_CRS = CRS.from_epsg(7850)


@pytest.fixture
def depth(tmp_path: Path) -> Path:
    path = tmp_path / "depth.tif"
    with (
        rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True),
        rasterio.open(
            path,
            "w",
            driver="GTiff",
            width=4,
            height=4,
            count=2,
            dtype="float32",
            transform=TRANSFORM,
            crs=SOURCE_CRS,
        ) as dataset,
    ):
        dataset.write(np.ones((4, 4), dtype=np.float32), 1)
        dataset.write(
            np.array([[0, 2, 3, 1], [0, 2, 4, 1], [0, 0, 0, 0], [1, 1, 1, 1]], dtype=np.float32),
            2,
        )
        mask = np.full((4, 4), 255, dtype=np.uint8)
        mask[1, 2] = 0
        dataset.write_mask(mask)
    return path


def test_native_band_windows_apply_mask_and_refuse_invalid_ranges(depth: Path) -> None:
    window = (1, 0, 2, 2)
    expected = np.array([[2, 3], [2, 4]], dtype=np.float32)
    np.testing.assert_array_equal(read_raster_band(depth, band=2, window=window), expected)
    actual = read_masked_raster_band(depth, band=2, window=window)
    assert actual.tolist() == [[2.0, 3.0], [2.0, None]]

    for reader in (read_raster_band, read_masked_raster_band):
        with pytest.raises(ValueError, match="band must be one or greater"):
            reader(depth, band=0)
        with pytest.raises(ValueError, match="requested band 3"):
            reader(depth, band=3)
        with pytest.raises(ValueError, match="offsets must be non-negative"):
            reader(depth, window=(0, -1, 2, 2))
        with pytest.raises(ValueError, match="lies outside"):
            reader(depth, window=(3, 0, 2, 2))


def test_flood_mask_and_polygon_respect_exact_threshold_and_native_validity(depth: Path, tmp_path: Path) -> None:
    mask = tmp_path / "flood.tif"
    assert calculate_flood_extent(depth, mask, 2.0, input_band=2, threads="1") == mask
    with rasterio.open(mask) as result:
        assert result.transform == TRANSFORM
        assert result.crs == SOURCE_CRS
        assert result.dtypes == ("uint8",)
        assert result.nodata == 0
        np.testing.assert_array_equal(result.read(1), [[0, 1, 1, 0], [0, 1, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]])

    vector = tmp_path / "flood.gpkg"
    assert polygonize_flood_extent(mask, vector) == vector
    with fiona.open(vector) as result:
        assert result.crs.to_epsg() == 7850
        features = list(result)
        assert len(features) == 1
        assert features[0].properties["value"] == 1
        geometry = features[0].geometry
        assert geometry is not None
        assert shape(geometry).area == pytest.approx(18.0)

    originals = [path.read_bytes() for path in (depth, mask, vector)]
    with pytest.raises(ValueError, match="Input and output paths are identical"):
        calculate_flood_extent(depth, depth, 2.0, overwrite=True)
    with pytest.raises(ValueError, match="requested band 3"):
        calculate_flood_extent(depth, tmp_path / "invalid.tif", 2.0, input_band=3)
    assert not (tmp_path / "invalid.tif").exists()
    with pytest.raises(FileExistsError, match="Output already exists"):
        polygonize_flood_extent(mask, vector)
    assert [path.read_bytes() for path in (depth, mask, vector)] == originals


@pytest.mark.parametrize(
    ("vector_format", "layer_name", "expected_layer"),
    [("gpkg", None, "raster_footprint"), ("gpkg", "valid_area", "valid_area"), ("shp", "valid_area", "boundary")],
)
def test_raster_footprint_preserves_nodata_geometry_and_source_metadata(
    tmp_path: Path, vector_format: VectorFormat, layer_name: str | None, expected_layer: str
) -> None:
    source = tmp_path / "depth.tif"
    with rasterio.open(
        source,
        "w",
        driver="GTiff",
        width=4,
        height=4,
        count=1,
        dtype="int16",
        nodata=-9999,
        transform=TRANSFORM,
        crs=SOURCE_CRS,
    ) as dataset:
        dataset.write(
            np.array(
                [[-9999, 1, 1, 1], [-9999, 1, -9999, 1], [-9999, 1, 1, 1], [-9999, -9999, -9999, -9999]],
                dtype=np.int16,
            ),
            1,
        )

    output = tmp_path / f"boundary.{vector_format}"
    if layer_name is None:
        footprint = create_raster_footprint(source, output, vector_format=vector_format)
    else:
        footprint = create_raster_footprint(source, output, vector_format=vector_format, layer_name=layer_name)
    assert footprint == output
    assert fiona.listlayers(output) == [expected_layer]
    with fiona.open(output, layer=expected_layer) as result:
        assert result.crs.to_epsg() == SOURCE_CRS.to_epsg()
        assert len(result) == 1
        feature = next(iter(result))
        assert feature.properties["location"] == str(source)
        assert feature.geometry is not None
        geometry = shape(feature.geometry)
        assert geometry.bounds == (450002.0, 6499991.0, 450008.0, 6500000.0)
        assert geometry.area == pytest.approx(48.0)


def test_raster_footprint_protects_output_created_during_computation(
    depth: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = tmp_path / "boundary.gpkg"
    compute_footprint = gdal.Footprint

    def compute_then_create_output(*args: object, **kwargs: object) -> object:
        footprint = compute_footprint(*args, **kwargs)
        output.write_bytes(b"existing output")
        return footprint

    monkeypatch.setattr(gdal, "Footprint", compute_then_create_output)
    with pytest.raises(FileExistsError, match="Output already exists"):
        create_raster_footprint(depth, output)
    assert output.read_bytes() == b"existing output"


def test_geotiff_translation_and_external_overview_leave_source_untouched(depth: Path, tmp_path: Path) -> None:
    source_bytes = depth.read_bytes()
    translated = tmp_path / "translated.tif"
    assert translate_to_geotiff(depth, translated, threads="1") == translated
    with rasterio.open(depth) as before, rasterio.open(translated) as after:
        np.testing.assert_array_equal(after.read(), before.read())
        np.testing.assert_array_equal(after.read_masks(), before.read_masks())
        assert after.transform == TRANSFORM
        assert after.crs == SOURCE_CRS
        assert after.compression == Compression.deflate

    translated_bytes = translated.read_bytes()
    sidecar = build_external_overviews(translated, levels=(2, 4), threads="1")
    assert sidecar == Path(f"{translated}.ovr")
    assert sidecar.is_file()
    with rasterio.open(translated) as dataset:
        assert dataset.overviews(1) == [2, 4]
    previous_mtime = sidecar.stat().st_mtime_ns
    assert build_external_overviews(translated, levels=(2, 4), threads="1") == sidecar
    assert sidecar.stat().st_mtime_ns == previous_mtime
    with pytest.raises(ValueError, match="At least one overview level"):
        build_external_overviews(translated, levels=(1,), threads="1")
    with pytest.raises(FileExistsError, match="Output already exists"):
        translate_to_geotiff(depth, translated)
    assert depth.read_bytes() == source_bytes
    assert translated.read_bytes() == translated_bytes


def test_invalid_raster_raises_gdal_errors_without_publishing_outputs(tmp_path: Path) -> None:
    source = tmp_path / "invalid.tif"
    source_bytes = b"This file is not a TIFF."
    source.write_bytes(source_bytes)

    for reader in (read_raster_band, read_masked_raster_band):
        with pytest.raises(RuntimeError, match=source.name):
            reader(source)
    with pytest.raises(RuntimeError, match=source.name):
        build_external_overviews(source, levels=(2,), threads="1")
    with pytest.raises(RuntimeError, match=source.name):
        translate_to_geotiff(source, tmp_path / "translated.tif", threads="1")
    with pytest.raises(RuntimeError, match=source.name):
        calculate_flood_extent(source, tmp_path / "flood.tif", 2.0, threads="1")
    with pytest.raises(RuntimeError, match=source.name):
        polygonize_flood_extent(source, tmp_path / "flood.gpkg")

    assert list(tmp_path.iterdir()) == [source]
    assert source.read_bytes() == source_bytes


def test_overwrite_refuses_a_hard_link_to_the_raster_source(depth: Path, tmp_path: Path) -> None:
    output = tmp_path / "alias.tif"
    output.hardlink_to(depth)
    source_bytes = depth.read_bytes()

    with pytest.raises(ValueError, match="Input and output paths are identical"):
        translate_to_geotiff(depth, output, overwrite=True)
    with pytest.raises(ValueError, match="Input and output paths are identical"):
        calculate_flood_extent(depth, output, 2.0, overwrite=True)

    assert output.samefile(depth)
    assert depth.read_bytes() == source_bytes
