"""Native GDAL virtual raster regression tests."""

from pathlib import Path

import numpy as np
import pytest

gdal = pytest.importorskip("osgeo.gdal")

from ryan_spatial.functions.gdal.raster_processing import build_vrt


def make_raster(path: Path, values: np.ndarray, *, origin_x: float = 0.0) -> None:
    rows, columns = values.shape
    dataset = gdal.GetDriverByName("GTiff").Create(str(path), columns, rows, 1, gdal.GDT_Float32)
    assert dataset is not None
    dataset.SetGeoTransform((origin_x, 1.0, 0.0, 2.0, 0.0, -1.0))
    band = dataset.GetRasterBand(1)
    band.SetNoDataValue(-9999.0)
    band.WriteArray(values.astype(np.float32))
    dataset.FlushCache()
    dataset = None


def test_default_vrt_mosaic_retains_last_source_precedence(tmp_path: Path) -> None:
    first, second = tmp_path / "a.tif", tmp_path / "b.tif"
    make_raster(first, np.array([[2, -9999], [5, 7]]), origin_x=0)
    make_raster(second, np.array([[9, 3], [1, 10]]), origin_x=1)
    result = tmp_path / "mosaic.vrt"
    build_vrt([first, second], result, source_nodata=-9999.0, vrt_nodata=-9999.0)
    dataset = gdal.Open(str(result))
    assert dataset is not None
    np.testing.assert_array_equal(dataset.ReadAsArray(), np.array([[2, 9, 3], [5, 1, 10]], dtype=np.float32))
    dataset = None


def test_pixel_function_is_maximum_not_last_source_mosaic(tmp_path: Path) -> None:
    if int(gdal.VersionInfo("VERSION_NUM")) < 3120000:
        pytest.skip("GDAL 3.12+ required")
    first, second = tmp_path / "a.tif", tmp_path / "b.tif"
    make_raster(first, np.array([[2, -9999], [5, 7]]), origin_x=0)
    make_raster(second, np.array([[9, 3], [1, 10]]), origin_x=1)
    result = tmp_path / "maximum.vrt"
    build_vrt(
        [first, second],
        result,
        source_nodata=-9999.0,
        vrt_nodata=-9999.0,
        pixel_function="max",
        resolution="highest",
        strict=True,
    )
    dataset = gdal.Open(str(result))
    assert dataset is not None
    np.testing.assert_array_equal(dataset.ReadAsArray(), np.array([[2, 9, 3], [5, 7, 10]], dtype=np.float32))
    assert dataset.GetGeoTransform() == (0.0, 1.0, 0.0, 2.0, 0.0, -1.0)
    dataset = None


def test_vrt_preserves_vsimem_identifier(tmp_path: Path) -> None:
    path = tmp_path / "a.tif"
    make_raster(path, np.array([[7, 8], [9, 10]]), origin_x=0)
    vrt_name = "/vsimem/test_maximum_vrt_no_windows_drive.vrt"
    try:
        result = build_vrt([path], vrt_name, source_nodata=-9999.0, vrt_nodata=-9999.0)
        assert result == vrt_name
        dataset = gdal.Open(str(result))
        assert dataset is not None
        np.testing.assert_array_equal(
            dataset.ReadAsArray(),
            np.array([[7, 8], [9, 10]], dtype=np.float32),
        )
        dataset = None
    finally:
        gdal.Unlink(vrt_name)


def test_pixel_function_refuses_older_gdal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def version_info(_: str) -> str:
        return "3110000"

    monkeypatch.setattr(gdal, "VersionInfo", version_info)
    with pytest.raises(RuntimeError, match=r"require GDAL 3\.12 or later"):
        build_vrt([tmp_path / "a.tif"], tmp_path / "maximum.vrt", pixel_function="max")


def test_user_resolution_requires_both_dimensions(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="requires both x_res and y_res"):
        build_vrt([tmp_path / "a.tif"], tmp_path / "mosaic.vrt", resolution="user", x_res=1.0)
