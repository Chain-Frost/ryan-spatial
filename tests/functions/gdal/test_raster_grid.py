"""Check physical origins, CRS and cumulative grid drift on small real GeoTIFFs."""

from pathlib import Path

import pytest

gdal = pytest.importorskip("osgeo.gdal")
osr = pytest.importorskip("osgeo.osr")

from ryan_spatial.functions.gdal.raster_grid import validate_same_grid

Transform = tuple[float, float, float, float, float, float]
REFERENCE: Transform = (100.0, 2.0, 0.0, 200.0, 0.0, -2.0)


def _grid(path: Path, transform: Transform | None = REFERENCE, *, epsg: int | None = None) -> Path:
    with gdal.ExceptionMgr(), osr.ExceptionMgr():
        dataset = gdal.GetDriverByName("GTiff").Create(str(path), 100, 50, 1, gdal.GDT_Byte)
        assert dataset is not None
        if transform is not None:
            dataset.SetGeoTransform(transform)
        if epsg is not None:
            crs = osr.SpatialReference()
            crs.ImportFromEPSG(epsg)
            dataset.SetSpatialRef(crs)
        dataset = None
    return path


@pytest.mark.parametrize("epsg", [None, 7850])
def test_aligned_tiles_allow_whole_pixel_offsets_and_small_roundoff(tmp_path: Path, epsg: int | None) -> None:
    first = _grid(tmp_path / "first.tif", epsg=epsg)
    second = _grid(tmp_path / "second.tif", (96 + 1e-9, 2 + 1e-11, 0, 206, 0, -2), epsg=epsg)
    validate_same_grid([first, second])


@pytest.mark.parametrize(
    ("transform", "reason"),
    [
        (None, "finite affine transform"),
        ((100, 2, 0.25, 200, 0, -2), "north-up"),
        ((100, 2, 0, 200, 0, 2), "north-up"),
        ((101, 2, 0, 200, 0, -2), "column offset"),
        ((100, 2, 0, 199, 0, -2), "row offset"),
        # Each individual step is within tolerance, but the far edge drifts too far.
        ((100, 2 + 1e-9, 0, 200, 0, -2), "different pixel size"),
        ((100, 2, 0, 200, 0, -2 - 1e-9), "different pixel size"),
    ],
)
def test_grid_rejects_incompatible_transforms(tmp_path: Path, transform: Transform | None, reason: str) -> None:
    first = _grid(tmp_path / "first.tif")
    second = _grid(tmp_path / "second.tif", transform)
    with pytest.raises(ValueError, match=reason):
        validate_same_grid([first, second])


@pytest.mark.parametrize("other", [None, 7851])
def test_grid_rejects_missing_or_different_crs(tmp_path: Path, other: int | None) -> None:
    first = _grid(tmp_path / "first.tif", epsg=7850)
    second = _grid(tmp_path / "second.tif", epsg=other)
    with pytest.raises(ValueError, match="different coordinate reference system"):
        validate_same_grid([first, second])
