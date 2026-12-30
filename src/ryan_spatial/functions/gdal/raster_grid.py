"""Validate raster grid metadata without reading cell values."""

# pyright: reportMissingTypeStubs=false, reportUnknownMemberType=false, reportUnknownVariableType=false

import math
from collections.abc import Sequence
from pathlib import Path
from typing import cast

from osgeo import gdal, osr


def validate_same_grid(input_files: Sequence[Path]) -> None:
    """Require rasters to share a north-up pixel grid and CRS.

    Parameters
    ----------
    input_files : sequence of pathlib.Path
        Rasters to compare with the first input. An empty sequence passes.
        Each raster must have a finite affine geotransform.

    Raises
    ------
    ValueError
        An affine transform is missing or nonfinite, a raster is rotated
        or sheared, or its CRS, pixel size or origin is incompatible with
        the reference grid.
    RuntimeError
        GDAL cannot open an input dataset.

    Notes
    -----
    Pixel sizes must be positive in X and negative in Y. The origin
    displacement from the reference must fall within 1e-8 reference
    pixels of a whole-pixel offset on each axis. The relative pixel-size
    difference multiplied by the tile width or height must stay within
    the same tolerance. Tagged rasters must have equivalent coordinate
    reference systems according to GDAL. Rasters without CRS metadata
    can share a local grid with other untagged rasters. The check uses
    metadata alone and permits disjoint extents or different dimensions.

    Examples
    --------
    Two untagged tiles on a 2-unit grid can meet at their edges.

    >>> from tempfile import TemporaryDirectory
    >>> with TemporaryDirectory() as directory:
    ...     paths = [Path(directory) / name for name in ("west.tif", "east.tif")]
    ...     driver = gdal.GetDriverByName("GTiff")
    ...     for path, west in zip(paths, (100, 104), strict=True):
    ...         tile = driver.Create(str(path), 2, 2, 1, gdal.GDT_Byte)
    ...         _ = tile.SetGeoTransform((west, 2, 0, 200, 0, -2))
    ...         tile = None
    ...     validate_same_grid(paths)
    """
    tolerance = 1e-8
    reference_transform: tuple[float, float, float, float, float, float] | None = None
    reference_crs: osr.SpatialReference | None = None
    with gdal.ExceptionMgr():
        for path in input_files:
            dataset = gdal.Open(str(path.absolute()))
            if dataset is None:
                msg = f"GDAL could not open {path}"
                raise RuntimeError(msg)
            transform = cast(
                "tuple[float, float, float, float, float, float] | None",
                dataset.GetGeoTransform(can_return_null=True),
            )
            crs: osr.SpatialReference | None = dataset.GetSpatialRef()
            width: int = dataset.RasterXSize
            height: int = dataset.RasterYSize
            dataset = None

            if transform is None or not all(map(math.isfinite, transform)):
                msg = f"Raster {path} needs a finite affine transform for a same-grid mosaic."
                raise ValueError(msg)
            origin_x, pixel_x, shear_x, origin_y, shear_y, pixel_y = transform
            if shear_x != 0 or shear_y != 0 or pixel_x <= 0 or pixel_y >= 0:
                msg = f"Raster {path} must have north-up pixels without rotation or shear for a same-grid mosaic."
                raise ValueError(msg)

            if reference_transform is None:
                reference_transform = transform
                reference_crs = crs
                continue

            reference = input_files[0]
            if (crs is None) != (reference_crs is None) or (
                crs is not None and reference_crs is not None and not crs.IsSame(reference_crs)
            ):
                msg = f"Raster {path} has a different coordinate reference system from {reference}."
                raise ValueError(msg)

            reference_x, reference_pixel_x, _, reference_y, _, reference_pixel_y = reference_transform
            if (
                abs((pixel_x - reference_pixel_x) / reference_pixel_x) * width > tolerance
                or abs((pixel_y - reference_pixel_y) / reference_pixel_y) * height > tolerance
            ):
                msg = f"Raster {path} has a different pixel size from {reference}."
                raise ValueError(msg)

            column_offset = (origin_x - reference_x) / reference_pixel_x
            row_offset = (origin_y - reference_y) / reference_pixel_y
            for axis, offset in (("column", column_offset), ("row", row_offset)):
                if not math.isfinite(offset) or abs(offset - round(offset)) > tolerance:
                    msg = (
                        f"Raster {path} has a fractional grid offset from {reference} ({axis} offset: {offset} pixels)."
                    )
                    raise ValueError(msg)
