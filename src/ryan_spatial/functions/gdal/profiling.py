"""Functions for sampling raster data along geometries."""

from __future__ import annotations

# Rasterio does not currently provide complete type information.
# pyright: reportUnknownArgumentType=false, reportUnknownMemberType=false, reportUnknownVariableType=false
from math import ceil, isfinite
from pathlib import Path
from typing import Literal, TypeAlias

import numpy as np
import rasterio
import rasterio.windows
from loguru import logger
from numpy.typing import NDArray
from rasterio.errors import WindowError
from shapely.geometry import LineString

FloatArray: TypeAlias = NDArray[np.float64]
BoolArray: TypeAlias = NDArray[np.bool_]
SamplingMethod: TypeAlias = Literal["bilinear", "bilinear_valid", "bilinear_masked", "nearest"]


class RasterSamplingError(RuntimeError):
    """Raised when a raster cannot be sampled along a supplied line."""


def _nearest_sample(band: FloatArray, rows: FloatArray, cols: FloatArray) -> FloatArray:
    """Return nearest-cell values for fractional centre-based indices."""
    row_indices = np.floor(rows + 0.5).astype(np.int64)
    col_indices = np.floor(cols + 0.5).astype(np.int64)
    height, width = band.shape
    out_of_bounds = (row_indices < 0) | (row_indices >= height) | (col_indices < 0) | (col_indices >= width)
    clipped_rows = np.clip(row_indices, 0, height - 1)
    clipped_cols = np.clip(col_indices, 0, width - 1)
    result = np.asarray(band[clipped_rows, clipped_cols], dtype=np.float64)
    result[out_of_bounds] = np.nan
    return result


def _containing_cells_are_valid(band: FloatArray, rows: FloatArray, cols: FloatArray) -> BoolArray:
    """Return whether each query lies inside a valid containing raster cell."""
    row_indices = np.floor(rows + 0.5).astype(np.int64)
    col_indices = np.floor(cols + 0.5).astype(np.int64)
    height, width = band.shape
    in_bounds = (row_indices >= 0) & (row_indices < height) & (col_indices >= 0) & (col_indices < width)
    clipped_rows = np.clip(row_indices, 0, height - 1)
    clipped_cols = np.clip(col_indices, 0, width - 1)
    return np.asarray(in_bounds & ~np.isnan(band[clipped_rows, clipped_cols]), dtype=np.bool_)


def _bilinear_sample(
    band: FloatArray,
    rows: FloatArray,
    cols: FloatArray,
    *,
    use_valid_neighbours: bool,
) -> FloatArray:
    """Return bilinear values for fractional centre-based array indices."""
    row0 = np.floor(rows).astype(np.int64)
    col0 = np.floor(cols).astype(np.int64)
    row1 = row0 + 1
    col1 = col0 + 1
    row_fraction = rows - row0
    col_fraction = cols - col0

    height, width = band.shape
    row0_clipped = np.clip(row0, 0, height - 1)
    row1_clipped = np.clip(row1, 0, height - 1)
    col0_clipped = np.clip(col0, 0, width - 1)
    col1_clipped = np.clip(col1, 0, width - 1)
    values = np.stack(
        (
            band[row0_clipped, col0_clipped],
            band[row0_clipped, col1_clipped],
            band[row1_clipped, col0_clipped],
            band[row1_clipped, col1_clipped],
        ),
        axis=0,
    )
    weights = np.stack(
        (
            (1.0 - row_fraction) * (1.0 - col_fraction),
            (1.0 - row_fraction) * col_fraction,
            row_fraction * (1.0 - col_fraction),
            row_fraction * col_fraction,
        ),
        axis=0,
    )
    in_bounds = np.stack(
        (
            (row0 >= 0) & (row0 < height) & (col0 >= 0) & (col0 < width),
            (row0 >= 0) & (row0 < height) & (col1 >= 0) & (col1 < width),
            (row1 >= 0) & (row1 < height) & (col0 >= 0) & (col0 < width),
            (row1 >= 0) & (row1 < height) & (col1 >= 0) & (col1 < width),
        ),
        axis=0,
    )
    positive_weight = weights > np.finfo(np.float64).eps
    valid = in_bounds & ~np.isnan(values)

    if use_valid_neighbours:
        usable_weights = np.where(valid, weights, 0.0)
        weight_sum = usable_weights.sum(axis=0)
        result = np.divide(
            (np.where(valid, values, 0.0) * usable_weights).sum(axis=0),
            weight_sum,
            out=np.full(rows.shape, np.nan, dtype=np.float64),
            where=weight_sum > 0.0,
        )
        return np.asarray(result, dtype=np.float64)

    invalid_required_neighbour = (positive_weight & ~valid).any(axis=0)
    result = (np.where(valid, values, 0.0) * weights).sum(axis=0)
    result[invalid_required_neighbour] = np.nan
    return np.asarray(result, dtype=np.float64)


def interpolate_short_nan_gaps(values: FloatArray, *, max_gap: int) -> FloatArray:
    """Interpolate complete internal NaN runs up to a specified length.

    Parameters
    ----------
    values : array_like
        One-dimensional profile in sample order. Sample indices are
        treated as equally spaced.
    max_gap : int
        Maximum number of consecutive NaN samples to fill. Zero disables
        filling.

    Returns
    -------
    numpy.ndarray
        Float64 copy in the original units. Each eligible gap is filled
        linearly between its adjacent samples. Leading, trailing and
        over-limit gaps remain NaN.

    Raises
    ------
    ValueError
        If max_gap is negative.

    Examples
    --------
    >>> import numpy as np
    >>> from ryan_spatial.functions.gdal.profiling import interpolate_short_nan_gaps
    >>> values = np.array([np.nan, 2.0, np.nan, 4.0])
    >>> interpolate_short_nan_gaps(values, max_gap=1).tolist()
    [nan, 2.0, 3.0, 4.0]
    """
    if max_gap < 0:
        msg = f"max_gap must be non-negative, received {max_gap}."
        raise ValueError(msg)
    result = np.asarray(values, dtype=np.float64).copy()
    if max_gap == 0 or result.size < 3:
        return result

    nan_mask = np.isnan(result)
    index = 0
    while index < result.size:
        if not nan_mask[index]:
            index += 1
            continue
        gap_start = index
        while index < result.size and nan_mask[index]:
            index += 1
        gap_end = index
        gap_length = gap_end - gap_start
        if gap_start == 0 or gap_end == result.size or gap_length > max_gap:
            continue
        result[gap_start:gap_end] = np.linspace(
            result[gap_start - 1],
            result[gap_end],
            gap_length + 2,
            dtype=np.float64,
        )[1:-1]
    return result


def sample_raster_along_line(
    line: LineString,
    raster_path: str | Path,
    spacing: float | None = None,
    *,
    method: SamplingMethod = "bilinear_masked",
) -> tuple[FloatArray, FloatArray]:
    """Sample the first raster band at evenly spaced stations along a line.

    Parameters
    ----------
    line : shapely.geometry.LineString
        Nonempty, positive-length geometry already expressed in the raster
        CRS. Distances are planar, measured in its coordinate units.
    raster_path : str or pathlib.Path
        Rasterio-readable raster. Band 1 is read with its mask, and declared
        NoData and nonfinite values are treated as missing.
    spacing : float or None, optional
        Finite positive upper bound on station spacing in raster CRS units.
        The default is half the smaller raster cell dimension.
    method : {"bilinear_masked", "bilinear", "bilinear_valid", "nearest"}, optional
        Bilinear methods interpolate between cell centres. The default
        requires a valid containing cell and renormalises weights over
        valid neighbours. ``bilinear`` propagates missing neighbours with
        weights above machine epsilon. ``bilinear_valid`` renormalises over
        valid neighbours without requiring a valid containing cell.
        ``nearest`` returns the containing cell's value.

    Returns
    -------
    distances : numpy.ndarray
        One-dimensional float64 stations, from zero through the full line
        length, including both endpoints.
    values : numpy.ndarray
        One-dimensional float64 values in station order. Values use stored
        band units and omit scale and offset conversion. NaN marks stations
        for which the selected method cannot obtain a valid value.

    Raises
    ------
    ValueError
        If the geometry, spacing or method is invalid.
    RasterSamplingError
        If reading or sampling the raster fails.

    Examples
    --------
    >>> from pathlib import Path
    >>> from tempfile import TemporaryDirectory
    >>> import numpy as np
    >>> import rasterio
    >>> from rasterio.transform import from_origin
    >>> from shapely.geometry import LineString
    >>> from ryan_spatial.functions.gdal.profiling import sample_raster_along_line
    >>> with TemporaryDirectory() as folder:
    ...     path = Path(folder) / "profile.tif"
    ...     with rasterio.open(
    ...         path, "w", driver="GTiff", width=2, height=1, count=1,
    ...         dtype="float32", transform=from_origin(0, 1, 1, 1),
    ...     ) as raster:
    ...         raster.write(np.array([[2.0, 4.0]], dtype=np.float32), 1)
    ...     line = LineString([(0.5, 0.5), (1.5, 0.5)])
    ...     distances, values = sample_raster_along_line(line, path, spacing=0.5)
    >>> distances.tolist(), values.tolist()
    ([0.0, 0.5, 1.0], [2.0, 3.0, 4.0])
    """
    if line.is_empty or line.length <= 0.0:
        msg = "The profile line must be non-empty and have positive length."
        raise ValueError(msg)
    if spacing is not None and (not isfinite(spacing) or spacing <= 0.0):
        msg = f"spacing must be a finite positive number, received {spacing!r}."
        raise ValueError(msg)
    if method not in {"bilinear", "bilinear_valid", "bilinear_masked", "nearest"}:
        msg = f"Unsupported sampling method: {method!r}."
        raise ValueError(msg)

    source_path = Path(raster_path)
    try:
        with rasterio.open(source_path) as source:
            cell_x = abs(float(source.res[0]))
            cell_y = abs(float(source.res[1]))
            effective_spacing = spacing if spacing is not None else min(cell_x, cell_y) / 2.0
            if not isfinite(effective_spacing) or effective_spacing <= 0.0:
                msg = f"Raster resolution produced invalid spacing {effective_spacing!r}."
                raise ValueError(msg)
            if spacing is None:
                logger.debug("Auto-detected spacing {:.3f} for {}", effective_spacing, source_path.name)

            length = float(line.length)
            interval_count = max(1, ceil(length / effective_spacing))
            distances = np.linspace(0.0, length, interval_count + 1, dtype=np.float64)
            coordinates = np.asarray(
                [(point.x, point.y) for point in (line.interpolate(distance) for distance in distances)],
                dtype=np.float64,
            )

            pad = max(cell_x, cell_y) * 2.0
            minimum = coordinates.min(axis=0) - pad
            maximum = coordinates.max(axis=0) + pad
            window = (
                rasterio.windows.from_bounds(
                    float(minimum[0]),
                    float(minimum[1]),
                    float(maximum[0]),
                    float(maximum[1]),
                    transform=source.transform,
                )
                .round_offsets()
                .round_lengths()
            )
            try:
                window = window.intersection(rasterio.windows.Window(0, 0, source.width, source.height))
            except WindowError:
                return distances, np.full(distances.shape, np.nan, dtype=np.float64)
            window_transform = source.window_transform(window)
            masked_band = source.read(1, window=window, masked=True)
            band = np.asarray(np.ma.filled(masked_band.astype(np.float64), np.nan), dtype=np.float64)
            band[~np.isfinite(band)] = np.nan
            # An explicit GDAL mask can leave the declared NoData value unmasked.
            if source.nodata is not None:
                band[band == source.nodata] = np.nan

            # Apply both affine basis vectors to the complete coordinate arrays.
            # Inverse coordinates refer to pixel corners, so shift to cell centres.
            inverse = ~window_transform
            x, y = coordinates.T
            cols = np.asarray(inverse.a * x + inverse.b * y + inverse.c - 0.5, dtype=np.float64)
            rows = np.asarray(inverse.d * x + inverse.e * y + inverse.f - 0.5, dtype=np.float64)

            if method == "nearest":
                values = _nearest_sample(band, rows, cols)
            else:
                values = _bilinear_sample(
                    band,
                    rows,
                    cols,
                    use_valid_neighbours=method in {"bilinear_valid", "bilinear_masked"},
                )
                if method == "bilinear_masked":
                    values[~_containing_cells_are_valid(band, rows, cols)] = np.nan
            return distances, values
    except (ValueError, RasterSamplingError):
        raise
    except Exception as exc:
        msg = f"Failed to sample raster {source_path}: {exc}"
        raise RasterSamplingError(msg) from exc
