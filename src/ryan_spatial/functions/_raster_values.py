"""Internal filtering for raster consumers that return float64 elevations."""

from collections.abc import Sequence

import numpy as np
import numpy.typing as npt


def _valid_float64_values(
    source: npt.NDArray[np.generic],
    sentinels: Sequence[int | float],
    *,
    metadata_nodata: bool,
    independent_mask: npt.NDArray[np.bool_] | None = None,
) -> tuple[npt.NDArray[np.bool_], npt.NDArray[np.float64]]:
    """Select finite cells before converting retained integer elevations to float64."""
    integer_band = source.dtype.kind in "iu"
    values = source if integer_band else source.astype(np.float64, copy=False)
    valid = np.isfinite(values)
    if independent_mask is not None:
        valid &= independent_mask

    for sentinel in sentinels:
        if integer_band:
            limits = np.iinfo(source.dtype.name)
            if isinstance(sentinel, (float, np.floating)):
                if not sentinel.is_integer():
                    continue
                if metadata_nodata and abs(sentinel) >= 2**53:
                    msg = "Rasterio NoData metadata may have lost integer precision; supply the exact integer sentinel"
                    raise ValueError(msg)
            integer_sentinel = int(sentinel)
            if limits.min <= integer_sentinel <= limits.max:
                valid &= values != np.asarray(integer_sentinel, dtype=source.dtype)
        else:
            valid &= values != sentinel

    selected = values[valid]
    elevations = selected.astype(np.float64, copy=False)
    if integer_band and source.dtype.itemsize == 8:
        # A conversion at the upper integer limit can round outside the dtype.
        # Check that bound before converting back to test for loss of precision.
        upper_bound = float(np.iinfo(source.dtype.name).max + 1)
        if np.any(elevations >= upper_bound) or np.any(elevations.astype(source.dtype) != selected):
            msg = "Raster contains a valid integer elevation that cannot be represented exactly as float64"
            raise ValueError(msg)
    return valid, elevations
