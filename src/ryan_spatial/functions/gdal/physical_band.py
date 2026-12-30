"""Validate metadata before using a raster band as physical values."""

from pathlib import Path
from typing import Protocol

import numpy as np
from ryan_core.functions.engineering_units import Quantity

_METRE_UNITS = frozenset({"m", "metre", "meter", "metres", "meters"})


class PhysicalBandMetadata(Protocol):
    """Metadata exposed by rasterio for each band."""

    @property
    def units(self) -> tuple[str | None, ...]:
        """Describe the dataset's per-band units.

        Returns
        -------
        tuple[str | None, ...]
            Unit labels, using None for untagged bands.
        """
        ...

    @property
    def scales(self) -> tuple[float, ...]:
        """Describe the dataset's per-band scales.

        Returns
        -------
        tuple[float, ...]
            Multiplicative factors applied to stored sample values before offsets.
        """
        ...

    @property
    def offsets(self) -> tuple[float, ...]:
        """Describe the dataset's per-band offsets.

        Returns
        -------
        tuple[float, ...]
            Additive offsets in the physical units of each band.
        """
        ...

    @property
    def dtypes(self) -> tuple[str, ...]:
        """Describe the dataset's per-band dtypes.

        Returns
        -------
        tuple[str, ...]
            NumPy data type names for the stored samples.
        """
        ...


def validate_unscaled_band(
    raster: PhysicalBandMetadata, path: str | Path, *, unit: str, allow_untagged_units: bool = False
) -> None:
    """Validate that first-band metadata describes unpacked physical samples.

    Parameters
    ----------
    raster : PhysicalBandMetadata
        Raster metadata with a unit, scale, offset and data type slot for
        at least one band. Only the first band's entries are inspected.
    path : str or pathlib.Path
        Source path for error diagnostics.
    unit : str
        Expected physical unit label. Registered equivalent spellings
        and recognised metre aliases are accepted at the same scale.
    allow_untagged_units : bool, optional
        Accept an absent unit tag on the assumption that the samples use
        the expected unit.

    Raises
    ------
    ValueError
        If band 1 has a scale other than one, an offset other than zero,
        an incompatible unit tag or a sample type other than real integer
        or floating point.

    Notes
    -----
    Validation inspects metadata without reading samples or converting units.

    Examples
    --------
    >>> from types import SimpleNamespace
    >>> band = SimpleNamespace(units=("metre",), scales=(1.0,), offsets=(0.0,), dtypes=("float32",))
    >>> validate_unscaled_band(band, "elevation.tif", unit="m")
    """
    scale, offset = raster.scales[0], raster.offsets[0]
    unit_label = "metre" if unit == "m" else unit
    if scale != 1 or offset != 0:
        msg = (
            f"{path}: band 1 requires unscaled {unit_label} samples with scale 1 and offset 0, "
            f"received scale {scale!r} and offset {offset!r}."
        )
        raise ValueError(msg)
    observed = raster.units[0]
    acceptable_units = _METRE_UNITS if unit == "m" else {unit}
    same_scale = observed in acceptable_units or (observed is not None and Quantity(0, observed).matches_unit(unit))
    if not same_scale and (observed is not None or not allow_untagged_units):
        msg = f"{path}: band 1 requires a {unit_label} unit ({unit!r}), received {observed!r}."
        raise ValueError(msg)
    dtype = raster.dtypes[0]
    if dtype.startswith("complex") or np.dtype(dtype).kind not in "iuf":
        msg = f"{path}: band 1 requires real {unit_label} samples, received {dtype!r}."
        raise ValueError(msg)
