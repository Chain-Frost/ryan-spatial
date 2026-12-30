"""Pixel-centre coordinate conversion without deprecated Affine tuple multiplication."""

import rasterio


def pixel_centre(transform: rasterio.Affine, row: int, col: int) -> tuple[float, float]:
    """Map a zero-based raster cell to the affine position of its centre.

    Parameters
    ----------
    transform : rasterio.Affine
        Pixel-to-map affine transform for pixel corners. Rotation and
        shear coefficients participate in the calculation.
    row : int
        Zero-based raster row.
    col : int
        Zero-based raster column.

    Returns
    -------
    tuple of float
        X and Y in the coordinate units of the transform. Half a pixel
        is added to each index before mapping. Raster bounds are unchecked.

    Examples
    --------
    >>> transform = rasterio.Affine(2, 0, 100, 0, -2, 200)
    >>> pixel_centre(transform, row=1, col=2)
    (105.0, 197.0)
    """
    x = float(col) + 0.5
    y = float(row) + 0.5
    return (
        transform.a * x + transform.b * y + transform.c,
        transform.d * x + transform.e * y + transform.f,
    )
