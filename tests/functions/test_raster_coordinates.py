"""Check centre coordinates independently of any GIS project or initialiser."""

from affine import Affine

from ryan_spatial.functions.geometry.raster_coordinates import pixel_centre


def test_first_pixel_is_half_a_cell_from_the_origin() -> None:
    assert pixel_centre(Affine(2, 0, 100, 0, -4, 200), 0, 0) == (101, 198)


def test_rotated_grid_uses_column_and_row_basis_vectors() -> None:
    # Origin plus 3.5 column vectors (2, -1) and 1.5 row vectors (4, -6).
    assert pixel_centre(Affine(2, 4, 100, -1, -6, 200), 1, 3) == (113, 187.5)
