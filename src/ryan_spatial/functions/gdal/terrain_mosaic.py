"""Build an ordered GDAL-backed DEM mosaic for watershed analysis.

First terrain source has highest priority. Lower-priority datasets fill only
missing/invalid cells; a provenance raster records which source was used.
The analysis DEM resolution is distinct from TUFLOW's hydraulic cell size.
"""

import math
from collections.abc import Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypedDict, cast

import fiona
import numpy as np
import pyproj
import rasterio
import rasterio.io
import rasterio.windows
from affine import Affine
from rasterio.crs import CRS
from rasterio.enums import Resampling
from rasterio.features import rasterize
from rasterio.transform import from_origin
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform_bounds, transform_geom
from rasterio.windows import Window


class RasterProfile(TypedDict):
    """GeoTIFF output options used by the blockwise terrain mosaic."""

    driver: str
    dtype: str
    count: int
    height: int
    width: int
    crs: CRS
    transform: Affine
    nodata: float
    compress: str
    BIGTIFF: str


@dataclass(frozen=True, slots=True)
class TerrainMosaic:
    """Describe the two aligned products of terrain composition.

    Attributes
    ----------
    dem : pathlib.Path
        Float32 GeoTIFF of the selected elevations.
    source_index : pathlib.Path
        UInt16 GeoTIFF of the one-based input layer ranks. Zero indicates
        missing terrain.
    resolution_m : float
        Square analysis pixel size in metres.
    """

    dem: Path
    source_index: Path
    resolution_m: float


@dataclass(frozen=True, slots=True)
class TerrainLayer:
    """Identify a terrain raster and an optional coverage clip.

    Attributes
    ----------
    raster : pathlib.Path
        Single-band terrain raster.
    clip : pathlib.Path or None
        Polygon or multipolygon vector dataset with a declared CRS.
        None uses the raster's full valid coverage.
    """

    raster: Path
    clip: Path | None = None


def require_horizontal_crs(crs: CRS) -> None:
    """Require a two-dimensional horizontal CRS for terrain reprojection.

    Parameters
    ----------
    crs : rasterio.crs.CRS
        CRS of a terrain raster or a proposed analysis grid.

    Raises
    ------
    ValueError
        The CRS is compound, has other than two axes, or is neither
        geographic nor projected.

    Notes
    -----
    This check screens the coordinate axes. Terrain composition assumes
    the source elevations already use a common vertical datum and units.

    Examples
    --------
    A geographic CRS can describe a source raster.

    >>> require_horizontal_crs(CRS.from_epsg(4326))
    """
    parsed = pyproj.CRS.from_wkt(crs.to_wkt())
    if parsed.is_compound or len(parsed.axis_info) != 2 or not (parsed.is_geographic or parsed.is_projected):
        msg = "Terrain reprojection requires an unambiguous two-dimensional horizontal CRS"
        raise ValueError(msg)


def compose_terrain(
    terrain_sources: Sequence[Path],
    *,
    target_crs: CRS,
    directory: Path,
    resolution_m: float | None = None,
    max_cells: int = 100_000_000,
    assume_missing_crs: CRS | None = None,
    bounds: tuple[float, float, float, float] | None = None,
) -> TerrainMosaic:
    """Build a priority mosaic from terrain rasters without polygon clips.

    Parameters
    ----------
    terrain_sources : sequence of pathlib.Path
        Nonempty list of unique single-band terrain rasters in descending
        priority. The first source with finite data and positive warped
        alpha at an output cell supplies its elevation.
    target_crs : rasterio.crs.CRS
        Two-dimensional projected CRS with metre-based axes.
    directory : pathlib.Path
        Directory for ``analysis_dem.tif`` and ``terrain_source_index.tif``.
    resolution_m : float or None, optional
        Finite positive square pixel size in metres. With None, use the
        larger pixel dimension of the first source in the target CRS.
    max_cells : int, optional
        Maximum total number of pixels on the snapped output grid.
    assume_missing_crs : rasterio.crs.CRS or None, optional
        Horizontal CRS to assign when an input lacks CRS metadata.
    bounds : tuple of float or None, optional
        Requested (west, south, east, north) bounds in metres in the
        target CRS. None uses the union of the transformed raster bounds.
        The requested extent is snapped outward to multiples of the pixel size.

    Returns
    -------
    TerrainMosaic
        Paths to the aligned elevation and source-index GeoTIFFs and their
        square pixel size in metres.

    Raises
    ------
    FileNotFoundError
        An input DEM is missing.
    FileExistsError
        Either output GeoTIFF already exists.
    ValueError
        Sources are empty or repeated, or source metadata, target grid,
        bounds, resolution or output dimensions are invalid.

    See Also
    --------
    compose_terrain_layers : Mosaic layers that can include polygon clips.

    Notes
    -----
    GDAL bilinearly resamples each source onto the target grid. Elevations
    must already have compatible units and vertical datums. The warp
    applies no vertical shift or vertical unit conversion.
    """
    layers = tuple(TerrainLayer(Path(item).absolute()) for item in terrain_sources)
    paths = tuple(item.raster for item in layers)
    if not paths or len(paths) != len(set(paths)):
        msg = "Terrain sources must be nonempty and unique, in priority order"
        raise ValueError(msg)
    return compose_terrain_layers(
        layers,
        target_crs=target_crs,
        directory=directory,
        resolution_m=resolution_m,
        max_cells=max_cells,
        assume_missing_crs=assume_missing_crs,
        bounds=bounds,
    )


def compose_terrain_layers(  # noqa: C901 - staged raster composition is intentionally explicit
    terrain_layers: Sequence[TerrainLayer],
    *,
    target_crs: CRS,
    directory: Path,
    resolution_m: float | None = None,
    max_cells: int = 100_000_000,
    assume_missing_crs: CRS | None = None,
    bounds: tuple[float, float, float, float] | None = None,
) -> TerrainMosaic:
    """Build a priority mosaic with optional polygon clips per layer.

    Parameters
    ----------
    terrain_layers : sequence of TerrainLayer
        One to 65,535 layers in descending priority. Each layer supplies
        an unrotated single-band raster and may specify a polygon clip.
        Repeated rasters retain distinct ranks.
    target_crs : rasterio.crs.CRS
        Two-dimensional projected CRS with metre-based axes.
    directory : pathlib.Path
        Directory for ``analysis_dem.tif`` and ``terrain_source_index.tif``.
        Missing directories are created. Existing outputs cause an error.
    resolution_m : float or None, optional
        Finite positive square pixel size in metres. With None, use the
        larger pixel dimension of the first source, which must already
        use the target CRS.
    max_cells : int, optional
        Positive limit on the total number of output cells. Each output
        dimension must be at least three pixels.
    assume_missing_crs : rasterio.crs.CRS or None, optional
        Horizontal CRS to assign to rasters without CRS metadata.
        Polygon clips must declare their own CRS.
    bounds : tuple of float or None, optional
        Finite (west, south, east, north) bounds in metres in the target
        CRS, with positive width and height. None uses the union of the
        transformed raster extents before applying clips. The extent
        is snapped outward to multiples of the output pixel size.

    Returns
    -------
    TerrainMosaic
        Paths to the Float32 DEM and aligned UInt16 source-index GeoTIFF,
        together with the pixel size in metres. Index values are one-based
        layer ranks and zero for uncovered cells, which hold DEM NoData.

    Raises
    ------
    FileNotFoundError
        A raster or clip file is absent.
    FileExistsError
        Either output GeoTIFF already exists.
    ValueError
        A layer, CRS, clip geometry, extent, resolution or output dimension
        violates the grid or source requirements.

    Notes
    -----
    GDAL bilinearly resamples each raster onto the target grid and provides
    an alpha band identifying source coverage, including rasters without a
    declared NoData value. The first layer with positive alpha, finite
    elevation and coverage inside its optional rasterized clip wins.
    Clips are transformed to the target CRS and rasterized using the
    pixel-centre rule. Layer priority controls selection after resampling
    and clipping. Elevations must already use compatible vertical datums
    and units. Warp options disable vertical shifts and unit conversion.

    Examples
    --------
    A valid cell uses the first layer. Its NoData hole uses the second.

    >>> from tempfile import TemporaryDirectory
    >>> with TemporaryDirectory() as directory:
    ...     root = Path(directory)
    ...     crs = CRS.from_epsg(28350)
    ...     high = np.full((3, 3), 11, dtype="float32")
    ...     high[1, 1] = -9999
    ...     low = np.full((3, 3), 7, dtype="float32")
    ...     layers = [TerrainLayer(root / name) for name in ("high.tif", "low.tif")]
    ...     for layer, data in zip(layers, (high, low), strict=True):
    ...         with rasterio.open(
    ...             layer.raster, "w", driver="GTiff", width=3, height=3,
    ...             count=1, dtype="float32", crs=crs,
    ...             transform=from_origin(100, 200, 1, 1), nodata=-9999,
    ...         ) as destination:
    ...             destination.write(data, 1)
    ...     mosaic = compose_terrain_layers(layers, target_crs=crs, directory=root)
    ...     with rasterio.open(mosaic.dem) as dem, rasterio.open(mosaic.source_index) as index:
    ...         elevations = dem.read(1)
    ...         ranks = index.read(1)
    ...     print(float(elevations[0, 0]), int(ranks[0, 0]))
    ...     print(float(elevations[1, 1]), int(ranks[1, 1]))
    11.0 1
    7.0 2
    """
    layers = tuple(
        TerrainLayer(item.raster.absolute(), item.clip.absolute() if item.clip else None) for item in terrain_layers
    )
    paths = tuple(item.raster for item in layers)
    if not paths:
        msg = "At least one terrain layer is required"
        raise ValueError(msg)
    # TGC commands may reuse a raster with distinct clips; each occurrence
    # remains a separate priority layer and source-index value.
    if len(paths) > np.iinfo(np.uint16).max:
        msg = "At most 65535 terrain sources are supported"
        raise ValueError(msg)
    require_horizontal_crs(target_crs)
    if not target_crs.is_projected or not math.isclose(target_crs.linear_units_factor[1], 1.0):
        msg = "Target CRS must be projected in metres"
        raise ValueError(msg)
    if max_cells <= 0:
        msg = "max_cells must be positive"
        raise ValueError(msg)
    for source in paths:
        if not source.is_file():
            raise FileNotFoundError(source)
    for layer in layers:
        if layer.clip is not None and not layer.clip.is_file():
            raise FileNotFoundError(layer.clip)
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / "analysis_dem.tif"
    provenance = directory / "terrain_source_index.tif"
    if target.exists() or provenance.exists():
        msg = "Terrain output already exists"
        raise FileExistsError(msg)

    with ExitStack() as stack:
        sources = [stack.enter_context(rasterio.open(path)) for path in paths]
        source_bounds = [_validated_bounds(source, target_crs, assume_missing_crs) for source in sources]
        if resolution_m is None:
            first = sources[0]
            first_crs = first.crs or assume_missing_crs
            if first_crs is None or first_crs != target_crs or not first_crs.is_projected:
                msg = "Specify --analysis-resolution-m if top-priority DEM requires reprojection"
                raise ValueError(msg)
            resolution_m = max(abs(first.res[0]), abs(first.res[1]))
        if not math.isfinite(resolution_m) or resolution_m <= 0:
            msg = "Analysis resolution must be finite and positive"
            raise ValueError(msg)

        requested = bounds or (
            min(b[0] for b in source_bounds),
            min(b[1] for b in source_bounds),
            max(b[2] for b in source_bounds),
            max(b[3] for b in source_bounds),
        )
        if len(requested) != 4 or not all(math.isfinite(item) for item in requested):
            msg = "Terrain bounds must be four finite coordinates"
            raise ValueError(msg)
        if requested[0] >= requested[2] or requested[1] >= requested[3]:
            msg = "Terrain bounds must have positive width and height"
            raise ValueError(msg)
        west = math.floor(requested[0] / resolution_m) * resolution_m
        south = math.floor(requested[1] / resolution_m) * resolution_m
        east = math.ceil(requested[2] / resolution_m) * resolution_m
        north = math.ceil(requested[3] / resolution_m) * resolution_m
        width = round((east - west) / resolution_m)
        height = round((north - south) / resolution_m)
        if width < 3 or height < 3 or width * height > max_cells:
            msg = f"Unsafe analysis raster size {width}x{height}; change analysis resolution"
            raise ValueError(msg)
        transform = from_origin(west, north, resolution_m, resolution_m)
        vrts = [
            stack.enter_context(
                WarpedVRT(
                    src,
                    src_crs=src.crs or assume_missing_crs,
                    crs=target_crs,
                    transform=transform,
                    width=width,
                    height=height,
                    resampling=Resampling.bilinear,
                    add_alpha=True,
                    APPLY_VERTICAL_SHIFT="NO",
                    MULT_FACTOR_VERTICAL_SHIFT="1",
                )
            )
            for src in sources
        ]
        clips = [_clip_geometries(layer.clip, target_crs) if layer.clip is not None else None for layer in layers]
        profile: RasterProfile = {
            "driver": "GTiff",
            "dtype": "float32",
            "count": 1,
            "height": height,
            "width": width,
            "crs": target_crs,
            "transform": transform,
            "nodata": -3.4028234663852886e38,
            "compress": "deflate",
            "BIGTIFF": "IF_SAFER",
        }
        provenance_profile: RasterProfile = {**profile, "dtype": "uint16", "nodata": 0}
        with (
            rasterio.open(target, "w", **cast("dict[str, Any]", profile)) as dem_output,
            rasterio.open(provenance, "w", **cast("dict[str, Any]", provenance_profile)) as provenance_output,
        ):
            for row in range(0, height, 512):
                for col in range(0, width, 512):
                    window = Window(col, row, min(512, width - col), min(512, height - row))
                    tile_shape = (int(window.height), int(window.width))
                    values = np.full(tile_shape, profile["nodata"], dtype=np.float32)
                    selected = np.zeros(tile_shape, dtype=np.uint16)
                    for rank, (vrt, clip_geometries) in enumerate(zip(vrts, clips, strict=True), start=1):
                        pixels = vrt.read(1, window=window)
                        # WarpedVRT(add_alpha=True) exposes source coverage in its
                        # final alpha band; read_masks(1) can report all-valid.
                        alpha = vrt.read(vrt.count, window=window)
                        valid = (selected == 0) & (alpha > 0) & np.isfinite(pixels)
                        if clip_geometries is not None:
                            clip_mask = rasterize(
                                [(geometry, 1) for geometry in clip_geometries],
                                out_shape=tile_shape,
                                transform=rasterio.windows.transform(window, transform),
                                fill=0,
                                dtype="uint8",
                            ).astype(bool)
                            valid &= clip_mask
                        values[valid] = pixels[valid]
                        selected[valid] = rank
                    dem_output.write(values, 1, window=window)
                    provenance_output.write(selected, 1, window=window)
    return TerrainMosaic(target, provenance, float(resolution_m))


def _clip_geometries(path: Path, target_crs: CRS) -> list[dict[str, Any]]:
    """Load polygon clip geometries and transform them to the analysis CRS."""
    geometries: list[dict[str, Any]] = []
    with fiona.open(path) as source:
        if not source.crs_wkt:
            msg = f"Terrain clip has no CRS: {path}"
            raise ValueError(msg)
        source_crs = CRS.from_wkt(source.crs_wkt)
        for feature in source:
            if feature.geometry is None:
                continue
            geometry = feature.geometry.__geo_interface__
            if source_crs != target_crs:
                geometry = cast("dict[str, Any]", transform_geom(source_crs, target_crs, geometry))
            if geometry.get("type") not in {"Polygon", "MultiPolygon"}:
                msg = f"Terrain clip must be polygonal: {path}"
                raise ValueError(msg)
            geometries.append(geometry)
    if not geometries:
        msg = f"Terrain clip has no usable polygons: {path}"
        raise ValueError(msg)
    return geometries


def _validated_bounds(
    source: rasterio.io.DatasetReader,
    target_crs: CRS,
    assume_missing_crs: CRS | None = None,
) -> tuple[float, float, float, float]:
    """Validate source geometry and transform its extent into the target CRS."""
    source_crs = source.crs or assume_missing_crs
    if source.count != 1 or source_crs is None:
        msg = f"Terrain must be single-band with CRS (or an explicit CRS override): {source.name}"
        raise ValueError(msg)
    require_horizontal_crs(source_crs)
    if source.transform.b or source.transform.d:
        msg = f"Rotated terrain is unsupported: {source.name}"
        raise ValueError(msg)
    return transform_bounds(source_crs, target_crs, *source.bounds, densify_pts=21)
