# ryan_spatial/functions/terrain_processing.py
"""Shared GeoTIFF-to-tabular terrain processing helpers."""

from typing import TypeAlias

__lazy_modules__ = ["numpy", "pandas", "rasterio"]

from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager
from multiprocessing import Pool, cpu_count
from pathlib import Path
from typing import Any, Protocol, cast

import numpy as np
import numpy.typing as npt
import pandas as pd
import rasterio
from loguru import logger
from ryan_core.functions.loguru_helpers import LogQueue, finish_worker_pool, worker_initializer
from tqdm import tqdm

NodataValue: TypeAlias = int | float
NodataValues: TypeAlias = NodataValue | Sequence[NodataValue] | None
TerrainTile: TypeAlias = tuple[tuple[int, int], pd.DataFrame]
FullSaveFunction: TypeAlias = Callable[[pd.DataFrame, Path, str], None]
TileSaveFunction: TypeAlias = Callable[[pd.DataFrame, Path, str, int, int], None]
SaveFunction: TypeAlias = FullSaveFunction | TileSaveFunction
TerrainTaskArguments: TypeAlias = tuple[str, Path, NodataValues, float | None]
TerrainTask: TypeAlias = tuple[TerrainTaskArguments, SaveFunction]


class RasterReader(Protocol):
    """Subset of Rasterio's dataset reader used by this module."""

    nodata: float | None

    def read(self, index: int) -> npt.NDArray[np.number[Any]]:
        """Read stored values from a single raster band.

        Parameters
        ----------
        index : int
            One-based band number.

        Returns
        -------
        numpy.ndarray
            Stored sample magnitudes in row and column order.
        """
        ...

    def xy(
        self, rows: npt.NDArray[np.integer[Any]], cols: npt.NDArray[np.integer[Any]]
    ) -> tuple[Sequence[float], Sequence[float]]:
        """Map paired cell indices to their centres.

        Parameters
        ----------
        rows : numpy.ndarray
            Zero-based row indices.
        cols : numpy.ndarray
            Zero-based column indices paired with the row indices.

        Returns
        -------
        tuple of sequence of float
            X and Y coordinates in the dataset's coordinate units.
        """
        ...


class _MaskedRaster(Protocol):
    """Float raster masking surface across supported NumPy typing releases."""

    mask: npt.NDArray[np.bool_]

    def compressed(self) -> npt.NDArray[np.float64]: ...


RasterContext: TypeAlias = AbstractContextManager[RasterReader]


def read_geotiff(filename: str | Path, nodata_values: NodataValues = None) -> pd.DataFrame:
    """Read finite first-band GeoTIFF samples with their pixel-centre coordinates.

    Parameters
    ----------
    filename : str or pathlib.Path
        GeoTIFF to read.
    nodata_values : float, sequence of float or None, optional
        Sentinels compared by equality after casting the band to float64.
        Large integers above 2**53 can become indistinguishable.
        None uses the dataset NoData value if declared. An explicit
        specification replaces the dataset default. Non-finite samples
        are always excluded.

    Returns
    -------
    pandas.DataFrame
        Columns ``X``, ``Y`` and ``Z`` in raster row and column order.
        Coordinates use the raster's CRS units. The Z column contains
        stored band values cast to float64 without scale or offset
        conversion. A read error is logged and yields an empty frame
        with the same columns.
    """
    logger.info("Loading file: {}", filename)
    try:
        open_raster = cast(
            "Callable[[str | Path], RasterContext]",
            rasterio.open,
        )
        with open_raster(filename) as f:
            source_band = f.read(1)

            # Use nodata value from file if nodata_values is None
            file_nodata: float | None = f.nodata
            normalized_nodata_values: Sequence[NodataValue]
            if nodata_values is None:
                normalized_nodata_values = [file_nodata] if file_nodata is not None else []
            else:
                normalized_nodata_values = nodata_values if isinstance(nodata_values, Sequence) else [nodata_values]

            # Mask out the nodata and unwanted values
            band: npt.NDArray[np.float64] = source_band.astype(np.float64)
            for value in normalized_nodata_values:
                band = np.where(band == value, np.nan, band)
            mask_invalid = cast("Callable[[npt.NDArray[np.float64]], _MaskedRaster]", getattr(np.ma, "masked_invalid"))  # noqa: B009 -- NumPy 2.3 stubs omit this public callable signature.
            masked_band = mask_invalid(band)

            # Get coordinates
            row, col = np.where(~masked_band.mask)
            x, y = f.xy(row, col)

        df = pd.DataFrame({"X": x, "Y": y, "Z": masked_band.compressed()})
        logger.debug("DataFrame shape after loading: {}", df.shape)
        return df

    except Exception as e:
        logger.error("Error reading file {}: {}", filename, e)
        return pd.DataFrame(columns=["X", "Y", "Z"])


def tile_data(df: pd.DataFrame, tile_size: float) -> list[TerrainTile]:
    """Partition terrain samples into nonempty axis-aligned square tiles.

    Parameters
    ----------
    df : pandas.DataFrame
        Terrain samples with finite numeric ``X`` and ``Y`` columns in a shared
        coordinate system. Other columns are carried through to the tiles.
    tile_size : float
        Positive tile side length in the same units as ``X`` and ``Y``.

    Returns
    -------
    list of TerrainTile
        Pairs of zero-based ``(x_index, y_index)`` and the tile's rows. The
        grid starts at the minimum X and Y. Each interval includes its
        lower bound and excludes its upper bound. Results follow X index,
        then Y index. An empty input yields an empty list.

    Examples
    --------
    >>> samples = pd.DataFrame({"X": [0.0, 10.0], "Y": [0.0, 0.0], "Z": [7.0, 9.0]})
    >>> [(index, tile["Z"].tolist()) for index, tile in tile_data(samples, 10.0)]
    [((0, 0), [7.0]), ((1, 0), [9.0])]
    """
    if df.empty:
        return []

    # Determine the range of X and Y
    x_min, x_max = float(df["X"].min()), float(df["X"].max())
    y_min, y_max = float(df["Y"].min()), float(df["Y"].max())

    # Compute the number of tiles in each direction
    # Add a small epsilon to ensure the max value is included if it falls exactly on a tile boundary
    x_tiles = int(np.ceil((x_max - x_min + 1e-6) / tile_size))
    y_tiles = int(np.ceil((y_max - y_min + 1e-6) / tile_size))

    # Ensure at least 1 tile if there is data (though the above logic should handle it)
    x_tiles: int = max(1, x_tiles)
    y_tiles: int = max(1, y_tiles)

    logger.info("Tiling data into {} x {} tiles.", x_tiles, y_tiles)

    tiles: list[TerrainTile] = []
    for i in tqdm(range(x_tiles), desc="Processing tiles (X-axis)"):
        for j in range(y_tiles):
            x_start: float = x_min + i * tile_size
            x_end: float = x_start + tile_size
            y_start: float = y_min + j * tile_size
            y_end: float = y_start + tile_size

            # Filter data within the tile
            tile_df = df[(df["X"] >= x_start) & (df["X"] < x_end) & (df["Y"] >= y_start) & (df["Y"] < y_end)]

            if not tile_df.empty:
                tiles.append(((i, j), tile_df))
            else:
                logger.debug("Tile ({}, {}) is empty. Skipping.", i, j)
    logger.info("Completed tiling. Generated {} non-empty tiles.", len(tiles))
    return tiles


def process_terrain_file(args_save_function: TerrainTask) -> None:
    """Process one terrain task from the multiprocessing pool.

    Parameters
    ----------
    args_save_function : TerrainTask
        Pair of the file-processing arguments and the output callback.
        The arguments are input filename, output directory, NoData
        specification and optional tile size in raster coordinate units.
        See ``process_terrain_file_inner`` for the callback signatures.
    """
    args, save_function = args_save_function
    process_terrain_file_inner(*args, save_function)


def process_terrain_file_inner(
    filename: str | Path,
    output_dir: Path,
    nodata_values: NodataValues,
    tile_size: float | None,
    save_function: SaveFunction,
) -> None:
    """Read and export valid terrain samples, optionally in square tiles.

    Parameters
    ----------
    filename : str or pathlib.Path
        GeoTIFF to process.
    output_dir : pathlib.Path
        Destination directory passed to the callback.
    nodata_values : NodataValues
        Explicit NoData sentinel or sequence, or None to use the dataset
        default. Non-finite band samples are always excluded.
    tile_size : float or None
        Positive tile side length in raster coordinate units. None or
        zero exports the observations as one frame.
    save_function : callable
        Callback accepting the frame, destination directory and filename
        stem. When tiling is enabled, append the zero-based X and Y tile
        indices to these arguments. A file without usable rows is skipped.
    """
    logger.info("Processing file: {}", filename)

    filename = Path(filename)

    df = read_geotiff(filename, nodata_values)

    # Ensure no NaN values are included
    initial_shape: tuple[int, int] = df.shape
    df = df.dropna()
    logger.debug("Dropped NaN values. DataFrame shape changed from {} to {}", initial_shape, df.shape)

    # Base filename without extension
    base_filename: str = filename.stem

    if df.empty:
        logger.warning("No valid data found in {}. Skipping file.", filename)
        return

    if tile_size:
        # Tile the data
        tiles: list[TerrainTile] = tile_data(df, tile_size)
        for (i, j), tile_df in tiles:
            cast("TileSaveFunction", save_function)(tile_df, output_dir, base_filename, i, j)
    else:
        # Export without tiling
        cast("FullSaveFunction", save_function)(df, output_dir, base_filename)


def parallel_process_multiple_terrain(
    files: Sequence[Path],
    output_dir: Path,
    nodata_values: NodataValues,
    tile_size: float | None,
    save_function: SaveFunction,
    log_queue: LogQueue | None = None,
) -> None:
    """Read and export terrain files concurrently in a process pool.

    Parameters
    ----------
    files : sequence of pathlib.Path
        GeoTIFFs to process independently. Each retains its coordinate units.
    output_dir : pathlib.Path
        Destination directory passed to the callback.
    nodata_values : NodataValues
        Common NoData override, or None to use each dataset's default.
    tile_size : float or None
        Positive tile side length in each raster's coordinate units.
        None or zero exports each usable file as one frame.
    save_function : callable
        Pickleable output callback. See ``process_terrain_file_inner`` for
        its arguments. Calls for different files can run concurrently.
    log_queue : LogQueue or None, optional
        Shared queue for worker logging, if provided.
    """
    # Create tasks for each file as ((args), save_function)
    tasks: list[TerrainTask] = [((str(file), output_dir, nodata_values, tile_size), save_function) for file in files]

    initializer = worker_initializer if log_queue is not None else None
    initargs = (log_queue,) if log_queue is not None else ()

    # Use multiprocessing to process files in parallel
    with Pool(processes=cpu_count(), initializer=initializer, initargs=initargs) as pool:
        list(
            tqdm(
                pool.imap_unordered(process_terrain_file, tasks),
                total=len(tasks),
                desc="Processing files",
            )
        )
        finish_worker_pool(pool, log_queue)
