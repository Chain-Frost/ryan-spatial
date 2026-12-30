# ryan_spatial/functions/lidar_processing.py
"""Point-cloud file conversion helpers."""

# laspy does not currently publish complete typing information for its optional
# compression backends. Keep strict checking enabled for this module otherwise.
# pyright: reportMissingTypeStubs=false, reportUnknownMemberType=false

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import laspy
from loguru import logger


def convert_laz_to_las(
    source: Path,
    output: Path,
    *,
    chunk_size: int = 1_000_000,
    overwrite: bool = False,
) -> Path:
    """Stream one compressed LAZ file to an uncompressed LAS file.

    Parameters
    ----------
    source : pathlib.Path
        Input point cloud readable by laspy with a compatible LAZ backend.
    output : pathlib.Path
        Destination file. Parent directories are created if needed.
    chunk_size : int, optional
        Maximum number of points transferred at a time. Must be positive.
    overwrite : bool, optional
        Allow replacement of an existing output.

    Returns
    -------
    pathlib.Path
        Absolute path to the written LAS file. Points and their coordinate
        scales and offsets are transferred without coordinate reprojection.

    Raises
    ------
    FileExistsError
        If the destination exists and overwrite is false.
    ValueError
        If chunk_size is less than one.

    Notes
    -----
    The writer uses the source header and point format. It writes directly
    to the destination, so a failed transfer can leave an incomplete file.

    Examples
    --------
    >>> from pathlib import Path
    >>> from tempfile import TemporaryDirectory
    >>> import laspy
    >>> import numpy as np
    >>> from ryan_spatial.functions.lidar_processing import convert_laz_to_las
    >>> with TemporaryDirectory() as folder:
    ...     source = Path(folder) / "points.laz"
    ...     points = laspy.create(point_format=3)
    ...     points.X = np.array([4, 9], dtype=np.int32)
    ...     points.write(source)
    ...     destination = convert_laz_to_las(source, source.with_suffix(".las"), chunk_size=1)
    ...     converted = laspy.read(destination)
    >>> converted.X.tolist(), converted.header.are_points_compressed
    ([4, 9], False)
    """
    source = source.absolute()
    output = output.absolute()
    if output.exists() and not overwrite:
        msg = f"Output already exists: {output}"
        raise FileExistsError(msg)
    if chunk_size < 1:
        msg = "chunk_size must be one or greater."
        raise ValueError(msg)
    output.parent.mkdir(parents=True, exist_ok=True)
    with laspy.open(source) as reader:
        with laspy.open(output, mode="w", header=reader.header, do_compress=False) as writer:
            for points in reader.chunk_iterator(chunk_size):
                writer.write_points(points)
    logger.info(f"Converted LAZ to LAS: {source} -> {output}")
    return output


def convert_laz_directory(
    source_directory: Path,
    output_directory: Path,
    *,
    recursive: bool = False,
    workers: int | None = None,
    chunk_size: int = 1_000_000,
    overwrite: bool = False,
) -> list[Path]:
    """Convert directory entries matching the LAZ glob into LAS files.

    Parameters
    ----------
    source_directory : pathlib.Path
        Directory searched for files matching ``*.laz``.
    output_directory : pathlib.Path
        Destination root. Outputs preserve paths relative to the source
        directory and replace the input extension with ``.las``.
    recursive : bool, optional
        Include matching files in subdirectories.
    workers : int or None, optional
        Positive worker limit for concurrent conversions. None or zero
        uses one worker. The effective limit is capped at the input count.
    chunk_size : int, optional
        Maximum number of points per transfer chunk for each active worker.
    overwrite : bool, optional
        Force conversion even when a destination's modification time is
        equal to or newer than the source. Older destinations are replaced
        regardless of this flag.

    Returns
    -------
    list of pathlib.Path
        Absolute paths of new or reused LAS files in sorted source path
        order. An empty match yields an empty list.

    Notes
    -----
    Reuse is based on modification times. Batch conversion writes files
    individually, so an error may leave outputs from successful transfers.
    """
    source_directory = source_directory.absolute()
    output_directory = output_directory.absolute()
    pattern = "**/*.laz" if recursive else "*.laz"
    sources = sorted(path for path in source_directory.glob(pattern) if path.is_file())
    if not sources:
        logger.warning(f"No LAZ files found in: {source_directory}")
        return []
    worker_count = min(len(sources), workers or 1)

    def process(source: Path) -> Path:
        relative = source.relative_to(source_directory).with_suffix(".las")
        output = output_directory / relative
        if output.exists() and not overwrite and output.stat().st_mtime >= source.stat().st_mtime:
            logger.info(f"LAS output is current: {output}")
            return output
        return convert_laz_to_las(source, output, chunk_size=chunk_size, overwrite=output.exists())

    if worker_count == 1:
        return [process(source) for source in sources]
    with ThreadPoolExecutor(max_workers=worker_count) as executor:
        return list(executor.map(process, sources))
