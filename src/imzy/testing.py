"""Helpers for writing small synthetic datasets, used by imzy's tests and by downstream packages.

These writers depend on optional packages (e.g. `h5py`) which are imported lazily.
"""

from __future__ import annotations

import struct
import typing as ty
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

__all__ = (
    "SyntheticSCiLS",
    "encode_length_prefixed",
    "encode_mz",
    "encode_spot_indices",
    "get_region_outline",
    "write_synthetic_scils",
)


@dataclass
class SyntheticSCiLS:
    """Synthetic SCiLS dataset together with the dense ground truth it was generated from."""

    sbd_path: Path
    slx_path: Path
    dense: np.ndarray  # (n_spots, n_bins) intensities
    mz_axis: np.ndarray
    x: np.ndarray  # raw coordinates
    y: np.ndarray
    rasters: np.ndarray
    norm_values: dict[str, np.ndarray]
    norm_targets: dict[str, float]
    spectra_mz: list[np.ndarray]  # precise m/z of the peaks of each spot (ascending, same order as the intensities)


def _encode_deltas(deltas: np.ndarray, width: int | None = None) -> tuple[bytes, int]:
    """Byte-plane shuffle (least-significant bytes first) unsigned integers using `width` (default: minimal) bytes."""
    peak = int(deltas.max()) if len(deltas) else 0
    needed = max(1, -(-peak.bit_length() // 8))
    width = needed if width is None else width
    assert width >= needed, "width is too small for the deltas"
    columns = deltas.astype("<u8").view(np.uint8).reshape(-1, 8)[:, :width]
    return np.ascontiguousarray(columns.T).tobytes(), width


def encode_spot_indices(spots: np.ndarray, width: int | None = None) -> bytes:
    """Encode sorted spot indices the way SCiLS does: delta -> byte-planes -> zlib."""
    data, _ = _encode_deltas(np.diff(spots.astype(np.int64), prepend=0), width)
    return zlib.compress(data)


def encode_mz(mz: np.ndarray, scale: float = 500_000.0, width: int | None = None) -> bytes:
    """Encode ascending m/z values the way SCiLS does: fixed-point deltas -> byte-planes -> zlib + 17-byte trailer."""
    mz = np.asarray(mz, dtype=np.float64)
    quantized = np.rint((mz - mz[0]) * scale).astype(np.int64)
    data, width = _encode_deltas(np.diff(quantized, prepend=quantized[0]), width)
    return zlib.compress(data) + struct.pack("<Bdd", width, scale, mz[0])


def encode_length_prefixed(items: dict[str, str]) -> str:
    """Encode key/value pairs as SCiLS' length-prefixed (UTF-8 byte count) string."""
    return "".join(f"{len(k.encode())}:{k}{len(v.encode())}:{v}" for k, v in items.items())


def _write_region(group: ty.Any, name: str, color: str, spots: np.ndarray) -> None:
    """Write the attributes and spot list of a SCiLS region."""
    group.attrs["name"] = np.array([name.encode()])
    group.attrs["type"] = np.array([b"Region"])
    group.attrs["Color"] = np.array([color.encode()])
    group.create_dataset("SpotList", data=np.unique(spots).astype(np.uint64))


def get_region_outline(
    spots: np.ndarray, x: np.ndarray, y: np.ndarray, rasters: np.ndarray, raster: int
) -> np.ndarray | None:
    """Return the outline that the synthetic writer stores for a region in a raster: the bounding box of its pixels.

    The vertices are `(x, y)` coordinates in the zero-based pixel grid of the raster, or `None` when the region has no
    pixels in the raster.
    """
    spots = np.asarray(spots, dtype=np.int64)
    spots = spots[rasters[spots] == raster]
    if not len(spots):
        return None
    in_raster = rasters == raster
    px, py = x[spots] - x[in_raster].min(), y[spots] - y[in_raster].min()
    x0, x1, y0, y1 = px.min() - 0.5, px.max() + 0.5, py.min() - 0.5, py.max() + 0.5
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float64)


def _write_region_outline(
    group: ty.Any, spots: np.ndarray, x: np.ndarray, y: np.ndarray, rasters: np.ndarray, matrices: list[np.ndarray]
) -> None:
    """Write the outline of a region as world coordinates, with the offset of each polygon in the flat coordinates."""
    points, offsets = [], []
    for raster, matrix in enumerate(matrices):
        polygon = get_region_outline(spots, x, y, rasters, raster)
        if polygon is None:
            continue
        offsets.append(2 * sum(len(p) for p in points))
        world = np.column_stack((polygon, np.zeros(len(polygon)), np.ones(len(polygon)))) @ matrix.T
        points.append(world[:, :2])
    if not points:
        return
    group.create_dataset("PolygonPoints", data=np.concatenate(points).ravel())
    group.create_dataset("PolygonOffsets", data=np.asarray(offsets, dtype=np.uint64))


def write_synthetic_scils(
    directory: Path,
    name: str = "synthetic",
    n_rasters: int = 1,
    with_tic_normalization: bool = True,
    seed: int = 0,
    empty_spots: tuple[int, ...] = (),
    regions: dict[str, np.ndarray] | None = None,
) -> SyntheticSCiLS:
    """Write a small SCiLS .sbd (HDF5) + .slx (SQLite) pair with random sparse data on an irregular grid.

    The file always holds the root region (all spots) and one top-level region for the dataset (called `name`, with
    the id `aaaa`). `regions` adds user regions below it: keys are names, where `/` separates nested regions (e.g.
    `tumor/core`, whose parent `tumor` must be given as well), and values are the (global) spot indices. The outline
    of a user region is the bounding box of its pixels in each raster, see `get_region_outline`.
    """
    import sqlite3

    import h5py

    rng = np.random.default_rng(seed)
    width, height, n_bins = 30, 20, 800
    yy, xx = np.mgrid[:height, :width]
    keep = rng.random(width * height) > 0.15
    x = (xx.ravel()[keep] + 2513).astype(np.int64)
    y = (yy.ravel()[keep] + 721).astype(np.int64)
    n_spots = len(x)
    rasters = np.repeat(np.arange(n_rasters), int(np.ceil(n_spots / n_rasters)))[:n_spots]
    mz_axis = np.linspace(300.0, 600.0, n_bins)

    # sparse intensities; vary bin density so that both 1- and 2-byte deltas are produced
    density = rng.choice([0.002, 0.02, 0.3], size=n_bins, p=[0.3, 0.4, 0.3])
    dense = (rng.random((n_spots, n_bins)) < density).astype(np.float32)
    dense *= rng.integers(1, 5000, size=(n_spots, n_bins)).astype(np.float32)
    dense[list(empty_spots)] = 0

    # image-major
    spot_chunks, spot_offsets, intensity_offsets, image_intensities = [], [], [], []
    spot_total = intensity_total = 0
    for j in range(n_bins):
        spots = np.flatnonzero(dense[:, j])
        spot_offsets.append(spot_total)
        intensity_offsets.append(intensity_total)
        if len(spots):
            chunk = encode_spot_indices(spots)
            spot_chunks.append(chunk)
            spot_total += len(chunk)
            image_intensities.append(dense[spots, j])
            intensity_total += len(spots)
    compressed = np.frombuffer(b"".join(spot_chunks), dtype=np.int8)
    image_intensities = np.concatenate(image_intensities).astype(np.float32)

    # spectrum-major: precise m/z = axis value + jitter of less than half a bin, so the nearest bin is the true bin
    spacing = mz_axis[1] - mz_axis[0]
    mz_blocks, spectra_mz, mz_offsets_spot = [], [], []
    mz_total = 0
    for i in range(n_spots):
        bins = np.flatnonzero(dense[i])
        mz_offsets_spot.append(mz_total)
        if len(bins) == 0:
            spectra_mz.append(np.empty(0))
            continue
        mz = mz_axis[bins] + rng.uniform(-0.4, 0.4, len(bins)) * spacing
        block = encode_mz(mz)
        mz_blocks.append(block)
        mz_total += len(block)
        # what the reader is expected to return (fixed-point quantization of the deltas)
        quantized = np.rint((mz - mz[0]) * 500_000.0).astype(np.int64)
        spectra_mz.append(mz[0] + quantized / 500_000.0)
    compressed_mz = np.frombuffer(b"".join(mz_blocks), dtype=np.int8)
    intensities = np.concatenate([dense[i][dense[i] > 0] for i in range(n_spots)]).astype(np.float32)
    counts = (dense > 0).sum(axis=1)
    intensity_offsets_spot = np.concatenate([[0], np.cumsum(counts)[:-1]]).astype(np.uint64)

    # normalizations: Values = norm / target, as in SCiLS
    tic = dense.sum(axis=1).astype(np.float64)
    rms = np.sqrt((dense.astype(np.float64) ** 2).sum(axis=1))
    norm_targets = {"Total Ion Count": float(tic.mean()), "Root Mean Square": float(rms.mean())}
    norm_values = {
        "Total Ion Count": (tic / norm_targets["Total Ion Count"]).astype(np.float32),
        "Root Mean Square": (rms / norm_targets["Root Mean Square"]).astype(np.float32),
    }
    if not with_tic_normalization:
        norm_values.pop("Total Ion Count")
        norm_targets.pop("Total Ion Count")

    sbd_path = directory / f"{name}.sbd"
    with h5py.File(sbd_path, "w") as f:
        f.attrs["SpectraType"] = np.array([b"Peaks"])
        f.attrs["nSpots"] = np.array([str(n_spots).encode()])
        f.create_dataset("SamplePositions/GlobalMassAxis/SamplePositions", data=mz_axis)
        group = f.create_group("SpectraGroup")
        group.create_dataset("imageSpotOffsets", data=np.asarray(spot_offsets, dtype=np.uint64))
        group.create_dataset("imageIntensityOffsets", data=np.asarray(intensity_offsets, dtype=np.uint64))
        group.create_dataset("compressedImageSpots", data=compressed)
        group.create_dataset("imageIntensities", data=image_intensities)
        group.create_dataset("intensityOffsets", data=intensity_offsets_spot)
        group.create_dataset("intensities", data=intensities)
        group.create_dataset("mzOffsets", data=np.asarray(mz_offsets_spot, dtype=np.uint64))
        group.create_dataset("compressedMz", data=compressed_mz)
        for i, (norm_name, values) in enumerate(norm_values.items()):
            norm = group.create_group(f"Normalizations/{i:032x}")
            norm.attrs["name"] = np.array([norm_name.encode()])
            norm.create_dataset("Values", data=values)
            norm.create_dataset("TargetValue", data=np.array([norm_targets[norm_name]]))
        f.create_dataset("MeasurementRasterIndices", data=rasters.reshape(1, -1).astype(np.int32))
        registration = f.create_group("Registrations/0")
        registration.create_dataset("OriginalCoordinates", data=np.vstack([x, y]).astype(np.uint64))
        matrices = []
        for r in range(n_rasters):
            matrix = np.eye(4)
            matrix[0, 0], matrix[1, 1] = 10.0, -10.0
            # origin of the raster in world coordinates; rasters (30 pixels of 10 um wide) are placed next to each other
            matrix[0, 3], matrix[1, 3] = 50.0 + 300.0 * r, 1500.0
            registration.create_dataset(f"Rasters/{r}/PixelToWorld", data=matrix)
            matrices.append(matrix)
        root = f.create_group("Regions")
        _write_region(root, "Regions", "#ff0000", np.arange(n_spots))
        dataset_region = root.create_group("aaaa")
        _write_region(dataset_region, name, "#1f78b4", np.arange(n_spots))
        dataset_region.attrs["Source/Polarity"] = np.array([b"negative"])
        groups = {"": dataset_region}
        for index, (region_path, spots) in enumerate((regions or {}).items()):
            parent, _, region_name = region_path.rpartition("/")
            group = groups[parent].create_group(f"{index:08x}-0000-4000-8000-000000000000")
            _write_region(group, region_name, f"#{(index * 0x3355AA) % 0xFFFFFF:06x}", np.asarray(spots))
            _write_region_outline(group, np.asarray(spots), x, y, rasters, matrices)
            groups[region_path] = group

    slx_path = directory / f"{name}.slx"
    conn = sqlite3.connect(slx_path)
    conn.executescript(
        """
        CREATE TABLE Master (KeyColumn TEXT NOT NULL UNIQUE, ValueColumn TEXT NOT NULL);
        CREATE TABLE MetaInformation (ID TEXT NOT NULL UNIQUE, MetaInformationString TEXT);
        CREATE TABLE DataSources (ID TEXT NOT NULL UNIQUE, SourcePath TEXT NOT NULL, OriginalImportPath TEXT NOT NULL,
            Rasters BLOB, Type TEXT NOT NULL, Polarity TEXT NOT NULL, SpotNameFormat TEXT NOT NULL,
            RecalibrationObjId TEXT);
        CREATE TABLE Rasters (ID TEXT NOT NULL UNIQUE, DataSourceId TEXT NOT NULL, ScilsRasterIdx NUMERIC NOT NULL,
            OriginalRasterIdx NUMERIC NOT NULL, RasterXOffset NUMERIC, RasterYOffset NUMERIC);
        """
    )
    conn.execute("INSERT INTO Master VALUES ('Version', '10')")
    meta = {"Source/Description": "Bruker timsTOF fleX .tsf file", "Source/Polarity": "positive", "Unit/µm²": "Å²"}
    conn.execute("INSERT INTO MetaInformation VALUES ('ds1', ?)", (encode_length_prefixed(meta),))
    conn.execute("INSERT INTO MetaInformation VALUES ('secure', 'T0l1R24y')")
    conn.execute(
        "INSERT INTO DataSources VALUES ('ds1', ?, ?, NULL, 'TSFSource', 'positive', 'fmt', NULL)",
        ("C:\\data.d", "C:\\data.mis"),
    )
    for r in range(n_rasters):
        conn.execute("INSERT INTO Rasters VALUES (?, 'ds1', ?, ?, 2513, 721)", (f"r{r}", r, r))
    conn.commit()
    conn.close()
    return SyntheticSCiLS(sbd_path, slx_path, dense, mz_axis, x, y, rasters, norm_values, norm_targets, spectra_mz)
