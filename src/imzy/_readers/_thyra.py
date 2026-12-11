"""Read Thyra's SpatialData Zarr output through the imaging reader interface."""

from __future__ import annotations

import json
import mmap
import typing as ty
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from weakref import finalize

import numpy as np
from ims_utils.spectrum import get_mzs_for_tol
from koyo.typing import PathLike
from numba import njit
from tqdm import tqdm

from imzy._readers._base import BaseReader
from imzy.hookspec import hook_impl

if ty.TYPE_CHECKING:
    from zarr import Array, Group

_BLOCK_SIZE = 262_144
_THYRA_VERSION = "uns/essential_metadata/thyra_version"
_MS_ANALYSIS = "uns/msi_metadata/ms_analysis"
_SPARSE_FORMATS = ("csc_matrix", "csr_matrix")


def _array(group: Group, key: str) -> Array:
    return ty.cast("Array", group[key])


def _scalar(group: Group, key: str) -> ty.Any:
    array = ty.cast("Array | None", group.get(key))
    return None if array is None else array[()]


def _is_ms1_table(group: Group) -> bool:
    if not all(key in group for key in (_THYRA_VERSION, "X", "obs/x", "obs/y", "var/mz")):
        return False
    if group["X"].attrs.get("encoding-type") not in _SPARSE_FORMATS:
        return False
    if "var/mobility" in group or "var/precursor_mz" in group:
        return False
    if _scalar(group, f"{_MS_ANALYSIS}/fragmentation/present"):
        return False
    for key in (f"{_MS_ANALYSIS}/fragmentation/ms_level", "uns/msms_schedule/ms_level"):
        level = _scalar(group, key)
        if level is not None and level > 1:
            return False
    z = ty.cast("Array | None", group.get("obs/z"))
    if z is None or not z.size:
        return True
    values = np.asarray(z[:])
    return bool(np.all(values == values[0]))


def _dataset_attrs(root: Group, table: str) -> dict[str, ty.Any]:
    attrs: dict[str, ty.Any] = root.attrs.asdict()
    datasets = attrs.get("msi_datasets")
    if datasets is None:
        return attrs
    return next((block for block in datasets.values() if table in block.get("elements", {}).get("tables", [])), {})


def _tic_shape(root: Group, table: str) -> tuple[int, ...] | None:
    tic = ty.cast("Group | None", root.get(f"images/{table}_tic"))
    if tic is None:
        return None
    attrs: dict[str, ty.Any] = tic.attrs.asdict()
    scales = attrs.get("ome", attrs).get("multiscales", [])
    if not scales:
        return None
    return _array(tic, scales[0]["datasets"][0]["path"]).shape


def _is_centroid_spectrum(table: Group) -> bool:
    representation = _scalar(table, f"{_MS_ANALYSIS}/spectrum_representation")
    if representation is not None:
        return bool(representation == "centroid")
    # Legacy Thyra also records inferred centroid data in essential_metadata.
    if _scalar(table, "uns/essential_metadata/spectrum_type") != "centroid spectrum":
        return False
    raw_params = _scalar(table, "uns/raw_metadata/cvParams")
    if not isinstance(raw_params, str):
        return False
    try:
        params = json.loads(raw_params)
    except json.JSONDecodeError:
        return False
    if not isinstance(params, list):
        return False
    accessions = [param.get("accession") for param in params if isinstance(param, dict)]
    return "MS:1000127" in accessions and "MS:1000128" not in accessions


@njit(cache=True)
def _row_slots(rows: np.ndarray, cursors: np.ndarray) -> np.ndarray:
    slots = np.empty(len(rows), dtype=np.int64)
    for i, row in enumerate(rows):
        slots[i] = cursors[row]
        cursors[row] += 1
    return slots


def _scratch_array(stack: ExitStack, path: Path, size: int, dtype: np.dtype) -> np.ndarray:
    nbytes = size * dtype.itemsize
    with path.open("w+b") as file:
        # Reserve disk space before mapping so a full scratch volume raises a Python I/O error.
        zeros = bytes(min(nbytes, 1024**2))
        for start in range(0, nbytes, len(zeros)):
            file.write(zeros[: nbytes - start])
        file.flush()
        mapping = stack.enter_context(mmap.mmap(file.fileno(), nbytes))
    return np.ndarray(size, dtype=dtype, buffer=mapping)


class ThyraReader(BaseReader):
    """Read one 2D MS1 table from a local Thyra SpatialData Zarr store.

    Pass ``table`` if the store contains multiple eligible tables. ``pixel_size`` overrides the X and Y pitch in
    micrometers. CSC spectrum reads use a temporary row index under ``scratch_dir`` or the system temp directory.
    Use the reader as a context manager to release that index promptly.
    """

    def __init__(
        self,
        path: PathLike,
        auto_profile: bool = True,
        *,
        table: str | None = None,
        pixel_size: tuple[float, float] | None = None,
        scratch_dir: PathLike | None = None,
    ) -> None:
        super().__init__(path, auto_profile=auto_profile)
        try:
            import zarr
        except ImportError as exc:
            raise ImportError(
                'Reading Thyra stores requires Zarr. Install "imzy[zarr]" on Python 3.11 or newer.'
            ) from exc

        root = zarr.open_group(self.path, mode="r")
        tables = ty.cast("Group | None", root.get("tables"))
        eligible: dict[str, tuple[Group, tuple[int, ...] | None]] = {}
        if tables is not None:
            for name, group in tables.groups():
                if _is_ms1_table(group):
                    shape = _tic_shape(root, name)
                    if shape is None or len(shape) in (2, 3):
                        eligible[name] = group, shape
        if not eligible:
            raise ValueError(f"{self.path}: No supported 2D MS1 Thyra tables found.")
        if table is None:
            if len(eligible) != 1:
                raise ValueError(
                    f"{self.path}: Select a Thyra table with table=. Available tables: {', '.join(sorted(eligible))}."
                )
            table = next(iter(eligible))
        if table not in eligible:
            raise ValueError(
                f"{self.path}: Unsupported Thyra table {table!r}. Available tables: {', '.join(sorted(eligible))}."
            )
        self.table = table
        self._table, tic_shape = eligible[table]
        self._scratch_dir = Path(scratch_dir) if scratch_dir is not None else None
        self._pixel_size_override = pixel_size

        attrs = _dataset_attrs(root, self.table)
        self._init_geometry(tic_shape, attrs)
        self._init_matrix()
        self._is_centroid = _is_centroid_spectrum(self._table)
        self._resources = ExitStack()
        finalize(self, self._resources.close)
        self._row_lock = Lock()
        self._row_index: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None

    def _init_geometry(self, tic_shape: tuple[int, ...] | None, attrs: dict[str, ty.Any]) -> None:
        x = np.asarray(_array(self._table, "obs/x")[:])
        y = np.asarray(_array(self._table, "obs/y")[:])
        if x.ndim != 1 or y.shape != x.shape or not len(x) or x.dtype.kind not in "iu" or y.dtype.kind not in "iu":
            raise ValueError(f"{self.path}: Thyra raster coordinates must be nonempty integer columns of equal length.")
        xy = np.column_stack((x.astype(np.int64, copy=False), y.astype(np.int64, copy=False)))
        if tic_shape is None:
            dimensions = attrs.get("msi_dataset_info", {}).get("dimensions_xyz")
            width, height = xy.max(axis=0) + 1 if dimensions is None else dimensions[:2]
            self._shape = int(height), int(width)
        else:
            self._shape = tic_shape[-2], tic_shape[-1]
        if (xy < 0).any() or (xy >= self._shape[::-1]).any() or len(np.unique(xy, axis=0)) != len(xy):
            raise ValueError(f"{self.path}: Thyra raster coordinates must be unique and within the image extent.")
        self._xyz_coordinates = np.column_stack((xy, np.zeros(len(xy), dtype=np.int64)))
        self._xyz_coordinates.setflags(write=False)
        pitch = tuple(_scalar(self._table, f"{_MS_ANALYSIS}/pixel_size_um/{axis}") for axis in ("x", "y"))
        self._pitch = tuple(
            value if value is not None else attrs.get(f"pixel_size_{axis}_um")
            for axis, value in zip(("x", "y"), pitch, strict=True)
        )
        if self._pixel_size_override is not None:
            if len(self._pixel_size_override) != 2 or not all(
                np.isfinite(value) and value > 0 for value in self._pixel_size_override
            ):
                raise ValueError("pixel_size must provide two positive finite values in micrometers.")
            self._pitch = tuple(self._pixel_size_override)

    def _init_matrix(self) -> None:
        self._mz = np.asarray(_array(self._table, "var/mz")[:], dtype=np.float64)
        if self._mz.ndim != 1 or not self._mz.size or not np.isfinite(self._mz).all() or np.any(np.diff(self._mz) <= 0):
            raise ValueError(f"{self.path}: Thyra m/z bins must be finite and strictly increasing.")
        self._mz.setflags(write=False)
        matrix = ty.cast("Group", self._table["X"])
        self._csc = matrix.attrs["encoding-type"] == "csc_matrix"
        self._data = _array(matrix, "data")
        self._indices = _array(matrix, "indices")
        self._indptr = np.asarray(_array(matrix, "indptr")[:])
        self._block_size = min(_BLOCK_SIZE, self._data.chunks[0], self._indices.chunks[0])
        major_size = len(self._mz) if self._csc else self.n_pixels
        attrs: dict[str, ty.Any] = matrix.attrs.asdict()
        if (
            tuple(attrs.get("shape", ())) != (self.n_pixels, len(self._mz))
            or self._data.ndim != 1
            or self._data.dtype.kind not in "fiu"
            or self._indices.shape != self._data.shape
            or self._indices.dtype.kind not in "iu"
            or self._indptr.shape != (major_size + 1,)
            or self._indptr.dtype.kind not in "iu"
            or self._indptr[0] != 0
            or self._indptr[-1] != self._data.size
            or np.any(self._indptr[1:] < self._indptr[:-1])
        ):
            raise ValueError(f"{self.path}: Invalid Thyra sparse intensity matrix.")

    def __enter__(self) -> ThyraReader:
        """Return the reader for use in a context manager."""
        return self

    def __exit__(self, *_: ty.Any) -> None:
        self.close()

    def close(self) -> None:
        """Release the temporary index, if one was built."""
        with self._row_lock:
            self._row_index = None
            self._resources.close()

    def _get_reader_kwargs(self) -> dict[str, ty.Any]:
        return {"table": self.table, "pixel_size": self._pixel_size_override, "scratch_dir": self._scratch_dir}

    @property
    def mz_min(self) -> float:
        """Lowest m/z on the stored axis."""
        return float(self._mz[0])

    @property
    def mz_max(self) -> float:
        """Highest m/z on the stored axis."""
        return float(self._mz[-1])

    @property
    def is_centroid(self) -> bool:
        """Whether Thyra explicitly reports a centroid spectrum representation."""
        return self._is_centroid

    @property
    def int_precision(self) -> str:
        """Return the imzML intensity precision for the stored values."""
        dtype = self._data.dtype
        if dtype.kind == "i":
            return "i" if dtype.itemsize <= 4 else "l"
        return "f" if dtype.kind == "f" and dtype.itemsize <= 4 else "d"

    @property
    def x_size(self) -> int:
        """Width of the stored raster, including unacquired pixels."""
        return self._shape[1]

    @property
    def y_size(self) -> int:
        """Height of the stored raster, including unacquired pixels."""
        return self._shape[0]

    @property
    def rois(self) -> list[int]:
        """The selected table is exposed as one region."""
        return [0]

    def _physical_size(self, axis: int) -> float:
        value = self._pitch[axis]
        if value is None or not np.isfinite(value) or value <= 0:
            raise ValueError(f"{self.path}: Thyra pixel pitch is unknown. Provide pixel_size=(x_um, y_um).")
        return float(value)

    @property
    def x_pixel_size(self) -> float:
        """X pixel pitch in micrometers."""
        return self._physical_size(0)

    @property
    def y_pixel_size(self) -> float:
        """Y pixel pitch in micrometers."""
        return self._physical_size(1)

    def _blocks(self, start: int, stop: int) -> ty.Iterator[tuple[int, int]]:
        while start < stop:
            end = min((start // self._block_size + 1) * self._block_size, stop)
            yield start, end
            start = end

    def _minor_indices(self, start: int, stop: int) -> np.ndarray:
        indices = np.asarray(self._indices[start:stop])
        size = self.n_pixels if self._csc else len(self._mz)
        if np.any(indices >= size) or np.any(indices < 0):
            raise ValueError(f"{self.path}: Thyra sparse matrix contains out-of-range indices.")
        return indices.astype(np.intp, copy=False)

    def _major_indices(self, start: int, stop: int) -> np.ndarray:
        return np.searchsorted(self._indptr[1:], np.arange(start, stop), side="right")

    def _entries(self) -> ty.Iterator[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        for start, stop in self._blocks(0, self._data.size):
            major = self._major_indices(start, stop)
            minor = self._minor_indices(start, stop)
            rows, columns = (minor, major) if self._csc else (major, minor)
            yield rows, columns, np.asarray(self._data[start:stop])

    def _build_row_index(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        pointers = np.zeros(self.n_pixels + 1, dtype=np.int64)
        if not self._data.size:
            return pointers, np.empty(0, dtype=np.intp), np.empty(0, dtype=self._data.dtype)
        for start, stop in self._blocks(0, self._data.size):
            np.add.at(pointers[1:], self._minor_indices(start, stop), 1)
        np.cumsum(pointers, out=pointers)
        cursors = pointers[:-1].copy()
        index_dtype = np.dtype(np.int32 if len(self._mz) - 1 <= np.iinfo(np.int32).max else np.int64)
        with ExitStack() as stack:
            directory = Path(stack.enter_context(TemporaryDirectory(prefix="imzy-thyra-", dir=self._scratch_dir)))
            bins = _scratch_array(stack, directory / "bins", self._data.size, index_dtype)
            values = _scratch_array(stack, directory / "intensities", self._data.size, self._data.dtype)
            for rows, columns, intensities in self._entries():
                slots = _row_slots(rows, cursors)
                bins[slots] = columns
                values[slots] = intensities
            self._resources.enter_context(stack.pop_all())
        return pointers, bins, values

    def _read_spectrum(self, index: int) -> tuple[np.ndarray, np.ndarray]:
        if not 0 <= index < self.n_pixels:
            raise IndexError(f"Pixel index {index} is out of bounds for {self.n_pixels} pixels.")
        if self._csc:
            with self._row_lock:
                if self._row_index is None:
                    self._row_index = self._build_row_index()
                pointers, bins, values = self._row_index
                start, stop = pointers[index : index + 2]
                columns = bins[start:stop].copy()
                intensities = values[start:stop].copy()
        else:
            start, stop = self._indptr[index : index + 2]
            columns = self._minor_indices(int(start), int(stop))
            intensities = np.asarray(self._data[int(start) : int(stop)])
        if self.is_centroid:
            occupied = intensities != 0
            return self._mz[columns[occupied]], intensities[occupied]
        spectrum = np.zeros(len(self._mz), dtype=intensities.dtype)
        spectrum[columns] = intensities
        return self._mz, spectrum

    def _read_spectra(self, indices: np.ndarray | None = None) -> ty.Iterator[tuple[np.ndarray, np.ndarray]]:
        for index in self.pixels if indices is None else indices:
            yield self._read_spectrum(int(index))

    def get_tic(self, silent: bool = False) -> np.ndarray:
        """Return total ion current in spectrum order."""
        if self._tic is None:
            tic = ty.cast("Array | None", self._table.get("obs/tic"))
            if tic is not None and tic.shape == (self.n_pixels,):
                self._tic = np.asarray(tic[:])
            else:
                totals = np.zeros(self.n_pixels, dtype=np.float64)
                for rows, _, values in self._entries():
                    np.add.at(totals, rows, values)
                self._tic = totals
        return self._tic

    def get_summed_spectrum(
        self, indices: ty.Iterable[int], scales: np.ndarray | None = None, silent: bool = False
    ) -> tuple[np.ndarray, np.ndarray]:
        """Sum the selected pixels on the stored m/z axis, with optional per-pixel weights."""
        pixels: np.ndarray = np.asarray(list(indices))
        if pixels.size == 0:
            raise ValueError("You must specify at least one index.")
        if pixels.ndim != 1 or pixels.dtype.kind not in "iu" or np.any(pixels < 0) or np.any(pixels >= self.n_pixels):
            raise IndexError(f"Pixel indices must be integers in the range [0, {self.n_pixels}).")
        pixels = pixels.astype(np.intp, copy=False)
        weights = np.zeros(self.n_pixels, dtype=np.float64)
        np.add.at(weights, pixels, 1 if scales is None else np.asarray(scales)[pixels])
        summed = np.zeros(len(self._mz), dtype=np.float64)
        for rows, columns, values in self._entries():
            row_weights = weights[rows]
            selected = row_weights != 0
            np.add.at(summed, columns[selected], values[selected] * row_weights[selected])
        if self.is_centroid:
            occupied = summed != 0
            return self._mz[occupied], summed[occupied]
        return self._mz, summed

    def _get_ions(
        self,
        mzs: ty.Iterable[float],
        tol: float | None = None,
        ppm: float | None = None,
        fill_value: float = np.nan,
        silent: bool = False,
    ) -> np.ndarray:
        lower, upper = get_mzs_for_tol(np.asarray(list(mzs)), tol, ppm)
        lo = np.searchsorted(self._mz, lower, side="left")
        hi = np.searchsorted(self._mz, upper, side="right")
        windows = list(zip(lo, hi, strict=True))
        result = np.zeros((self.n_pixels, len(windows)), dtype=np.float64)
        if not windows:
            return result
        if self._csc:
            ranges = [(int(self._indptr[first]), int(self._indptr[last])) for first, last in windows]
            total = sum(max(last - first, 0) for first, last in ranges)
            with tqdm(total=total, disable=silent, desc="Extracting ions", unit="entry") as progress:
                for index, (first, last) in enumerate(ranges):
                    for start, stop in self._blocks(first, last):
                        rows = self._minor_indices(start, stop)
                        np.add.at(result[:, index], rows, np.asarray(self._data[start:stop]))
                        progress.update(stop - start)
        else:
            with tqdm(total=self._data.size, disable=silent, desc="Extracting ions", unit="entry") as progress:
                for rows, columns, values in self._entries():
                    for index, (first, last) in enumerate(windows):
                        mask = (columns >= first) & (columns < last)
                        np.add.at(result[:, index], rows[mask], values[mask])
                    progress.update(len(values))
        return result

    def _get_ions_yield(
        self,
        mzs: ty.Iterable[float],
        tol: float | None = None,
        ppm: float | None = None,
        fill_value: float = np.nan,
        silent: bool = False,
    ) -> ty.Iterator[tuple[int | None, int | None, np.ndarray | None]]:
        yield None, None, self._get_ions(mzs, tol, ppm, fill_value, silent)

    def get_ion_image(
        self,
        mz: float,
        tol: float | None = None,
        ppm: float | None = None,
        fill_value: float = np.nan,
        silent: bool = False,
    ) -> np.ndarray:
        """Sum a mass window for each acquired pixel and place it on the raster."""
        return self.reshape(self._get_ions([mz], tol, ppm, fill_value, silent)[:, 0], fill_value=fill_value)

    def get_ion_images(
        self,
        mzs: ty.Iterable[float],
        tol: float | None = None,
        ppm: float | None = None,
        fill_value: float = np.nan,
        silent: bool = False,
    ) -> np.ndarray:
        """Extract mass windows and return one raster per target m/z."""
        return self.reshape_batch(self._get_ions(mzs, tol, ppm, fill_value, silent), fill_value=fill_value)


@hook_impl
def imzy_reader(path: PathLike, reader_kwargs: dict[str, ty.Any]) -> ThyraReader | None:
    """Recognize Thyra's table provenance before loading the optional Zarr backend."""
    tables = Path(path) / "tables"
    if tables.is_dir() and any(tables.glob(f"*/{_THYRA_VERSION}")):
        return ThyraReader(path, **reader_kwargs)
    return None
