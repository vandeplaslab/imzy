"""Reader for SCiLS Lab datasets (`.sbd` + `.slx`).

File format
-----------
A SCiLS dataset is a pair of files that share a stem:

- `.sbd` - HDF5 file with the spectral data, coordinates, regions, normalizations, optical images, etc.
- `.slx` - SQLite file with acquisition metadata (optional for reading ion images, see `_slx.py`).

Everything needed lives in the SBD file, mostly inside `SpectraGroup/`. The (sparse, centroided) peak data is stored
twice:

- **image-major** (per m/z bin; used for ion images): `imageSpotOffsets`, `imageIntensityOffsets`,
  `compressedImageSpots` and `imageIntensities`. The m/z axis is `SamplePositions/GlobalMassAxis/SamplePositions` and
  bin `j` corresponds to axis value `j`. Bin `j` owns bytes `imageSpotOffsets[j]:imageSpotOffsets[j+1]` of
  `compressedImageSpots` and floats `imageIntensityOffsets[j]:imageIntensityOffsets[j+1]` of `imageIntensities`
  (uncompressed).
- **spectrum-major** (per spot; used for spectra): `mzOffsets`, `intensityOffsets`, `compressedMz` and `intensities`.
  Spot `s` owns bytes `mzOffsets[s]:mzOffsets[s+1]` of `compressedMz` and floats
  `intensityOffsets[s]:intensityOffsets[s+1]` of `intensities`, ordered by ascending m/z.

Both `compressedImageSpots` and `compressedMz` consist of independent zlib streams (zstd since SCiLS Lab 14), one per
bin/spot. Once decompressed, a stream holds `n` unsigned integers (`n` = number of spots in the bin / peaks in the spot)
that are delta-encoded and stored as byte-planes (all least-significant bytes first, i.e. the array is transposed).
Decoding is: decompress -> reshape to `(width, n)` -> transpose -> view as `uint{8 * width}` -> `cumsum`. Reading zstd
streams requires Python 3.14+ or one of the `backports.zstd`, `pyzstd` or `zstandard` packages.

- Image-major: the element width is `len(data) // n` (1 - 8 bytes) and the result is the sorted spot indices. The
  intensities pair one-to-one with these spot indices.
- Spectrum-major: the width and the (fixed-point) origin are given by a 17-byte trailer that follows the zlib stream:
  `uint8 width`, `float64 scale` (500,000 in the data seen so far) and `float64 mz0` (the first m/z). The first delta
  is 0 and `mz = mz0 + cumsum(deltas) / scale`, i.e. the m/z values have a 2 micro-Da resolution - much finer than the
  global axis. The nearest global axis bin of each peak is the bin in which the image-major layout holds it (99.99 %).

Other relevant datasets: `Registrations/<i>/OriginalCoordinates` (2, n_spots) integer grid coordinates,
`Registrations/<i>/Rasters/<r>/PixelToWorld` (4, 4; pixel size in micrometers), `MeasurementRasterIndices` (raster index
of each spot) and `SpectraGroup/Normalizations/<id>/{Values,TargetValue}` where `Values = TIC / TargetValue`.

Regions are stored as a tree of HDF5 groups (`type` attribute `Region`) inside `Regions/`. The `Regions` group itself is
the root region and holds every spot; its children are the regions of each imported dataset, whose children are the
regions drawn by the user (which can be nested further). Each region has `name` and `Color` (hex) attributes, a
`SpotList` dataset with the sorted (global) indices of its spots and the outline in `PolygonPoints`/`PolygonOffsets`.
`PolygonPoints` is a flat array of `x, y` world coordinates (micrometers) and `PolygonOffsets` holds the index (into
that flat array) at which each polygon starts; a region that spans two rasters has (at least) one polygon in each.
Inverting `PixelToWorld` of a raster maps world coordinates to the zero-based pixel grid of that raster.

Note
----
The ion images reflect the processed peak list that SCiLS stored on its global m/z axis (quantized to the axis spacing,
roughly 1.5 - 10 mDa), not the raw vendor data.

SCiLS Lab (or HDFView) sometimes leave the HDF5 "open for write" flag set in the SBD file, which makes a plain read-only
open fail. The file is then re-opened in SWMR read mode, which never modifies the file.
"""

from __future__ import annotations

import importlib
import struct
import typing as ty
import warnings
import zlib
from contextlib import contextmanager
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np
from ims_utils.spectrum import get_mzs_for_tol
from koyo.typing import PathLike
from tqdm import tqdm

from imzy._readers._base import BaseReader
from imzy._readers.scils._slx import is_sqlite, read_slx_metadata
from imzy.hookspec import hook_impl

HDF5_MAGIC = b"\x89HDF\r\n\x1a\n"
SBD_SUFFIX = ".sbd"
SLX_SUFFIX = ".slx"
_NORMALIZATION_ALIASES = {
    "tic": "total ion count",
    "total ion count": "total ion count",
    "rms": "root mean square",
    "root mean square": "root mean square",
}
_SHORT_NORMALIZATION_NAMES = {"total ion count": "TIC", "root mean square": "RMS"}
_MZ_TRAILER = struct.Struct("<Bdd")  # element width, scale, first m/z
_SPECTRA_CHUNK = 256  # number of spectra that are read from the file at once
_ZSTD_MAGIC = b"\x28\xb5\x2f\xfd"
_ZSTD_MODULES = ("compression.zstd", "backports.zstd", "pyzstd", "zstandard")  # in order of preference


def _find_sibling(path: Path, suffix: str) -> Path | None:
    """Find file with the same stem and a different suffix (case-insensitive)."""
    for candidate in (path.with_suffix(suffix), path.with_suffix(suffix.upper())):
        if candidate.is_file():
            return candidate
    for candidate in path.parent.glob(f"{path.stem}.*"):
        if candidate.suffix.lower() == suffix and candidate.is_file():
            return candidate
    return None


def resolve_scils_paths(path: PathLike) -> tuple[Path | None, Path | None]:
    """Return `(sbd_path, slx_path)` for either of the two files. Missing files are returned as `None`."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == SBD_SUFFIX:
        return (path if path.is_file() else None), _find_sibling(path, SLX_SUFFIX)
    if suffix == SLX_SUFFIX:
        return _find_sibling(path, SBD_SUFFIX), (path if path.is_file() else None)
    return None, None


def is_scils(path: PathLike) -> bool:
    """Check whether the path points to a SCiLS `.sbd` (HDF5) or `.slx` (SQLite) file with an existing SBD file."""
    sbd_path, slx_path = resolve_scils_paths(path)
    if sbd_path is None:
        return False
    if Path(path).suffix.lower() == SLX_SUFFIX and not (slx_path and is_sqlite(slx_path)):
        return False
    try:
        with open(sbd_path, "rb") as f:
            return f.read(len(HDF5_MAGIC)) == HDF5_MAGIC
    except OSError:
        return False


@cache
def _get_zstd_decompressor_factory() -> ty.Callable[[], ty.Any]:
    """Return a callable that creates a zstd decompressor (with `decompress`, `eof` and `unused_data`)."""
    for name in _ZSTD_MODULES:
        try:
            module = importlib.import_module(name)
        except ImportError:
            continue
        if name == "zstandard":
            return lambda: module.ZstdDecompressor().decompressobj()
        return module.ZstdDecompressor  # type: ignore[no-any-return]
    raise ImportError(
        "This SCiLS Lab file uses zstd compression (SCiLS Lab 14 and newer). Reading it requires Python 3.14+ or"
        " one of the 'backports.zstd', 'pyzstd' or 'zstandard' packages."
    )


def _decompress(raw: bytes) -> tuple[bytes, bytes]:
    """Decompress a zlib or zstd stream and return the data and the bytes that follow the stream."""
    decompressor = _get_zstd_decompressor_factory()() if raw[:4] == _ZSTD_MAGIC else zlib.decompressobj()
    data = decompressor.decompress(raw)
    if not decompressor.eof:
        raise ValueError(f"Incomplete compressed SCiLS block ({len(raw)} bytes).")
    return data, decompressor.unused_data


def decode_spot_indices(raw: bytes, n: int) -> np.ndarray:
    """Decode the spot indices of a single m/z bin.

    Parameters
    ----------
    raw : bytes
        Compressed (zlib) bytes of the bin, taken from `SpectraGroup/compressedImageSpots`.
    n : int
        Number of spots in the bin (`imageIntensityOffsets[j + 1] - imageIntensityOffsets[j]`).
    """
    data, _ = _decompress(raw)
    width, remainder = divmod(len(data), n)
    if remainder or not 1 <= width <= 8:
        raise ValueError(f"Unexpected size of decompressed SCiLS spot block ({len(data)} bytes for {n} spots).")
    return _undo_delta(data, n, width)


def decode_mz(raw: bytes, n: int) -> np.ndarray:
    """Decode the m/z values of a single spectrum.

    Parameters
    ----------
    raw : bytes
        Compressed bytes of the spectrum, taken from `SpectraGroup/compressedMz`: a zlib (or zstd) stream followed by a
        17-byte trailer (element width, scale, first m/z).
    n : int
        Number of peaks in the spectrum (`intensityOffsets[s + 1] - intensityOffsets[s]`).
    """
    if n == 0:
        return np.empty(0, dtype=np.float64)
    data, trailer = _decompress(raw)
    if len(trailer) != _MZ_TRAILER.size:
        raise ValueError(f"Unexpected size of the SCiLS m/z trailer ({len(trailer)} bytes).")
    width, scale, mz0 = _MZ_TRAILER.unpack(trailer)
    if not 1 <= width <= 8 or len(data) != width * n or scale <= 0:
        raise ValueError(f"Unexpected SCiLS m/z block (width={width}, scale={scale}, {len(data)} bytes for {n} peaks).")
    return mz0 + _undo_delta(data, n, width) / scale


def _undo_delta(data: bytes, n: int, width: int) -> np.ndarray:
    """Un-shuffle byte-planes of `n` unsigned integers of `width` bytes and undo delta-encoding."""
    planes = np.frombuffer(data, dtype=np.uint8).reshape(width, n)
    if width in (1, 2, 4, 8):
        deltas = np.ascontiguousarray(planes.T).view(f"<u{width}").reshape(n)
    else:  # e.g. 3 bytes: pad each element to 8 bytes
        padded = np.zeros((n, 8), dtype=np.uint8)
        padded[:, :width] = planes.T
        deltas = padded.view("<u8").reshape(n)
    return np.cumsum(deltas, dtype=np.int64)


def _attr(attrs: ty.Mapping[str, ty.Any], key: str, default: ty.Any = None) -> ty.Any:
    """Read scalar attribute (SCiLS stores them as 1-element byte-string arrays)."""
    value = attrs.get(key)
    if value is None:
        return default
    value = np.asarray(value).ravel()
    if not value.size:
        return default
    item = value[0]
    return item.decode("utf-8", errors="replace") if isinstance(item, bytes) else item


@dataclass(frozen=True)
class SCiLSRegion:
    """Region (a selection of spots) defined in SCiLS Lab.

    Attributes
    ----------
    id : str
        Identifier (UUID) of the region, unique within the file.
    name : str
        Name of the region, as shown in SCiLS Lab.
    parent_id : str, optional
        Identifier of the parent region, `None` for top-level regions (the regions of each imported dataset).
    path : tuple of str
        Names of the regions from the top-level region down to (and including) this region.
    color : str
        Color of the region as a hex string, e.g. `#993333`.
    n_spots : int
        Number of spots in the region, across all rasters.
    is_dataset : bool
        Whether SCiLS Lab created the region for an imported dataset (it carries `Source/*` metadata). Projects that
        combine other SCiLS Lab projects nest the dataset regions of each project below the region of that project.
    """

    id: str
    name: str
    parent_id: str | None
    path: tuple[str, ...]
    color: str
    n_spots: int
    is_dataset: bool = False

    @property
    def depth(self) -> int:
        """Depth of the region in the tree, 1 for the top-level regions."""
        return len(self.path)


class SCiLSReader(BaseReader):
    """Reader for SCiLS Lab `.sbd`/`.slx` datasets.

    Ion images are extracted from the image-major layout of the SBD file, so the cost of an ion image scales with the
    number of m/z bins inside the window rather than with the size of the dataset.

    Parameters
    ----------
    path : PathLike
        Path to the `.sbd` or `.slx` file. The sibling file is found automatically; the SLX file is optional.
    auto_profile : bool
        Unused, kept for API compatibility with other readers.
    roi : int, optional
        Raster (measurement region) index to restrict the reader to. By default, all spots are used. Datasets that
        contain multiple rasters can have overlapping coordinates, in which case selecting each raster is advised.
    """

    def __init__(self, path: PathLike, auto_profile: bool = True, roi: int | None = None):
        sbd_path, slx_path = resolve_scils_paths(path)
        if sbd_path is None:
            raise FileNotFoundError(f"Could not find the SCiLS .sbd file for '{path}'.")
        super().__init__(sbd_path, auto_profile=auto_profile)
        self.slx_path = slx_path
        self.roi = None if roi in (None, "None") else int(roi)  # type: ignore[call-overload]
        self._regions: dict[str, tuple[SCiLSRegion, str]] | None = None
        self._init()

    # ------------------------------------------------------------------------------------------------------------
    # initialization
    # ------------------------------------------------------------------------------------------------------------
    @contextmanager
    def _open(self) -> ty.Iterator[ty.Any]:
        """Open the SBD file for reading, also when SCiLS/HDFView left the "open for write" flag set."""
        import h5py

        error: OSError | None = None
        for kwargs in ({}, {"swmr": True}, {"swmr": True, "locking": False}):
            try:
                f = h5py.File(self.path, "r", **kwargs)
            except OSError as exc:
                error = error or exc
                continue
            try:
                yield f
            finally:
                f.close()
            return
        raise error  # type: ignore[misc]

    def _init(self) -> None:
        with self._open() as f:
            if "SpectraGroup" not in f:
                raise ValueError(f"'{self.path}' does not look like a SCiLS .sbd file (missing 'SpectraGroup').")
            attrs = f.attrs
            self.spectra_type = str(_attr(attrs, "SpectraType", ""))
            if self.spectra_type and self.spectra_type != "Peaks":
                warnings.warn(
                    f"SCiLS spectra type '{self.spectra_type}' has not been tested - only 'Peaks' is supported.",
                    stacklevel=3,
                )
            self.sbd_attributes: dict[str, ty.Any] = {key: _attr(attrs, key) for key in attrs}
            self._init_index(f)
            coordinates = self._init_geometry(f)
            self._init_normalizations(f)
            self._source_attributes = self._read_source_attributes(f)

        x, y = coordinates[0, self._spots], coordinates[1, self._spots]
        self.x_min_raw, self.x_max_raw = int(x.min()), int(x.max())
        self.y_min_raw, self.y_max_raw = int(y.min()), int(y.max())
        self._xyz_coordinates = np.column_stack((x - self.x_min_raw, y - self.y_min_raw, np.zeros_like(x)))

        self.slx_metadata: dict[str, ty.Any] = read_slx_metadata(self.slx_path) if self.slx_path else {}

    def _init_index(self, f: ty.Any) -> None:
        """Load the m/z axis and the image-major index (small arrays; the peak data itself is read on demand)."""
        positions = f["SamplePositions"]
        axis_key = "GlobalMassAxis" if "GlobalMassAxis" in positions else next(iter(positions))
        self._mz_axis = positions[axis_key]["SamplePositions"][:].astype(np.float64)
        spectra = f["SpectraGroup"]
        self._spot_offsets = self._extend_offsets(
            spectra["imageSpotOffsets"][:], spectra["compressedImageSpots"].shape[0]
        )
        self._intensity_offsets = self._extend_offsets(
            spectra["imageIntensityOffsets"][:], spectra["imageIntensities"].shape[0]
        )
        # spectrum-major index (per spot); only needed for spectra and TIC
        self._has_spectra = all(
            key in spectra for key in ("mzOffsets", "compressedMz", "intensityOffsets", "intensities")
        )
        if self._has_spectra:
            self._mz_offsets = self._extend_offsets(spectra["mzOffsets"][:], spectra["compressedMz"].shape[0])
            self._peak_offsets = self._extend_offsets(spectra["intensityOffsets"][:], spectra["intensities"].shape[0])

    def _init_geometry(self, f: ty.Any) -> np.ndarray:
        """Load rasters, pixel size and return the raw integer coordinates of all spots, shape (2, n_spots)."""
        registrations = f["Registrations"]
        registration = registrations["0" if "0" in registrations else min(registrations.keys())]
        coordinates = registration["OriginalCoordinates"][:].astype(np.int64)
        n_spots = coordinates.shape[1]
        self.n_spots_all = n_spots
        if "MeasurementRasterIndices" in f:
            self._raster_indices = f["MeasurementRasterIndices"][:].ravel().astype(int)
        else:
            self._raster_indices = np.zeros(n_spots, dtype=int)
        self._rois = np.unique(self._raster_indices).tolist()
        if self.roi is None:
            self._spots = np.arange(n_spots)
        elif self.roi in self._rois:
            self._spots = np.flatnonzero(self._raster_indices == self.roi)
        else:
            raise ValueError(f"ROI {self.roi} was not found. Available ROIs: {self._rois}")

        # pixel size is stored in the pixel -> world (micrometers) matrix of the raster
        self._pixel_size = self._pixel_size_y = 1.0
        self._pixel_to_world: np.ndarray | None = None  # only set when the pixels of the reader form a single raster
        rasters = registration.get("Rasters", {})
        raster_key = str(self._rois[0] if self.roi is None else self.roi)
        single_raster = raster_key in rasters and (self.roi is not None or len(self._rois) == 1)
        if raster_key not in rasters and len(rasters):
            raster_key = min(rasters.keys())
        if raster_key in rasters and "PixelToWorld" in rasters[raster_key]:
            matrix = rasters[raster_key]["PixelToWorld"][:]
            self._pixel_size, self._pixel_size_y = float(abs(matrix[0, 0])), float(abs(matrix[1, 1]))
            if single_raster:
                self._pixel_to_world = np.asarray(matrix, dtype=np.float64)
        return coordinates

    def _init_normalizations(self, f: ty.Any) -> None:
        """Load the normalizations (`Values` are divisors, such that `TIC / Values == TargetValue`)."""
        self._normalizations: dict[str, tuple[np.ndarray, float]] = {}
        group = f["SpectraGroup"].get("Normalizations", {})
        for key in group:
            norm = group[key]
            if "Values" not in norm:
                continue
            name = str(_attr(norm.attrs, "name", key))
            target = float(norm["TargetValue"][0]) if "TargetValue" in norm else 1.0
            self._normalizations[name] = (norm["Values"][:].astype(np.float64), target)

    @staticmethod
    def _extend_offsets(offsets: np.ndarray, total: int) -> np.ndarray:
        """Offsets are bin *starts*; append the total length so that every bin has an end."""
        return np.append(offsets.astype(np.int64), np.int64(total))

    @staticmethod
    def _read_source_attributes(f: ty.Any) -> dict[str, ty.Any]:
        """Read `Source/...` attributes that SCiLS stores on the top-level region."""
        regions = f.get("Regions", {})
        for key in regions:
            group = regions[key]
            if hasattr(group, "attrs") and any(str(k).startswith("Source/") for k in group.attrs):
                return {str(k): _attr(group.attrs, k) for k in group.attrs}
        return {}

    # ------------------------------------------------------------------------------------------------------------
    # properties
    # ------------------------------------------------------------------------------------------------------------
    @property
    def mz_min(self) -> float:
        """Minimum m/z value of the global mass axis."""
        return float(self._mz_axis[0])

    @property
    def mz_max(self) -> float:
        """Maximum m/z value of the global mass axis."""
        return float(self._mz_axis[-1])

    @property
    def mz_axis(self) -> np.ndarray:
        """Global mass axis on which SCiLS stores the peaks."""
        return self._mz_axis

    @property
    def is_centroid(self) -> bool:
        """SCiLS stores peak lists, which are centroided."""
        return True

    @property
    def rois(self) -> list[int]:
        """List of rasters (measurement regions)."""
        return list(self._rois)

    def get_n_pixels_for_roi(self, roi: int) -> int:
        """Return the number of pixels in the raster."""
        return int(np.count_nonzero(self._raster_indices == roi))

    def get_pixels_for_roi(self, roi: int) -> np.ndarray:
        """Return indices of the pixels that belong to the raster."""
        if self.roi is not None:
            return self.pixels if roi == self.roi else np.asarray([], dtype=int)
        return np.flatnonzero(self._raster_indices == roi)

    def _get_reader_kwargs(self) -> dict[str, ty.Any]:
        return {} if self.roi is None else {"roi": self.roi}

    @property
    def x_pixel_size(self) -> float:
        """X pixel size in micrometers."""
        return self._pixel_size

    @property
    def y_pixel_size(self) -> float:
        """Y pixel size in micrometers."""
        return self._pixel_size_y

    @property
    def metadata(self) -> dict[str, ty.Any]:
        """Metadata from the SBD attributes and (if available) SLX file."""
        return {"sbd": self.sbd_attributes, "source": self._source_attributes, "slx": self.slx_metadata}

    @property
    def polarity(self) -> str | None:
        """Ion polarity ('positive'/'negative') if known."""
        for source in self.slx_metadata.get("data_sources", []):
            if source.get("polarity"):
                return str(source["polarity"])
        polarity = self._source_attributes.get("Source/Polarity")
        return str(polarity) if polarity else None

    # ------------------------------------------------------------------------------------------------------------
    # regions
    # ------------------------------------------------------------------------------------------------------------
    def _read_regions(self) -> dict[str, tuple[SCiLSRegion, str]]:
        """Walk the region tree and return `{id: (region, HDF5 path)}`; the root region (all spots) is excluded."""
        regions: dict[str, tuple[SCiLSRegion, str]] = {}

        def _walk(group: ty.Any, parent_id: str | None, parent_path: tuple[str, ...]) -> None:
            for key in group:
                child = group[key]
                if not hasattr(child, "attrs") or _attr(child.attrs, "type") != "Region":
                    continue
                name = str(_attr(child.attrs, "name", key))
                path = (*parent_path, name)
                n_spots = int(child["SpotList"].shape[0]) if "SpotList" in child else 0
                is_dataset = any(str(attr).startswith("Source/") for attr in child.attrs)
                region = SCiLSRegion(
                    key, name, parent_id, path, str(_attr(child.attrs, "Color", "")), n_spots, is_dataset
                )
                regions[key] = (region, child.name)
                _walk(child, key, path)

        with self._open() as f:
            if "Regions" in f:
                _walk(f["Regions"], None, ())
        return regions

    @property
    def regions(self) -> list[SCiLSRegion]:
        """Regions defined in SCiLS Lab, parents before their children. The root region (all spots) is excluded."""
        if self._regions is None:
            self._regions = self._read_regions()
        return [region for region, _ in self._regions.values()]

    def get_region_mask(self, region: SCiLSRegion | str) -> np.ndarray:
        """Return a boolean array that marks the pixels of the reader that belong to the region.

        Parameters
        ----------
        region : SCiLSRegion or str
            Region or its identifier, see `regions`.

        Returns
        -------
        np.ndarray
            Boolean array with one value per pixel, in the same order as the pixels of the reader (i.e. restricted to
            the selected raster, if any).
        """
        with self._open() as f:
            group = f[self._get_region_h5_path(region)]
            spots = group["SpotList"][:].astype(np.int64) if "SpotList" in group else np.empty(0, dtype=np.int64)
        return np.isin(self._spots, spots)

    def get_region_polygons(self, region: SCiLSRegion | str, mask: np.ndarray | None = None) -> list[np.ndarray]:
        """Return the outline of a region as polygons in the pixel grid of the reader.

        The outline is converted from world coordinates (micrometers) with the pixel -> world matrix of the raster, so
        pixel centers are at integer coordinates. Only the polygons whose center lies within the extent of the pixels of
        the region are returned, e.g. regions that span multiple rasters have a polygon in each raster. Holes are not
        distinguished from other polygons.

        Parameters
        ----------
        region : SCiLSRegion or str
            Region or its identifier, see `regions`.
        mask : np.ndarray, optional
            Mask of the region, as returned by `get_region_mask`; read from the file when not given.

        Returns
        -------
        list of np.ndarray
            Polygons of shape (n_vertices, 2) with the `(x, y)` coordinates of their vertices. The polygons are not
            closed (the first vertex is not repeated). Empty when the region has no pixels or no outline.

        Raises
        ------
        ValueError
            When the reader covers multiple rasters (select one with `roi`), the raster has no pixel -> world matrix or
            the mask does not match the pixels of the reader.
        """
        if self._pixel_to_world is None:
            raise ValueError("Region outlines require a single raster - select one with the `roi` parameter.")
        h5_path = self._get_region_h5_path(region)
        mask = self.get_region_mask(region) if mask is None else np.asarray(mask, dtype=bool)
        if mask.shape != (self.n_pixels,):
            raise ValueError(f"The mask has shape {mask.shape} but the reader has {self.n_pixels:,} pixels.")
        if not mask.any():
            return []
        with self._open() as f:
            group = f[h5_path]
            if "PolygonPoints" not in group:
                return []
            points = group["PolygonPoints"][:].astype(np.float64).reshape(-1, 2)
            # offsets index the flat array of coordinates, i.e. 2 values per vertex
            offsets = (
                group["PolygonOffsets"][:].astype(np.int64) // 2 if "PolygonOffsets" in group else np.zeros(1, int)
            )
        world = np.column_stack((points, np.zeros(len(points)), np.ones(len(points))))
        pixels = (world @ np.linalg.inv(self._pixel_to_world).T)[:, :2]

        # keep the polygons whose center lies within the extent of the pixels of the region; polygons of other rasters
        # map outside of it, even when the rasters are next to each other
        xy = self._xyz_coordinates[mask, :2]
        lo, hi = xy.min(axis=0) - 0.5, xy.max(axis=0) + 0.5
        polygons = []
        for start, end in zip(offsets, [*offsets[1:], len(pixels)], strict=True):
            polygon = pixels[int(start) : int(end)]
            center = (polygon.min(axis=0) + polygon.max(axis=0)) / 2 if len(polygon) else lo - 1
            if len(polygon) >= 3 and np.all(center >= lo) and np.all(center <= hi):
                polygons.append(polygon)
        return polygons

    def _get_region_h5_path(self, region: SCiLSRegion | str) -> str:
        """Return the path of the HDF5 group of a region."""
        region_id = region.id if isinstance(region, SCiLSRegion) else str(region)
        if self._regions is None:
            self._regions = self._read_regions()
        if region_id not in self._regions:
            raise KeyError(f"Region '{region_id}' was not found.")
        return self._regions[region_id][1]

    # ------------------------------------------------------------------------------------------------------------
    # normalizations
    # ------------------------------------------------------------------------------------------------------------
    @property
    def normalization_names(self) -> list[str]:
        """Names of the normalizations stored in the file, e.g. 'Total Ion Count'."""
        return list(self._normalizations)

    def _resolve_normalization(self, name: str) -> str:
        lookup = {key.lower(): key for key in self._normalizations}
        key = _NORMALIZATION_ALIASES.get(name.lower(), name.lower())
        if key not in lookup:
            raise ValueError(f"Normalization '{name}' not found. Available normalizations: {self.normalization_names}")
        return lookup[key]

    def get_normalization_factors(self, name: str) -> np.ndarray:
        """Return SCiLS' per-pixel normalization divisors (`Values`).

        An image normalized the SCiLS way is `image / factors`, which makes the per-pixel TIC (or RMS) equal to the
        normalization's target value.
        """
        values, _ = self._normalizations[self._resolve_normalization(name)]
        return values[self._spots]

    def get_normalizations(self, silent: bool = False) -> dict[str, np.ndarray]:
        """Get normalizations stored in the file as imzy-style multipliers.

        Keys are 'TIC' and 'RMS' where available (other normalizations keep their SCiLS name). Like in other imzy
        readers, the multiplier is `1 / (value / median(value))`.
        """
        data = {}
        for name, (values, _) in self._normalizations.items():
            values = values[self._spots]
            positive = values > 0
            median = np.median(values[positive]) if positive.any() else 1.0
            multiplier = np.ones(len(values), dtype=np.float32)
            multiplier[positive] = median / values[positive]
            data[_SHORT_NORMALIZATION_NAMES.get(name.lower(), name)] = multiplier
        return data

    # ------------------------------------------------------------------------------------------------------------
    # spectra
    # ------------------------------------------------------------------------------------------------------------
    def _read_chunk(self, f: ty.Any, spots: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
        """Read and decode the spectra of `spots` (indices of spots in the file); the order is kept."""
        if not self._has_spectra:
            raise ValueError("This SCiLS file does not contain per-spot spectra (SpectraGroup/compressedMz, ...).")
        spectra = f["SpectraGroup"]
        mz_offsets, peak_offsets = self._mz_offsets, self._peak_offsets
        lo, hi = int(spots.min()), int(spots.max())
        if hi - lo + 1 <= 4 * len(spots):  # (mostly) contiguous -> a single read for the whole range
            mz_start, peak_start = mz_offsets[lo], peak_offsets[lo]
            compressed = spectra["compressedMz"][mz_start : mz_offsets[hi + 1]].tobytes()
            intensities = spectra["intensities"][peak_start : peak_offsets[hi + 1]]
            blocks = [
                (
                    compressed[mz_offsets[s] - mz_start : mz_offsets[s + 1] - mz_start],
                    intensities[peak_offsets[s] - peak_start : peak_offsets[s + 1] - peak_start],
                )
                for s in spots
            ]
        else:
            blocks = [
                (
                    spectra["compressedMz"][mz_offsets[s] : mz_offsets[s + 1]].tobytes(),
                    spectra["intensities"][peak_offsets[s] : peak_offsets[s + 1]],
                )
                for s in spots
            ]
        return [(decode_mz(raw, len(y)), np.asarray(y, dtype=np.float32)) for raw, y in blocks]

    def _read_spectrum(self, index: int) -> tuple[np.ndarray, np.ndarray]:
        """Return `(m/z, intensities)` of a pixel."""
        if not 0 <= index < self.n_pixels:
            raise IndexError(f"Pixel index {index} is out of bounds for {self.n_pixels} pixels.")
        with self._open() as f:
            return self._read_chunk(f, self._spots[[index]])[0]

    def _read_spectra(self, indices: np.ndarray | None = None) -> ty.Iterator[tuple[np.ndarray, np.ndarray]]:
        indices = self.pixels if indices is None else np.asarray(indices, dtype=np.int64)
        if len(indices) and (indices.min() < 0 or indices.max() >= self.n_pixels):
            raise IndexError(f"Pixel indices must be in the range [0, {self.n_pixels}).")
        spots = self._spots[indices]
        with self._open() as f:
            for start in range(0, len(spots), _SPECTRA_CHUNK):
                yield from self._read_chunk(f, spots[start : start + _SPECTRA_CHUNK])

    def nearest_mz_bins(self, mz: np.ndarray) -> np.ndarray:
        """Return indices of the global mass axis bins that are the closest to the specified m/z values."""
        axis = self._mz_axis
        right = np.clip(np.searchsorted(axis, mz), 1, len(axis) - 1)
        return np.where(np.abs(axis[right - 1] - mz) <= np.abs(axis[right] - mz), right - 1, right)

    def get_summed_spectrum(
        self, indices: ty.Iterable[int], scales: np.ndarray | None = None, silent: bool = False
    ) -> tuple[np.ndarray, np.ndarray]:
        """Sum pixel data to produce summed mass spectrum.

        Peaks are summed on the global mass axis of the file (each peak is assigned to the nearest bin), which is the
        axis SCiLS uses for its own summed/mean spectra.

        Parameters
        ----------
        indices : iterable of int
            Pixel indices.
        scales : np.ndarray, optional
            Multiplier for each pixel (indexed by pixel index, i.e. of length `n_pixels`), e.g. from
            `get_normalizations`.
        silent : bool
            Disable the progress bar.

        Returns
        -------
        mz : np.ndarray
            Global mass axis.
        intensities : np.ndarray
            Summed intensities for each point of the axis.
        """
        indices = np.asarray(list(indices), dtype=np.int64)
        if indices.size == 0:
            raise ValueError("You must specify at least one index.")
        if np.any(indices >= self.n_pixels) or np.any(indices < 0):
            raise ValueError("You cannot specify indices that are greater than the total number of pixels.")
        scales = np.ones(self.n_pixels, dtype=np.float32) if scales is None else np.asarray(scales)
        summed = np.zeros(len(self._mz_axis), dtype=np.float64)
        with tqdm(total=len(indices), disable=silent, desc="Summing spectra...") as progress:
            for start in range(0, len(indices), _SPECTRA_CHUNK):
                chunk = indices[start : start + _SPECTRA_CHUNK]
                bins, weights = [], []
                for index, (mz, y) in zip(chunk, self._read_spectra(chunk), strict=True):
                    bins.append(self.nearest_mz_bins(mz))
                    weights.append(y * scales[index])
                summed += np.bincount(
                    np.concatenate(bins), weights=np.concatenate(weights), minlength=len(self._mz_axis)
                )
                progress.update(len(chunk))
        return self._mz_axis.copy(), summed

    # ------------------------------------------------------------------------------------------------------------
    # TIC
    # ------------------------------------------------------------------------------------------------------------
    def get_tic(self, silent: bool = False) -> np.ndarray:
        """Return TIC per pixel.

        When SCiLS stored a 'Total Ion Count' normalization, the TIC is derived from it (`Values * TargetValue`), which
        avoids reading all intensities; otherwise intensities are summed per spot.
        """
        if self._tic is None:
            for name, (values, target) in self._normalizations.items():
                if name.lower() == "total ion count":
                    tic = values * target
                    break
            else:
                if not self._has_spectra:
                    raise ValueError("The TIC cannot be determined: the file has no TIC normalization or spectra.")
                with self._open() as f:
                    intensities = f["SpectraGroup/intensities"][:].astype(np.float64)
                offsets = self._peak_offsets[:-1]
                tic = np.zeros(len(offsets))
                nonempty = self._peak_offsets[1:] > offsets
                tic[nonempty] = np.add.reduceat(intensities, offsets[nonempty])
            self._tic = tic[self._spots].astype(np.float32)
        return self._tic

    # ------------------------------------------------------------------------------------------------------------
    # ion images
    # ------------------------------------------------------------------------------------------------------------
    def _window_values(self, f: ty.Any, mz_min: float, mz_max: float) -> np.ndarray:
        """Sum intensities of all bins with `mz_min <= m/z <= mz_max` for each spot of the file."""
        n_spots = self.n_spots_all
        start = int(np.searchsorted(self._mz_axis, mz_min, side="left"))
        end = int(np.searchsorted(self._mz_axis, mz_max, side="right"))
        if end <= start:
            return np.zeros(n_spots)
        spot_offsets, intensity_offsets = self._spot_offsets, self._intensity_offsets
        if intensity_offsets[end] == intensity_offsets[start]:
            return np.zeros(n_spots)

        spectra = f["SpectraGroup"]
        spot_start = spot_offsets[start]
        compressed = spectra["compressedImageSpots"][spot_start : spot_offsets[end]].tobytes()
        intensities = spectra["imageIntensities"][intensity_offsets[start] : intensity_offsets[end]]

        blocks = []
        for j in range(start, end):
            n = int(intensity_offsets[j + 1] - intensity_offsets[j])
            if n:
                blocks.append(
                    decode_spot_indices(compressed[spot_offsets[j] - spot_start : spot_offsets[j + 1] - spot_start], n)
                )
        spots = np.concatenate(blocks)
        return np.bincount(spots, weights=intensities, minlength=n_spots)[:n_spots]

    def _windows_to_pixels(
        self,
        mzs_min: np.ndarray,
        mzs_max: np.ndarray,
        normalization: str | None = None,
    ) -> np.ndarray:
        """Return array of shape (n_pixels, n_windows)."""
        factors = None
        if normalization is not None:
            factors = self.get_normalization_factors(normalization)
            factors = np.where(factors > 0, factors, np.inf)  # pixels without signal stay at 0
        res = np.zeros((self.n_pixels, len(mzs_min)), dtype=np.float32)
        with self._open() as f:
            for i in range(len(mzs_min)):
                values = self._window_values(f, float(mzs_min[i]), float(mzs_max[i]))[self._spots]
                res[:, i] = values if factors is None else values / factors
        return res

    def get_ion_image_range(self, mz_min: float, mz_max: float, normalization: str | None = None) -> np.ndarray:
        """Return ion image for the explicit window `mz_min <= m/z <= mz_max`.

        Parameters
        ----------
        mz_min, mz_max : float
            Boundaries of the m/z window (inclusive).
        normalization : str, optional
            Name of one of the stored normalizations (e.g. 'TIC', 'RMS'); see `normalization_names`.
        """
        if mz_max < mz_min:
            raise ValueError("`mz_max` must not be smaller than `mz_min`.")
        res = self._windows_to_pixels(np.asarray([mz_min]), np.asarray([mz_max]), normalization)
        return self.reshape(res[:, 0])

    def get_ion_image(
        self,
        mz: float,
        tol: float | None = None,
        ppm: float | None = None,
        fill_value: float = np.nan,
        silent: bool = False,
        normalization: str | None = None,
    ) -> np.ndarray:
        """Return ion image for specified m/z with tolerance or ppm.

        `fill_value` is only accepted for API compatibility; every pixel has a value.
        """
        mzs_min, mzs_max = get_mzs_for_tol(np.asarray([mz]), tol, ppm)
        res = self._windows_to_pixels(mzs_min, mzs_max, normalization)
        return self.reshape(res[:, 0])

    def _get_ions(
        self,
        mzs: ty.Iterable[float],
        tol: float | None = None,
        ppm: float | None = None,
        fill_value: float = np.nan,
        silent: bool = False,
        normalization: str | None = None,
    ) -> np.ndarray:
        mzs_min, mzs_max = get_mzs_for_tol(np.asarray(list(mzs), dtype=np.float64), tol, ppm)
        return self._windows_to_pixels(mzs_min, mzs_max, normalization)

    def _get_ions_yield(
        self,
        mzs: ty.Iterable[float],
        tol: float | None = None,
        ppm: float | None = None,
        fill_value: float = np.nan,
        silent: bool = False,
    ) -> ty.Iterator[tuple[int | None, int | None, np.ndarray | None]]:
        mzs_min, mzs_max = get_mzs_for_tol(np.asarray(list(mzs), dtype=np.float64), tol, ppm)
        res = np.zeros((self.n_pixels, len(mzs_min)), dtype=np.float32)
        with self._open() as f:
            for i in range(len(mzs_min)):
                res[:, i] = self._window_values(f, float(mzs_min[i]), float(mzs_max[i]))[self._spots]
                yield i, len(mzs_min), None
        yield None, None, res

    def get_ion_images(
        self,
        mzs: ty.Iterable[float],
        tol: float | None = None,
        ppm: float | None = None,
        fill_value: float = np.nan,
        silent: bool = False,
        normalization: str | None = None,
    ) -> np.ndarray:
        """Return many ion images for specified m/z values. Output shape is (n_mzs, height, width)."""
        res = self._get_ions(mzs, tol, ppm, fill_value, silent, normalization)
        return self.reshape_batch(res)


@hook_impl
def imzy_reader(path: PathLike, **kwargs: ty.Any) -> SCiLSReader | None:
    """Return SCiLSReader if path is a SCiLS .sbd/.slx file."""
    if is_scils(path):
        return SCiLSReader(path, **kwargs)
    return None
