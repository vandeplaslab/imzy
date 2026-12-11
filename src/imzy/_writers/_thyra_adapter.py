"""Adapt an open imzy reader to Thyra's streaming converter."""

from __future__ import annotations

import typing as ty
from functools import cached_property

import numpy as np
from thyra.core.base_extractor import MetadataExtractor
from thyra.core.base_reader import BaseMSIReader
from thyra.core.mass_axis import DEFAULT_MAX_MASS_AXIS_LENGTH, MassAxisAccumulator
from thyra.errors import ConversionRefused
from thyra.metadata.types import ComprehensiveMetadata, EssentialMetadata

from imzy._readers.imzml import IMZMLReader
from imzy._writers._imzml import _resolve_reader_coordinate_origin

if ty.TYPE_CHECKING:
    from imzy._readers._base import BaseReader


class ImzyThyraReader(BaseMSIReader):
    """Borrow an imzy reader and expose its raster and spectra to Thyra."""

    def __init__(
        self, reader: BaseReader, *, pixel_size: tuple[float, float] | None = None, drop_negative: bool = False
    ) -> None:
        super().__init__(reader.path, max_mass_axis_length=DEFAULT_MAX_MASS_AXIS_LENGTH)
        self._reader = reader
        self._drop_negative = drop_negative
        pitch = (reader.x_pixel_size, reader.y_pixel_size) if pixel_size is None else pixel_size
        if len(pitch) != 2 or not all(np.isfinite(value) and value > 0 for value in pitch):
            raise ValueError("pixel_size must provide two positive finite lengths in micrometers.")
        self.pixel_size = float(pitch[0]), float(pitch[1])

        xyz = np.asarray(reader.xyz_coordinates)
        if xyz.shape != (reader.n_pixels, 3) or not len(xyz):
            raise ValueError("Thyra export requires at least one pixel and one XYZ coordinate per spectrum.")
        if not np.isfinite(xyz).all():
            raise ValueError("Thyra export requires finite raster coordinates.")
        self.coordinates = xyz.astype(np.int64, copy=True)
        if not np.array_equal(xyz, self.coordinates):
            raise ValueError("Thyra export requires integer raster coordinates.")
        origin = int(_resolve_reader_coordinate_origin(reader, "auto") == "one")
        first_z = int(self.coordinates[:, 2].min())
        self.coordinate_offsets = (origin, origin, first_z)
        if isinstance(reader, IMZMLReader):
            x_base, y_base, z_base = reader.source_coordinate_base
            self.coordinate_offsets = (x_base, y_base, first_z - 1 + z_base if z_base is not None else 0)
        self.coordinates[:, :2] -= origin
        self.coordinates[:, 2] -= first_z
        if np.any(self.coordinates < 0):
            raise ValueError("Thyra export requires nonnegative raster coordinates after origin conversion.")

    def _create_metadata_extractor(self) -> MetadataExtractor:
        return _ImzyMetadataExtractor(self)

    @property
    def has_shared_mass_axis(self) -> bool:
        """Use the single recorded m/z block when the imzML reader shares one."""
        return isinstance(self._reader, IMZMLReader) and self._reader._shared_mz

    @cached_property
    def _mass_axis_and_peak_count(self) -> tuple[np.ndarray, int]:
        accumulator = MassAxisAccumulator(len(self.coordinates), self.max_mass_axis_length)
        if self.has_shared_mass_axis:
            mz, _ = self._reader.get_spectrum(0)
            accumulator.add(np.asarray(mz, dtype=np.float64))
            return accumulator.finish(), mz.size * len(self.coordinates)
        previous = None
        total_peaks = 0
        for _, mz, _ in self.iter_spectra():
            total_peaks += mz.size
            if previous is None or not np.array_equal(mz, previous):
                accumulator.add(mz)
                previous = mz.copy()
        return accumulator.finish(), total_peaks

    def get_common_mass_axis(self) -> np.ndarray:
        """Return the sorted union of the reader's m/z values."""
        return self._mass_axis_and_peak_count[0]

    def iter_spectra(self) -> ty.Generator[tuple[tuple[int, int, int], np.ndarray, np.ndarray], None, None]:
        """Yield the selected spectra in raster coordinates with measured intensities."""
        with self._reader._enable_faster_iter():
            spectra = self._reader.spectra_iter(silent=True)
            for (x, y, z), (mz, intensity) in zip(self.coordinates, spectra, strict=True):
                coords = int(x), int(y), int(z)
                values = np.asarray(intensity, dtype=np.float64)
                if not self._drop_negative and np.any(values < 0):
                    raise ConversionRefused(
                        f"Negative intensities at output pixel {coords}. Pass drop_negative=True to discard them."
                    )
                yield coords, np.asarray(mz, dtype=np.float64), values

    def close(self) -> None:
        """Leave the caller's reader open."""


class _ImzyMetadataExtractor(MetadataExtractor):
    def __init__(self, adapter: ImzyThyraReader) -> None:
        super().__init__(adapter)
        self._adapter = adapter

    def _extract_essential_impl(self) -> EssentialMetadata:
        adapter = self._adapter
        reader = adapter._reader
        x_min, y_min, _ = adapter.coordinates.min(axis=0)
        x_max, y_max, z_max = adapter.coordinates.max(axis=0)
        height, width = reader.image_shape
        axis, peak_count = adapter._mass_axis_and_peak_count
        return EssentialMetadata(
            dimensions=(max(width, int(x_max) + 1), max(height, int(y_max) + 1), int(z_max) + 1),
            coordinate_bounds=(float(x_min), float(x_max), float(y_min), float(y_max)),
            mass_range=(float(axis[0]), float(axis[-1])),
            pixel_size=adapter.pixel_size,
            n_spectra=reader.n_pixels,
            total_peaks=peak_count,
            source_path=str(adapter.data_path.resolve()),
            coordinate_offsets=adapter.coordinate_offsets,
            spectrum_type="centroid spectrum" if reader.is_centroid else "profile spectrum",
        )

    def _extract_comprehensive_impl(self) -> ComprehensiveMetadata:
        return ComprehensiveMetadata(
            essential=self.get_essential(),
            format_specific={"imzy_reader": type(self._adapter._reader).__name__},
            acquisition_params={},
            instrument_info={},
            raw_metadata={},
        )
