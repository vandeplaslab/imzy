"""Write imzy spectra to Thyra's SpatialData Zarr format."""

from __future__ import annotations

import typing as ty
from pathlib import Path

from koyo.typing import PathLike

if ty.TYPE_CHECKING:
    from imzy._readers._base import BaseReader


def write_thyra(
    reader: BaseReader,
    output_path: PathLike,
    *,
    dataset_id: str = "msi_dataset",
    pixel_size: tuple[float, float] | None = None,
    drop_negative: bool = False,
) -> Path:
    """Write the reader's selected spectra to a new Thyra SpatialData Zarr store.

    ``pixel_size`` supplies or overrides the X and Y raster pitch in micrometers.
    Pass ``drop_negative=True`` to let Thyra discard negative intensities. The default rejects them.
    The writer preserves the stored m/z values on a common axis and keeps the reader open.
    """
    try:
        from thyra import SpatialDataConverter
        from thyra.core.base_converter import PixelSizeSource
    except ModuleNotFoundError as exc:
        if exc.name != "thyra":
            raise
        raise ImportError('Writing Thyra stores requires "imzy[thyra]" on Python 3.12 through 3.14.') from exc

    from imzy._writers._thyra_adapter import ImzyThyraReader

    path = Path(output_path)
    if path.suffix.lower() != ".zarr":
        path = path.with_name(f"{path.name}.zarr")
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"Thyra output already exists: {path}")

    adapter = ImzyThyraReader(reader, pixel_size=pixel_size, drop_negative=drop_negative)
    path.parent.mkdir(parents=True, exist_ok=True)
    pitch_options: dict[str, ty.Any] = {}
    if pixel_size is not None:
        pitch_options = {
            "pixel_size_um": adapter.pixel_size[0],
            "pixel_size_y_um": adapter.pixel_size[1],
            "pixel_size_source": PixelSizeSource.USER_PROVIDED,
        }
    converter = SpatialDataConverter(adapter, path, dataset_id=dataset_id, include_optical=False, **pitch_options)
    if not converter.convert():
        raise RuntimeError(converter.failure_reason or f"Thyra could not write {path}.")
    return path
