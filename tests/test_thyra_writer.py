"""Tests for writing Thyra stores through an imzy reader."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

from imzy import IMZMLReader, IMZMLWriter, ThyraReader, get_reader, write_thyra

pytestmark = [
    pytest.mark.filterwarnings("ignore:The inplace keyword in DataFrame.set_index is deprecated"),
    pytest.mark.filterwarnings(r"ignore:Call to deprecated class Scaler\.:DeprecationWarning"),
]


def test_thyra_writer_requires_optional_extra(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "thyra", None)
    source = tmp_path / "source"
    with IMZMLWriter(source, pixel_size=(10.0, 10.0)) as writer:
        writer.add_spectrum([100.0], [1.0], (1, 1))
    with IMZMLReader(source.with_suffix(".imzML"), backend="python") as reader:
        with pytest.raises(ImportError, match=r"imzy\[thyra\]"):
            write_thyra(reader, tmp_path / "output.zarr")
    assert not (tmp_path / "output.zarr").exists()


def test_write_thyra_profile_raster(tmp_path: Path) -> None:
    pytest.importorskip("thyra")
    source = tmp_path / "profile"
    with IMZMLWriter(source, spectrum_type="profile", pixel_size=(20.0, 30.0), image_shape=(4, 6)) as writer:
        writer.add_spectrum([100.0, 101.0, 102.0], [1.0, 0.0, 3.0], (3, 1))
        writer.add_spectrum([100.0, 101.0, 102.0], [2.0, 5.0, 0.0], (2, 3))

    with IMZMLReader(source.with_suffix(".imzML"), backend="python") as reader:
        path = write_thyra(reader, tmp_path / "converted", dataset_id="profile")
        assert path == tmp_path / "converted.zarr"
        assert reader.auto_profile
        assert reader.get_spectrum(0)[1][0] == 1.0
        with pytest.raises(FileExistsError, match="already exists"):
            write_thyra(reader, path)

    converted = get_reader(path)
    assert isinstance(converted, ThyraReader)
    with converted:
        assert converted.table == "profile_z0"
        assert converted.image_shape == (4, 6)
        assert (converted.x_pixel_size, converted.y_pixel_size) == (20.0, 30.0)
        assert not converted.is_centroid
        np.testing.assert_array_equal(converted.xyz_coordinates, [[2, 0, 0], [1, 2, 0]])
        np.testing.assert_array_equal(converted.get_spectrum(0), ([100.0, 101.0, 102.0], [1.0, 0.0, 3.0]))
        np.testing.assert_array_equal(converted.get_spectrum(1), ([100.0, 101.0, 102.0], [2.0, 5.0, 0.0]))


def test_write_thyra_selected_centroid_plane(tmp_path: Path) -> None:
    pytest.importorskip("thyra")
    import zarr

    source = tmp_path / "centroid"
    with IMZMLWriter(source, spectrum_type="centroid", pixel_size=(20.0, 30.0)) as writer:
        writer.add_spectrum([900.0], [1.0], (1, 1, 1))
        writer.add_spectrum([100.0, 101.0], [3.0, 4.0], (1, 1, 2))
        writer.add_spectrum([101.0, 103.0], [5.0, 9.0], (2, 1, 2))

    with IMZMLReader(source.with_suffix(".imzML"), backend="python", z_plane=2) as reader:
        path = write_thyra(reader, tmp_path / "centroid.zarr", pixel_size=(40.0, 60.0))

    store = zarr.open_group(path, mode="r")
    assert store.attrs["coordinate_systems"]["global"]["coordinate_offsets_px"] == [1, 1, 2]
    provenance = store["tables/msi_dataset_z0/uns/msi_metadata/provenance"]
    assert provenance["pixel_size_source"][()] == "manual"
    with ThyraReader(path, scratch_dir=tmp_path) as reader:
        assert reader.is_centroid
        assert reader.n_pixels == 2
        assert reader.mz_max == 103.0
        assert (reader.x_pixel_size, reader.y_pixel_size) == (40.0, 60.0)
        np.testing.assert_array_equal(reader.get_spectrum(0), ([100.0, 101.0], [3.0, 4.0]))
        np.testing.assert_array_equal(reader.get_spectrum(1), ([101.0, 103.0], [5.0, 9.0]))


def test_write_thyra_preserves_sparse_source_plane_numbers(tmp_path: Path) -> None:
    pytest.importorskip("thyra")
    import zarr

    source = tmp_path / "volume"
    with IMZMLWriter(source, pixel_size=(20.0, 30.0)) as writer:
        writer.add_spectrum([100.0], [3.0], (1, 1, 4))
        writer.add_spectrum([100.0], [5.0], (1, 1, 8))

    with IMZMLReader(source.with_suffix(".imzML"), backend="python") as reader:
        path = write_thyra(reader, tmp_path / "volume.zarr")

    store = zarr.open_group(path, mode="r")
    offset = store.attrs["coordinate_systems"]["global"]["coordinate_offsets_px"][2]
    planes = sorted(int(table.rsplit("_z", 1)[1]) + offset for table in store["tables"].group_keys())
    assert planes == [4, 8]


def test_write_thyra_negative_intensities_require_opt_in(tmp_path: Path) -> None:
    pytest.importorskip("thyra")
    source = tmp_path / "signed"
    with IMZMLWriter(source, spectrum_type="profile", pixel_size=(20.0, 30.0)) as writer:
        writer.add_spectrum([100.0, 101.0], [1.0, 2.0], (1, 1))
        writer.add_spectrum([100.0, 101.0], [-2.0, 4.0], (2, 1))

    path = tmp_path / "signed.zarr"
    with IMZMLReader(source.with_suffix(".imzML"), backend="python") as reader:
        with pytest.raises(RuntimeError, match="Negative intensities.*drop_negative=True"):
            write_thyra(reader, path)
        assert not path.exists()
        assert reader.auto_profile
        write_thyra(reader, path, drop_negative=True)

    with ThyraReader(path, scratch_dir=tmp_path) as reader:
        np.testing.assert_array_equal(reader.get_spectrum(1), ([100.0, 101.0], [0.0, 4.0]))
