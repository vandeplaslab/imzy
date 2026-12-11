"""Thyra SpatialData Zarr reader tests."""

from __future__ import annotations

import json
import sys
import typing as ty
from pathlib import Path

import numpy as np
import pytest
from click.testing import CliRunner
from scipy.sparse import csc_matrix, csr_matrix

from imzy import IMZMLReader, ThyraReader, get_reader
from imzy.cli import main

if ty.TYPE_CHECKING:
    from zarr import Group

zarr = pytest.importorskip("zarr")

_MZ = np.array([100.0, 101.0, 102.0, 103.0, 104.0])
_X = np.array([3, 1, 2, 3])
_Y = np.array([2, 0, 2, 0])
_DATA = np.array([[0, 10.1, 0, 6, 9], [2, 0, 0, 8, 0], [0, 0, 0, 0, 0], [7, 3, 0, 0, 4]], dtype=np.float64)


def _write_string(group: Group, key: str, value: str) -> None:
    group.create_array(key, shape=(), dtype=str)[()] = value


def _write_table(
    root: Group,
    name: str,
    *,
    layout: str = "csc",
    representation: str | None = None,
    data: np.ndarray = _DATA,
) -> Group:
    group = root.create_group(f"tables/{name}", attributes={"encoding-type": "anndata", "encoding-version": "0.1.0"})
    matrix = csc_matrix(data) if layout == "csc" else csr_matrix(data)
    x = group.create_group("X", attributes={"encoding-type": f"{layout}_matrix", "shape": list(matrix.shape)})
    for key in ("indptr", "indices", "data"):
        x.create_array(key, data=getattr(matrix, key), chunks=(3,))
    group.create_array("obs/x", data=_X)
    group.create_array("obs/y", data=_Y)
    group.create_array("var/mz", data=_MZ)
    _write_string(group, "uns/essential_metadata/thyra_version", "4.0")
    if representation:
        _write_string(group, "uns/msi_metadata/ms_analysis/spectrum_representation", representation)
    return group


@pytest.mark.parametrize("layout", ["csc", "csr"])
def test_sparse_spectra_and_images(tmp_path: Path, layout: str) -> None:
    path = tmp_path / "sample.zarr"
    root = zarr.open_group(path, mode="w", zarr_format=2)
    root.attrs.update({"msi_dataset_info": {"dimensions_xyz": [6, 4, 1]}, "pixel_size_x_um": 20, "pixel_size_y_um": 30})
    _write_table(root, "sample_z0", layout=layout)
    scratch = tmp_path / "scratch"
    scratch.mkdir()

    reader = get_reader(path, scratch_dir=scratch)
    assert isinstance(reader, ThyraReader)
    with reader:
        assert reader.table == "sample_z0"
        assert reader.image_shape == (4, 6)
        assert reader.x_pixel_size == 20.0
        assert reader.y_pixel_size == 30.0
        assert not reader.is_centroid
        assert (reader.mz_min, reader.mz_max) == (100.0, 104.0)
        np.testing.assert_array_equal(reader.xyz_coordinates, np.column_stack((_X, _Y, np.zeros(len(_X)))))
        np.testing.assert_allclose(reader.get_tic(), _DATA.sum(axis=1))
        np.testing.assert_allclose(
            reader.get_summed_spectrum([0, 3, 0], scales=np.arange(1, 5))[1], 2 * _DATA[0] + 4 * _DATA[3]
        )
        table = reader.to_table((value for value in [100.5, 104, 120]), tol=0.5)
        np.testing.assert_allclose(table, np.column_stack((_DATA[:, :2].sum(axis=1), _DATA[:, 4], np.zeros(4))))
        image = np.full((4, 6), np.nan)
        image[_Y, _X] = _DATA[:, 1]
        np.testing.assert_allclose(reader.get_ion_image(101, ppm=10), image)
        np.testing.assert_allclose(
            reader.get_ion_images([101], tol=0.1, fill_value=-1)[0], np.nan_to_num(image, nan=-1)
        )
        assert not list(scratch.iterdir())

        for index, (axis, values) in zip((3, 2, 0), reader.spectra_iter([3, 2, 0], silent=True), strict=True):
            np.testing.assert_array_equal(axis, _MZ)
            np.testing.assert_array_equal(values, _DATA[index])
        assert bool(list(scratch.iterdir())) == (layout == "csc")
        with pytest.raises(IndexError):
            reader.get_spectrum(-1)
    assert not list(scratch.iterdir())
    np.testing.assert_array_equal(values, _DATA[0])


def test_select_table_and_metadata(tmp_path: Path) -> None:
    path = tmp_path / "multi.zarr"
    root = zarr.open_group(path, mode="w", zarr_format=3)
    table = _write_table(root, "pos_z1", representation="centroid")
    table.create_array("obs/tic", data=_DATA.sum(axis=1))
    table.create_array("uns/msi_metadata/ms_analysis/pixel_size_um/y", data=np.array(50.0))
    table.create_array("uns/msi_metadata/ms_analysis/fragmentation/present", data=np.array(False))
    table.create_array("uns/msi_metadata/ms_analysis/fragmentation/ms_level", data=np.array(1))
    _write_table(root, "neg_z0")
    _write_table(root, "pos_z1_mobility").create_array("var/mobility", data=_MZ)
    _write_table(root, "pos_z1_msms").create_array("var/precursor_mz", data=_MZ)
    _write_table(root, "scheduled_z0").create_array("uns/msms_schedule/ms_level", data=np.array(2))
    _write_table(root, "volume").create_array("obs/z", data=np.array([0, 1, 0, 1]))
    root.attrs["msi_datasets"] = {
        "pos": {"pixel_size_x_um": 20.0, "pixel_size_y_um": 30.0, "elements": {"tables": ["pos_z1"]}},
        "neg": {"pixel_size_x_um": 70.0, "elements": {"tables": ["neg_z0"]}},
    }
    image = root.create_group(
        "images/pos_z1_tic", attributes={"ome": {"multiscales": [{"datasets": [{"path": "s0"}]}]}}
    )
    image.create_array("s0", shape=(1, 5, 7), dtype="f4")
    with pytest.raises(ValueError, match=r"Available tables: neg_z0, pos_z1\.$"):
        get_reader(path)
    with pytest.raises(ValueError, match="Unsupported Thyra table"):
        get_reader(path, table="scheduled_z0")

    with ThyraReader(path, table="pos_z1", scratch_dir=tmp_path) as reader:
        assert reader.is_centroid
        assert reader.image_shape == (5, 7)
        assert (reader.x_pixel_size, reader.y_pixel_size) == (20.0, 50.0)
        assert reader._get_reader_kwargs()["table"] == "pos_z1"
        np.testing.assert_array_equal(reader.get_tic(), _DATA.sum(axis=1))
        for index, (axis, intensities) in enumerate(reader.spectra_iter(silent=True)):
            occupied = _DATA[index] != 0
            np.testing.assert_array_equal(axis, _MZ[occupied])
            np.testing.assert_array_equal(intensities, _DATA[index, occupied])

    with ThyraReader(path, table="neg_z0") as reader:
        assert reader.image_shape == (3, 4)
        assert reader.x_pixel_size == 70.0
        with pytest.raises(ValueError, match="pixel_size="):
            _ = reader.y_pixel_size
    with ThyraReader(path, table="neg_z0", pixel_size=(15.0, 25.0)) as reader:
        assert (reader.x_pixel_size, reader.y_pixel_size) == (15.0, 25.0)


def test_reject_merged_volume_with_only_one_occupied_plane(tmp_path: Path) -> None:
    path = tmp_path / "volume.zarr"
    root = zarr.open_group(path, mode="w", zarr_format=3)
    root.attrs["msi_dataset_info"] = {"dimensions_xyz": [6, 4, 2]}
    table = _write_table(root, "volume")
    table.create_array("obs/z", data=np.zeros(len(_X), dtype=np.int64))
    image = root.create_group(
        "images/volume_tic", attributes={"ome": {"multiscales": [{"datasets": [{"path": "s0"}]}]}}
    )
    image.create_array("s0", shape=(1, 2, 4, 6), dtype="f4")

    with pytest.raises(ValueError, match="No supported 2D MS1 Thyra tables"):
        get_reader(path)

    _write_table(root, "slice_z1")
    with ThyraReader(path) as reader:
        assert reader.table == "slice_z1"
        assert reader.image_shape == (4, 6)


@pytest.mark.parametrize(
    ("accessions", "representation", "expected_centroid"),
    [
        (["MS:1000127"], None, True),
        (["IMS:1000031"], None, False),
        (["MS:1000127", "MS:1000128"], None, False),
        (["MS:1000127"], "profile", False),
    ],
)
def test_legacy_centroid_requires_explicit_declaration(
    tmp_path: Path, accessions: list[str], representation: str | None, expected_centroid: bool
) -> None:
    path = tmp_path / "legacy.zarr"
    root = zarr.open_group(path, mode="w", zarr_format=2)
    table = _write_table(root, "sample_z0", layout="csr", representation=representation)
    _write_string(table, "uns/essential_metadata/spectrum_type", "centroid spectrum")
    _write_string(table, "uns/raw_metadata/cvParams", json.dumps([{"accession": value} for value in accessions]))

    with ThyraReader(path) as reader:
        assert reader.is_centroid == expected_centroid
        axis, intensity = reader.get_spectrum(0)
        bins = _DATA[0] != 0 if expected_centroid else slice(None)
        np.testing.assert_array_equal(axis, _MZ[bins])
        np.testing.assert_array_equal(intensity, _DATA[0, bins])


def test_summed_spectrum_excludes_unselected_values(tmp_path: Path) -> None:
    path = tmp_path / "legacy.zarr"
    root = zarr.open_group(path, mode="w", zarr_format=2)
    data = _DATA.copy()
    data[1, 0] = np.nan
    _write_table(root, "sample_z0", layout="csr", data=data)

    with ThyraReader(path) as reader:
        np.testing.assert_array_equal(reader.get_summed_spectrum([0])[1], data[0])
        np.testing.assert_array_equal(reader.get_summed_spectrum([0, 1], scales=np.array([1, 0, 1, 1]))[1], data[0])
        assert np.isnan(reader.get_summed_spectrum([1])[1][0])


@pytest.mark.parametrize("layout", ["csc", "csr"])
def test_ion_extraction_progress(tmp_path: Path, layout: str, capsys: pytest.CaptureFixture[str]) -> None:
    path = tmp_path / "sample.zarr"
    root = zarr.open_group(path, mode="w", zarr_format=2)
    _write_table(root, "sample_z0", layout=layout)

    with ThyraReader(path) as reader:
        reader.get_ion_image(101, tol=0.1, silent=True)
        assert capsys.readouterr().err == ""
        reader.get_ion_image(101, tol=0.1, silent=False)
    assert "100%" in capsys.readouterr().err


def test_detection_uses_thyra_provenance(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "generic.zarr"
    root = zarr.open_group(path, mode="w", zarr_format=2)
    table = _write_table(root, "generic")
    del table["uns/essential_metadata/thyra_version"]
    with pytest.raises(NotImplementedError):
        get_reader(path)

    _write_string(table, "uns/essential_metadata/thyra_version", "4.0")
    monkeypatch.setitem(sys.modules, "zarr", None)
    with pytest.raises(ImportError, match=r"imzy\[zarr\]"):
        get_reader(path)


def test_row_index_cleans_up_on_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from imzy._readers import _thyra

    path = tmp_path / "sample.zarr"
    root = zarr.open_group(path, mode="w", zarr_format=2)
    _write_table(root, "sample_z0")
    scratch = tmp_path / "scratch"
    scratch.mkdir()

    def fail(_rows: np.ndarray, _cursors: np.ndarray) -> ty.NoReturn:
        raise OSError("scratch write failed")

    with ThyraReader(path, scratch_dir=scratch) as reader:
        with monkeypatch.context() as patch:
            patch.setattr(_thyra, "_row_slots", fail)
            with pytest.raises(OSError, match="scratch write failed"):
                reader.get_spectrum(0)
        assert not list(scratch.iterdir())
        np.testing.assert_array_equal(reader.get_spectrum(0)[1], _DATA[0])
    assert not list(scratch.iterdir())


def test_convert_thyra_to_imzml(tmp_path: Path) -> None:
    from imzy import write_imzml

    path = tmp_path / "sample.zarr"
    root = zarr.open_group(path, mode="w", zarr_format=2)
    table = _write_table(root, "sample_z0")
    table.create_array("obs/z", data=np.zeros(len(_X), dtype=np.int64))
    root.attrs.update({"msi_dataset_info": {"dimensions_xyz": [6, 4, 1]}, "pixel_size_x_um": 20, "pixel_size_y_um": 30})
    cli = CliRunner().invoke(main, ["convert", str(path), str(tmp_path / "cli"), "--silent"])
    assert cli.exit_code == 0, cli.exception

    with ThyraReader(path, scratch_dir=tmp_path) as reader:
        out = write_imzml(reader, tmp_path / "python", silent=True)
    for converted in (tmp_path / "cli.imzML", out):
        with IMZMLReader(converted, backend="python") as reader:
            assert reader.image_shape == (4, 6)
            assert (reader.x_pixel_size, reader.y_pixel_size) == (20.0, 30.0)
            np.testing.assert_array_equal(reader.x_coordinates, _X + 1)
            np.testing.assert_array_equal(reader.y_coordinates, _Y + 1)
            for index, (axis, values) in enumerate(reader.spectra_iter(silent=True)):
                np.testing.assert_array_equal(axis, _MZ)
                np.testing.assert_array_equal(values, _DATA[index])
