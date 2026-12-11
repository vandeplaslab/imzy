"""Tests for imzml files."""

import numpy as np
import pytest

from imzy import TSFReader, get_reader
from imzy._readers.bruker import HAS_BRUKER_BACKEND

from .utilities import get_tsf_data


@pytest.mark.skipif(not HAS_BRUKER_BACKEND, reason="Bruker reader requires `pytsf` on macOS.")
@pytest.mark.parametrize("path", get_tsf_data())
def test_init(path):
    reader: TSFReader = get_reader(path)
    assert isinstance(reader, TSFReader)
    assert reader.n_pixels > 0
    assert reader.xyz_coordinates.shape[0] == reader.n_pixels
    assert reader.xyz_coordinates.shape[1] == 3  # x, y and z

    # get spectrum
    x, y = reader.get_spectrum(0)
    assert x.shape == y.shape
    # also possible by getter
    x, y = reader[1]
    assert x.shape == y.shape

    # get ROIs
    assert reader.rois == [0]

    # get pixel size
    assert reader.pixel_size == reader.x_pixel_size == reader.y_pixel_size

    # get tic
    tic = reader.get_tic()
    assert tic.ndim == 1
    assert len(tic) == reader.n_pixels
    tic_2d = reader.reshape(tic)
    assert tic_2d.ndim == 2

    # get image
    image = reader.get_ion_image(500, tol=0.5)
    assert image.ndim == 2

    image = reader.get_ion_image(500, ppm=5)
    assert image.ndim == 2

    images = reader.get_ion_images([500, 600], tol=0.5)
    assert images.ndim == 3
    assert len(images) == 2

    images = reader.get_ion_images([500, 600], ppm=3)
    assert images.ndim == 3
    assert len(images) == 2

    for x, y in reader.spectra_iter():
        assert x.shape == y.shape

    # get summed spectrum
    mz_min, mz_max = reader.get_acquisition_mass_range()
    assert mz_min != mz_max
    mz_x, mz_y = reader.get_summed_spectrum(reader.pixels)
    assert mz_x.shape == mz_y.shape


@pytest.mark.skipif(not HAS_BRUKER_BACKEND, reason="Bruker reader requires `pytsf` on macOS.")
@pytest.mark.parametrize("path", get_tsf_data())
def test_summed_spectrum_centroid(path):
    """Centroid-only TSF data must be reprofiled onto `mz_x` instead of failing on shape mismatch."""
    reader: TSFReader = get_reader(path)
    reader._is_centroid = True  # bundled example is profile; force the centroid code path
    indices = np.asarray([0, reader.n_pixels - 1])
    mz_x, mz_y = reader.get_summed_spectrum(indices, silent=True)
    assert mz_x.shape == mz_y.shape == reader.mz_x.shape
    expected = np.zeros_like(mz_x, dtype=np.float64)
    for index in indices:
        x, y = reader.read_centroid_spectrum(index)
        expected += reader._centroid_to_profile(x, y, resolution=reader.resolution, mz_grid=mz_x)[1]
    np.testing.assert_allclose(mz_y, expected)
    assert mz_y.sum() > 0
    reader.close()


@pytest.mark.skipif(not HAS_BRUKER_BACKEND, reason="Bruker reader requires `pytsf` on macOS.")
@pytest.mark.parametrize("path", get_tsf_data())
def test_to_zarr(path, tmp_path):
    pytest.importorskip("zarr")
    pytest.importorskip("dask.array")
    reader = TSFReader(path)

    mzs = [500, 550, 600, 601, 603]
    zarr_temp = tmp_path / "output.zarr"
    zarr_path = reader.to_zarr(zarr_temp, mzs, tol=0.5)
    assert zarr_path.exists()


@pytest.mark.skipif(not HAS_BRUKER_BACKEND, reason="Bruker reader requires `pytsf` on macOS.")
@pytest.mark.parametrize("path", get_tsf_data())
def test_to_h5(path, tmp_path):
    reader = TSFReader(path)

    mzs = [500, 550, 600, 601, 603]
    h5_temp = tmp_path / "output"  # forgot to include .h5 extension
    h5_path = reader.to_hdf5(h5_temp, mzs, tol=0.5)
    assert h5_path.exists()
    assert h5_temp != h5_path


@pytest.mark.skipif(not HAS_BRUKER_BACKEND, reason="Bruker reader requires `pytsf` on macOS.")
@pytest.mark.parametrize("path", get_tsf_data())
def test_read_centroid_spectrum(path):
    reader = TSFReader(path)
    for pixel in reader.pixels:
        mzs, intensities = reader.read_centroid_spectrum(pixel)
    assert mzs.dtype == np.float64
    assert intensities.dtype == np.float32
    assert pixel == reader.n_pixels - 1


@pytest.mark.skipif(not HAS_BRUKER_BACKEND, reason="Bruker reader requires `pytsf` on macOS.")
@pytest.mark.parametrize("path", get_tsf_data())
def test_norms(path, tmp_path):
    reader = TSFReader(path)

    h5_temp = tmp_path / "output"  # forgot to include .h5 extension
    h5_path = reader.extract_normalizations_hdf5(h5_temp)
    assert h5_path.exists()
    assert h5_temp != h5_path
