import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np


def get_imzml_data(pattern: str = "*.imzML") -> list[Path]:
    """Get data from the `_test_data` folder."""
    test_dir = Path(__file__).parent / "_test_data"
    return list(test_dir.glob(pattern))


def get_tsf_data(pattern: str = "*_tsf.d") -> list[Path]:
    """Get data from the `_test_data` folder."""
    test_dir = Path(__file__).parent / "_test_data"
    return list(test_dir.glob(pattern))


def get_tdf_data(pattern: str = "*_tdf.d"):
    """Get data from the `_test_data` folder."""
    test_dir = Path(__file__).parent / "_test_data"
    return list(test_dir.glob(pattern))


# ---------------------------------------------------------------------------------------------------------------------
# TOFWERK synthetic data
# ---------------------------------------------------------------------------------------------------------------------
@dataclass
class SyntheticTofwerk:
    """Synthetic TOFWERK TofDAQ imaging file together with the ground truth it was generated from."""

    path: Path
    peaks: np.ndarray  # (writes, bufs, 1, n_peaks)
    tof: np.ndarray  # (writes, bufs, 1, n_samples)
    masses: np.ndarray
    mass_axis: np.ndarray
    labels: list[str]
    write_bufs: dict[int, list[tuple[int, int]]]  # roi -> (write, buf) of each valid spot, in pixel order
    xy: dict[int, list[tuple[int, int]]]  # roi -> expected (x, y) grid position of each valid spot


def write_synthetic_tofwerk(
    directory: Path, name: str = "synthetic.h5", duplicate: bool = False, userblock: bool = False
) -> SyntheticTofwerk:
    """Write a small TofDAQ-like file with 2 sample lines, 1 reference line and one invalid spot.

    Layout of `ImageData/SpotData/Data` (the reference line is stored first to exercise scan offsets):
    - reference line: 3 spots along x at y=900.3 -> writes/bufs (2, 0..2)
    - sample line 0: x=100.5, y=200.2, 220.2, 240.2 -> (0, 1), (0, 2), (0, 3)
    - sample line 1: x=120.5, same y -> (1, 0), (1, 1), (1, 2); the last spot is invalid
    """
    import h5py

    rng = np.random.default_rng(42)
    n_writes, n_bufs = 3, 4
    masses = np.array([10.0, 20.0, 30.0, 40.0])
    labels = ["[10A]+", "[20B]+", "[30C]+", "[40D]+"]
    mass_axis = np.linspace(5.0, 45.0, 9)
    peaks = rng.normal(5, 3, size=(n_writes, n_bufs, 1, len(masses))).astype(np.float32)
    tof = rng.normal(5, 3, size=(n_writes, n_bufs, 1, len(mass_axis))).astype(np.float32)

    line1_x = 100.5 if duplicate else 120.5
    spots = np.array(
        [
            # valid, x, y, z, write, buf
            [1, 5000.3, 900.3, 10.0, 2, 0],
            [1, 5020.3, 900.3, 10.0, 2, 1],
            [1, 5040.3, 900.3, 10.0, 2, 2],
            [1, 100.5, 200.2, 10.0, 0, 1],
            [1, 100.5, 220.2, 10.0, 0, 2],
            [1, 100.5, 240.2, 10.0, 0, 3],
            [1, line1_x, 200.2, 10.0, 1, 0],
            [1, line1_x, 220.2, 10.0, 1, 1],
            [0, line1_x, 240.2, 10.0, -1, -1],
        ],
        dtype=np.float64,
    )
    scans = np.array(
        [
            # scan type, sample type, mode, offset, n spots, layer
            [0, 1, 0, 0, 3, 0],
            [0, 0, 0, 3, 3, 0],
            [0, 0, 0, 6, 3, 0],
        ],
        dtype=np.float64,
    )
    peak_table = np.zeros(
        len(masses),
        dtype=[
            ("label", "S64"),
            ("mass", "<f4"),
            ("lower integration limit", "<f4"),
            ("upper integration limit", "<f4"),
        ],
    )
    peak_table["label"] = [label.encode() for label in labels]
    peak_table["mass"] = masses
    peak_table["lower integration limit"] = masses - 0.5
    peak_table["upper integration limit"] = masses + 0.5

    path = Path(directory) / name
    # TofDAQ files start with a user block, which moves the HDF5 signature away from the start of the file
    with h5py.File(path, "w", userblock_size=512 if userblock else 0) as f:
        f.attrs["TofDAQ Version"] = np.array([1.99])
        f.attrs["IonMode"] = np.bytes_(b"positive")
        image = f.create_group("ImageData")
        image.attrs["SpotSpacing"] = np.array([20.0])
        image.attrs["SampleName"] = np.bytes_(b"synthetic")
        scan_group = image.create_group("ScanData")
        scan_group.create_dataset("Data", data=scans)
        for i, scan_name in enumerate(["STD", "Line0", "Line1"]):
            scan_group.attrs[f"ScanName{i:05d}"] = np.bytes_(scan_name.encode())
        image.create_group("SpotData").create_dataset("Data", data=spots)
        f.create_group("PeakData").create_dataset("PeakData", data=peaks)
        f["PeakData"].create_dataset("PeakTable", data=peak_table)
        full = f.create_group("FullSpectra")
        full.create_dataset("TofData", data=tof)
        full.create_dataset("MassAxis", data=mass_axis.astype(np.float32))
    if userblock:
        with open(path, "r+b") as f:
            f.write(b"=" * 512)

    return SyntheticTofwerk(
        path=path,
        peaks=peaks,
        tof=tof,
        masses=masses,
        mass_axis=mass_axis.astype(np.float32).astype(np.float64),
        labels=labels,
        write_bufs={0: [(0, 1), (0, 2), (0, 3), (1, 0), (1, 1)], 1: [(2, 0), (2, 1), (2, 2)]},
        xy={0: [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1)], 1: [(0, 0), (1, 0), (2, 0)]},
    )


# ---------------------------------------------------------------------------------------------------------------------
# PHI SmartSoft-TOF
# ---------------------------------------------------------------------------------------------------------------------
@dataclass
class SyntheticPhi:
    """Synthetic PHI SmartSoft-TOF `.raw` file together with the ground truth it was generated from."""

    path: Path
    events: np.ndarray  # (n, 3) x, y, channel of each event that should be kept
    nx: int
    ny: int
    slope: float  # calibration that should be used by default
    offset: float
    n_invalid: int
    n_off_raster: int
    n_off_axis: int

    def mz(self, channel: np.ndarray, slope: float | None = None, offset: float | None = None) -> np.ndarray:
        """m/z of channel indices (channel 0 = StartFlightTime)."""
        slope = self.slope if slope is None else slope
        offset = self.offset if offset is None else offset
        t_us = 0.5 + np.asarray(channel, dtype=np.float64) * 0.001
        return (slope * t_us + offset) ** 2

    def dense(self) -> dict[int, dict[int, int]]:
        """Pixel index -> {channel: count}."""
        out: dict[int, dict[int, int]] = {}
        for x, y, channel in self.events:
            pixel = out.setdefault(int(y * self.nx + x), {})
            pixel[int(channel)] = pixel.get(int(channel), 0) + 1
        return out


PHI_SLOPE, PHI_OFFSET = 2.0, 0.0
PHI_RECAL_SLOPE, PHI_RECAL_OFFSET = 2.01, 0.002


def _phi_block(block_id: int, payload: bytes = b"", size: int | None = None) -> bytes:
    return struct.pack("<H10sI", block_id, b"\x00" * 10, len(payload) if size is None else size) + payload


def _phi_event(x: int, y: int, tof_ps: int, valid: bool = True) -> int:
    return (y << 43) | (x << 32) | ((1 << 31) if valid else 0) | tof_ps


def write_synthetic_phi(  # noqa: C901
    directory: Path,
    name: str = "synthetic.raw",
    recalibrated: bool = False,
    mosaic: bool = False,
    header_overrides: dict[str, str | None] | None = None,
    terminate_header: bool = True,
) -> SyntheticPhi:
    """Write a small PHI-like file: 4x4 raster (8x4 for `mosaic`), 2 frames, pixel (3, 3) without any ions.

    Calibration: `sqrt(m/z) = 2 * t_us`, flight times 0.5-10 us in 1 ns channels, mass range 0.9-300, so channel 0
    (m/z 1) is the first channel of the axis. Contains invalid records, off-raster and off-axis events, an unknown
    block and optionally an appended recalibration block.
    """
    rng = np.random.default_rng(7)
    n_pixels = 4
    header_size = 2048
    start_ps, bin_ps = 500_000, 1_000

    tiles = [(0, 0), (1, 0)] if mosaic else [(0, 0)]
    kept = []
    frames: list[list[tuple[tuple[int, int], list[int]]]] = [[], []]
    for frame in frames:
        for tile in tiles:
            words = []
            for _ in range(150):
                x, y = rng.integers(0, n_pixels, size=2)
                if x == 3 and y == 3:
                    continue
                channel = int(rng.choice([10, 11, 500, 501, 3000, 7000]))
                jitter = int(rng.integers(-400, 401))  # rounds back onto the channel
                words.append(_phi_event(int(x), int(y), start_ps + channel * bin_ps + jitter))
                kept.append((int(x) + tile[0] * n_pixels, int(y) + tile[1] * n_pixels, channel))
            words += [
                _phi_event(1, 1, start_ps + 10 * bin_ps, valid=False),  # missing valid bit
                0xADADADADADADADAD,  # uninitialised fill, high bits set
                _phi_event(n_pixels, 0, start_ps + 10 * bin_ps),  # off raster
                _phi_event(0, 0, start_ps - 200 * bin_ps),  # before the flight time range
                _phi_event(0, 0, start_ps + 9000 * bin_ps),  # above the mass range
            ]
            frame.append((tile, words))

    header = {
        "HeaderSize": str(header_size),
        "ImagePixels": str(n_pixels),
        "Mass/Time": str(PHI_SLOPE),
        "MassOffset": str(PHI_OFFSET),
        "StartFlightTime": "0.5",
        "StopFlightTime": "10.0",
        "SpecBinSize": "1.0",
        "SecIonPolarity": "Negative",
        "NoFrames": "2",
        "Calibrated": "no",
    }
    for key, value in (header_overrides or {}).items():
        if value is None:
            header.pop(key, None)
        else:
            header[key] = value
    lines = ["SOFH", *(f"{key}: {value}" for key, value in header.items())]
    lines += ["[Acq Base]", "Start Mass (amu)=0.9", "End Mass (amu)=300.0", "MSMS Active=Inactive"]
    lines += ["[PHI LMIG]", "Raster Size (um)=100.0", "Raster Size Calibration=1.550, 1.550"]
    if terminate_header:
        lines.append("EOFH")
    text = ("\r\n".join(lines) + "\r\n").encode("latin-1")
    assert len(text) < header_size
    content = bytearray(text + b"\x00" * (header_size - len(text)))

    for frame in frames:
        for tile, words in frame:
            if mosaic:
                content += _phi_block(6, struct.pack("<II", *tile), size=0)
            # split into two event blocks to exercise merging
            data = np.asarray(words, dtype="<u8").tobytes()
            half = (len(words) // 2) * 8
            content += _phi_block(1, data[:half]) + _phi_block(1, data[half:])
        content += _phi_block(2)
    content += _phi_block(99, b"\x01" * 12)  # unknown block, skipped
    if recalibrated:
        info = f"AsciiInfoBlock01\r\nMass/Time: {PHI_RECAL_SLOPE}\r\nMassOffset: {PHI_RECAL_OFFSET}\r\n"
        content += _phi_block(14, info.encode("latin-1"))
    content += _phi_block(0)

    path = Path(directory) / name
    path.write_bytes(bytes(content))
    events = np.asarray(kept, dtype=np.int64)
    n_tiles = len(tiles) * len(frames)
    return SyntheticPhi(
        path=path,
        events=events,
        nx=n_pixels * len(tiles),
        ny=n_pixels,
        slope=PHI_RECAL_SLOPE if recalibrated else PHI_SLOPE,
        offset=PHI_RECAL_OFFSET if recalibrated else PHI_OFFSET,
        n_invalid=2 * n_tiles,
        n_off_raster=n_tiles,
        n_off_axis=2 * n_tiles,
    )
