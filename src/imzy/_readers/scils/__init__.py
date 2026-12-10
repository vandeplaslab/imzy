"""SCiLS Lab (.sbd/.slx) reader."""

from imzy._readers.scils._scils import SCiLSReader, SCiLSRegion, decode_mz, decode_spot_indices, is_scils
from imzy._readers.scils._slx import parse_length_prefixed, read_slx_metadata

__all__ = [
    "SCiLSReader",
    "SCiLSRegion",
    "decode_mz",
    "decode_spot_indices",
    "is_scils",
    "parse_length_prefixed",
    "read_slx_metadata",
]
