"""Plugin manager."""

from __future__ import annotations

import typing as ty

from koyo.system import IS_WIN
from koyo.typing import PathLike
from pluggy import PluginManager

from imzy import hookspec
from imzy._readers import _thyra
from imzy._readers.bruker import HAS_BAF_BACKEND, _baf, _neoflex, _rapiflex, _tdf, _tsf
from imzy._readers.imzml import _imzml
from imzy._readers.phi import _phi
from imzy._readers.scils import _scils
from imzy._readers.tofwerk import _tofwerk

if IS_WIN:
    from imzy._readers.waters import _raw
else:
    _raw = None  # type: ignore[assignment]


if ty.TYPE_CHECKING:
    from imzy._readers import BaseReader


class ImzyPluginManager(PluginManager):
    """Plugin manager."""

    def __init__(self):
        super().__init__("imzy")
        self.add_hookspecs(hookspec)
        # register own plugins
        self.register(_imzml)
        self.register(_scils)
        self.register(_thyra)
        self.register(_tofwerk)
        self.register(_phi)
        if _tdf is not None:
            self.register(_tdf)
        if _tsf is not None:
            self.register(_tsf)
        if _neoflex is not None:
            self.register(_neoflex)
        self.register(_rapiflex)
        if HAS_BAF_BACKEND:
            self.register(_baf)
        if _raw is not None:
            self.register(_raw)
        # add entry hooks
        self.load_setuptools_entrypoints("imzy.plugins")

    def get_reader(self, path: PathLike, **kwargs: ty.Any) -> BaseReader:
        """Get reader for the specified path."""
        for reader in self.hook.imzy_reader(path=path, reader_kwargs=kwargs):
            if reader is not None:
                return reader
        raise NotImplementedError(f"Reader for dataset with specified path has not been implemented yet. (path={path})")
