"""
Shared cache-directory resolution for radbelt1d.data_loader's submodules.
===========================================================================

Left to a plain relative path (e.g. ``"goes_cache"``), a cache directory
depends on the *current working directory* at call time -- running the same
script from a repo root vs. from ``notebooks/`` (as Jupyter does by default)
silently creates two separate cache copies of the same downloaded files.

:func:`default_cache_dir` anchors the default instead to this package's own
installed location, so the cache directory is the same regardless of where
a script or notebook happens to be run from. Every source caches under one
shared ``data_cache/`` directory, each in its own named subdirectory (e.g.
``data_cache/goes_cache/``, ``data_cache/omni_cache/``,
``data_cache/rbsp_fedu_cache/``), so all downloaded data lives in one place.
"""

from __future__ import annotations

from pathlib import Path

#: Directory containing this file (radbelt1d/data_loader/).
_THIS_DIR = Path(__file__).resolve().parent

#: Name of the shared parent directory every source caches under.
_DATA_CACHE_DIRNAME = "data_cache"


def default_cache_dir(name: str) -> Path:
    """Return a predictable, repo/package-anchored cache directory.

    Resolves to ``<directory containing the radbelt1d package>/data_cache/
    {name}`` -- for an editable development install, this is
    ``<repo_root>/data_cache/{name}``, the same folder no matter what
    directory the caller's script or notebook was launched from.
    (``data_loader/`` -> ``radbelt1d/`` -> the directory containing it.)
    """
    return _THIS_DIR.parent.parent / _DATA_CACHE_DIRNAME / name
