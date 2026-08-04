"""
Shared HTTP-fetch-with-local-cache primitive for radbelt1d.data_loader.
==========================================================================

Every submodule in this package downloads something and caches it locally
(SWPC JSON, OMNI2 text, RBSP CDF binaries, directory-listing HTML) with the
same policy: reuse the cached copy if it's younger than a caller-supplied
age, otherwise re-download; fall back to a stale cache if the network is
unavailable. :func:`fetch_cached` is that one implementation, used by every
submodule instead of each re-implementing it.

Uses ``requests`` if installed, else falls back to the standard library's
``urllib`` -- neither is a hard dependency of this package.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Union

try:
    import requests as _requests
    _HAS_REQUESTS = True
except ImportError:
    import urllib.request as _urllib_request
    _HAS_REQUESTS = False


def fetch_cached(url: str, cache_path: Union[str, Path], cache_hours: float,
                 binary: bool = False, timeout: float = 60.0,
                 label: str = "") -> Union[str, bytes]:
    """Return the contents of *url*, from *cache_path* if fresh enough.

    Parameters
    ----------
    url : str
        The URL to fetch.
    cache_path : str or Path
        Local file the downloaded content is cached to/read from.
    cache_hours : float
        Re-download only if the cached file is older than this.
    binary : bool
        If True, read/write/return ``bytes`` (e.g. for CDF files); if
        False (default), read/write/return ``str``.
    timeout : float
        Network timeout in seconds.
    label : str
        Optional short prefix for the printed status line (e.g. a
        source name), purely cosmetic.

    Returns
    -------
    str or bytes
    """
    cache_path = Path(cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tag = f"{label}: " if label else ""

    if cache_path.exists():
        age_hours = (datetime.now(timezone.utc) -
                     datetime.fromtimestamp(cache_path.stat().st_mtime,
                                            tz=timezone.utc)
                     ).total_seconds() / 3600
        if age_hours < cache_hours:
            print(f"  {tag}using cached: {cache_path}")
            return cache_path.read_bytes() if binary else cache_path.read_text()

    print(f"  {tag}downloading: {url}")
    try:
        if _HAS_REQUESTS:
            resp = _requests.get(url, timeout=timeout)
            resp.raise_for_status()
            data = resp.content if binary else resp.text
        else:
            with _urllib_request.urlopen(url, timeout=timeout) as r:
                raw = r.read()
            data = raw if binary else raw.decode()
        if binary:
            cache_path.write_bytes(data)
        else:
            cache_path.write_text(data)
        return data
    except Exception as exc:
        if cache_path.exists():
            print(f"  {tag}network error ({exc}); using stale cache: {cache_path}")
            return cache_path.read_bytes() if binary else cache_path.read_text()
        raise
