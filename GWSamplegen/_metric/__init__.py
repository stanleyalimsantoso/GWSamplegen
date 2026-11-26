"""Private production SEOBNRv5EHM sensitivity kernels.

This subpackage differentiates the source of pySEOBNR 0.3.6
(https://git.ligo.org/waveforms/software/pyseobnr, GPL-3.0-or-later), so it is
distributed under the GNU General Public License v3.0 or later. The rest of
GWSamplegen keeps its MIT licence.
"""
from functools import cache
from pathlib import Path
import hashlib


@cache
def source_bytes(path):
    """Frozen source contents, read once per process for the pinned model."""
    return Path(path).read_bytes()


@cache
def source_digest(path):
    return hashlib.sha256(source_bytes(path)).hexdigest()


@cache
def checked_text(path, expected):
    if source_digest(path) != expected:
        raise RuntimeError(f'Unaudited numerical source: {path}')
    return source_bytes(path).decode()
