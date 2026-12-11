"""Large node outputs on disk instead of in RAM (L9.519; helper, not a node).

100 frames of 1080p cost 2.5 GB per picture output and 0.83 GB per mask. ``Outputs`` hands out ordinary zero-filled
NumPy arrays; when the whole set is large for this PC they live in a file that Windows / Linux pages in and out, so
``torch.from_numpy`` of them is a normal CPU tensor (same values, in-place changes work) that can leave RAM.

    big = Outputs(total_bytes)
    guide = big.zeros((n, h, w, 3))
    for t in range(n):
        guide[t] = ...
        big.rest()                      # written frames may leave RAM now
    return torch.from_numpy(guide)

Clean-up needs no code: the file has no name (Linux) or is opened delete-on-close (Windows), so the system removes it
when the last tensor or slice of it is gone, and also when the process is killed. The space is reserved first; if the
disk cannot give it, that array stays in RAM. Files go to ComfyUI's temp folder (no gain if that is a RAM disk).
Env C2C_BIG_OUTPUT=ram or disk forces the choice. Apache-2.0, C2C/MEC.
"""
from __future__ import annotations

import ctypes
import logging
import math
import mmap
import os
import shutil
import sys
import tempfile

import numpy as np

log = logging.getLogger("C2C.BigOutput")
ENV = "C2C_BIG_OUTPUT"
GB = 1024 ** 3
RAM_SHARE = 0.25                        # larger than this share of the PC's RAM: disk
RAM_SPARE = 2 * GB                      # keep this much free RAM for everything else
DISK_SPARE = 2 * GB                     # never fill the disk further than this
REST_STEP = GB                          # RAM the written frames may use before rest() lets them go
SMALL = 16 * 1024 ** 2                  # an array below this always stays in RAM


def _ram():
    """(total, available) bytes; (0, 0) when unknown."""
    try:
        import psutil
        v = psutil.virtual_memory()
        return int(v.total), int(v.available)
    except Exception:  # noqa: BLE001
        return 0, 0


def _resident() -> int:
    """RAM this process uses now; 0 = unknown (rest() then acts once and leaves the rest to the system)."""
    try:
        import psutil
        return int(psutil.Process().memory_info().rss)
    except Exception:  # noqa: BLE001
        return 0


def folder() -> str:
    try:
        import folder_paths
        base = folder_paths.get_temp_directory()
    except Exception:  # noqa: BLE001 - outside ComfyUI
        base = tempfile.gettempdir()
    path = os.path.join(base, "c2c_big")
    os.makedirs(path, exist_ok=True)
    return path


def wants_disk(total_bytes: int) -> bool:
    force = os.environ.get(ENV, "").strip().lower()
    if force in ("ram", "disk"):
        return force == "disk"
    total, available = _ram()
    return bool(total) and (total_bytes > total * RAM_SHARE or total_bytes > available - RAM_SPARE)


def _map(nbytes: int, where: str) -> mmap.mmap:
    """A zero-filled, writable mapping of ``nbytes`` with its disk space reserved. OSError when it cannot be."""
    free = shutil.disk_usage(where).free
    if free - nbytes < DISK_SPARE:
        raise OSError(f"{nbytes / GB:.1f} GB needed, {free / GB:.1f} GB free")
    with tempfile.TemporaryFile(prefix="c2c_big_", dir=where) as fh:    # the mapping keeps its own handle
        if hasattr(os, "posix_fallocate"):
            os.posix_fallocate(fh.fileno(), 0, nbytes)                  # a sparse file would crash on a full disk
        return mmap.mmap(fh.fileno(), nbytes)                           # Windows: this reserves the space


class Outputs:
    """The big arrays of one run. ``total_bytes`` = all of them together, it decides RAM or disk."""

    def __init__(self, total_bytes: int, where: str | None = None):
        self.disk = wants_disk(int(total_bytes))
        self._where = where
        self._arrays = []
        self._low = None

    def zeros(self, shape, dtype=np.float32) -> np.ndarray:
        shape = tuple(int(s) for s in shape)
        nbytes = math.prod(shape) * np.dtype(dtype).itemsize
        if self.disk and nbytes >= SMALL:
            try:
                arr = np.frombuffer(_map(nbytes, self._where or folder()), dtype=dtype).reshape(shape)
                self._arrays.append(arr)
                return arr
            except (OSError, ValueError) as exc:
                log.warning("[C2C] A %.1f GB output stays in RAM, no room for it on disk: %s", nbytes / GB, exc)
        return np.zeros(shape, dtype)

    def rest(self) -> None:
        """Call after each frame: the pages may leave RAM. The values stay; the next read brings them back. Acts only
        when the process grew by REST_STEP since the last time: dropping on every frame made Windows fetch the same
        pages again and again (152 million page faults in three runs of 100 frames, measured)."""
        if not self._arrays:
            return
        now = _resident()
        if self._low is not None and 0 <= now - self._low < REST_STEP:
            return
        for arr in self._arrays:
            _drop(arr)
        self._low = _resident()


def _drop(arr: np.ndarray) -> None:
    try:
        if sys.platform == "win32":
            # unlocking pages that are not locked takes them out of the working set (documented in VirtualUnlock)
            ctypes.windll.kernel32.VirtualUnlock(ctypes.c_void_p(arr.ctypes.data), ctypes.c_size_t(arr.nbytes))
        elif hasattr(mmap, "MADV_DONTNEED"):
            base = arr
            while isinstance(base, np.ndarray):
                base = base.base
            getattr(base, "obj", base).madvise(mmap.MADV_DONTNEED)      # shared file mapping: the file keeps the data
    except Exception as exc:  # noqa: BLE001 - only a hint
        log.debug("rest skipped: %s", exc)


def wont_fit(n: int, ram_per_frame: int, disk_per_frame: int = 0) -> str:
    """"" when n frames fit, else plain words with the number of frames that do. ram_per_frame = what must be in RAM
    at once (beyond what is already loaded), disk_per_frame = what Outputs can put on disk."""
    _total, available = _ram()
    limits, free = [], 0
    if disk_per_frame > 0:
        try:
            free = shutil.disk_usage(folder()).free
        except OSError:                                                # no folder: Outputs then uses RAM
            ram_per_frame, disk_per_frame = ram_per_frame + disk_per_frame, 0
    if ram_per_frame > 0 and available:
        limits.append((max(0, available - RAM_SPARE) // ram_per_frame, "RAM", n * ram_per_frame, available))
    if disk_per_frame > 0:
        limits.append((max(0, free - DISK_SPARE) // disk_per_frame, "disk space", n * disk_per_frame, free))
    short = [x for x in limits if x[0] < n]
    if not short:
        return ""
    fits, what, need, have = min(short)
    return (f"{n} frames need about {need / GB:.1f} GB of {what}, and {have / GB:.1f} GB is free. "
            + (f"About {fits} frames would fit: use a shorter range or a smaller size." if fits
               else "Close other programs or use a smaller size."))
