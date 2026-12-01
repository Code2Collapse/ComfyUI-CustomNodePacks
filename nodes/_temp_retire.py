"""Temp hygiene for preview files (L9.282 P2.4, 2026-12-01).

Save Video and the Video Comparer write a new uniquely named preview file into ComfyUI's temp folder on every run.
ComfyUI empties that folder only at start-up, so a long session grew it by one or two files per run, forever.
Now each file name carries the executing node's id, and after a node writes a new one its older files with the same
prefix are deleted, keeping the newest ``keep`` (2 by default: another open tab may still show the previous one).

Never deletes outside ComfyUI's temp folder (real-path checked) and never raises: hygiene is best effort.
Found on the way: the comparer names files from time.time_ns(), which ticks ~15 ms on Windows, so two writes of the
same tag in one tick shared a name and the second overwrote the first. With the per-node prefix such a collision can
only replace that same node's own previous file of that tag (which this module would retire anyway).
License: Apache-2.0.
"""
from __future__ import annotations

import logging
import os
import re

log = logging.getLogger("C2C.TempRetire")
KEEP = 2


def node_key() -> str:
    """The executing node's id, filename-safe ("x" outside the executor or when core is absent)."""
    try:
        from comfy_execution.utils import get_executing_context
        ctx = get_executing_context()
        if ctx is not None and ctx.node_id is not None:
            return re.sub(r"[^A-Za-z0-9]+", "-", str(ctx.node_id)).strip("-") or "x"
    except Exception:  # noqa: BLE001
        pass
    return "x"


def prefixed(tag: str) -> str:
    """The per-node prefix a writer puts in front of its unique part: ``{tag}_n{node}_``."""
    return f"{tag}_n{node_key()}_"


def _inside_temp(directory: str) -> bool:
    try:
        import folder_paths
        temp = os.path.realpath(folder_paths.get_temp_directory())
        d = os.path.realpath(directory)
        return os.path.commonpath([temp, d]) == temp
    except Exception:  # noqa: BLE001 - no core / different drives: refuse
        return False


def retire(directory: str, prefix: str, keep: int = KEEP) -> int:
    """Delete all but the newest ``keep`` files in ``directory`` whose names start with ``prefix``. Returns how many
    were deleted. Only inside ComfyUI's temp folder; any error is logged, never raised."""
    if not prefix or not _inside_temp(directory):
        return 0
    try:
        names = [n for n in os.listdir(directory) if n.startswith(prefix)]
        paths = [os.path.join(directory, n) for n in names if os.path.isfile(os.path.join(directory, n))]
        paths.sort(key=lambda p: os.path.getmtime(p), reverse=True)
        gone = 0
        for p in paths[max(0, int(keep)):]:
            try:
                os.remove(p)
                gone += 1
            except OSError:
                pass                                       # in use (Windows) or already gone: next run tries again
        return gone
    except Exception as exc:  # noqa: BLE001
        log.debug("[C2C] temp retire skipped: %s", exc)
        return 0
