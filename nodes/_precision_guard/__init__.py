"""L9.605 Precision Guard (C2C) - slices S1 (L1 Precision Lens) + S3 (L3 I/O advisor) + S4 (L2 repair, opt-in).

Design: docs/design/L9.605/README.md (rev 1); front-end contract: docs/design/L9.605/NEON_CONTRACT.md.
Measures, per node with a declared IMAGE output, whether the node snapped finer input to 8-bit levels or clipped
HDR, with the source's bit depth deciding the severity. In ``off`` / ``detect`` it never changes data, node classes,
the cache or the global RNG. Default mode ``off``; kill switch ``C2C_PRECISION=0`` (nothing installed).

S3 adds the L3 I/O advisor (``advisor.py``: reader probes with the 20 ms budget / late re-send, writer checks,
verified replace_node / set_widget / insert_after actions), GET /c2c/precision/registry, POST /c2c/precision/classes
and the user deny file. S4 adds the opt-in EXPERIMENTAL L2 repair (``rescue.py``; mode ``repair`` only, allow-listed
recipes, verified against the plain pass, H5 cache-key salt). S5 adds the float replacement of
core ``comfy.utils.lanczos`` (``lanczos_float.py``, setting ``lanczosFloat``, on by default since L9.635). Video work (S6) is not built.
"""
from __future__ import annotations

import logging

log = logging.getLogger("C2C.PrecisionGuard")


def install():
    """Install the executor hooks (guarded; never raises)."""
    try:
        from . import hooks
        return hooks.install()
    except Exception as exc:  # noqa: BLE001 - the pack must keep loading
        log.warning("[precision] not installed: %s", exc)
        return None


def register_routes(server) -> None:
    try:
        from . import routes
        routes.register_routes(server)
    except Exception as exc:  # noqa: BLE001
        log.warning("[precision] routes unavailable: %s", exc)
