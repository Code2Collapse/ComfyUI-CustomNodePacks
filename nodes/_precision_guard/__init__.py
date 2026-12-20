"""L9.605 Precision Guard (C2C) - slice S1: the L1 Precision Lens (detection only).

Design: docs/design/L9.605/README.md (rev 1); front-end contract: docs/design/L9.605/NEON_CONTRACT.md.
Measures, per node with a declared IMAGE output, whether the node snapped finer input to 8-bit levels or clipped
HDR, with the source's bit depth deciding the severity. It never changes data, node classes, the cache or the global
RNG. Default mode ``off``; kill switch ``C2C_PRECISION=0`` (nothing installed).

Repair (S4), the I/O advisor + registry routes (S3), float lanczos (S5) and video work (S6) are not in this slice.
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
