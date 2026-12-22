"""L9.632 Universal Mask Finish (C2C) - backend of Neon's per-node ``c2c_mask_finish`` property.

Owner request (2026-12-22): a soft / hard_binary / core_hard_edge_soft finish for every node with a MASK slot.
Front end: js/c2c_mask_finish.js + js/lazy/c2c_mask_finish.mjs (writes ``node.properties.c2c_mask_finish``).
Spec: docs/evidence/neon_spec_mask_finish_2026-12-22.md (17:34 IST section). Math: ``finish.py``; executor hooks
H1 / H3 / H5: ``hooks.py`` (same architecture as ``nodes/_precision_guard``); route: ``routes.py``.
Kill switch ``C2C_MASK_FINISH_DISABLE=1`` (nothing installed; checked again per prompt).
"""
from __future__ import annotations

import logging

log = logging.getLogger("C2C.MaskFinish")


def install():
    """Install the executor hooks (guarded; never raises)."""
    try:
        from . import hooks
        return hooks.install()
    except Exception as exc:  # noqa: BLE001 - the pack must keep loading
        log.warning("[mask-finish] not installed: %s", exc)
        return None


def register_routes(server) -> None:
    try:
        from . import routes
        routes.register_routes(server)
    except Exception as exc:  # noqa: BLE001
        log.warning("[mask-finish] route unavailable: %s", exc)
