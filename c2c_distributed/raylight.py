"""L9.82 slice 9: Raylight presence detection only (A20 Part 16, backend RaylightModelParallel).

Never imports ray, xfuser or raylight: it looks for Raylight's registered node ids in the loaded node mappings and
asks importlib whether ``ray`` could be imported (``find_spec`` does not import it). The backend itself is served by
C2C's Ray-free ProcessRanks / procmodel; interop with a real Ray cluster is owner question Q3 (ledger L9.480).

Node ids verified from the real source: https://github.com/komikndr/raylight, ``src/raylight/nodes.py``
NODE_CLASS_MAPPINGS (commit cd80cec, 2026-11-29; Apache-2.0). Only ids are listed; no code is copied.
"""
from __future__ import annotations

import importlib.util
import sys
from typing import Optional

RAYLIGHT_REPO = "https://github.com/komikndr/raylight"
RAYLIGHT_CHECKED_COMMIT = "cd80cec"
RAYLIGHT_NODE_IDS = (
    "XFuserKSamplerAdvanced", "UnifiedParallelSampler", "DPKSamplerAdvanced", "RayKill", "RayKillInit",
    "RayUNETLoader", "RayLoraLoader", "RayControlNetLoader", "RayControlNetApply", "RayVAELoader",
    "RayCleanVRAMUsed", "RayInitializer", "RayInitializerAdvanced", "DPNoiseList", "DPConditioningList",
    "DPLatentList", "RayVAEDecodeDistributed", "RaySeedVR2VAEDecodeDistributed",
)
# the ids that only Raylight's core runtime registers (loader + initializer); one of them = "present"
_CORE_IDS = ("RayInitializer", "RayUNETLoader")
NOTE = ("RaylightModelParallel is served by C2C ProcessRanks (Ray-free). Interop with an installed Raylight / Ray "
        "cluster is owner question Q3; C2C never installs ray or xfuser.")


def _spec_present(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def detect(mappings: Optional[dict] = None) -> dict:
    source = "argument"
    if mappings is None:
        mod = sys.modules.get("nodes")
        mappings = getattr(mod, "NODE_CLASS_MAPPINGS", None) if mod is not None else None
        source = "nodes.NODE_CLASS_MAPPINGS" if isinstance(mappings, dict) else "none (ComfyUI nodes not loaded)"
        mappings = mappings if isinstance(mappings, dict) else {}
    matched = [k for k in RAYLIGHT_NODE_IDS if k in mappings]
    return {"present": any(k in matched for k in _CORE_IDS), "matched": matched, "source": source,
            "ray_installed": _spec_present("ray"), "xfuser_installed": _spec_present("xfuser"),
            "repo": RAYLIGHT_REPO, "checked_commit": RAYLIGHT_CHECKED_COMMIT, "note": NOTE}
