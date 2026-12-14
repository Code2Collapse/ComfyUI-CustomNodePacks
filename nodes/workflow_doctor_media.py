"""L9.83 S8: Workflow Doctor media rules for Load Video (C2C), registered through workflow_doctor.register_rules.

media_frame_cap_off_grid (info): a format preset with a frame rule (count = step*n + plus) snaps the loaded count
DOWN onto its grid (nodes/c2c_video/nodes_load.py apply_format_frames), so a frame_load_cap off the grid loads fewer
frames than the cap says. The reversible fix raises the cap to the next count the format accepts.

Static only: no file is opened, so a clip shorter than the cap is not known here ("at most").
"""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional

PROVIDER_ID = "c2c_media"
LOADER_TYPES = ("LoadVideoC2C",)
# Mirror of the "frames" entries of nodes/c2c_video/nodes_load.py FORMAT_PRESETS (step, plus); a test keeps them equal.
# Kept here so the Doctor never imports the video stack (torch / PyAV) to read a table.
FORMAT_FRAMES: Dict[str, tuple] = {
    "Mochi": (6, 1), "LTXV": (8, 1), "Hunyuan": (4, 1), "Cosmos": (8, 1), "Wan": (4, 1), "MiniMax H3": (17, 5),
}
FORMAT_NAMES = frozenset(FORMAT_FRAMES) | {"None", "AnimateDiff"}

RULES: List[Dict[str, str]] = [
    {"id": "media_frame_cap_off_grid", "severity": "info",
     "title": "Frame cap is off the format's frame grid",
     "description": "Load Video (C2C) snaps the frame count down onto the format preset's grid (step*n+plus), "
                    "so a frame_load_cap off that grid loads fewer frames than the cap."},
]


def _int(v: Any) -> Optional[int]:
    if isinstance(v, bool):
        return None
    if isinstance(v, int):
        return v
    if isinstance(v, float) and v.is_integer():
        return int(v)
    return None


def _linked(n: Dict[str, Any], name: str) -> bool:
    ins = n.get("inputs")
    if isinstance(ins, list):
        return any(isinstance(i, dict) and i.get("name") == name and i.get("link") is not None for i in ins)
    if isinstance(ins, dict):                     # API JSON: a link is [node_id, slot]
        return isinstance(ins.get(name), list)
    return False


def _on_grid(n: int, step: int, plus: int) -> bool:
    return n >= plus and (n - plus) % step == 0


def check(nodes: List[Dict[str, Any]], links: List[Any], widget: Callable[[Dict[str, Any], str], Any]
          ) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for n in nodes:
        t = str(n.get("type") or "")
        if t not in LOADER_TYPES or n.get("mode") in (2, 4):
            continue
        fmt = widget(n, "format")
        if fmt not in FORMAT_NAMES or fmt not in FORMAT_FRAMES:   # unknown value = wrong slot read: stay silent
            continue
        handles = widget(n, "handles")
        if handles == "fit":                      # fit pads UP to the grid instead of snapping down
            continue
        if _linked(n, "frame_load_cap"):          # value comes from a wire: the saved widget value is stale
            continue
        secs = widget(n, "seconds_cap")
        if isinstance(secs, (int, float)) and not isinstance(secs, bool) and secs > 0:
            continue                              # the smaller of the two caps wins; fps is unknown statically
        cap = _int(widget(n, "frame_load_cap"))
        if cap is None or cap <= 0:
            continue
        step, plus = FORMAT_FRAMES[fmt]
        if _on_grid(cap, step, plus):
            continue
        down = ((cap - plus) // step) * step + plus if cap >= plus else None
        up = plus if cap < plus else down + step
        nid = n.get("id")
        loads = f"at most {down} frames" if down is not None else "no frames (the loader errors)"
        out.append({
            "id": "media_frame_cap_off_grid", "node_id": nid, "node_type": t,
            "detail": f"frame_load_cap={cap} with format '{fmt}' ({step}n+{plus}) loads {loads}.",
            "fix_hint": f"Set frame_load_cap to {up}" + (f" (or {down})" if down else "") + " so the cap is on the grid.",
            "fix": {"kind": "set_widget", "node_id": nid, "widget": "frame_load_cap", "value": up,
                    "label": f"Set frame_load_cap={up} on {t} #{nid}"},
        })
    return out


def register(register_rules: Callable[..., None], widget: Callable[[Dict[str, Any], str], Any]) -> None:
    register_rules(PROVIDER_ID, RULES, lambda nodes, links: check(nodes, links, widget))
