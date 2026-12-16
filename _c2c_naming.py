"""_c2c_naming.py - CustomNodePacks menu domains and one display-name style (L9.542).

Runs after _c2c_menu.rebrand_v1 has filed every node under "🐺 C2C/🧰 Core/<family>". It folds the 34 families
into 10 domains and gives every display name the one house style "<Title> (C2C)". Node ids, inputs, outputs and
defaults are untouched, so saved workflows load as before (LiteGraph saves a title only when the user changed it).
Design and measurements: docs/research/cnp_naming_l9542_2026-12-16.md (workspace). Env C2C_LEGACY_MENU=1 skips it.
"""

from __future__ import annotations

import os
import re
from typing import Any, MutableMapping

# family (last path segment after "🧰 Core/") -> domain path. A family not listed stays where it is.
FAMILY_DOMAIN = {
    "Video": "Video", "Preview": "Video", "Stabilization": "Video", "Temporal": "Video", "VFX": "Video",
    "Mask": "Masking", "Segmentation": "Masking", "SAM": "Masking/SAM", "Legacy": "Masking/Legacy",
    "Pipeline": "Matting", "Matting": "Matting", "Viewer helpers": "Matting/Viewer helpers",
    "Inpaint": "Inpaint",
    "Face": "Face & Pose", "Pose": "Face & Pose", "Paint": "Face & Pose",
    "Plate": "Color & Plate", "Frequency": "Color & Plate", "Layer Effects": "Color & Plate",
    "Sampling": "Pipeline", "Control": "Pipeline", "Tiling": "Pipeline", "Prompt Relay": "Pipeline",
    "VAE": "Pipeline", "Color Science": "Pipeline", "Distributed": "Pipeline/Multi-GPU",
    "Diagnostics": "Diagnostics", "Model Analysis": "Diagnostics",
    "AI Image": "AI", "Magnific": "AI/OmniScale",
    "Helpers": "Utils", "Utils": "Utils", "Audio": "Utils", "Render Farm": "Utils/Render Farm",
    "Vault": "Utils/Vault",
}

_TAIL = re.compile(r"^(?P<head>.*?)\s*\((?P<inner>[^()]*)\)\s*$")


def domain_category(category: Any, base: str) -> Any:
    """'<base>/<family>' -> '<base>/<domain>'. Anything else (other base, deeper path, unknown family) unchanged."""
    if not isinstance(category, str) or not category.startswith(base + "/"):
        return category
    family = category[len(base) + 1:]
    if "/" in family or family not in FAMILY_DOMAIN:
        return category
    return f"{base}/{FAMILY_DOMAIN[family]}"


def house_name(name: Any) -> Any:
    """One display-name style: '<Title> (C2C)'; a trailing note becomes '(C2C, <note>)'. Idempotent."""
    if not isinstance(name, str) or not name.strip():
        return name
    s = re.sub(r"\s*\(MEC\)", "", name).strip()
    s = re.sub(r"^C2C\s+(?=\S)", "", s)
    m = _TAIL.match(s)
    if m and re.search(r"\bC2C\b", m.group("inner")):
        return s                                  # already "(C2C)" / "(C2C, ...)"
    if m and m.group("head"):
        return f"{m.group('head')} (C2C, {m.group('inner').strip()})"
    return f"{s} (C2C)"


def _wrap_v3(cls: type, base: str) -> bool:
    if cls.__dict__.get("_c2c_naming_wrapped"):
        return False
    orig = getattr(cls, "define_schema", None)
    if orig is None:
        return False

    def define_schema(c, _orig=orig):
        schema = _orig()
        try:
            schema.category = domain_category(schema.category, base)
            schema.display_name = house_name(schema.display_name or getattr(schema, "node_id", None))
        except Exception:
            pass
        return schema

    cls.define_schema = classmethod(define_schema)
    cls._c2c_naming_wrapped = True
    if getattr(cls, "_CATEGORY", None) is not None:
        cls._CATEGORY = None
    return True


def apply(class_map: MutableMapping[str, type], display_map: MutableMapping[str, str], base: str) -> int:
    """Re-file and rename every node of the pack in place. Returns how many classes changed. Never raises per node."""
    if os.environ.get("C2C_LEGACY_MENU", "").strip() == "1":
        return 0
    from ._c2c_menu import _is_v3

    changed, seen = 0, set()
    for node_id, cls in class_map.items():
        if node_id in display_map:
            display_map[node_id] = house_name(display_map[node_id])
        if id(cls) in seen:
            continue
        seen.add(id(cls))
        try:
            if _is_v3(cls):
                changed += _wrap_v3(cls, base)
                continue
            old = getattr(cls, "CATEGORY", None)
            new = domain_category(old, base)
            if new != old:
                cls.CATEGORY = new
                changed += 1
        except Exception:
            pass
    return changed
