"""Which MaskOps sockets matter for the current settings (L7.154).

The node has 14 input sockets and 30 outputs and most graphs use four or five. The front end shows the sockets this
table asks for, plus every linked or pinned one. The table is DATA: it travels in ``/object_info`` as the ``image``
input's ``c2c_slots`` option, so the page needs no route and no copy of the rules. It changes no slot, no index and no
saved workflow; a front end that does not know it shows every socket, as before.

A condition is a list of alternatives; each alternative maps widget name -> ``[op, value]`` and all of its entries must
hold. Ops: ``in`` / ``not_in`` (value is a list), ``gt`` (number), ``set`` (text is not blank),
``starts`` (menu entries carry tags such as ``bgmattingv2  [missing-deps]``). ``[]`` never holds.

* ``always``  shown on every node.
* ``auto``    shown while the condition holds.
* ``reads``   the socket does something only while the condition holds; without the key it always does. The picker
              can grey the others and say why.
* ``group``   heading in the picker.
"""
from __future__ import annotations

from typing import Any, Dict, Mapping

from . import _engines

_NATIVE, _SAM, _SEC, _BG = _engines.NATIVE, _engines.SAM_VITMATTE, _engines.SEC_MATANYONE, _engines.REMOVE_BG

PROMPT, MATTE, PLATE, MODEL = "Prompts", "Masks and trimaps", "Plates", "Model"
RESULT, COMP, REGION, LAYER, REPORT = ("Mask and matte", "Compositing", "Edge and region masks", "Layers and geometry",
                                       "Report")


def _backend(*names):
    return [{"backend": ["in", list(names)]}]


def _on(widget):
    return [{widget: ["not_in", ["off"]]}]


INPUTS: Dict[str, Dict[str, Any]] = {
    "image": {"always": True, "group": PLATE},
    "external_mask": {"always": True, "group": MATTE},
    "positive_coords": {"group": PROMPT, "reads": _backend(_NATIVE, _SEC)},
    "negative_coords": {"group": PROMPT, "reads": _backend(_NATIVE, _SEC)},
    "pos_bbox": {"group": PROMPT, "reads": _backend(_NATIVE, _SAM, _SEC)},
    "neg_bbox": {"group": PROMPT, "reads": _backend(_NATIVE)},
    "normal_bbox": {"group": PROMPT, "reads": _backend(_NATIVE, _SAM, _SEC)},
    "text_prompt": {"group": PROMPT, "reads": _backend(_NATIVE, _SEC)},
    "external_trimap": {"group": MATTE},
    "holdout_mask": {"group": MATTE},
    "core_mask": {"group": MATTE},
    "exclude_mask": {"group": MATTE, "auto": [{"exclude_text": ["set", True]}]},
    "background_plate": {"group": PLATE, "auto": [{"backend": ["in", [_NATIVE]], "matter": ["starts", "bgmattingv2"]}]},
    "sam_model": {"group": MODEL, "auto": [{"backend": ["in", [_SAM]], "sam_model_name": ["in", ["none"]]}],
                  "reads": _backend(_SAM)},
}

_GEO = "geometry_layers"
OUTPUTS: Dict[str, Dict[str, Any]] = {
    "mask": {"always": True, "group": RESULT},
    "alpha": {"always": True, "group": RESULT},
    "preview": {"always": True, "group": RESULT},
    "trimap": {"group": RESULT},
    "bbox": {"group": REPORT},
    "bbox_json": {"group": REPORT},
    "score": {"group": REPORT},
    "info": {"group": REPORT},
    "despilled": {"group": COMP, "auto": _on("despill")},
    "lightwrap_rgba": {"group": COMP, "auto": [{"lightwrap_strength": ["gt", 0]}]},
    "edge_mask": {"group": REGION},
    "inside_mask": {"group": REGION},
    "outside_mask": {"group": REGION},
    "luma_key_mask": {"group": REGION, "auto": [{"enable_luma_key": ["in", [True]]}]},
    "problem_regions": {"group": REPORT, "reads": [{"enable_diagnose": ["in", [True]]}]},
    "severity": {"group": REPORT, "reads": [{"enable_diagnose": ["in", [True]]}]},
    "suggested_method": {"group": REPORT, "reads": [{"enable_diagnose": ["in", [True]]}]},
    "object_alphas": {"group": LAYER, "auto": [{"individual_objects": ["in", [True]]}]},
    "foreground": {"group": COMP},
    "binary_mask": {"group": RESULT, "auto": [{"output_mode": ["in", ["both"]]}]},
    "comp_mask": {"group": COMP, "auto": [{"comp_mask_expand": ["not_in", [0]]}, {"comp_mask_feather": ["gt", 0]}]},
    "clean_foreground": {"group": COMP, "auto": _on("fg_decontam")},
    "interface_band": {"group": REGION, "auto": [{"interface_band_px": ["gt", 0]}]},
    "part_alphas": {"group": LAYER, "auto": _on("part_layers")},
    "part_names": {"group": LAYER, "auto": _on("part_layers")},
    "normals": {"group": LAYER, "auto": [{_GEO: ["in", ["normals", "normals + pointmap"]]}]},
    "pointmap": {"group": LAYER, "auto": [{_GEO: ["in", ["pointmap", "normals + pointmap"]]}]},
    "depth": {"group": LAYER, "auto": [{_GEO: ["in", ["pointmap", "normals + pointmap"]]}]},
    "cut_mask": {"group": REGION, "auto": [{"exclude_text": ["set", True]}]},
    "clean_plate": {"group": COMP, "auto": _on("auto_clean_plate")},
}


def table() -> Dict[str, Any]:
    """What ``/object_info`` carries. Outputs also hold their fixed index: links are saved by index."""
    return {"version": 1, "inputs": INPUTS,
            "outputs": {k: {**v, "index": i} for i, (k, v) in enumerate(OUTPUTS.items())}}


def holds(condition, widgets: Mapping[str, Any]) -> bool:
    """The reference evaluation of a condition (the page's version must agree with it)."""
    def one(name, test):
        op, want = test
        have = widgets.get(name)
        if op == "in":
            return have in want
        if op == "not_in":
            return have not in want
        if op == "gt":
            return have is not None and float(have) > float(want)
        if op == "set":
            return bool(str(have or "").strip()) is bool(want)
        if op == "starts":
            return str(have or "").startswith(want)
        raise ValueError(f"unknown op {op!r}")
    return any(all(one(k, t) for k, t in alt.items()) for alt in condition or [])


def shown(side: Mapping[str, Mapping[str, Any]], widgets: Mapping[str, Any]):
    """The names shown without any link or pin."""
    return [n for n, r in side.items() if r.get("always") or holds(r.get("auto"), widgets)]
