"""The SAM model dropdown shared by the nodes that can read a SAM model (L7.66, owner D0.48 Q32).

``sam_model_name`` replaces the SAM Model Loader node next to them: the node loads the picked checkpoint itself, with
the loader's own code and default settings, and only when the chosen mode really runs SAM. A wired ``sam_model`` always
wins, so saved graphs with the loader run exactly as before; "none" (the default) loads nothing.

Lifetime: the node instance holds the model it loaded, as ComfyUI's cache held the loader's output, so removing the
node or "Free model and node cache" releases it. Nodes that pick the same file share one loaded copy.
"""
from __future__ import annotations

import os
import threading
import weakref
from typing import Any, List, Optional

NONE = "none"
INPUT = "sam_model_name"

_LOCK = threading.Lock()


class _Held:
    """One loaded SAM model (a plain dict cannot be weakly referenced)."""

    __slots__ = ("model", "key", "__weakref__")

    def __init__(self, model: Any, key: tuple):
        self.model, self.key = model, key


_LOADED: "weakref.WeakValueDictionary[tuple, _Held]" = weakref.WeakValueDictionary()


def _loader():
    from .sam_model_loader import SAMModelLoaderMEC
    return SAMModelLoaderMEC


def choices() -> List[str]:
    """"none" + the SAM Model Loader's list, without its "(place model in ...)" line."""
    try:
        names = _loader().INPUT_TYPES()["required"]["model_name"][0]
    except Exception:  # noqa: BLE001 - a loader that does not import must not take the node's menu down
        names = []
    return [NONE] + [n for n in names if not str(n).startswith("(")]


def spec(when: str, download_input: str) -> tuple:
    """The input spec. ``when`` = which setting reads it, ``download_input`` = the node's own consent switch."""
    return (choices(), {
        "default": NONE,
        "tooltip": f"[{when}] SAM 2.1 / SAM 3 checkpoint, loaded by this node (no SAM Model Loader needed). Read only "
                   "by that setting; a model wired to sam_model is used instead. '[download]' entries are fetched "
                   f"only while {download_input} is on.",
    })


def is_none(name: Any) -> bool:
    return str(name or "").strip().lower() in ("", NONE)


def validate(name: Any):
    """For VALIDATE_INPUTS: True, or the reason. "x" and "[download] x" are the same model (a saved graph has either,
    depending on whether the file was installed when it was saved)."""
    return True if is_none(name) or not isinstance(name, str) else _loader().VALIDATE_INPUTS(name)


def _key(name: str) -> Optional[tuple]:
    """(path, mtime, size) of the installed file; None while it is not on this machine."""
    try:
        path = _loader()._resolve_path(_loader()._clean_name(name))
        st = os.stat(path)
        return (os.path.normcase(os.path.abspath(path)), st.st_mtime_ns, st.st_size)
    except Exception:  # noqa: BLE001 - not installed: load() decides (download, stand-in or error)
        return None


def _dtype() -> str:
    """The loader's own default (float16) on a CUDA GPU; float32 elsewhere, where SAM 2 has no half-precision path."""
    import torch
    try:
        import comfy.model_management as mm
        kind = mm.get_torch_device().type
    except Exception:  # noqa: BLE001 - outside ComfyUI
        kind = "cuda" if torch.cuda.is_available() else "cpu"
    return "float16" if kind == "cuda" else "float32"


def pick(owner: Any, sam_model: Any, name: Any, allow_download: bool = False) -> Any:
    """The SAM model to run: the wired one, else the picked one (loaded once), else None. Call it only where SAM is
    about to run. ``owner`` = the node instance, which keeps the model alive."""
    if sam_model is not None or is_none(name):
        return sam_model
    with _LOCK:
        key = _key(str(name))
        held = _LOADED.get(key) if key else None
        if held is None:
            owner._sam_choice_held = None          # drop the previous model before the next one takes its memory
            model = _loader()().load(str(name), "auto", "auto", False, _dtype(), bool(allow_download))[0]
            key = key or _key(str(name))           # just downloaded
            if key is None or (isinstance(model, dict) and model.get("model_free")):
                return model                       # the stand-in: look again next run, the file may be there then
            held = _LOADED[key] = _Held(model, key)
        owner._sam_choice_held = held
        return held.model
