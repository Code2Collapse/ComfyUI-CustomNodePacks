"""L9.605 S1 - Precision Guard configuration (design section 3.1, NEON_CONTRACT section 1-2).

Resolution per key: environment (env-locked) -> value staged by ``POST /c2c/precision/config`` -> the user's saved
setting (comfy.settings.json via ``nodes/_c2c_settings``) -> declared default. ``snapshot()`` is taken once per prompt
(H1) and is immutable; a POST only changes what the NEXT prompt sees.

Kill switch: ``C2C_PRECISION=0`` (or ``off``) -> nothing is installed (``killed()``).
"""
from __future__ import annotations

import os
import threading
from types import MappingProxyType
from typing import Any, Dict, List, Mapping, Optional, Tuple

PREFIX = "c2c.precision."
# L9.643: "universal" appended (universal repair of classes that are not allow-listed; acts only in repair mode)
KEYS = ("mode", "repairLevel", "hdrRescue", "maxCostX", "lanczosFloat", "ioAdvisor", "badges", "universal")
POSTABLE = ("mode", "repairLevel", "hdrRescue", "maxCostX", "lanczosFloat", "ioAdvisor", "universal")
DEFAULTS: Dict[str, Any] = {"mode": "off", "repairLevel": "balanced", "hdrRescue": True, "maxCostX": 6,
                            "lanczosFloat": True, "ioAdvisor": True, "badges": "warnings",
                            "universal": True}
KILL_ENV = "C2C_PRECISION"
# S4 ships the repair recipes (rescue.py; EXPERIMENTAL, owner decision D2). Repair also needs the executor hooks H1 +
# H3 + H5 (cache-key salt): without them it stays unavailable (design 2, 11) - see repair_available().
REPAIR_AVAILABLE = True
REPAIR_REASON = "Repair needs the executor hooks (prompt, node output, cache key); one is missing in this ComfyUI."
# S5 ships the float lanczos (lanczos_float.py; owner decision D1; default ON since L9.635, owner 2026-12-22: unset =
# on, an explicitly saved false or C2C_PRECISION_LANCZOS=0 stays off, C2C_PRECISION=0 removes it). It also needs H1 (the
# per-prompt flag), H5 (cache-key salt of the lanczos callers) and H6 (comfy.utils.lanczos) - see lanczos_available().
LANCZOS_AVAILABLE = True
LANCZOS_REASON = "Float lanczos needs the executor hooks (prompt, cache key) and comfy.utils.lanczos(samples, width, " \
                 "height); one is missing or changed in this ComfyUI."
# S3: GET /c2c/precision/registry + POST /c2c/precision/classes exist (routes.py)
CLASSES_AVAILABLE = True
REGISTRY_AVAILABLE = True

_LOCK = threading.Lock()
_REPAIR_HOOKS = [False]          # set by hooks.install(): H1 + H3 + H5 installed
_REPAIR_MISSING: List[str] = []  # r1 L6: which of H1 / H3 / H5 is missing (named in repairReason)
_LANCZOS_HOOKS = [False]         # S5: set by hooks.install(): H1 + H5 + H6 installed
_LANCZOS_MISSING: List[str] = []
_STAGED: Dict[str, Any] = {}
_EPOCH = [0]


def killed() -> bool:
    return os.environ.get(KILL_ENV, "").strip().lower() in ("0", "off")


def set_repair_hooks(ok: bool, missing=None) -> None:
    _REPAIR_HOOKS[0] = bool(ok)
    _REPAIR_MISSING[:] = [] if ok else [str(m) for m in (missing or [])]


def set_lanczos_hooks(ok: bool, missing=None) -> None:
    _LANCZOS_HOOKS[0] = bool(ok)
    _LANCZOS_MISSING[:] = [] if ok else [str(m) for m in (missing or [])]


def lanczos_available() -> bool:
    return bool(LANCZOS_AVAILABLE and _LANCZOS_HOOKS[0] and not killed())


def lanczos_reason() -> Optional[str]:
    if lanczos_available():
        return None
    if _LANCZOS_MISSING:
        return LANCZOS_REASON + " Missing: " + ", ".join(_LANCZOS_MISSING) + "."
    return LANCZOS_REASON


def repair_available() -> bool:
    return bool(REPAIR_AVAILABLE and _REPAIR_HOOKS[0])


def repair_reason() -> Optional[str]:
    if repair_available():
        return None
    if REPAIR_AVAILABLE and _REPAIR_MISSING:
        return REPAIR_REASON + " Missing: " + ", ".join(_REPAIR_MISSING) + "."
    return REPAIR_REASON


def _settings():
    try:
        from .. import _c2c_settings as S
        return S
    except Exception:  # noqa: BLE001 - outside the package (tests import by path)
        try:
            import importlib
            return importlib.import_module("nodes._c2c_settings")
        except Exception:  # noqa: BLE001
            return None


def _decl(key: str):
    S = _settings()
    if S is None:
        return None, None
    try:
        return S, S._REG.get(PREFIX + key)
    except Exception:  # noqa: BLE001
        return S, None


def _env_valid(S, key: str) -> bool:
    """An env value the settings layer would actually use (an invalid one is ignored there, so it must not lock the
    setting read-only in the UI either)."""
    decl = S._REG.get(PREFIX + key)
    raw = os.environ.get(getattr(decl, "env", "") or "", "")
    try:
        S._coerce(decl, raw)
        return True
    except Exception:  # noqa: BLE001
        return False


def env_locked() -> List[str]:
    out = []
    S = _settings()
    for k in KEYS:
        try:
            if S is not None and S.is_env_locked(PREFIX + k) and _env_valid(S, k):
                out.append(PREFIX + k)
        except Exception:  # noqa: BLE001
            pass
    return out


def _resolve(key: str) -> Any:
    if key == "mode" and killed():
        return "off"                       # kill switch: never parsed as a mode (no "invalid value" warning)
    S, decl = _decl(key)
    if decl is not None and decl.env:
        raw = os.environ.get(decl.env, "")
        if raw != "":
            try:
                return S._coerce(decl, raw)
            except Exception:  # noqa: BLE001 - invalid env value: ignored (S.get warns once)
                pass
    with _LOCK:
        if key in _STAGED:
            return _STAGED[key]
    if S is not None and decl is not None:
        try:
            return S.get(PREFIX + key)
        except Exception:  # noqa: BLE001
            pass
    return DEFAULTS[key]


def values() -> Dict[str, Any]:
    return {k: _resolve(k) for k in KEYS}


def epoch() -> int:
    with _LOCK:
        return _EPOCH[0]


def snapshot() -> Mapping[str, Any]:
    """Immutable per-prompt view. ``effective_mode``: ``repair`` degrades to ``detect`` when repair is unavailable."""
    v = values()
    if killed():
        v["mode"] = "off"
    eff = v["mode"]
    if eff == "repair" and not repair_available():
        eff = "detect"
    v["effective_mode"] = eff
    v["lanczosFloat"] = bool(v.get("lanczosFloat")) and lanczos_available()   # S5: off unless H1 + H5 + H6
    v["epoch"] = epoch()
    return MappingProxyType(v)


def stage(body: Dict[str, Any]) -> Tuple[Optional[Dict[str, Any]], Optional[Tuple[int, Dict[str, Any]]]]:
    """Validate + stage a POST body. Returns (changed, None) or (None, (status, error_body))."""
    if not isinstance(body, dict):
        return None, (400, {"error": "body must be a JSON object", "field": ""})
    changed: Dict[str, Any] = {}
    locked = set(env_locked())
    for k, raw in body.items():
        if k not in POSTABLE:
            return None, (400, {"error": "unknown field", "field": k})
        if PREFIX + k in locked:
            return None, (409, {"error": "env_locked", "field": k})
        S, decl = _decl(k)
        try:
            val = S._coerce(decl, raw) if (S is not None and decl is not None) else raw
        except Exception as exc:  # noqa: BLE001
            return None, (400, {"error": str(exc) or "invalid value", "field": k})
        if k == "mode" and val == "repair" and not repair_available():
            # r2 L-1: the same text as GET /config repairReason (names the missing hook)
            return None, (400, {"error": "repair_unavailable: " + (repair_reason() or REPAIR_REASON), "field": k})
        if k == "lanczosFloat" and val and not lanczos_available():
            return None, (400, {"error": "lanczos_float_unavailable", "field": k})
        changed[k] = val
    if not changed:                       # an empty body changes nothing: no new epoch
        return changed, None
    with _LOCK:
        _STAGED.update(changed)
        _EPOCH[0] += 1
    return changed, None


def reset_staged() -> None:
    with _LOCK:
        _STAGED.clear()


def config_body(hooks: Dict[str, bool], installed: bool) -> Dict[str, Any]:
    v = values()
    if killed():
        v["mode"] = "off"
    body = {"version": 1, "installed": bool(installed), "killed": killed(), "hooks": dict(hooks),
            "repairAvailable": repair_available(), "repairReason": repair_reason(),
            "lanczosFloatAvailable": lanczos_available(), "lanczosFloatReason": lanczos_reason(),
            # S3 routes (POST /classes, GET /registry) are built: the UI shows "Ignore this node type"
            "classesAvailable": CLASSES_AVAILABLE, "registryAvailable": REGISTRY_AVAILABLE}
    body.update({k: v[k] for k in POSTABLE})
    body["epoch"] = epoch()
    body["env_locked"] = env_locked()
    return body
