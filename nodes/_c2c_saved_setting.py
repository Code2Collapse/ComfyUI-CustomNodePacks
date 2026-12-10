"""Read a C2C setting from any pack, without CustomNodePacks' registry (L3.02, design: docs/research/
L3_settings_secrets_audit.md section S9). Canonical copy in ComfyUI-CustomNodePacks/nodes/; the other packs ship a
byte-identical copy (tools/sync_vendored.py group py-saved-setting) because each pack must work alone.

    get(setting_id, default, env=None, parse=None)

= the environment variable ``env`` when it is set (its old meaning: ``parse`` turns the raw string into a value; a
value that does not parse is ignored), else the user's saved value in ``user/default/comfy.settings.json`` (re-read
only when the file changes), else ``default``. Never raises: a missing ComfyUI, a broken file or a wrong type gives
the default. A saved value of the wrong type (a bool for a number setting, a string that is not a number, ...) gives
the default and logs one warning per (setting, value) pair (L9.460).
"""
from __future__ import annotations

import json
import logging
import os
import threading
import time
from typing import Any, Callable, Optional

_CACHE: dict = {"path": None, "mtime": None, "data": {}}
_LOCK = threading.Lock()
_SETTLE_NS = 1_000_000_000   # a file changed less than 1 s ago is always re-read (coarse filesystem clocks)
_WARNED: set = set()
_LOG = logging.getLogger(__name__)


def _invalid(setting_id: str, val: Any, default: Any) -> Any:
    """Warn once per (setting, bad value), then give the default."""
    try:
        shown = repr(val)[:200]
    except Exception:  # noqa: BLE001 - an odd repr must not break a read
        shown = "?"
    key = (setting_id, type(val).__name__, shown)
    with _LOCK:
        first = key not in _WARNED
        _WARNED.add(key)
    if first:
        _LOG.warning("[C2C] setting %s: saved value %s (%s) is invalid, using the default %r",
                     setting_id, shown, key[1], default)
    return default


def _settings_path() -> Optional[str]:
    try:
        import folder_paths  # type: ignore
        base = folder_paths.get_user_directory()
    except Exception:  # noqa: BLE001 - outside ComfyUI
        return None
    return os.path.join(base, "default", "comfy.settings.json") if base else None


def _saved() -> dict:
    path = _settings_path()
    if not path:
        return {}
    try:
        st = os.stat(path)
    except OSError:
        return {}
    mtime = (st.st_mtime_ns, st.st_ctime_ns, st.st_size)
    with _LOCK:
        if _CACHE["path"] == path and _CACHE["mtime"] == mtime:
            return _CACHE["data"]
        try:
            with open(path, encoding="utf-8") as fh:
                data = json.load(fh)
            data = data if isinstance(data, dict) else {}
        except Exception:  # noqa: BLE001 - a broken file means nothing saved
            data = {}
        settled = abs(time.time_ns() - st.st_mtime_ns) > _SETTLE_NS
        _CACHE.update(path=path, mtime=mtime if settled else None, data=data)
        return data


def get(setting_id: str, default: Any, env: Optional[str] = None,
        parse: Optional[Callable[[str], Any]] = None) -> Any:
    if env:
        raw = os.environ.get(env)
        if raw is not None and raw != "":
            try:
                return parse(raw) if parse else raw
            except Exception:  # noqa: BLE001 - an unparsable variable is ignored, as the old reads did
                pass
    val = _saved().get(setting_id, None)
    if val is None:
        return default
    if isinstance(default, bool):
        return val if isinstance(val, bool) else _invalid(setting_id, val, default)
    if isinstance(default, (int, float)):
        if isinstance(val, bool):  # bool is an int subclass: True would become 1 (L9.460)
            return _invalid(setting_id, val, default)
        try:
            return type(default)(val)
        except (TypeError, ValueError, OverflowError):
            return _invalid(setting_id, val, default)
    if isinstance(val, type(default)) or default is None:
        return val
    return _invalid(setting_id, val, default)
