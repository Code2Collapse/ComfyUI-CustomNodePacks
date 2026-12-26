"""L9.643 - universal repair (design docs/design/L9.605/README.md section 14; owner 2026-12-23: "16-bit across all
nodes ... within seconds"; overrides D2's allow-list-only rule).

A node class that is NOT in ``rescue.ALLOW`` is repaired in ``repair`` mode (setting ``universal``, default on) when it
passes the static exclusions (``eligibility``, fail-closed, cached per class) and the run-time gates in
``hooks._repair_universal``. Strategies are the shipped ones with an unknown-node twist: R3 / R5 run without a bias and
are then mean-matched to pass 0 (the node's look never moves, only sub-LSB detail is added); R7 for HDR. Every run is
verified against pass 0 (``rescue.envelope_check``); a class is qualified only after ``U_QUALIFY`` good runs, each of
which also re-plays pass 0 once to catch non-deterministic nodes. Qualification state lives in memory and in
``<user dir>/c2c/precision_universal.json`` (written only when a state changes).
"""
from __future__ import annotations

import contextvars
import inspect
import json
import logging
import os
import re
import tempfile
import sys
import threading
from typing import Any, Dict, List, Optional, Tuple

import torch

from . import detect, registry, rescue

log = logging.getLogger("C2C.PrecisionGuard")

LSB = rescue.LSB
U_PASS0_MAX_S = 1.0          # 14.4: a node whose plain call took longer is never re-run universally ("slow")
U_FREE_S = 0.25              # 14.4: an estimated repair of at most this many seconds passes the maxCostX gate (a
                             # ratio on a millisecond node is noise; the owner asked for "within seconds")
U_PRIOR_X = 1.2              # 14.4: cost of one extra pass of an unknown class (pass 0 = 1); learned values win above it
U_QUALIFY = 2                # 14.5: good runs (replay + envelope + gain) before a class + strategy is qualified
U_GAIN_MIN = 0.05            # 14.7: at least 5 % of the samples must gain sub-8-bit detail
U_NOGAIN_DROP = 2            # 14.5: runs below U_GAIN_MIN before the strategy is dropped for the class
U_SHIFT_MAX_LSB = 1.5        # 14.6: a mean-match shift above this = a clear failure
U_N = {"fast": 2, "balanced": 4, "max": 16}
STATE_REL = ("c2c", "precision_universal.json")
MAX_CLASSES = 2000
SALT = ("universal",)
# A plain Entry for the shared helpers (memory gate, R7): no bias, no static ceiling (ceiling_bits is never claimed).
ENTRY = rescue.Entry(n_q=0, input_cast="float", bias_lsb=0.0, overhead_x=U_PRIOR_X)

# ── static exclusions (14.3) ────────────────────────────────────────────────────────────────────────────────────
MODEL_TYPES = frozenset({"MODEL", "CLIP", "VAE", "CLIP_VISION", "CLIP_VISION_OUTPUT", "CONTROL_NET", "UPSCALE_MODEL",
                         "STYLE_MODEL", "GLIGEN", "LATENT", "CONDITIONING", "NOISE", "SAMPLER", "SIGMAS", "GUIDER",
                         "PHOTOMAKER", "INSTANTID", "IPADAPTER", "BBOX_DETECTOR", "SEGM_DETECTOR", "SAM_MODEL"})
NETWORK_INPUTS = frozenset({"api_key", "apikey", "token", "url", "endpoint", "base_url", "api_url", "host", "webhook",
                            "auth_token", "access_token", "server_url"})
NETWORK_WORDS = frozenset({"api", "http", "https", "request", "requests", "upload", "download", "openai", "gemini",
                           "claude", "anthropic", "gpt", "llm", "ollama", "replicate", "fal", "kling", "runway",
                           "luma", "ideogram", "recraft", "stability", "cloud", "remote", "webhook", "discord",
                           "telegram"})
IO_WORDS = frozenset({"save", "preview", "write", "export", "load", "upload", "show", "display"})
RANDOM_WORDS = ("seed", "noise", "random")
_WORD = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+")

_ELIG: Dict[Any, Optional[str]] = {}
_ELIG_LOCK = threading.Lock()


def words(s: Any) -> List[str]:
    """Lower-case words of a class name / module / category ("HTTPRequestImage" -> http, request, image)."""
    return [w.lower() for w in _WORD.findall(str(s or ""))]


def word_set(s: Any) -> set:
    """``words`` plus every joined pair of neighbours, so a vendor split by the case rule is still one word
    ("OpenAIImageEdit" -> open, ai, ... and openai)."""
    w = words(s)
    return set(w) | {a + b for a, b in zip(w, w[1:])}


def _input_specs(cls) -> List[Tuple[str, str]]:
    it = cls.INPUT_TYPES() if hasattr(cls, "INPUT_TYPES") else {}
    out = []
    for section in ("required", "optional"):
        for name, spec in (it.get(section) or {}).items():
            t = spec[0] if isinstance(spec, (tuple, list)) and spec else spec
            out.append((str(name), detect._type_name(t)))
    return out


def _has_fingerprint(cls) -> bool:
    """Core's own test (execution.py:81-86, READ 0.46.3): a V3 class overriding ``fingerprint_inputs`` or any class
    with ``IS_CHANGED``."""
    try:
        from comfy_api.internal import _ComfyNodeInternal, first_real_override  # type: ignore
        if isinstance(cls, type) and issubclass(cls, _ComfyNodeInternal) \
                and first_real_override(cls, "fingerprint_inputs") is not None:
            return True
    except ImportError:
        pass
    return hasattr(cls, "IS_CHANGED")


def _static_reason(class_type: str, cls) -> Optional[str]:
    if getattr(cls, "OUTPUT_NODE", False):
        return "output"
    if getattr(cls, "API_NODE", False):
        return "api"
    mod = str(getattr(cls, "__module__", "") or "")
    if mod.replace("\\", "/").replace("/", ".").split(".")[0].startswith("comfy_api_nodes") \
            or ".comfy_api_nodes" in mod or mod.startswith("comfy_api_nodes"):
        return "api"
    cat = getattr(cls, "CATEGORY", "") or ""
    cat_words = words(cat)
    if "api" in cat_words:
        return "api"
    if getattr(cls, "NOT_IDEMPOTENT", False):
        return "impure"
    if getattr(cls, "INPUT_IS_LIST", False):
        return "list"
    oil = getattr(cls, "OUTPUT_IS_LIST", None)
    if oil and any(bool(x) for x in oil):
        return "list"
    specs = _input_specs(cls)
    for name, tn in specs:
        low = name.lower()
        if any(w in low for w in RANDOM_WORDS):
            return "impure"
        if low in NETWORK_INPUTS:
            return "network"
        if tn in MODEL_TYPES or "MODEL" in tn:
            return "model"
    name_words = word_set(class_type)
    if name_words & NETWORK_WORDS or word_set(mod) & NETWORK_WORDS or word_set(cat) & NETWORK_WORDS:
        return "network"
    if name_words & IO_WORDS:
        return "io"
    if _has_fingerprint(cls):
        return "fingerprint"
    se = source_side_effect(cls)
    if se:
        return se
    if rescue._is_async(cls, cls):
        return "async"
    outs, img_in, _vid = detect.slots(cls)
    if not img_in:
        return "no_image_input"
    if not outs:
        return "no_image_output"
    return None



# ── side effects (14.3b, verifier r1: a neutral-named file writer was re-run) ─────────────────────────────────────
# Two fail-closed layers. (1) STATIC: the source of the class's FUNCTION (V3: ``execute``) is scanned for writer /
# network / process calls; no readable source = excluded. (2) RUN TIME: pass 0 of every universal candidate runs
# under a ``sys.addaudithook`` sentinel (installed once, on the first universal pass; a no-op outside a watched
# call). Any write-mode open, file-system change, socket, subprocess or URL request during pass 0 marks the class
# ``side_effect`` (persisted) BEFORE any re-call, so it is never called a second time; re-calls are watched too.
# Not covered (documented): a C extension writing without a Python open (e.g. cv2.imwrite) inside a HELPER the static
# scan does not see.
_SRC_SIDE = re.compile(
    r"\b(imwrite|VideoWriter|tofile|savez|savez_compressed|save_image|save_file|write_bytes|write_text|"
    r"urlopen|urlretrieve|requests|httpx|aiohttp|subprocess|Popen|system|socket|sqlite3|"
    r"shutil|makedirs|mkdir|remove|unlink|rename|replace_file)\b"
    r"|\.save\s*\(|\.write\s*\(|\.dump\s*\(|\bopen\s*\(")
_AUDIT_EVENTS = frozenset({
    "os.remove", "os.rename", "os.replace", "os.mkdir", "os.rmdir", "os.truncate", "os.symlink", "os.link",
    "os.chmod", "os.chown", "os.utime", "os.system", "os.exec", "os.spawn", "os.posix_spawn", "os.startfile",
    "os.kill", "os.putenv", "os.unsetenv", "shutil.copyfile", "shutil.copymode", "shutil.copystat", "shutil.copytree",
    "shutil.move", "shutil.rmtree", "shutil.make_archive", "shutil.unpack_archive", "socket.connect", "socket.bind",
    "socket.sendto", "socket.sendmsg", "socket.getaddrinfo", "subprocess.Popen", "urllib.Request",
    "http.client.connect", "http.client.send", "ftplib.connect", "smtplib.connect", "sqlite3.connect",
    "tempfile.mkstemp", "tempfile.mkdtemp", "webbrowser.open"})
_W_FLAGS = getattr(os, "O_WRONLY", 1) | getattr(os, "O_RDWR", 2) | getattr(os, "O_CREAT", 0x40) \
    | getattr(os, "O_APPEND", 0x400) | getattr(os, "O_TRUNC", 0x200)
_WATCH: "contextvars.ContextVar[Optional[list]]" = contextvars.ContextVar("c2c_pg_universal_watch", default=None)
_HOOKED = [False]
_HOOK_LOCK = threading.Lock()


def source_side_effect(cls) -> Optional[str]:
    """"side_effect_src" when the class's run method source calls a writer / network / process API, "no_source" when
    the source cannot be read (fail-closed), else None."""
    fn_name = getattr(cls, "FUNCTION", None) or "execute"
    fn = getattr(cls, fn_name, None)
    if fn is None:
        return "no_source"
    try:
        src = inspect.getsource(inspect.unwrap(getattr(fn, "__func__", fn)))
    except (OSError, TypeError):
        return "no_source"
    # docstrings / comments may mention "save"; strip them roughly (a false positive only excludes, never re-runs)
    code = re.sub(r"#[^\n]*", "", src)
    code = re.sub(r'("""|\'\'\')[\s\S]*?\1', "", code)
    return "side_effect_src" if _SRC_SIDE.search(code) else None


def _audit(event: str, args) -> None:
    sink = _WATCH.get()
    if sink is None:
        return
    try:
        if event == "open":
            path, mode, flags = (tuple(args) + (None, None, None))[:3]
            write = (isinstance(mode, str) and any(c in mode for c in "wax+")) \
                or (isinstance(flags, int) and bool(flags & _W_FLAGS))
            if write:
                sink.append(f"open:{path!s:.120}")
        elif event in _AUDIT_EVENTS:
            sink.append(f"{event}")
    except Exception:  # noqa: BLE001 - an audit hook must never raise; fail closed
        sink.append(event)


def _install_hook() -> None:
    if _HOOKED[0]:
        return
    with _HOOK_LOCK:
        if not _HOOKED[0]:
            sys.addaudithook(_audit)
            _HOOKED[0] = True


class watch:
    """Context manager: side-effect events seen in this context (and threads that copy it) go to ``self.events``."""
    __slots__ = ("events", "_tok")

    def __init__(self):
        self.events: List[str] = []
        self._tok = None

    def __enter__(self):
        _install_hook()
        self._tok = _WATCH.set(self.events)
        return self

    def __exit__(self, *exc):
        _WATCH.reset(self._tok)
        return False


def side_effect(class_type: str, cls) -> Optional[str]:
    return _state(class_type, cls).get("side_effect")


def mark_side_effect(class_type: str, cls, events) -> None:
    what = ", ".join(sorted(set(str(e) for e in events))[:4])[:200] or "side effect"

    def f(st):
        if st.get("side_effect"):
            return False
        st["side_effect"] = what
        return True
    _change(class_type, cls, f)
    log.info("[precision] universal: %s has side effects (%s): never re-run", class_type, what)


def eligibility(class_type: str, cls) -> Optional[str]:
    """None = eligible for universal repair, else the exclusion reason (14.3). Fail-closed: an exception = "error".
    The allow-list, the (user-editable) deny list and the run-time ``side_effect`` mark (set after the first call,
    L9.654) are checked every call; the rest is cached per class."""
    why = _static_eligibility(class_type, cls)
    if why is None and side_effect(class_type, cls):
        return "side_effect"
    return why


def _static_eligibility(class_type: str, cls) -> Optional[str]:
    """``eligibility`` without the run-time ``side_effect`` mark."""
    if class_type in rescue.ALLOW:
        return "allowlisted"
    try:
        if registry.classify(class_type, cls) is not None:
            return "deny"
    except Exception:  # noqa: BLE001
        return "error"
    key = (class_type, cls)
    try:
        with _ELIG_LOCK:
            if key in _ELIG:
                return _ELIG[key]
    except TypeError:
        return "error"
    try:
        why = _static_reason(class_type, cls)
    except Exception:  # noqa: BLE001 - fail closed
        why = "error"
    with _ELIG_LOCK:
        _ELIG[key] = why
    return why


def class_for(class_type: str):
    """The live class of ``class_type`` from core's ``nodes.NODE_CLASS_MAPPINGS`` (as the cache code sees it), or None."""
    import sys
    for modname in ("comfy_execution.caching", "execution"):
        m = sys.modules.get(modname)
        nm = getattr(m, "nodes", None) if m is not None else None
        mp = getattr(nm, "NODE_CLASS_MAPPINGS", None)
        if isinstance(mp, dict):
            return mp.get(class_type)
    return None


def salt_ok(class_type: str) -> bool:
    """H5 (14.9): salt this node? An unresolvable class is salted (over-approximation, design 4.1).
    A class marked ``side_effect`` at run time stays salted: dropping the salt would change its cache key and run the
    file writer once more on unchanged inputs (L9.654)."""
    if class_type in rescue.ALLOW:
        return False
    cls = class_for(class_type)
    if cls is None:
        return True
    return _static_eligibility(class_type, cls) is None


# ── qualification state (14.5, 14.8) ───────────────────────────────────────────────────────────────────────────
_LOCK = threading.Lock()
_WRITE_LOCK = threading.Lock()
_STATE: Dict[str, Dict[str, Any]] = {}       # class_type -> {module, qualified, veto, no_gain, nondeterministic}
_RUN: Dict[Tuple[str, str], Dict[str, int]] = {}   # (class, sid) -> {"good": n, "nogain": n} (memory only)
_LOADED = [False]


STATE_ENV = "C2C_PRECISION_UNIVERSAL_STATE"   # "off" = memory only; a path = use that file (tests)


def state_path() -> Optional[str]:
    """The persisted state file, or None (memory only). Only inside a running ComfyUI server (``PromptServer.instance``
    set), so test drivers and scripts never write into a real user directory; ``C2C_PRECISION_UNIVERSAL_STATE`` =
    ``off`` disables it, a path overrides it."""
    env = os.environ.get(STATE_ENV, "").strip()
    if env.lower() in ("0", "off", "none"):
        return None
    if env:
        return env
    try:
        import sys
        srv = sys.modules.get("server")
        if getattr(getattr(srv, "PromptServer", None), "instance", None) is None:
            return None
        import folder_paths  # type: ignore
        return os.path.join(folder_paths.get_user_directory(), *STATE_REL)
    except Exception:  # noqa: BLE001 - outside ComfyUI: memory only
        return None


def _blank(module: str) -> Dict[str, Any]:
    return {"module": module, "qualified": set(), "veto": set(), "no_gain": set(), "nondeterministic": False,
            "side_effect": None}


def _load() -> None:
    with _LOCK:
        if _LOADED[0]:
            return
        _LOADED[0] = True
    path = state_path()
    if not path or not os.path.isfile(path):
        return
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        classes = data.get("classes") if isinstance(data, dict) and data.get("version") == 1 else None
        if not isinstance(classes, dict):
            return
        loaded = {}
        for ct, e in list(classes.items())[:MAX_CLASSES]:
            if not isinstance(ct, str) or not isinstance(e, dict):
                continue
            st = _blank(str(e.get("module") or ""))
            for k in ("qualified", "veto", "no_gain"):
                v = e.get(k)
                if isinstance(v, list):
                    st[k] = {str(s) for s in v if isinstance(s, str)}
            st["nondeterministic"] = bool(e.get("nondeterministic"))
            se = e.get("side_effect")
            st["side_effect"] = str(se)[:200] if se else None
            loaded[ct] = st
        with _LOCK:
            for ct, st in loaded.items():
                _STATE.setdefault(ct, st)
    except Exception as exc:  # noqa: BLE001 - a broken file is ignored (logged), never fatal
        log.warning("[precision] %s unreadable, ignored: %s", path, exc)


def _dump() -> Dict[str, Any]:
    with _LOCK:
        classes = {ct: {"module": st["module"], "qualified": sorted(st["qualified"]), "veto": sorted(st["veto"]),
                        "no_gain": sorted(st["no_gain"]), "nondeterministic": bool(st["nondeterministic"]),
                        "side_effect": st.get("side_effect")}
                   for ct, st in sorted(_STATE.items())[:MAX_CLASSES]}
    return {"version": 1, "classes": classes}


def _save() -> None:
    path = state_path()
    if not path:
        return
    with _WRITE_LOCK:
        try:
            d = os.path.dirname(path)
            os.makedirs(d, exist_ok=True)
            fd, tmp = tempfile.mkstemp(prefix=".precision_universal.", suffix=".tmp", dir=d)
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    json.dump(_dump(), fh, indent=2, sort_keys=True)
                    fh.flush()
                    os.fsync(fh.fileno())
                os.replace(tmp, path)
            except BaseException:
                try:
                    os.unlink(tmp)
                except OSError:
                    pass
                raise
        except Exception as exc:  # noqa: BLE001 - persistence is optional; memory state stays
            log.warning("[precision] could not write %s: %s", path, exc)


def _module_of(cls) -> str:
    return str(getattr(cls, "__module__", "") or "")


def _state(class_type: str, cls) -> Dict[str, Any]:
    """The class's state (created when missing). A persisted entry of another module (another pack now provides the
    class name) is replaced."""
    _load()
    mod = _module_of(cls)
    with _LOCK:
        st = _STATE.get(class_type)
        if st is None or (st["module"] and mod and st["module"] != mod):
            st = _blank(mod)
            _STATE[class_type] = st
        return st


def _change(class_type: str, cls, fn) -> None:
    st = _state(class_type, cls)
    with _LOCK:
        changed = fn(st)
        if changed and len(_STATE) > MAX_CLASSES:
            _STATE.pop(next(iter(_STATE)), None)
    if changed:
        _save()


def nondeterministic(class_type: str, cls) -> bool:
    return bool(_state(class_type, cls)["nondeterministic"])


def mark_nondeterministic(class_type: str, cls) -> None:
    def f(st):
        if st["nondeterministic"]:
            return False
        st["nondeterministic"] = True
        return True
    _change(class_type, cls, f)


def dropped(class_type: str, cls, sid: str) -> bool:
    st = _state(class_type, cls)
    return sid in st["veto"] or sid in st["no_gain"] or rescue.is_vetoed(class_type, sid)


def qualified(class_type: str, cls, sid: str) -> bool:
    return sid in _state(class_type, cls)["qualified"]


def veto(class_type: str, cls, sid: str) -> None:
    rescue.veto(class_type, sid)

    def f(st):
        if sid in st["veto"]:
            return False
        st["veto"].add(sid)
        st["qualified"].discard(sid)
        return True
    _change(class_type, cls, f)


def note_marginal(class_type: str, cls, sid: str) -> None:
    with _LOCK:
        _RUN.pop((class_type, sid), None)
    if rescue.note_marginal(class_type, sid):
        veto(class_type, cls, sid)


def note_no_gain(class_type: str, cls, sid: str) -> bool:
    """True once the strategy is dropped for the class (``U_NOGAIN_DROP`` runs below ``U_GAIN_MIN``)."""
    with _LOCK:
        r = _RUN.setdefault((class_type, sid), {"good": 0, "nogain": 0})
        r["nogain"] += 1
        r["good"] = 0
        drop = r["nogain"] >= U_NOGAIN_DROP
    if drop:
        def f(st):
            if sid in st["no_gain"]:
                return False
            st["no_gain"].add(sid)
            st["qualified"].discard(sid)
            return True
        _change(class_type, cls, f)
    return drop


def note_good(class_type: str, cls, sid: str) -> bool:
    """A verified run with gain. Returns True when the class + strategy is (now) qualified."""
    rescue.note_good(class_type, sid)
    with _LOCK:
        r = _RUN.setdefault((class_type, sid), {"good": 0, "nogain": 0})
        r["good"] += 1
        r["nogain"] = 0
        q = r["good"] >= U_QUALIFY
    if q:
        def f(st):
            if sid in st["qualified"]:
                return False
            st["qualified"].add(sid)
            return True
        _change(class_type, cls, f)
    return qualified(class_type, cls, sid)


def forget(names) -> int:
    """POST /c2c/precision/universal ``forget``: drop the learned state of these classes ("all" = every class)."""
    _load()
    with _LOCK:
        if names == "all":
            n = len(_STATE)
            _STATE.clear()
            _RUN.clear()
        else:
            n = 0
            for ct in names:
                if _STATE.pop(ct, None) is not None:
                    n += 1
                for k in [k for k in _RUN if k[0] == ct]:
                    _RUN.pop(k, None)
    with rescue._LOCK:
        if names == "all":
            for k in [k for k in rescue._VETO if k[0] not in rescue.ALLOW]:
                rescue._VETO.discard(k)
        else:
            for k in [k for k in rescue._VETO if k[0] in set(names)]:
                rescue._VETO.discard(k)
    _save()
    return n


def reset() -> None:
    """Forget the in-memory state and re-read the file on next use (tests, ``rescue.reset_session``)."""
    with _LOCK:
        _STATE.clear()
        _RUN.clear()
        _LOADED[0] = False
    with _ELIG_LOCK:
        _ELIG.clear()


def body() -> Dict[str, Any]:
    """GET /c2c/precision/registry ``universal`` (appended)."""
    d = _dump()["classes"]
    with _ELIG_LOCK:
        excl = {}
        for (ct, _cls), why in _ELIG.items():
            if why is not None:
                excl[ct] = why
    return {"classes": d, "excluded": dict(sorted(excl.items())),
            "limits": {"pass0_max_s": U_PASS0_MAX_S, "prior_x": U_PRIOR_X, "qualify_runs": U_QUALIFY,
                       "gain_min": U_GAIN_MIN}}


def validate_forget(body) -> Tuple[Optional[Any], Optional[Dict[str, str]]]:
    if not isinstance(body, dict) or set(body) != {"forget"}:
        return None, {"error": "body must be {\"forget\": [class_type...] | \"all\"}", "field": ""}
    v = body["forget"]
    if v == "all":
        return "all", None
    if not isinstance(v, list) or len(v) > MAX_CLASSES or \
            not all(isinstance(n, str) and n.strip() and len(n) <= registry.MAX_NAME for n in v):
        return None, {"error": "must be a list of class_type strings or \"all\"", "field": "forget"}
    return [n.strip() for n in v], None


# ── strategies (14.4, 14.6, 14.7) ───────────────────────────────────────────────────────────────────────────────
def candidates(xs: Dict[str, torch.Tensor], p: Dict[int, torch.Tensor], in_hdr: bool) -> Tuple[str, ...]:
    if in_hdr:
        return ("R7",)
    if len(xs) == 1 and len(p) == 1:
        x = next(iter(xs.values()))
        p0 = next(iter(p.values()))
        if tuple(x.shape) == tuple(p0.shape):
            return ("R5", "R3")
    return ("R3",)


def resolve(sid: str, level: str) -> int:
    return U_N.get(level, 4) if sid == "R3" else 1


def calls_for(sid: str, n: int, r5_cached: bool) -> int:
    """Node calls INCLUDING pass 0, without the replay (R7: first try; ``max_calls_for`` adds its retry)."""
    if sid == "R3":
        return n
    if sid == "R5":
        return 1 if r5_cached else 1 + len(rescue.R5_HOLDS)
    if sid == "R7":
        return 2
    return 1


def gate_overhead(class_type: str, sid: str, dev: str) -> Tuple[float, str]:
    lv = rescue.learned_overhead(class_type, sid, dev)
    if lv is not None and lv > U_PRIOR_X + 1e-9:
        return lv, "learned"
    return U_PRIOR_X, "universal_prior"


def cost_free(t0_s: float, ov_x: float, calls: int) -> bool:
    """14.4: the estimated extra time (``(calls - 1) * ov_x * t0_s``) is within ``U_FREE_S``."""
    try:
        return max(0, int(calls) - 1) * float(ov_x) * float(t0_s) <= U_FREE_S + 1e-12
    except (TypeError, ValueError):
        return False


def replay_same(p: Dict[int, torch.Tensor], o: Dict[int, Any], key: str) -> bool:
    """Pass 0 re-played on the same inputs: bit-identical on the 4096 output samples (14.5)."""
    try:
        for i, t in p.items():
            r = o.get(i)
            if not isinstance(r, torch.Tensor) or tuple(r.shape) != tuple(t.shape) or r.dtype != t.dtype:
                return False
            if not torch.equal(detect.sample(t, f"{key}:{i}").cpu(), detect.sample(r, f"{key}:{i}").cpu()):
                return False
        return True
    except Exception:  # noqa: BLE001 - fail closed
        return False


def _mean_match(p: torch.Tensor, r: torch.Tensor, key: str) -> Tuple[torch.Tensor, float]:
    """(r shifted so its mean over pass-0-interior samples equals pass 0's, shift in LSB). Pass 0 kept where clipped."""
    ps = detect.sample(p, key).float().cpu()
    rs = detect.sample(r, key).float().cpu()
    inside = rescue._interior(ps) & torch.isfinite(rs)     # L9.654: a NaN sample must not turn the shift into NaN
    if int(inside.sum()) == 0:
        return torch.where(rescue._interior(p.float()), r, p.float()).clamp_(0, 1), 0.0
    s = float((ps[inside].double() - rs[inside].double()).mean())
    pf = p.float()
    out = torch.where(rescue._interior(pf), r + s, pf).clamp_(0, 1)
    return out, s / LSB


async def _run_r3(n: int, xs, p, call, key: str):
    pf = {i: t.float() for i, t in p.items()}
    acc = {i: t.clone() for i, t in pf.items()}
    lo = {i: detect.sample(t, f"{key}:{i}").float().cpu() for i, t in pf.items()}
    hi = {i: v.clone() for i, v in lo.items()}
    for k in range(1, n):
        d = (k / n) * LSB
        o = await call({name: x.float() + d for name, x in xs.items()})
        rescue._check_shape(o, p)
        for i in acc:
            of = o[i].float()
            acc[i].add_(of).sub_(d)
            s = detect.sample(of, f"{key}:{i}").float().cpu()
            torch.minimum(lo[i], s, out=lo[i])
            torch.maximum(hi[i], s, out=hi[i])
        del o
    out, shift, gains = {}, 0.0, []
    for i, a in acc.items():
        r, sh = _mean_match(p[i], a.div_(n), f"{key}:{i}")
        out[i] = r
        shift = sh if abs(sh) > abs(shift) else shift
        ps = detect.sample(pf[i], f"{key}:{i}").float().cpu()
        inside = rescue._interior(ps)
        ni = int(inside.sum())
        gains.append(float(((hi[i] - lo[i]) >= 0.5 * LSB)[inside].sum()) / ni if ni >= detect.MIN_INTERIOR else 0.0)
    return out, n, {"gain": round(min(gains), 4) if gains else 0.0, "shift_lsb": round(shift, 3)}


def _px(t: torch.Tensor, key: str) -> torch.Tensor:
    """[N, C] whole pixels at the 4096 sample positions (batch, row, column of the sample indices)."""
    idx = detect._indices(key, tuple(t.shape))
    if t.device.type != "cpu":
        idx = tuple(i.to(t.device) for i in idx)
    return t[idx[0], idx[1], idx[2], :]


async def _run_r5(class_type: str, values, xs, p, call, key: str):
    if len(xs) != 1 or len(p) != 1:
        raise rescue.RescueSkip("condition", "R5 needs one IMAGE input and one IMAGE output")
    name, x = next(iter(xs.items()))
    oi, p0 = next(iter(p.items()))
    _B, H, W, C = (int(v) for v in x.shape)
    if tuple(p0.shape) != tuple(x.shape) or H * W < 256 * C:
        raise rescue.RescueSkip("condition", "R5 needs a same-size output and >= 256 pixels per channel")
    ck = rescue.r5_key(class_type, values, xs)
    calls = 1
    with rescue._LOCK:
        lut = rescue._R5_CACHE.get(ck) if ck is not None else None
        if lut is not None:
            rescue._R5_CACHE.move_to_end(ck)
    if lut is None:
        luts, spread = [], 0.0
        for h in rescue.R5_HOLDS:
            img, k, c = rescue._r5_probe(H, W, C, h, x.device)
            o = await call({name: img})
            calls += 1
            t = o.get(oi)
            if not isinstance(t, torch.Tensor) or tuple(t.shape) != tuple(img.shape):
                raise rescue.RescueFailed("shape", "an R5 probe pass returned a different shape")
            y, sp = rescue._r5_lut(t, k, c, C)
            luts.append(y)
            spread = max(spread, sp)
        hold = float((luts[0] - luts[1]).abs().max()) / LSB
        if not (hold <= rescue.R5_HOLD_TOL_LSB + 1e-6 and spread <= rescue.R5_HOLD_TOL_LSB + 1e-6):
            raise rescue.RescueFailed("not_pointwise", f"R5 probe: not per-channel pointwise (hold {hold:.2f}, "
                                                       f"spread {spread:.2f} LSB)")
        lut = luts[0]
        if ck is not None:
            with rescue._LOCK:
                rescue._R5_CACHE[ck] = lut
                while len(rescue._R5_CACHE) > rescue.R5_CACHE_MAX:
                    rescue._R5_CACHE.popitem(last=False)
    left = lut[:, :-1]
    steps = (lut[:, 1:] - left).abs()[(left > 0) & (left < 1)]
    step = float(steps.max()) / LSB if steps.numel() else 0.0
    if step > rescue.R5_MAX_STEP_LSB + 1e-3:
        raise rescue.RescueSkip("condition", f"R5: the curve is too steep for a verified repair ({step:.1f} LSB)")
    # knots (14.6): grid k/255 (the node casts its input to 8 bit) or the probe points (float input) - the one that
    # fits pass 0 better on the sampled pixels after the mean match
    k_px = f"{key}:{oi}"
    xp = _px(x, k_px).float().view(1, 1, -1, C)
    pp = _px(p0, k_px).float().view(1, 1, -1, C)
    best = None
    for grid in (True, False):
        y = rescue._r5_apply(xp, pp, lut, grid, 0.0)
        ins = rescue._interior(pp)
        if int(ins.sum()) == 0:
            continue
        sh = float((pp[ins].double() - y[ins].double()).mean())
        rms = float(((pp[ins].double() - y[ins].double() - sh) ** 2).mean().sqrt())
        if best is None or rms < best[0]:
            best = (rms, grid, sh)
    if best is None:
        raise rescue.RescueSkip("condition", "R5: no interior pixels")
    _rms, grid, sh = best
    off = sh / LSB
    r = rescue._r5_apply(x, p0, lut, grid, off)
    # gain (14.7): the interpolated value vs the LUT at the lower knot, on the sampled pixels
    pos = xp.clamp(0, 1) * 255.0
    if grid:
        xs_snap = torch.floor(pos) / 255.0
    else:
        xs_snap = ((torch.floor(pos - rescue.R5_DELTA).clamp_(min=0) + rescue.R5_DELTA) / 255.0).clamp_(max=1.0)
        xs_snap = torch.where(pos < rescue.R5_DELTA, xp, xs_snap)
    y_in = rescue._r5_apply(xp, pp, lut, grid, off)
    y_kn = rescue._r5_apply(xs_snap, pp, lut, grid, off)
    ins = rescue._interior(pp)
    ni = int(ins.sum())
    gain = float(((y_in - y_kn).abs() >= 0.1 * LSB)[ins].sum()) / ni if ni >= detect.MIN_INTERIOR else 0.0
    return {oi: r}, calls, {"gain": round(gain, 4), "shift_lsb": round(off, 3), "knots": "grid" if grid else "probe"}


async def _run_r7(xs, p, call, max_calls, key: str):
    rep, calls = await rescue.run("R7", 1, ENTRY, xs, p, call, max_calls=max_calls)
    gains = []
    for i, t in p.items():
        ps = detect.sample(t.float(), f"{key}:{i}").float().cpu()
        rs = detect.sample(rep[i].float(), f"{key}:{i}").float().cpu()
        clipped = (ps <= 0) | (ps >= 1)
        gains.append(float((clipped & ((rs - ps).abs() >= LSB)).sum()) / float(ps.numel()))
    return rep, calls, {"gain": round(min(gains), 4) if gains else 0.0, "shift_lsb": 0.0}


async def run(sid: str, n: int, class_type: str, values, xs, p, call, max_calls: Optional[int] = None):
    """(repaired IMAGE outputs, node calls incl. pass 0, extra {gain, shift_lsb, ...}). ``p`` is never modified."""
    key = f"{class_type}|env"
    if sid == "R3":
        return await _run_r3(n, xs, p, call, key)
    if sid == "R5":
        return await _run_r5(class_type, values, xs, p, call, key)
    if sid == "R7":
        return await _run_r7(xs, p, call, max_calls, key)
    raise rescue.RescueFailed("error", f"unknown universal strategy {sid}")


def shift_ok(extra: Dict[str, Any]) -> bool:
    try:
        return abs(float(extra.get("shift_lsb") or 0.0)) <= U_SHIFT_MAX_LSB + 1e-9
    except (TypeError, ValueError):
        return False

