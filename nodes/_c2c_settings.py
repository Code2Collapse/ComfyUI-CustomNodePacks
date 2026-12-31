"""C2C settings registry (L3.01, slice S3 of docs/research/L3_settings_secrets_audit.md).

ONE typed declaration per setting a backend reads: id, type, default, limits / options, tooltip, panel group, pack,
the environment variable that overrides it (env-locked), the code that consumes it. ``get(id)`` resolves

    environment (when the setting names one, parsed to its type)  ->  the user's saved value (comfy.settings.json,
    validated: a bad value falls back to the default with one warning)  ->  the declared default

``GET /c2c/settings/schema`` publishes the declarations (no values, never a secret) for js/_c2c_settings_registry.js,
which registers every id the page has not registered yet (fe 1.53.10: extension ``init`` hooks are awaited before the
graph loads; verified in the audit, section 0). ``GET /c2c/settings/effective`` (this machine only) returns the
resolved values and which ones are env-locked. Setting ids are persistence keys: never rename one.

Secrets are NOT settings (S4, the secret hub): a declaration with secret=True is refused.
"""
from __future__ import annotations

import json
import logging
import os
import threading
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

LOG = logging.getLogger("C2C.Settings")
TYPES = ("boolean", "number", "slider", "combo", "text")


@dataclass(frozen=True)
class Setting:
    id: str
    type: str
    default: Any
    name: str
    group: Sequence[str]                      # panel path under "C2C", e.g. ("Video", "Colour Management")
    pack: str = "ComfyUI-CustomNodePacks"
    tooltip: str = ""
    options: Sequence[str] = ()
    min: Optional[float] = None
    max: Optional[float] = None
    step: Optional[float] = None
    env: Optional[str] = None                 # environment variable that overrides (locks) it
    restart: bool = False                     # takes effect after a restart only
    consumer: str = ""                        # "module:function" that reads it (lint: L3.05)
    secret: bool = False


_REG: Dict[str, Setting] = {}
_LOCK = threading.Lock()
_SETTLE_NS = 1_000_000_000
_SAVED: Dict[str, Any] = {"path": None, "mtime": None, "data": {}}
_WARNED: set = set()


def register(*settings: Setting) -> None:
    """Declare settings. Re-declaring an id with the same declaration is a no-op; a different one is an error."""
    for s in settings:
        if s.secret:
            raise ValueError(f"{s.id}: secrets are not settings (use the secret hub)")
        if s.type not in TYPES:
            raise ValueError(f"{s.id}: unknown type {s.type!r}")
        if s.type == "combo" and s.default not in s.options:
            raise ValueError(f"{s.id}: default {s.default!r} is not one of its options")
        with _LOCK:
            old = _REG.get(s.id)
            if old is not None and old != s:
                raise ValueError(f"{s.id}: declared twice with different values")
            _REG[s.id] = s


def declared() -> List[Setting]:
    with _LOCK:
        return list(_REG.values())


def _settings_path(user: str = "default") -> Optional[str]:
    try:
        import folder_paths  # type: ignore
        base = folder_paths.get_user_directory()
    except Exception:  # noqa: BLE001 - outside ComfyUI
        return None
    return os.path.join(base, user, "comfy.settings.json") if base else None


def _saved(user: str = "default") -> Dict[str, Any]:
    """The user's comfy.settings.json, re-read only when the file changes."""
    path = _settings_path(user)
    if not path or not os.path.isfile(path):
        return {}
    try:
        st = os.stat(path)
        mtime = (st.st_mtime_ns, st.st_ctime_ns, st.st_size)
        if _SAVED["path"] == path and _SAVED["mtime"] == mtime:
            return _SAVED["data"]
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        data = data if isinstance(data, dict) else {}
        # A file written a moment ago can be written again within one tick of a coarse filesystem clock, with the
        # same stamp and size: such a read is not trusted for the next call.
        settled = abs(time.time_ns() - st.st_mtime_ns) > _SETTLE_NS
        _SAVED.update(path=path, mtime=mtime if settled else None, data=data)
        return data
    except Exception as exc:  # noqa: BLE001 - a broken file means "nothing saved", said once
        if path not in _WARNED:
            _WARNED.add(path)
            LOG.warning("C2C settings: could not read %s (%s); using defaults", path, exc)
        return {}


def _coerce(s: Setting, value: Any) -> Any:
    """``value`` as the setting's type, or raise ValueError."""
    if s.type == "boolean":
        if isinstance(value, bool):
            return value
        if isinstance(value, str) and value.strip().lower() in ("1", "true", "yes", "on", "0", "false", "no", "off"):
            return value.strip().lower() in ("1", "true", "yes", "on")
        raise ValueError("not a boolean")
    if s.type in ("number", "slider"):
        if isinstance(value, bool):
            raise ValueError("not a number")
        v = float(value)
        if v != v:
            raise ValueError("not a number")
        if (s.min is not None and v < s.min) or (s.max is not None and v > s.max):
            raise ValueError(f"outside [{s.min}, {s.max}]")
        return int(v) if isinstance(s.default, int) and v.is_integer() else v
    if s.type == "combo":
        v = str(value)
        if v in s.options:
            return v
        for o in s.options:                # environment values were often matched case-insensitively
            if o.lower() == v.strip().lower():
                return o
        raise ValueError(f"not one of {list(s.options)}")
    return "" if value is None else str(value)


def is_env_locked(setting_id: str) -> bool:
    s = _REG.get(setting_id)
    return bool(s and s.env and os.environ.get(s.env, "") != "")


def get(setting_id: str, user: str = "default") -> Any:
    """Environment -> saved -> default (see the module doc). An undeclared id raises KeyError."""
    s = _REG[setting_id]
    if s.env:
        raw = os.environ.get(s.env, "")
        if raw != "":
            try:
                return _coerce(s, raw)
            except ValueError as exc:
                _warn_once(f"env:{s.id}", "C2C settings: %s=%r is not valid for %s (%s); ignored", s.env, raw, s.id, exc)
    data = _saved(user)
    if s.id in data:
        try:
            return _coerce(s, data[s.id])
        except ValueError as exc:
            _warn_once(f"saved:{s.id}", "C2C settings: saved %s=%r is not valid (%s); using the default %r",
                       s.id, data[s.id], exc, s.default)
    return s.default


def _warn_once(key: str, msg: str, *args) -> None:
    if key not in _WARNED:
        _WARNED.add(key)
        LOG.warning(msg, *args)


def schema() -> List[Dict[str, Any]]:
    """The front end's view of every declaration (no values)."""
    out = []
    for s in sorted(declared(), key=lambda x: x.id):
        d = {"id": s.id, "name": s.name, "type": s.type, "defaultValue": s.default,
             "category": ["C2C", *s.group], "tooltip": s.tooltip, "pack": s.pack}
        if s.options:
            d["options"] = list(s.options)
        attrs = {k: v for k, v in (("min", s.min), ("max", s.max), ("step", s.step)) if v is not None}
        if attrs:
            d["attrs"] = attrs
        if s.env:
            d["env"] = s.env
        if s.restart:
            d["restart"] = True
        out.append(d)
    return out


def effective(user: str = "default") -> List[Dict[str, Any]]:
    return [{"id": s.id, "value": get(s.id, user), "env_locked": is_env_locked(s.id), "env": s.env}
            for s in sorted(declared(), key=lambda x: x.id)]


def register_routes(server) -> None:
    from aiohttp import web

    routes = server.routes

    @routes.get("/c2c/settings/schema")
    async def _schema(_request):  # noqa: ANN001 - declarations only, no values, no secrets
        return web.json_response({"settings": schema()})

    @routes.get("/c2c/settings/effective")
    async def _effective(request):  # noqa: ANN001
        try:
            from ._local_ui_guard import refuse_remote
            denied = refuse_remote(request, "C2C settings")
            if denied is not None:
                return denied
        except Exception:  # noqa: BLE001 - no guard, no values
            return web.json_response({"error": "unavailable"}, status=503)
        user = request.headers.get("comfy-user") or "default"
        user = user if user.replace("-", "").replace("_", "").isalnum() else "default"
        return web.json_response({"settings": effective(user)})


# ── declarations (slice 1: the settings a backend already reads; each mirrors its JS declaration exactly) ──────────
register(
    Setting("c2c.saveVideo.naming", "combo", "Folder Version Incrementer", "Save Video file naming",
            ("Video", "Save"), options=("Folder Version Incrementer", "ComfyUI counter"),
            consumer="nodes.c2c_video.save_encode:effective_naming"),
    Setting("c2c.video.cm.ocioConfig", "text", "", "OCIO config file (used when $OCIO is not set)",
            ("Video", "Colour Management"), consumer="nodes.c2c_video.save_ocio:_setting"),
    Setting("c2c.video.cm.builtinConfig", "combo", "studio (latest)", "Built-in OCIO config",
            ("Video", "Colour Management"),
            options=("studio (latest)", "cg (latest)", "studio ACES 1.3", "cg ACES 1.3"),
            consumer="nodes.c2c_video.save_ocio:_setting"),
    Setting("c2c.video.cm.processing", "combo", "Auto", "Processing", ("Video", "Colour Management"),
            options=("Auto", "Exact CPU", "OCIO GPU"), consumer="nodes.c2c_video.save_ocio:_setting"),
    Setting("c2c.video.cm.view", "text", "", "Display view (empty = the config's default)",
            ("Video", "Colour Management"), consumer="nodes.c2c_video.save_ocio:_setting"),
)

# slice 2: backend environment tunables that had no UI (audit section 3b, rec S); the variable still wins (env-locked)
register(
    Setting("c2c.models.neverDownload", "boolean", False, "Never download models",
            ("Models & Downloads",), env="C2C_NO_DOWNLOADS",
            tooltip="On: no node of CustomNodePacks, WanNodeExperiments, WanAnimatePreprocessV2 or GLM-Image "
                    "downloads model weights, even with its own 'Allow Download' ticked; nodes use "
                    "installed copies or their labelled model-free method and say which model is missing. Downloads "
                    "you start yourself (Model Browser) are not affected.",
            consumer="nodes._download_policy:never_download"),
    Setting("c2c.video.uploadMaxMB", "number", 20000, "Largest upload (MB)", ("Video", "Upload"),
            min=0, max=1000000, step=1, env="C2C_UPLOAD_MAX_MB",   # min 0: the variable always took any size
            tooltip="Biggest single file Load Video (C2C) / Load Images accept from the upload button.",
            consumer="nodes.c2c_video.media_upload:max_bytes"),
)

# slice 3 (audit 3b rec S/R): more environment-only switches get a setting; each variable still wins
register(
    Setting("c2c.insight.enabled", "boolean", True, "Per-node time and memory (Insight)", ("Diagnostics",),
            env="C2C_INSIGHT", restart=True,
            tooltip="Measures each node's run time and memory and shows it under the node. Off: the executor hook "
                    "is not installed at all.", consumer="nodes.insight:install"),
    Setting("c2c.matte.viewer", "boolean", True, "Matte viewer", ("Masks",), env="C2C_VIEWER",
            tooltip="The interactive viewer on Mask + Matting and the SAM nodes. Off: their plain widgets (picks as "
                    "a text box). A saved selection still applies, so results never change.",
            consumer="nodes.mask_matting._picks:viewer_enabled"),
    Setting("c2c.matte.livePreview", "boolean", True, "Live matte while running", ("Masks",),
            env="C2C_MASK_LIVE_PREVIEW",
            tooltip="While Mask + Matting runs, its viewer shows the matte of the newest finished frame and the "
                    "frame count (at most twice a second, one small frame). Off: the result only at the end.",
            consumer="nodes.mask_matting._live_preview:enabled"),
    Setting("c2c.models.fallbacks", "boolean", True, "Model-free fallbacks", ("Models & Downloads",),
            env="C2C_MODEL_FALLBACK",
            tooltip="When a mask / matting model is missing, run the labelled model-free method instead of stopping "
                    "with an error.", consumer="nodes.mask_matting._classic:fallback_allowed"),
    Setting("c2c.video.saveFfmpeg", "boolean", True, "Encode with FFmpeg", ("Video", "Save"), env="C2C_SAVE_FFMPEG",
            tooltip="Save Video (C2C) uses an installed FFmpeg for the codecs it supports (NVENC, ProRes, ...). Off: "
                    "always the built-in PyAV encoder.", consumer="nodes.c2c_video.save_ffmpeg:ffmpeg_for"),
    Setting("c2c.vault.ttlMinutes", "number", 480, "Unlock lasts (minutes)", ("Vault",), max=100000, step=1,   # no min: 0 or less always meant no expiry
            env="C2C_VAULT_TTL_MINUTES", restart=True,
            tooltip="How long an unlocked Vault stays unlocked. 0 = until ComfyUI restarts.",
            consumer="nodes.vault_node:_ttl_seconds"),
    Setting("c2c.matte.sam31Refine", "boolean", False, "SAM 3.1 refine pass", ("Masks",), env="MEC_SAM31_REFINE",
            tooltip="One extra refinement pass on SAM 3.1's mask logits (slower).",
            consumer="nodes.mask_matting.segmenters.sam31_backend:_sam31_refine_on"),
    Setting("c2c.matte.samEmbedCacheMB", "number", 0, "SAM 3: keep image results (MB)", ("Masks",),
            min=0, max=8192, step=64, env="C2C_SAM_EMBED_CACHE_MB",
            tooltip="RAM used to remember what SAM 3 worked out for recent pictures, so new clicks, words or "
                    "thresholds on the same picture skip its slowest step. Results do not change. Helps most on "
                    "slower graphics cards; try 256. 0 = off (default).",
            consumer="nodes.mask_matting._embed_cache:budget_bytes"),
    Setting("c2c.video.sourceProxy", "boolean", True, "Write a source proxy", ("Video", "Save"),
            env="C2C_SAVE_SOURCE_PROXY",
            tooltip="Save Video (C2C) also writes a small H.264 proxy of the clip for the player and review.",
            consumer="nodes.c2c_video.save_encode:proxy_disabled"),
    Setting("c2c.preview.noForce", "boolean", False, "Do not force sampler previews on", ("Previews",),
            env="C2C_NO_FORCE_PREVIEW", restart=True,
            tooltip="C2C switches ComfyUI's sampler previews on at start-up so long video runs show progress. On: "
                    "leave ComfyUI's own preview setting alone.",
            consumer="nodes._c2c_preview_guard:ensure_previews_enabled"),
    Setting("c2c.preview.videoFrame", "combo", "sweep", "Video preview frame", ("Previews",),
            options=("sweep", "middle", "first"), env="C2C_PREVIEW_VIDEO_FRAME", restart=True,
            tooltip="Which frame of a video latent the sampler preview shows. sweep: the next frame on every preview "
                    "(motion and temporal problems become visible); middle: one frame from the centre; first: frame "
                    "0, ComfyUI's own behaviour.", consumer="nodes._c2c_preview_guard:_video_frame_policy"),
    # the backend half of two switches the front end already declares (same id: one switch per feature)
    Setting("c2c.tensor_inspector.enabled", "boolean", True, "Tensor Inspector: enabled", ("Diagnostics",),
            env="C2C_TENSOR_INSPECTOR", restart=True,
            tooltip="Right-click a node -> 'Inspect tensor outputs'. Off also skips the executor hook that measures "
                    "every node's outputs (from the next start).", consumer="nodes.tensor_inspector:install"),
    Setting("c2c.seedvr2.preview", "boolean", True, "SeedVR2 preview", ("Video", "SeedVR2 preview"),
            env="C2C_SEEDVR2_PREVIEW",
            tooltip="Live before/after view on the SeedVR2 Video Upscaler. Off also stops wrapping the upscaler for "
                    "new runs (a module wrapped earlier stays wrapped until restart).",
            consumer="nodes.seedvr2_preview:enabled"),
    Setting("c2c.distributed.enabled", "boolean", True, "C2C Distributed (multi-GPU)", ("Multi-GPU",),
            env="C2C_DISTRIBUTED", restart=True,
            tooltip="Split work across several GPUs (C2C Distributed nodes). Off: the C2C Distributed nodes stop with "
                    "an error that says it is switched off, and models they patched earlier run as a normal single-GPU "
                    "call.", consumer="c2c_distributed:enabled"),
    Setting("c2c.distributed.idleUnloadS", "number", 0, "Unload idle GPU workers after (s)", ("Multi-GPU",),
            min=0, max=86400, step=1, env="C2C_DISTRIBUTED_IDLE_UNLOAD_S",
            tooltip="C2C Distributed keeps a model loaded on each extra GPU between runs. After this many idle "
                    "seconds it is unloaded to free VRAM; 0 = keep it loaded.",
            consumer="c2c_distributed.procmodel:idle_unload_seconds"),
    Setting("c2c.video.autoDecoder", "combo", "exact", "Automatic decoder may use", ("Video", "Load"),
            options=("exact", "fast", "gpu"), env="C2C_VIDEO_AUTO",
            tooltip="Load Video (C2C) with decoder 'auto': exact = always the exact reader (measured as fast on the "
                    "CPU); fast / gpu = allow the ffmpeg fast path (gpu: NVDEC) for large loads after a self-check.",
            consumer="nodes.c2c_video.fast_decode:plan_decoder"),
    # L9.262: the Frame Player's proxy threshold (docs/research/L9.262_frame_player_proxy_design.md)
    Setting("c2c.framePlayer.proxyAbove", "number", 120, "Frame Player: one proxy video above (frames)",
            ("Video", "Preview"), min=0, max=100000, step=1, env="C2C_FRAME_PLAYER_PROXY_ABOVE",
            tooltip="Clips longer than this reach the Video Frame Player as ONE small proxy video instead of a "
                    "picture per frame (bounded disk and browser memory). 0 = always one picture per frame.",
            consumer="nodes.video_frame_player:_proxy_above"),
    # L9.356: two memory budgets that were bare environment variables (the variable still wins when set)
    Setting("c2c.video.frameCacheMB", "number", 512, "Decoded frame cache (MB)", ("Video", "Load"),
            min=0, max=65536, step=64, env="C2C_FRAME_CACHE_MB",
            tooltip="RAM kept for recently decoded image-sequence frames, so overlapping window reads do not "
                    "decode the same files again. 0 = no cache.",
            consumer="c2c_core.video.reader:_frame_cache_budget"),
    Setting("c2c.video.pixelKeepMB", "number", 256, "Pixel readout: keep recent images (MB)", ("Video", "Preview"),
            min=0, max=65536, step=64, env="C2C_PIXEL_KEEP_MB",
            tooltip="RAM kept for the latest CPU images so a pixel readout click still answers after the run. "
                    "0 = weak references only (a click may answer 'gone').",
            consumer="nodes._pixel_refs:_keep_budget"),
)

# Node Identity (docs/node-identity.md): per-user title preferences. The admin rules are NOT settings (core's settings
# POST is not local-only): they live in $C2C_HOME/node_identity_policy.json, written only by the admin route.
register(
    Setting("c2c.nodeIdentity.hideTitles", "boolean", False, "Hide node titles", ("Canvas", "Node Identity"),
            tooltip="Hides the title text of every node (both renderers); the title bar, collapse button, badges and "
                    "status icons stay, and node sizes do not change. A node's own override (right-click -> Node "
                    "Identity) wins. Shortcut: Alt+Shift+T. The admin can turn the feature off.",
            consumer="nodes.node_identity.policy:effective_state"),
    Setting("c2c.nodeIdentity.hoverReveal", "boolean", True, "Show name and node type on hover",
            ("Canvas", "Node Identity"),
            tooltip="While titles are hidden, pointing at a node shows its name and its node type.",
            consumer="nodes.node_identity.policy:effective_state"),
)

# L9.605 Precision Guard (docs/design/L9.605/README.md section 3.1, NEON_CONTRACT section 1). Read once per prompt by
# the guard's snapshot. C2C_PRECISION=0 (or off) is the kill switch: nothing is installed. "repair" (S4) is opt-in and
# experimental; the float lanczos (S5, lanczosFloat) is ON by default since L9.635 (owner 2026-12-22) and changes the
# pixels of existing resize workflows; a saved false or C2C_PRECISION_LANCZOS=0 keeps it off.
_PG = ("Colour management",)
_PG_C = "nodes._precision_guard.config:snapshot"
register(
    Setting("c2c.precision.mode", "combo", "off", "Precision guard", _PG, options=("off", "detect", "repair"),
            env="C2C_PRECISION",
            tooltip="Checks every node with an image input and output for lost precision (8-bit snapping, clipped "
                    "HDR) and badges it. off: no checks. detect: check only, never changes a pixel. repair "
                    "(experimental): also re-runs listed nodes to recover lost bits, checked against the plain result. "
                    "C2C_PRECISION=0 removes the guard entirely.", consumer=_PG_C),
    Setting("c2c.precision.repairLevel", "combo", "balanced", "Precision guard: repair quality (slower = more bits)",
            _PG, options=("fast", "balanced", "max"), env="C2C_PRECISION_LEVEL",
            tooltip="How hard repair works: fast = 1 run (bias fix), balanced = 4 runs (~10 bits), max = 16 runs "
                    "(~11-12 bits).", consumer=_PG_C),
    Setting("c2c.precision.hdrRescue", "boolean", True, "Precision guard: keep HDR (values above 1) where possible",
            _PG, tooltip="Lets repair keep values above 1 on nodes that clip HDR (Sharpen, Blend, Batch Uncrop).",
            consumer=_PG_C),
    Setting("c2c.precision.maxCostX", "number", 6, "Precision guard: max run-time multiplier", _PG,
            min=1, max=32, step=1, tooltip="Repair is skipped when it would make a node slower than this many times "
                                           "(predicted from measured costs).", consumer=_PG_C),
    Setting("c2c.precision.lanczosFloat", "boolean", True, "Precision guard: float lanczos resize",
            _PG, env="C2C_PRECISION_LANCZOS",
            tooltip="Replaces core's 8-bit lanczos resize (Upscale Image lanczos, Flux Kontext scale, Image Stitch ...) "
                    "with a float one: no 8-bit steps, values above 1 kept; 0-1 images stay in 0-1. On by default; "
                    "it changes the pixels of existing resize workflows (switch it off to get core's 8-bit result).", consumer=_PG_C),
    Setting("c2c.precision.ioAdvisor", "boolean", True, "Precision guard: check loaders and savers", _PG,
            tooltip="Flags loaders and savers that read or write fewer bits than the source has.", consumer=_PG_C),
    Setting("c2c.precision.badges", "combo", "warnings", "Precision guard: badges", _PG,
            options=("off", "warnings", "all"),
            tooltip="Which precision badges the canvas shows: warnings only (default), all, or none. The check "
                    "itself always records.", consumer=_PG_C),
    # L9.643 (owner 2026-12-23 "16-bit across all nodes"): appended; acts only where the node's mode is repair
    Setting("c2c.precision.universal", "boolean", True, "Precision guard: repair every node type",
            _PG, env="C2C_PRECISION_UNIVERSAL",
            tooltip="In repair mode, also re-runs node types that have no measured recipe when they snap a deep "
                    "(16-bit / HDR) image to 8 bits. Every repair is checked against the plain result; output, API, "
                    "seeded, list and slow (> 1 s) nodes are never re-run. Off = only the listed node types.",
            consumer=_PG_C),
)
