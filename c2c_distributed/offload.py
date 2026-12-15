"""Split-model device offload (L9.544): the diffusion model on one GPU, VAE / text encoder / SAM on another.

No NCCL and no process group: every model runs whole on its own GPU and tensors cross by device copy, so it works on
mixed (heterogeneous) rigs with two or more GPUs. The moves themselves are core's own (ComfyUI >= 0.39
comfy_extras/nodes_multigpu.py: Select Model / CLIP / VAE Device), which reload independent weights for the new GPU
through the loader's cached_patcher_init instead of moving weights another patcher may still own.
"""
from __future__ import annotations

AUX_CHOICES = ("off", "auto") + tuple(f"gpu:{i}" for i in range(8))
DIT_CHOICES = ("default",) + tuple(f"gpu:{i}" for i in range(8))

_NO_NCCL = "no NCCL: each model runs whole on its own GPU, tensors cross by device copy"


def _core_select():
    try:
        import comfy_extras.nodes_multigpu as nm
        for name in ("SelectModelDeviceNode", "SelectCLIPDeviceNode", "SelectVAEDeviceNode"):
            getattr(nm, name)
        return nm
    except (ImportError, AttributeError):
        return None


def devices():
    import comfy.model_management as mm
    return list(mm.get_all_torch_devices())


def _first(out):
    """io.NodeOutput (core V3) or a plain tuple -> its first value."""
    for attr in ("result", "args"):
        v = getattr(out, attr, None)
        if isinstance(v, (tuple, list)) and v:
            return v[0]
    if isinstance(out, (tuple, list)):
        return out[0]
    return out


def _index(choice):
    try:
        return int(str(choice).split(":", 1)[1])
    except (IndexError, ValueError):
        return None


def _real_device(obj, *attrs):
    for a in attrs:
        v = getattr(obj, a, None) if obj is not None else None
        if v is not None:
            return v
    return None


def _same(a, b):
    return a is not None and str(a) == str(b)


def resolve_aux(choice, dit_device, devs):
    """-> (core device option 'gpu:N' or None, note). Pure: no core import."""
    if choice in (None, "off"):
        return None, ""
    devs = list(devs or [])
    if len(devs) < 2:
        where = str(devs[0]) if devs else "none"
        return None, (f"split offload: only one GPU visible ({where}) - VAE / text encoder / SAM stay where their "
                      f"loaders put them")
    if choice == "auto":
        dit = str(dit_device) if dit_device is not None else str(devs[0])
        for i, d in enumerate(devs):
            if str(d) != dit:
                return f"gpu:{i}", ""
        return None, f"split offload: every visible GPU is the diffusion model's ({dit}) - nothing moved"
    i = _index(choice)
    if i is None or not 0 <= i < len(devs):
        return None, f"split offload: {choice} not present ({len(devs)} GPUs visible) - left in place"
    return choice, ""


def apply(model, choice_dit="default", choice_aux="off", vae=None, clip=None, sam_model=None, _select=None,
          _devices=None):
    """-> (model, vae, clip, sam_model, plan lines). Defaults: everything returned unchanged, no lines."""
    if choice_dit in (None, "default") and choice_aux in (None, "off"):
        return model, vae, clip, sam_model, []
    nm = _select if _select is not None else _core_select()
    if nm is None:
        return model, vae, clip, sam_model, ["split offload needs ComfyUI core >= 0.39 (Select Model / CLIP / VAE "
                                             "Device); nothing moved"]
    devs = list(_devices) if _devices is not None else devices()
    lines = []
    if choice_dit not in (None, "default"):
        i = _index(choice_dit)
        if i is None or not 0 <= i < len(devs):
            lines.append(f"dit_device: {choice_dit} not present ({len(devs)} GPUs visible) - diffusion model left "
                         f"on {getattr(model, 'load_device', '?')}")
        else:
            try:
                model = _first(nm.SelectModelDeviceNode.execute(model, device=choice_dit))
            except RuntimeError as exc:
                lines.append(f"dit_device: could not move the diffusion model: {exc}; left in place")
    dit_device = getattr(model, "load_device", None)
    opt, note = resolve_aux(choice_aux, dit_device, devs)
    if note:
        lines.append(note)
    if opt is None:
        if choice_dit not in (None, "default"):
            lines.insert(0, f"split offload: diffusion model on {dit_device}")
        return model, vae, clip, sam_model, lines
    dev = devs[_index(opt)]
    moved = []
    if vae is not None:
        try:
            vae = _first(nm.SelectVAEDeviceNode.execute(vae, device=opt))
        except RuntimeError as exc:
            lines.append(f"could not move the VAE: {exc}; left in place")
        else:
            # core 0.39 logs a failed reload and returns the VAE unmoved: read where it really is
            got = _real_device(vae, "device", "load_device")
            if _same(got, dev):
                moved.append("VAE")
            else:
                lines.append(f"VAE stayed on {got}: loader cannot reload weights")
    if clip is not None:
        try:
            clip = _first(nm.SelectCLIPDeviceNode.execute(clip, device=opt))
        except RuntimeError as exc:
            lines.append(f"could not move the text encoder: {exc}; left in place")
        else:
            got = _real_device(getattr(clip, "patcher", None), "load_device") or _real_device(clip, "load_device")
            if _same(got, dev):
                moved.append("text encoder")
            else:
                lines.append(f"text encoder stayed on {got}: loader cannot reload weights")
    if isinstance(sam_model, dict):
        if sam_model.get("offload_to_cpu"):
            # Only the small wrapper dict is copied (shallow on purpose): the model object is shared, the SAM nodes
            # move it to inference_device per call and back to CPU afterwards, so the input wrapper is untouched.
            sam_model = dict(sam_model)
            sam_model["device"] = sam_model["original_device"] = sam_model["inference_device"] = str(dev)
            moved.append("SAM")
        else:
            lines.append(f"SAM stays on {sam_model.get('device', '?')}: loaded without offload_to_cpu, its weights "
                         f"are not moved (turn on offload_to_cpu in the SAM loader to run it on {dev})")
    lines.insert(0, f"split offload: diffusion model on {dit_device}; {' / '.join(moved) or ('nothing moved' if (vae, clip, sam_model) != (None, None, None) else 'nothing connected')} "
                    f"on {dev} ({_NO_NCCL})")
    return model, vae, clip, sam_model, lines


_MISMATCH = ("Expected all tensors to be on the same device", "found at least two devices")


def explain_device_error(exc):
    """A raw torch device-mismatch error -> a RuntimeError in words; anything else -> None."""
    msg = str(exc)
    if not any(k in msg for k in _MISMATCH):
        return None
    first = msg.strip().splitlines()[0][:200] if msg.strip() else msg
    return RuntimeError(
        f"C2C Multi-GPU: two tensors of one operation are on different devices ({first}). Usually a model was moved by "
        "a device node after another node had already used it, or a custom node keeps its own tensors on a fixed "
        "GPU. Put C2C Multi-GPU Split / Select Device nodes right after the loaders, or set split_offload to off.")
