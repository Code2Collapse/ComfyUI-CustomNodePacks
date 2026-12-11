"""An independent copy of a core VAE that never shares ComfyUI's memory handles with the original.

A plain copy.deepcopy(vae) also copies what core's dynamic VRAM loader keeps on the model (comfy_aimdo VBAR ranges on
the modules, host buffers and pins on the model, the patcher itself). Those objects own native memory and free it in
__del__, so two copies free it twice and the whole process aborts ("free(): double free detected" /
"malloc_consolidate()"). Here only the module tree and its weights are copied; the copy gets its own patcher and starts
as a model that was never loaded.
"""
from __future__ import annotations

import copy
from typing import Any

# run-time state core keeps on a model or its modules (comfy/model_patcher.py, comfy/pinned_memory.py); never copied
_RUNTIME_NAMES = frozenset({"current_patcher", "comfy_patched_weights", "model_loaded_weight_memory",
                            "model_lowvram", "lowvram_patch_counter", "current_weight_patches_uuid",
                            "model_offload_buffer_memory"})
_RUNTIME_PREFIXES = ("dynamic_", "_v_", "_pin")
_PLAIN = (type(None), bool, int, float, complex, str, bytes, type)


def _is_runtime(name: str) -> bool:
    return name == "_v" or name in _RUNTIME_NAMES or name.startswith(_RUNTIME_PREFIXES)


def copy_vae_module(module: Any) -> Any:
    """Deep copy of a VAE's torch module without core's load state."""
    memo: dict = {}
    for m in module.modules():
        for name, value in vars(m).items():
            # plain values are shared singletons: a memo entry for one would replace every equal value in the copy
            if _is_runtime(name) and not isinstance(value, _PLAIN):
                memo[id(value)] = None
    new = copy.deepcopy(module, memo)
    vars(new).pop("device", None)                          # where the original is loaded; the new patcher sets its own
    for m in new.modules():
        for name in [n for n in vars(m) if _is_runtime(n)]:
            delattr(m, name)
        if hasattr(m, "prev_comfy_cast_weights"):          # the original was loaded in low-VRAM mode
            m.comfy_cast_weights = m.prev_comfy_cast_weights
            del m.prev_comfy_cast_weights
            for fn in ("weight_function", "bias_function"):
                if hasattr(m, fn):
                    setattr(m, fn, [])
    return new


def copy_vae(vae: Any) -> Any:
    """A VAE object with its own weights. Objects that are not a core VAE (no patcher) are deep-copied as before."""
    module = getattr(vae, "first_stage_model", None)
    patcher = getattr(vae, "patcher", None)
    if patcher is None or not hasattr(module, "modules"):
        return copy.deepcopy(vae)
    new = copy.copy(vae)
    new.__dict__.pop("_c2c_replicas", None)                # multi-GPU replicas belong to the original's weights
    new.first_stage_model = copy_vae_module(module).to(patcher.offload_device)
    new.patcher = type(patcher)(new.first_stage_model, load_device=patcher.load_device,
                                offload_device=patcher.offload_device)
    if hasattr(module, "current_patcher"):
        new.first_stage_model.current_patcher = new.patcher
    return new
