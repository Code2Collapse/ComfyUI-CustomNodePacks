"""
SAMModelLoaderMEC – Load SAM2.1 / SAM3 checkpoints.

Supports:
  - SAM 2.1 via official sam2 package (pip install SAM-2)
  - SAM 3  via sam2 package (uses SAM2 infrastructure)
  - .safetensors / .pt / .pth checkpoint formats
  - Optional CPU-offload to save VRAM
  - Automatic model type detection from filename
  - Auto-download from HuggingFace Hub when model not found locally

NOTE: Legacy SAM 1 (vit_h/l/b) and the original SAM 2.0 line are no
longer supported; only SAM 2.1 and SAM 3 are exposed.
"""

import os
import torch
import gc
import logging

logger = logging.getLogger("MEC")


class _ArchitectureMismatch(RuntimeError):
    """The checkpoint was found but does not fit the architecture it is built on (never a model-free fallback)."""

try:
    import folder_paths
    HAS_FOLDER_PATHS = True
except ImportError:
    HAS_FOLDER_PATHS = False


# ──────────────────────────────────────────────────────────────────────
#  Device-juggling helpers for inference nodes
# ──────────────────────────────────────────────────────────────────────
#
# SAM/SAM2 wrappers may have ``offload_to_cpu=True`` set, in which case
# the ``model`` object lives on CPU between calls. Inference nodes
# should call ``move_to_inference_device(wrapper)`` at entry and
# ``restore_device(wrapper)`` in their ``finally`` block to avoid
# device-mismatch errors when chaining multiple SAM inferences.
#
# Both helpers are no-ops when the wrapper is missing a device field
# or when the underlying model has no ``.to()`` method (e.g. a raw
# state dict). They never raise.

def _model_to(obj, device):
    """Best-effort .to(device); silently ignore objects that can't move."""
    if obj is None:
        return obj
    try:
        if hasattr(obj, "to"):
            obj.to(device)
        # Some SAM2 wrappers expose .model rather than being nn.Module
        inner = getattr(obj, "model", None)
        if inner is not None and hasattr(inner, "to") and inner is not obj:
            inner.to(device)
    except Exception as exc:
        logger.warning("[MEC] SAM .to(%s) failed: %s", device, exc)
    return obj


def _inference_device_str():
    try:
        import comfy.model_management as mm
        return str(mm.get_torch_device().type)
    except Exception:
        return "cuda" if torch.cuda.is_available() else "cpu"


def move_to_inference_device(sam_wrapper):
    """Move a SAM wrapper's underlying model onto its inference device.

    Returns the device string actually used. Safe to call repeatedly.
    """
    if not isinstance(sam_wrapper, dict):
        return None
    inference_dev = _inference_device_str()
    device = sam_wrapper.get("device") or inference_dev
    if sam_wrapper.get("offload_to_cpu"):
        # When offload is enabled, the resting place is CPU; we still
        # need to move it onto the inference device for the call.
        target = sam_wrapper.get("inference_device") or inference_dev   # L9.544 split offload GPU
    else:
        target = device
    _model_to(sam_wrapper.get("model"), target)
    return target


def restore_device(sam_wrapper):
    """Move the SAM wrapper's model back to its resting device.

    For ``offload_to_cpu=True`` wrappers, this returns the model to CPU.
    Otherwise it's a no-op (the model never left ``original_device``).
    Always followed by an empty_cache() to free VRAM.
    """
    if not isinstance(sam_wrapper, dict):
        return
    if sam_wrapper.get("offload_to_cpu"):
        _model_to(sam_wrapper.get("model"), "cpu")
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ── Official SAM2 config mapping for build_sam2 ──────────────────────
# Keys match filename stems; values are config paths for the official
# sam2 package (pip install SAM-2). Only SAM 2.1 configs are exposed —
# SAM 2.0 has been removed from the supported model set.
SAM2_CONFIGS = {
    "sam2.1_hiera_tiny":  "configs/sam2.1/sam2.1_hiera_t.yaml",
    "sam2.1_hiera_small": "configs/sam2.1/sam2.1_hiera_s.yaml",
    "sam2.1_hiera_base":  "configs/sam2.1/sam2.1_hiera_b+.yaml",
    "sam2.1_hiera_large": "configs/sam2.1/sam2.1_hiera_l.yaml",
}

# ── HuggingFace Hub auto-download registry ────────────────────────────
# Only SAM 2.1 checkpoints are listed; SAM 2.0 and original SAM 1
# (vit_h/l/b) have been retired.
_DOWNLOAD_REGISTRY = {
    "sam2.1_hiera_large.pt": {
        "repo_id": "facebook/sam2.1-hiera-large",
        "filename": "sam2.1_hiera_large.pt",
    },
    "sam2.1_hiera_base_plus.pt": {
        "repo_id": "facebook/sam2.1-hiera-base-plus",
        "filename": "sam2.1_hiera_base_plus.pt",
    },
    "sam2.1_hiera_small.pt": {
        "repo_id": "facebook/sam2.1-hiera-small",
        "filename": "sam2.1_hiera_small.pt",
    },
    "sam2.1_hiera_tiny.pt": {
        "repo_id": "facebook/sam2.1-hiera-tiny",
        "filename": "sam2.1_hiera_tiny.pt",
    },
}


def _detect_config(model_name):
    """Detect SAM2 config path from model filename.

    Returns a config name suitable for the official sam2 ``build_sam2``
    API (e.g. ``configs/sam2.1/sam2.1_hiera_t.yaml``).
    """
    name = model_name.lower().replace("-", "_").replace(" ", "_")
    for key, config in SAM2_CONFIGS.items():
        normalized_key = key.replace(".", "").replace("_", "")
        normalized_name = name.replace(".", "").replace("_", "")
        if normalized_key in normalized_name:
            return config
    # Heuristic fallback — SAM 2.1 is the only supported SAM2 variant.
    prefix = "configs/sam2.1/sam2.1"
    if "tiny" in name or "_t." in name:
        return f"{prefix}_hiera_t.yaml"
    if "small" in name or "_s." in name:
        return f"{prefix}_hiera_s.yaml"
    if "base" in name or "_b+" in name or "_b." in name:
        return f"{prefix}_hiera_b+.yaml"
    # Default to large
    return f"{prefix}_hiera_l.yaml"


class SAMModelLoaderMEC:
    """Load a Segment Anything Model (SAM 2.1 or SAM 3).

    Uses the official ``sam2`` Python package (pip install SAM-2) for
    both architectures. Legacy SAM 1 (vit_h/l/b) and the original
    SAM 2.0 line are not supported.
    """

    SUPPORTED_TYPES = ["auto", "sam2.1", "sam3"]

    @classmethod
    def INPUT_TYPES(cls):
        model_files = []
        if HAS_FOLDER_PATHS:
            for key in ("sams", "sam2", "sam3"):
                if key in folder_paths.folder_names_and_paths:
                    try:
                        model_files += folder_paths.get_filename_list(key)
                    except Exception:
                        pass
            # Also scan common extra locations
            cls._scan_extra_paths(model_files)
            # agy review 2026-11-28: the Hugging Face cache inside the models folder (.cache/huggingface/.gitignore,
            # CACHEDIR.TAG, *.lock, *.incomplete) showed up as "models". Only weight files are listed.
            _w = (".pt", ".pth", ".safetensors", ".bin", ".ckpt")
            model_files = list(dict.fromkeys(
                f for f in model_files
                if str(f).lower().endswith(_w) and ".cache" not in str(f).replace("\\", "/").split("/")))
        if not model_files:
            model_files = ["(place model in models/sams/ or models/sam2/)"]

        # Add well-known downloadable models that aren't already present
        for name in _DOWNLOAD_REGISTRY:
            if name not in model_files:
                model_files.append(f"[download] {name}")

        return {
            "required": {
                "model_name": (sorted(set(model_files)), {
                    "tooltip": (
                        "SAM checkpoint (.pth/.pt/.safetensors).\n"
                        "Models prefixed with [download] will be auto-downloaded "
                        "from HuggingFace Hub on first use."
                    ),
                }),
                "model_type": (cls.SUPPORTED_TYPES, {
                    "default": "auto",
                    "tooltip": (
                        "Model architecture. 'auto' detects from filename.\n"
                        "sam2.1: Segment Anything 2.1 (requires sam2 package)\n"
                        "sam3:   SAM3 (uses SAM2 infrastructure)"
                    ),
                }),
                "device": (["auto", "cuda", "cpu"], {"default": "auto", "tooltip": "Device to load the model on. 'auto' picks CUDA when available."}),
                "offload_to_cpu": ("BOOLEAN", {
                    "default": False,
                    "tooltip": (
                        "Keep model on CPU between inferences. "
                        "Saves ~2-4 GB VRAM at cost of slower inference."
                    ),
                }),
                "dtype": (["float16", "bfloat16", "float32"], {
                    "default": "float16",
                    "tooltip": "Model precision. float16 saves VRAM, bfloat16 for newer GPUs.",
                }),
            },
            "optional": {
                # L7.97 (owner 2026-10-12): appended last; off = never download
                "allow_download": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Download a '[download]' model if it is not installed (into models/sam2/). Off: installed models are used wherever they are; a missing one gives the model-free stand-in (GrabCut, approximate, labelled by the SAM nodes) and the console names the file to install.",
                }),
            },
        }

    @staticmethod
    def _clean_name(model_name: str) -> str:
        return model_name[len("[download] "):] if str(model_name).startswith("[download] ") else str(model_name)

    @classmethod
    def VALIDATE_INPUTS(cls, model_name):
        """Accept both spellings of a model (L2.13). The list offers '[download] x' until x is on disk and 'x'
        after, so a workflow saved with one spelling stopped validating once the other applied - on the next machine
        or right after the first download. Naming model_name here makes ComfyUI skip its own list check for it."""
        clean = cls._clean_name(model_name)
        if clean in _DOWNLOAD_REGISTRY:
            return True
        try:
            options = cls.INPUT_TYPES()["required"]["model_name"][0]
        except Exception:
            return True
        if model_name in options or clean in options or f"[download] {clean}" in options:
            return True
        if os.path.isabs(clean) and os.path.exists(clean):
            return True
        return (f"SAM model '{clean}' is not installed and cannot be downloaded automatically. "
                f"Place it in models/sams/ or models/sam2/, or pick one of: {', '.join(options[:12])}")

    @classmethod
    def _scan_extra_paths(cls, model_files):
        """Scan additional common model directories."""
        if not HAS_FOLDER_PATHS:
            return
        try:
            base = folder_paths.base_path  # ComfyUI root
            extra_dirs = [
                os.path.join(base, "models", "sam2"),
                os.path.join(base, "models", "sams"),
                os.path.join(base, "models", "sam3"),
            ]
            for d in extra_dirs:
                if os.path.isdir(d):
                    for f in os.listdir(d):
                        if f.endswith((".pth", ".pt", ".safetensors", ".bin")):
                            if f not in model_files:
                                model_files.append(f)
        except Exception:
            pass

    RETURN_TYPES = ("SAM_MODEL",)
    RETURN_NAMES = ("sam_model",)
    OUTPUT_TOOLTIPS = (
        "Loaded SAM model wrapper for downstream SAM nodes.",
    )
    FUNCTION = "load"
    CATEGORY = "C2C/SAM"
    DEPRECATED = True       # L7.66 (owner D0.48 Q32): the SAM nodes have the dropdown; saved graphs keep this node
    DESCRIPTION = (
        "Load SAM 2.1 or SAM 3 model. "
        "Auto-detects architecture from filename. "
        "Supports VRAM offload."
    )

    def load(self, model_name: str, model_type: str, device: str,
             offload_to_cpu: bool, dtype: str, allow_download: bool = False):
        from ._download_policy import allow_downloads
        with allow_downloads(allow_download):
            return self._load_impl(model_name, model_type, device, offload_to_cpu, dtype)

    def _load_impl(self, model_name: str, model_type: str, device: str,
                   offload_to_cpu: bool, dtype: str):

        dtype_map = {
            "float32": torch.float32,
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
        }
        torch_dtype = dtype_map.get(dtype, torch.float16)
        if device == "auto":
            try:                                   # L9.262 (CNP-NODES-1 audit): ComfyUI's device first (--cpu, the chosen GPU); torch's own guess only outside ComfyUI
                import comfy.model_management as _mm
                device = str(_mm.get_torch_device())
            except Exception:  # noqa: BLE001
                device = "cuda" if torch.cuda.is_available() else "cpu"

        clean_name = model_name.replace("[download] ", "")
        _base = os.path.basename(clean_name).lower()
        if _base.startswith("sec-") or _base.startswith("sec_"):
            # L9.493: SeC checkpoints sit in the same model folders, so they appear in this list, but SeC is a
            # 4B vision-language tracker, not a SAM 2.1 / SAM 3 model. Loading one here fell through to the
            # SAM 2.1 path and failed with an unrelated "needs the sam2 package" message.
            raise ValueError(
                f"SAM Model Loader (MEC): '{clean_name}' is a SeC tracking checkpoint, not a SAM 2.1 or SAM 3 "
                "model, so this loader cannot build it. Fix: pick a sam2.1_* or sam3 file in model_name here, or "
                "use the Mask + Matting node with engine 'SeC + MatAnyone2', which loads SeC models itself.")
        detected_type = self._detect_type(clean_name) if model_type == "auto" else model_type

        sam_model = None
        load_method = "unknown"

        if detected_type not in ("sam2.1", "sam3"):
            raise ValueError(
                f"Unsupported SAM model_type '{detected_type}'. "
                f"Only 'sam2.1' and 'sam3' are supported. "
                f"Legacy SAM 1 (vit_h/l/b) and SAM 2.0 have been removed."
            )

        try:
            model_path = self._resolve_path(model_name, download_missing_registry=True)
            sam_model, load_method = self._load_sam2_family(
                model_path, clean_name, detected_type, torch_dtype, device, offload_to_cpu
            )

            if sam_model is None:
                sam_model, load_method = self._load_generic_fallback(
                    model_path, torch_dtype, device, offload_to_cpu
                )
        except Exception as exc:
            # L7.98: no SAM model here (none placed, the `sam2` package missing, no internet for a [download]).
            # Hand out the model-free stand-in instead: the SAM nodes downstream run GrabCut and label their result
            # approximate. C2C_MODEL_FALLBACK=off keeps the error.
            from .mask_matting import _classic
            # Audit 2026-11-27: a checkpoint that IS on disk but does not fit (a SAM 3 file) is not a missing model.
            # Its message says "weights missing", which the model-free policy read as "no model" and handed out
            # GrabCut instead of the error.
            if isinstance(exc, _ArchitectureMismatch):
                raise
            if not (_classic.fallback_allowed() and _classic.is_missing_model_error(exc)):
                raise
            stand_in = _classic.model_free_sam(clean_name, exc)
            logger.warning("[MEC] SAM model '%s' not available (%s) - handing out the model-free stand-in; SAM "
                           "nodes using it give approximate GrabCut masks.", clean_name,
                           stand_in["fallback_from"]["why"][:160])
            from ._download_policy import model_status
            stand_in["model_status"] = model_status(fallback_why=stand_in["fallback_from"]["why"])
            return (stand_in,)

        result = {
            "model": sam_model,
            "model_type": detected_type,
            "device": device,
            "original_device": device,  # the device the model was loaded onto;
                                          # callers should restore here in finally:
                                          # see move_to_inference_device / restore_device.
            "offload_to_cpu": offload_to_cpu,
            "dtype": torch_dtype,
            "model_path": model_path,
            "load_method": load_method,
        }
        from ._download_policy import model_status  # owner D7.91: found / loaded / missing / needs permission
        result["model_status"] = model_status(path=model_path or "")

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        logger.info(
            f"[MEC] Loaded {detected_type} via {load_method}: "
            f"{model_name} (dtype={dtype}, device={device})"
        )
        return (result,)

    # ── Path resolution ───────────────────────────────────────────────
    @staticmethod
    def _resolve_path(model_name, download_missing_registry=False):
        """Path of a SAM checkpoint. '[download] x' downloads x when it is missing. A plain registry name that is
        missing downloads only with download_missing_registry=True, which load() passes: probes such as the image
        mask editor's "is this installed?" must never start a multi-GB download."""
        # Handle auto-download prefix
        clean_name = model_name
        needs_download = False
        if model_name.startswith("[download] "):
            clean_name = model_name[len("[download] "):]
            needs_download = True

        # Strategy 1: folder_paths registered keys
        if HAS_FOLDER_PATHS:
            for key in ("sams", "sam2", "sam3"):
                if key in folder_paths.folder_names_and_paths:
                    try:
                        path = folder_paths.get_full_path(key, clean_name)
                        if path and os.path.exists(path):
                            return path
                    except Exception:
                        continue

        # Strategy 2: Direct filesystem scan of common model directories
        if HAS_FOLDER_PATHS:
            try:
                models_dir = getattr(folder_paths, 'models_dir', None)
                if not models_dir:
                    models_dir = os.path.join(folder_paths.base_path, "models")
                for subdir in ("sam2", "sams", "sam3"):
                    candidate = os.path.join(models_dir, subdir, clean_name)
                    if os.path.exists(candidate):
                        return candidate
            except Exception:
                pass

        # Strategy 3: Check if it's an absolute path that exists
        if os.path.isabs(clean_name) and os.path.exists(clean_name):
            return clean_name

        # Strategy 4 (L7.97, owner: no duplicate downloads): the same file in any folder ComfyUI knows (other packs)
        try:
            from .model_manager import _find_file_model_elsewhere
            elsewhere = _find_file_model_elsewhere(clean_name)
        except Exception:
            elsewhere = None
        if elsewhere:
            return elsewhere

        # Auto-download from HuggingFace Hub if flagged - or when a registry model saved under its plain name (it
        # was on disk where the workflow was saved) is missing on this machine (L2.13).
        if needs_download or (download_missing_registry and clean_name in _DOWNLOAD_REGISTRY):
            from ._download_policy import ModelNotDownloaded, downloads_allowed
            if not downloads_allowed():                  # L7.97: only with the node's Allow Download
                raise ModelNotDownloaded(
                    clean_name,
                    target=SAMModelLoaderMEC._download_dir(), file_name=clean_name,   # absolute folder + file name
                    source=f"https://huggingface.co/{_DOWNLOAD_REGISTRY.get(clean_name, {}).get('repo_id', '')}")
            return SAMModelLoaderMEC._auto_download(clean_name)

        # Not found — give a helpful error
        search_paths = []
        if HAS_FOLDER_PATHS:
            models_dir = getattr(folder_paths, 'models_dir',
                                 os.path.join(getattr(folder_paths, 'base_path', ''), "models"))
            search_paths = [os.path.join(models_dir, d) for d in ("sam2", "sams", "sam3")]
        raise FileNotFoundError(
            f"SAM model '{clean_name}' not found.\n"
            f"Searched: {', '.join(search_paths)}\n"
            f"Place the model file in one of those directories, "
            f"or select a [download] model to auto-download from HuggingFace."
        )

    @staticmethod
    def _download_dir() -> str:
        """Absolute folder a SAM download goes to: the first registered sam2 / sams path, else <models>/sam2. Shared
        by the download and by the 'not installed' message, so the message names exactly where the file belongs."""
        download_dir = None
        if HAS_FOLDER_PATHS:
            for key in ("sam2", "sams"):
                if key in folder_paths.folder_names_and_paths:
                    paths = folder_paths.folder_names_and_paths[key]
                    if isinstance(paths, (list, tuple)) and len(paths) > 0:
                        candidate = paths[0] if isinstance(paths[0], str) else paths[0][0] if isinstance(paths[0], (list, tuple)) else None
                        if candidate:
                            download_dir = candidate
                            break
        if not download_dir:
            if HAS_FOLDER_PATHS:
                models_dir = getattr(folder_paths, "models_dir", None)
                if not models_dir:
                    models_dir = os.path.join(folder_paths.base_path, "models")
                download_dir = os.path.join(models_dir, "sam2")
            else:
                download_dir = os.path.join(
                    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                    "models", "sam2",
                )
        return os.path.abspath(download_dir)

    @staticmethod
    def _auto_download(model_name):
        """Download model from HuggingFace Hub to the sam2 models directory."""
        entry = _DOWNLOAD_REGISTRY.get(model_name)
        if not entry:
            raise FileNotFoundError(
                f"Model '{model_name}' not in download registry. "
                f"Available: {', '.join(_DOWNLOAD_REGISTRY.keys())}"
            )

        download_dir = SAMModelLoaderMEC._download_dir()
        os.makedirs(download_dir, exist_ok=True)
        dest_path = os.path.join(download_dir, model_name)

        # If already downloaded, return
        if os.path.exists(dest_path):
            logger.info(f"[MEC] Model already downloaded: {dest_path}")
            return dest_path

        repo_id = entry["repo_id"]
        filename = entry["filename"]
        logger.info(f"[MEC] Auto-downloading {model_name} from {repo_id}...")

        try:
            from huggingface_hub import hf_hub_download
            downloaded = hf_hub_download(
                repo_id=repo_id,
                filename=filename,
                local_dir=download_dir,
                local_dir_use_symlinks=False,
            )
            # hf_hub_download may put file in a subdirectory; move to expected location
            if os.path.exists(downloaded) and downloaded != dest_path:
                import shutil
                shutil.move(downloaded, dest_path)
            logger.info(f"[MEC] Downloaded {model_name} → {dest_path}")
            return dest_path
        except ImportError:
            raise RuntimeError(
                f"huggingface_hub package not installed. Install with:\n"
                f"  pip install huggingface_hub\n"
                f"Or manually download '{model_name}' from https://huggingface.co/{repo_id} "
                f"and place it in {download_dir}"
            )
        except Exception as e:
            raise RuntimeError(f"Failed to download {model_name} from {repo_id}: {e}")

    # ── Type detection ────────────────────────────────────────────────
    @staticmethod
    def _detect_type(model_name):
        name = model_name.lower()
        if "sam3" in name:
            return "sam3"
        if "sam2.1" in name or "sam2_1" in name:
            return "sam2.1"
        # Default everything else (including unlabelled checkpoints) to
        # SAM 2.1 — SAM 2.0 / SAM 1 are no longer supported.
        return "sam2.1"

    # ── SAM 2.1 / SAM 3 ──────────────────────────────────────────────
    def _load_sam2_family(self, model_path, model_name, model_type,
                          torch_dtype, device, offload):
        """Load SAM 2.1 / SAM 3 model using the official sam2 package.

        Strategy:
          1. Load state_dict from any format (safetensors/pt/pth)
          2. Build model architecture via ``build_sam2`` (no checkpoint)
          3. Inject state_dict into the architecture
          4. Create a proper SAM2Base model ready for SAM2ImagePredictor
        """
        config_name = _detect_config(model_name)

        # ── Step 1: Load state_dict ────────────────────────────────────
        state_dict = self._load_state_dict(model_path)

        # ── Step 2: Build architecture + load weights ──────────────────
        try:
            from sam2.build_sam import build_sam2
        except ImportError as exc:
            # A22 L9.136: a raw state dict used to be returned here; every SAM node downstream then produced an empty
            # mask. Stop in words instead (the loader's caller applies the model-free policy, L7.98).
            raise RuntimeError(
                "SAM Model Loader (MEC) needs the sam2 package for SAM 2.1 checkpoints. Install it with: "
                "pip install git+https://github.com/facebookresearch/sam2.git") from exc

        model = build_sam2(
            config_file=config_name,
            ckpt_path=None,      # architecture only
            device="cpu",
        )

        # strict=False tolerates minor key mismatches between SAM2 revisions / fp16 conversions - but a checkpoint
        # that does not fit at all (a SAM 3 file built on the SAM 2.1-large config) would leave random weights and
        # give garbage masks with no error (A22 L9.136), so a large mismatch is refused.
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        n_model = max(1, len(model.state_dict()))
        n_ckpt = max(1, len(state_dict))
        if len(missing) > 0.05 * n_model or len(unexpected) > 0.05 * n_ckpt:
            raise _ArchitectureMismatch(
                f"SAM Model Loader (MEC): {model_name} does not fit the SAM 2.1 architecture it is built on "
                f"({config_name}): {len(missing)} of {n_model} weights missing, {len(unexpected)} of {n_ckpt} "
                "checkpoint weights unused. SAM 3 checkpoints need ComfyUI core's SAM 3 nodes; for SAM 2.1 pick the "
                "matching size (tiny / small / base+ / large).")
        if missing:
            logger.debug(f"[MEC] SAM2 missing keys: {len(missing)}")
        if unexpected:
            logger.debug(f"[MEC] SAM2 unexpected keys: {len(unexpected)}")

        model = model.to(torch_dtype)
        if not offload:
            model = model.to(device)
        model.eval()
        return model, "build_sam2"

    # ── State dict loader (safetensors / pt / pth) ────────────────────
    @staticmethod
    def _load_state_dict(model_path):
        """Load state_dict from any supported checkpoint format."""

        # safetensors (preferred — fast, safe)
        if model_path.endswith(".safetensors"):
            try:
                from safetensors.torch import load_file
                return load_file(model_path)
            except ImportError:
                pass

        # comfy.utils (handles both safetensors and pt)
        try:
            from comfy.utils import load_torch_file
            sd = load_torch_file(model_path)
            # Official checkpoints nest under "model" key
            if isinstance(sd, dict) and "model" in sd and isinstance(sd["model"], dict):
                sd = sd["model"]
            return sd
        except ImportError:
            pass

        # torch.load fallback (pt/pth only)
        sd = torch.load(model_path, map_location="cpu", weights_only=True)
        if isinstance(sd, dict) and "model" in sd:
            sd = sd["model"]
        return sd

    # ── Generic fallback ──────────────────────────────────────────────
    @staticmethod
    def _load_generic_fallback(model_path, torch_dtype, device, offload):
        """Last-resort loader: return raw state_dict."""
        try:
            sd = SAMModelLoaderMEC._load_state_dict(model_path)
            logger.warning("[MEC] Using generic state_dict loader — predictor may not work")
            return {"state_dict": sd, "dtype": torch_dtype, "device": device}, "generic"
        except Exception as e:
            raise RuntimeError(
                f"Failed to load model '{model_path}': {e}\n"
                f"If this is a .safetensors file, ensure 'safetensors' package is installed.\n"
                f"For SAM2/2.1 models, install: pip install git+https://github.com/facebookresearch/sam2.git"
            )


# A28 (ORDERS 29, docs/audit/A28/PARAM_CNP_A.md "SAMModelLoaderMEC"): which controls show when, read by js/_c2c_node_layout.js.
# Display only: every input keeps its name, order, type and default, is saved and reaches the node's function as before.
# allow_download sits in Model setup (no model-status provider here, so status never hides it).
try:
    from ._layout_decl import declare_layout, merge, sections
except ImportError:  # pragma: no cover - loaded outside the pack
    declare_layout = None
if declare_layout is not None:
    declare_layout(SAMModelLoaderMEC, sections(Model_setup=["model_type", "allow_download"],
                                               Performance=["device", "offload_to_cpu", "dtype"]))
