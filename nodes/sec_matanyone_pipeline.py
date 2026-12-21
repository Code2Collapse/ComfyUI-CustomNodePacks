"""
SeCMatAnyonePipelineMEC – SeC segmentation + MatAnyone2 alpha matting pipeline.

Pipeline stages:
  1. **SeC coarse segmentation** – MLLM-based object tracking (video-aware)
  2. **MatAnyone2 alpha matting** – Temporal-consistent alpha with warmup protocol
  3. **Edge refinement** – Optional ViTMatte / guided-filter edge cleanup
  4. **Post-processing** – Hole filling, small region removal

Best for: Video object segmentation with compositing-grade alpha edges,
especially scenes with occlusions, re-appearances, and complex motion.

Key differences from SAM + ViTMatte Pipeline:
  - SeC uses a Large Vision-Language Model for semantic understanding (text prompts)
  - MatAnyone2 provides temporal consistency across video frames
  - Better for long video sequences with appearance changes
"""


from __future__ import annotations

from . import _interrupt_check as _IC
from ._is_changed_util import hash_args_and_kwargs

import gc
import json
import logging

import numpy as np
import torch
import torch.nn.functional as F

from .model_manager import (
    MODEL_REGISTRY,
    get_or_load_model,
    clear_cache,
    scan_model_dir,
)

from . import _progress as _PB
from .utils import (
    HAS_CV2,
    compute_edge_band_np,
    fill_holes,
    remove_small_regions,
    make_split_preview,
)

logger = logging.getLogger("MEC")


class SeCMatAnyonePipelineMEC:
    """End-to-end SeC → MatAnyone2 pipeline.

    Combines SeC MLLM segmentation with MatAnyone2 temporal alpha matting
    for production-grade video masking with compositing-quality edges.
    """

    REFINE_METHODS = ["none", "vitmatte", "guided_filter", "multi_scale_guided"]

    @classmethod
    def INPUT_TYPES(cls):
        seg_models = []
        for name, reg in sorted(MODEL_REGISTRY.items()):
            if reg.get("family") in ("sec", "sam2", "sam3"):
                seg_models.append(name)
        if not seg_models:
            seg_models = ["sec_4b"]

        return {
            "required": {
                "image": ("IMAGE", {
                    "tooltip": "Single image or video frames (B>1 for video).",
                }),
                "segmentation_model": (seg_models, {
                    "default": seg_models[0],
                    "tooltip": (
                        "Segmentation model for coarse masks.\n"
                        "SeC: tracks one object through video from a point or box on frame 0 (text alone is not enough).\n"
                        "SAM2/3: best for point/bbox prompts."
                    ),
                }),
                "text_prompt": ("STRING", {
                    "default": "",
                    "multiline": False,
                    "tooltip": (
                        "Text description of target object (e.g. 'cat', 'person in red').\n"
                        "Used by SeC for semantic tracking. Leave empty for point/bbox prompts."
                    ),
                }),
                "points_json": ("STRING", {
                    "default": "[]",
                    "multiline": True,
                    "tooltip": 'Point prompts: [{"x":100,"y":200,"label":1}, ...]',
                }),
                "bbox_json": ("STRING", {
                    "default": "",
                    "multiline": False,
                    "tooltip": "Bounding box: [x1,y1,x2,y2]",
                }),
                "matting_backend": (["matanyone2", "vitmatte_small", "vitmatte_base", "auto"], {
                    "default": "auto",
                    "tooltip": (
                        "Alpha matting backend.\n"
                        "auto: MatAnyone2 for video (B>1), ViTMatte for single images.\n"
                        "matanyone2: Video matting with temporal consistency.\n"
                        "vitmatte_small/base: Neural matting (best edge quality per frame)."
                    ),
                }),
                "edge_radius": ("INT", {
                    "default": 15, "min": 1, "max": 200, "step": 1,
                    "tooltip": "Edge refinement radius in pixels.",
                }),
                "n_warmup": ("INT", {
                    "default": 5, "min": 1, "max": 30, "step": 1,
                    "tooltip": "MatAnyone2 warmup frames (more = better temporal init).",
                }),
                "precision": (["fp16", "bf16", "fp32"], {
                    "default": "fp16",
                    "tooltip": "Segmentation model precision.",
                }),
                "fill_holes_enabled": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Fill interior holes in the final alpha.",
                }),
                "min_region_size": ("INT", {
                    "default": 64, "min": 0, "max": 10000, "step": 1,
                    "tooltip": "Remove isolated regions smaller than N pixels.",
                }),
            },
            "optional": {
                "positive_coords": ("STRING", {
                    "forceInput": True,
                    "tooltip": "Positive points from Points Mask Editor.",
                }),
                "negative_coords": ("STRING", {
                    "forceInput": True,
                    "tooltip": "Negative points from Points Mask Editor.",
                }),
                "bbox": ("BBOX", {
                    "tooltip": "Positive bbox from upstream node.",
                }),
                "edge_refine_method": (cls.REFINE_METHODS, {
                    "default": "none",
                    "tooltip": (
                        "Optional post-matting edge refinement.\n"
                        "none: use raw MatAnyone2 output.\n"
                        "vitmatte/guided_filter: refine edges after matting."
                    ),
                }),
                "keep_model_loaded": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Keep models in VRAM between runs.",
                }),
                # L7.97 (owner 2026-10-12): appended last; off = never download
                "allow_download": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Download the segmentation / matting models if they are not installed (into their "
                               "models/ subfolders). Off: installed copies are used wherever they are; without them "
                               "the node segments and mattes model-free (GrabCut + optical flow + guided filter, "
                               "approximate) and names the models to install.",
                }),
            },
        }

    RETURN_TYPES = ("IMAGE", "MASK", "MASK", "IMAGE", "STRING")
    RETURN_NAMES = ("rgb", "alpha_mask", "coarse_mask", "preview", "info")
    OUTPUT_TOOLTIPS = (
        "Original RGB frames passed through for downstream nodes.",
        "Compositing-grade alpha mask after MatAnyone2 + optional refinement.",
        "Coarse segmentation mask before alpha matting.",
        "Side-by-side preview of input frames and final alpha overlay.",
        "JSON summary of stages, models, and per-stage timings.",
    )
    FUNCTION = "process"
    CATEGORY = "C2C/Pipeline"
    DESCRIPTION = (
        "SeC + MatAnyone2 end-to-end pipeline:\n"
        "1. SeC/SAM segmentation → coarse masks\n"
        "2. MatAnyone2 temporal alpha matting → compositing-grade alpha\n"
        "3. Optional edge refinement\n"
        "4. Post-processing (hole fill, region cleanup)\n\n"
        "Best for video scenes with occlusions, re-appearances, and complex motion."
    )

    @classmethod
    def IS_CHANGED(cls, image, segmentation_model, text_prompt, points_json, bbox_json,
                   matting_backend, edge_radius, n_warmup, precision,
                   fill_holes_enabled, min_region_size,
                   positive_coords=None, negative_coords=None, bbox=None,
                   edge_refine_method="none", keep_model_loaded=True, **kwargs):
        return hash_args_and_kwargs(
            image, segmentation_model, text_prompt, points_json, bbox_json,
            matting_backend, edge_radius, n_warmup, precision,
            fill_holes_enabled, min_region_size,
            positive_coords, negative_coords, bbox,
            edge_refine_method, keep_model_loaded, **kwargs,
        )

    def process(
        self,
        image: torch.Tensor,
        segmentation_model: str,
        text_prompt: str,
        points_json: str,
        bbox_json: str,
        matting_backend: str,
        edge_radius: int,
        n_warmup: int,
        precision: str,
        fill_holes_enabled: bool,
        min_region_size: int,
        positive_coords: str | None = None,
        negative_coords: str | None = None,
        bbox=None,
        edge_refine_method: str = "none",
        keep_model_loaded: bool = True,
        allow_download: bool = False,
    ):
        if not isinstance(image, torch.Tensor) or image.ndim != 4:
            raise ValueError("SeCMatAnyonePipelineMEC expects IMAGE tensor [B,H,W,C]")
        # L9.613 (as L9.611 / L9.612): the model-free GrabCut path seeds its colour GMMs by k-means on OpenCV's shared
        # theRNG(); reset it once per run so an identical re-run equals the first run (fresh-thread state).
        try:
            from .mask_matting._classic import reset_cv_rng
            reset_cv_rng()
        except Exception:                                 # no OpenCV: nothing in the run draws from theRNG
            pass

        from ._download_policy import allow_downloads
        with torch.no_grad(), allow_downloads(allow_download):
            return self._process_impl(
                image, segmentation_model, text_prompt, points_json, bbox_json,
                matting_backend, edge_radius, n_warmup, precision,
                fill_holes_enabled, min_region_size,
                positive_coords, negative_coords, bbox,
                edge_refine_method, keep_model_loaded,
            )

    def _process_impl(
        self,
        image: torch.Tensor,
        segmentation_model: str,
        text_prompt: str,
        points_json: str,
        bbox_json: str,
        matting_backend: str,
        edge_radius: int,
        n_warmup: int,
        precision: str,
        fill_holes_enabled: bool,
        min_region_size: int,
        positive_coords: str | None = None,
        negative_coords: str | None = None,
        bbox=None,
        edge_refine_method: str = "none",
        keep_model_loaded: bool = True,
    ):
        B, H, W, C = image.shape
        is_video = B > 1
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self._vitmatte_alternate = None
        # L9.547 NEONA: the list's first entry (the widget default, alphabetical: a SAM 2.1 model) prefers an
        # installed SeC-4B when it is not installed itself and there is a point / box to start from
        requested_model = segmentation_model
        segmentation_model = self._prefer_installed_sec(segmentation_model, points_json, positive_coords,
                                                        bbox_json, bbox)

        # ── Stage 1: Coarse Segmentation ──────────────────────────────
        # MANUAL bug-fix (Apr 2026): the legacy import targeted
        # `unified_segmentation_node.UnifiedSegmentationNode` which lives in
        # `_deprecated/`.  The active replacement is
        # `unified_segmentation.UnifiedSegmentation` whose `segment()` exposes
        # a smaller kwarg surface — call it with only the supported keys.
        from .mask_matting import _classic
        model_free: dict = {}
        try:
            if self._is_sec_model(segmentation_model):
                # L7.117: the list offers model_manager's "sec_4b" (official sharded OpenIXCLab/SeC-4B, or a
                # single-file copy - model_manager resolves both). unified_segmentation's registry knows only
                # single-file sec_4b_<dtype> names, so this choice always raised "Unknown model 'sec_4b'". Run it on
                # the engine this pack ships, through the same segmenter Segment & Matte uses (one registry).
                coarse_masks, score = self._sec_segment(image, segmentation_model, points_json, positive_coords,
                                                        negative_coords, bbox_json, bbox, precision, device)
            else:
                from .unified_segmentation import UnifiedSegmentation
                coarse_masks, score, seg_info = UnifiedSegmentation().segment(
                    image=image,
                    model_name=segmentation_model,
                    # L9.156: positive / negative coords used to reach only the model-free fallback
                    points_json=self._merged_points_json(points_json, positive_coords, negative_coords),
                    bbox_json=bbox_json,
                    multimask=True,
                    mask_index=0,
                    precision=precision,
                    bbox=bbox,
                    text_prompt=text_prompt,
                    existing_mask=None,
                )
        except Exception as exc:
            # L7.97: the segmentation model is not installed (and may not be downloaded) -> model-free, labelled
            if not (_classic.fallback_allowed() and _classic.is_missing_model_error(exc)):
                raise
            coarse_masks, score = self._model_free_segment(image, points_json, positive_coords, negative_coords,
                                                           bbox_json, bbox, text_prompt)
            model_free["segmentation"] = {**_classic.describe_fallback(segmentation_model, exc),
                                          "used": _classic.LABEL_SEGMENT}
            logger.warning("[MEC] SeC pipeline: %s - model-free segmentation.", str(exc)[:200])

        # ── Stage 2: Alpha Matting ────────────────────────────────────
        actual_backend = matting_backend
        if actual_backend == "auto":
            actual_backend = "matanyone2" if is_video else "vitmatte_small"

        self._matting_failed = []
        if actual_backend == "matanyone2":
            try:
                alpha_mask = self._run_matanyone2(
                    image, coarse_masks, n_warmup, B, H, W, device,
                )
            except Exception as e:
                # MatAnyone2 weights are not yet on HuggingFace (the upstream
                # `pq-yang/MatAnyone2` repo doesn't exist as of May 2026).  We
                # fall back to ViTMatte so the pipeline still produces a
                # usable alpha — the user just loses temporal consistency.
                logger.warning(
                    "[MEC] MatAnyone2 unavailable (%s: %s) → falling back to "
                    "vitmatte_small. Install MatAnyone2 weights manually to "
                    "models/matanyone2/ to enable temporal matting.",
                    type(e).__name__, str(e)[:120],
                )
                actual_backend = "vitmatte_small"
                try:
                    alpha_mask = self._run_vitmatte(
                        image, coarse_masks, actual_backend, edge_radius, B, H, W, device,
                    )
                except Exception as exc:
                    if not (_classic.fallback_allowed() and _classic.is_missing_model_error(exc)):
                        raise
                    model_free["matting"] = {**_classic.describe_fallback("matanyone2 / vitmatte_small", exc),
                                             "used": _classic.LABEL_MATTE}
                    logger.warning("[MEC] SeC pipeline: %s - model-free guided-filter matte.", str(exc)[:200])
                    actual_backend = "guided_filter (model-free)"
                    alpha_mask = self._model_free_matte(image, coarse_masks, edge_radius)
        else:
            alpha_mask = None
            try:
                alpha_mask = self._run_vitmatte(
                    image, coarse_masks, actual_backend, edge_radius, B, H, W, device,
                )
            except Exception as exc:
                if not (_classic.fallback_allowed() and _classic.is_missing_model_error(exc)):
                    raise
                model_free["matting"] = {**_classic.describe_fallback(actual_backend, exc),
                                         "used": _classic.LABEL_MATTE}
                logger.warning("[MEC] SeC pipeline: %s - model-free guided-filter matte.", str(exc)[:200])
                actual_backend = "guided_filter (model-free)"
                alpha_mask = self._model_free_matte(image, coarse_masks, edge_radius)

        # ── Stage 3: Optional Edge Refinement ─────────────────────────
        if edge_refine_method != "none":
            alpha_mask = self._edge_refine(
                image, alpha_mask, edge_refine_method, edge_radius, B, H, W,
            )

        # ── Stage 4: Post-processing ─────────────────────────────────
        if fill_holes_enabled or min_region_size > 0:
            alpha_mask = self._post_process(
                alpha_mask, fill_holes_enabled, min_region_size, B, H, W,
            )

        alpha_mask = alpha_mask.float().clamp(0.0, 1.0)

        # Build outputs
        rgb = image[:B] * alpha_mask.unsqueeze(-1)

        # Preview: side-by-side original vs masked
        try:
            preview = make_split_preview(
                image[0], coarse_masks[0], alpha_mask[0],
            )
            preview = preview.unsqueeze(0)
        except Exception:
            preview = rgb[:1]

        # Free VRAM
        if not keep_model_loaded:
            clear_cache()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        from ._download_policy import model_status  # owner D7.91 status line
        info = json.dumps({
            "segmentation_model": segmentation_model,
            **({"segmentation_model_requested": requested_model,
                "segmentation_model_note": f"{requested_model} is not installed; the installed {segmentation_model} "
                                           "ran instead"} if segmentation_model != requested_model else {}),
            **({"matting_model": self._vitmatte_alternate} if self._vitmatte_alternate else {}),
            "matting_backend": actual_backend,
            "is_video": is_video,
            "frames": B,
            "seg_score": round(score, 4),
            "edge_refine": edge_refine_method,
            "n_warmup": n_warmup,
            # owner D7.91: found / loaded / missing / needs permission, per model
            "model_status": "; ".join(
                f"{part}: " + (model_status(fallback_why=model_free[part].get("why", "")) if part in model_free
                                else "loaded") for part in ("segmentation", "matting")),
            **({"approximate": True, "model_free": model_free} if model_free else {}),
            # L9.156: frames where the matter failed and the coarse mask was used instead
            **({"matting_failed_frames": [i for i, _ in self._matting_failed],
                "matting_note": f"MatAnyone2 failed on {len(self._matting_failed)} of {B} frames; those frames carry "
                                f"the coarse mask (first error: {self._matting_failed[0][1]})"}
               if getattr(self, "_matting_failed", None) else {}),
        }, indent=2)

        return (rgb, alpha_mask, coarse_masks, preview, info)

    # ── model-free stand-ins (L7.97) ──────────────────────────────────

    @staticmethod
    def _default_seg_model() -> str:
        """The segmentation list's first entry - the widget default (INPUT_TYPES, _engines.sec_model_choices)."""
        names = [n for n, reg in sorted(MODEL_REGISTRY.items()) if reg.get("family") in ("sec", "sam2", "sam3")]
        return names[0] if names else "sec_4b"

    @staticmethod
    def _model_installed(name: str) -> bool:
        """``name``'s weights are on disk (never downloads)."""
        from ._download_policy import allow_downloads
        from .model_manager import get_model_path
        try:
            with allow_downloads(False):
                return bool(get_model_path(name))
        except Exception:  # noqa: BLE001 - ModelNotDownloaded / unknown name = not installed
            return False

    @classmethod
    def _prefer_installed_sec(cls, name, points_json, positive_coords, bbox_json, bbox) -> str:
        """L9.547 NEONA: the default (alphabetical) choice ``sam2.1_hiera_base_plus`` on a machine that has only
        SeC-4B went to the model-free segmenter. The default runs on an installed SeC-4B instead when the default is
        not installed and a point or box is given (SeC cannot start from text alone). Anything else, and a machine
        with neither model, keep ``name``."""
        name = str(name)
        if name.replace("[download] ", "") != cls._default_seg_model() or cls._is_sec_model(name):
            return name
        from .mask_matting.utils import parse_points
        from .utils import parse_bbox_input
        try:
            pos, _neg = parse_points(points_json or "")
            pos = list(pos) + list(parse_points(positive_coords or "")[0])
            has_prompt = bool(pos) or parse_bbox_input(bbox_json, bbox) is not None
        except Exception:  # noqa: BLE001 - an unreadable prompt: leave the choice alone
            return name
        if not has_prompt or cls._model_installed(name.replace("[download] ", "")):
            return name
        from ._download_policy import downloads_allowed
        if downloads_allowed():        # allow_download=True: fetch and run the chosen model, as before NEONA
            return name
        sec = next((n for n, reg in sorted(MODEL_REGISTRY.items()) if reg.get("family") == "sec"), None)
        if sec is None or not cls._model_installed(sec):
            return name
        logger.info("[MEC] SeC pipeline: %s is not installed - using the installed %s.", name, sec)
        return sec

    @staticmethod
    def _is_sec_model(name) -> bool:
        """A SeC choice from model_manager's registry (e.g. "sec_4b"), which unified_segmentation cannot load."""
        return (MODEL_REGISTRY.get(str(name).replace("[download] ", ""), {}) or {}).get("family") == "sec"

    @staticmethod
    def _sec_segment(image, model_name, points_json, positive_coords, negative_coords, bbox_json, bbox, precision,
                     device):
        """L7.117: SeC on nodes/sec_engine via the Segment & Matte SeC backend (model_manager "sec_4b"). SeC tracks
        from a point or a box on frame 0; it cannot start from text alone (the backend says so)."""
        from .mask_matting.segmenters.video_backend import SeCSegmenter
        from .mask_matting.utils import parse_points
        from .utils import parse_bbox_input
        pos, neg = parse_points(points_json or "")
        for raw, is_pos in ((positive_coords, True), (negative_coords, False)):
            a, b = parse_points(raw or "")
            (pos if is_pos else neg).extend(a + b)
        box = parse_bbox_input(bbox_json, bbox)
        box = tuple(float(v) for v in np.asarray(box).reshape(-1)[:4]) if box is not None else None
        seg = SeCSegmenter(model_name=str(model_name).replace("[download] ", ""), device=device, precision=precision)
        out = seg.segment(image, positive_points=pos or None, negative_points=neg or None, bbox=box,
                          frame_annotation=0, tracking_direction="forward")
        return out["mask"].float().clamp(0, 1), float(out["score"])

    @staticmethod
    def _merged_points_json(points_json, positive_coords, negative_coords) -> str:
        """points_json plus the positive / negative coords as one MEC list [{"x","y","label"}] (label 1 / 0). Unchanged
        when there are no coords, so runs that only use points_json send exactly what they always sent."""
        if not (str(positive_coords or "").strip() or str(negative_coords or "").strip()):
            return points_json
        from .mask_matting.utils import parse_points
        pos, neg = parse_points(points_json or "")
        for raw, is_pos in ((positive_coords, True), (negative_coords, False)):
            a, b = parse_points(raw or "")
            (pos if is_pos else neg).extend(a + b)
        return json.dumps([{"x": float(x), "y": float(y), "label": 1} for x, y in pos]
                          + [{"x": float(x), "y": float(y), "label": 0} for x, y in neg])

    @staticmethod
    def _model_free_segment(image, points_json, positive_coords, negative_coords, bbox_json, bbox, text_prompt):
        """The prompts this node takes, through the model-free segmenter (GrabCut, tracked by optical flow)."""
        from .mask_matting.segmenters.classic_backend import ClassicSegmenter
        from .mask_matting.utils import parse_points
        from .utils import parse_bbox_input
        pos, neg = parse_points(points_json or "")
        for raw, is_pos in ((positive_coords, True), (negative_coords, False)):
            a, b = parse_points(raw or "")
            (pos if is_pos else neg).extend(a + b)
        box = parse_bbox_input(bbox_json, bbox)
        box = tuple(float(v) for v in np.asarray(box).reshape(-1)[:4]) if box is not None else None
        out = ClassicSegmenter().segment(image, positive_points=pos, negative_points=neg, bbox=box,
                                         text_prompt=text_prompt or "", tracking_direction="bidirectional")
        return out["mask"].float().clamp(0, 1), float(out["score"])

    def _model_free_matte(self, image, coarse_masks, edge_radius):
        from .mask_matting import _classic
        alphas = []
        for i in range(coarse_masks.shape[0]):
            tri = torch.from_numpy(self._generate_trimap(coarse_masks[i].cpu().numpy().astype(np.float32),
                                                         int(edge_radius)).astype(np.float32) / 255.0)
            img = image[min(i, image.shape[0] - 1):min(i, image.shape[0] - 1) + 1, ..., :3].float().cpu()
            alphas.append(_classic.guided_matte(img, tri.unsqueeze(0), radius=max(2, int(edge_radius)))[0])
        return torch.stack(alphas)

    # ── MatAnyone2 matting ────────────────────────────────────────────

    def _run_matanyone2(self, image, mask, n_warmup, B, H, W, device):
        """MatAnyone2 temporal alpha matting with warmup protocol."""
        loaded = get_or_load_model("matanyone2", precision="fp32", device=device)
        core = loaded["core"] if isinstance(loaded, dict) else loaded

        alphas = []
        failed: list = []

        first_img = image[0].permute(2, 0, 1).to(device)
        first_mask = mask[0].unsqueeze(0).to(device)
        first_mask_bin = (first_mask > 0.5).float()

        try:
            core.step(first_img, first_mask_bin)
        except Exception as exc:
            logger.debug("[MEC] MatAnyone2 initial step: %s", exc)

        for _ in _PB.track(range(n_warmup), n_warmup, "MatAnyone"):
            try:
                core.step(first_img, first_frame_pred=True)
            except TypeError:
                try:
                    core.step(first_img, first_mask_bin)
                except Exception:
                    break
            except Exception:
                break

        for i in _PB.track(range(B), B, "MatAnyone"):
            _IC.check()
            img_t = image[min(i, image.shape[0] - 1)].permute(2, 0, 1).to(device)
            m_t = mask[i].unsqueeze(0).to(device)
            m_bin = (m_t > 0.5).float()

            try:
                alpha = core.step(img_t, m_bin) if i == 0 else core.step(img_t)
                if isinstance(alpha, torch.Tensor):
                    alphas.append(alpha.cpu().squeeze())
                else:
                    alphas.append(torch.from_numpy(np.array(alpha, dtype=np.float32)))
            except Exception as exc:
                logger.warning("[MEC] MatAnyone2 frame %d: %s", i, exc)
                alphas.append(mask[i].cpu())
                failed.append((i, f"{type(exc).__name__}: {str(exc)[:160]}"))

        # L9.156: a frame MatAnyone2 could not matte carries the COARSE mask - say so; if no frame was matted, this is
        # not a MatAnyone2 result at all: raise, so the caller's visible ViTMatte fallback runs instead
        self._matting_failed = failed
        if failed and len(failed) == B:
            raise RuntimeError(f"MatAnyone2 failed on every frame ({failed[0][1]})")
        return torch.stack(alphas)

    # ── ViTMatte matting ──────────────────────────────────────────────

    def _run_vitmatte(self, image, mask, variant, edge_radius, B, H, W, device):
        """ViTMatte per-frame alpha matting."""
        from PIL import Image as PILImage

        try:
            loaded = get_or_load_model(variant, precision="fp32", device=device)
        except Exception as exc:
            # L9.547 NEONA: the registry knows only the distinctions-646 checkpoints; an installed composition-1k one
            # (e.g. hustvl/vitmatte-base-composition-1k in the HF cache) stands in before the guided-filter fallback
            from .mask_matting import _classic
            from .model_manager import load_vitmatte_alternate
            if not _classic.is_missing_model_error(exc):
                raise
            loaded = load_vitmatte_alternate(str(variant), device=device)
            if loaded is None:
                raise
            self._vitmatte_alternate = {"wanted": str(variant), "used": loaded["repo"], "path": loaded["path"]}
        if isinstance(loaded, dict):
            model, processor = loaded["model"], loaded["processor"]
        else:
            model, processor = loaded, None

        if processor is None:
            from transformers import VitMatteImageProcessor
            processor = VitMatteImageProcessor()

        dev = next(model.parameters()).device
        alphas = []

        for i in _PB.track(range(B), B, "MatAnyone"):
            _IC.check()
            img_np = (image[min(i, image.shape[0] - 1)].cpu().numpy() * 255).astype(np.uint8)
            mask_np = mask[i].cpu().numpy().astype(np.float32)

            trimap_u8 = self._generate_trimap(mask_np, edge_radius)
            pil_img = PILImage.fromarray(img_np[:, :, :3])
            pil_tri = PILImage.fromarray(trimap_u8, mode="L")

            inputs = processor(images=pil_img, trimaps=pil_tri, return_tensors="pt")
            inputs = {k: v.to(dev) for k, v in inputs.items()}

            with torch.no_grad():
                out = model(**inputs)

            a = out.alphas[0, 0].cpu()
            if a.shape[0] != H or a.shape[1] != W:
                a = F.interpolate(
                    a.unsqueeze(0).unsqueeze(0), (H, W),
                    mode="bilinear", align_corners=False,
                )[0, 0]

            edge_band = compute_edge_band_np(mask_np, edge_radius)
            eb_t = torch.from_numpy(edge_band)
            blended = mask[i].cpu() * (1 - eb_t) + a * eb_t
            alphas.append(blended)

        return torch.stack(alphas)

    # ── Edge refinement ───────────────────────────────────────────────

    def _edge_refine(self, image, alpha, method, edge_radius, B, H, W):
        """Post-matting edge refinement."""
        if method == "vitmatte":
            return self._run_vitmatte(
                image, alpha, "vitmatte_small", edge_radius, B, H, W,
                "cuda" if torch.cuda.is_available() else "cpu",
            )
        elif method == "guided_filter" and HAS_CV2:
            import cv2
            refined = []
            for i in _PB.track(range(B), B, "MatAnyone"):
                _IC.check()
                img_np = (image[min(i, image.shape[0] - 1)].cpu().numpy() * 255).astype(np.uint8)
                a_np = alpha[i].cpu().numpy()
                guide = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
                r = cv2.ximgproc.guidedFilter(
                    guide, a_np.astype(np.float32), edge_radius, 1e-4,
                ) if hasattr(cv2, 'ximgproc') else a_np
                refined.append(torch.from_numpy(r))
            return torch.stack(refined)
        elif method == "multi_scale_guided":
            from .utils import multi_scale_guided_refine
            refined = []
            for i in _PB.track(range(B), B, "MatAnyone"):
                _IC.check()
                img_np = (image[min(i, image.shape[0] - 1)].cpu().numpy() * 255).astype(np.uint8)
                a_np = alpha[i].cpu().numpy()
                r = multi_scale_guided_refine(img_np, a_np, edge_radius, 0.5)
                if r is not None:
                    refined.append(torch.from_numpy(r))
                else:
                    refined.append(alpha[i])
            return torch.stack(refined)

        return alpha

    # ── Post-processing ───────────────────────────────────────────────

    def _post_process(self, alpha, do_fill, min_size, B, H, W):
        """Fill holes and remove small regions."""
        processed = []
        for i in _PB.track(range(B), B, "MatAnyone"):
            _IC.check()
            a = alpha[i].cpu().numpy()
            if do_fill:
                a = fill_holes(a)
            if min_size > 0:
                a = remove_small_regions(a, min_size)
            processed.append(torch.from_numpy(a))
        return torch.stack(processed)

    # ── Trimap generation ─────────────────────────────────────────────

    @staticmethod
    def _generate_trimap(mask_np: np.ndarray, edge_radius: int) -> np.ndarray:
        """Generate 3-region trimap: 255=fg, 128=unknown, 0=bg."""
        if not HAS_CV2:
            out = np.zeros(mask_np.shape, dtype=np.uint8)
            out[mask_np > 0.5] = 255
            return out

        import cv2
        binary = (mask_np > 0.5).astype(np.uint8) * 255
        ksize = edge_radius * 2 + 1
        kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
        eroded = cv2.erode(binary, kern, iterations=1)
        dilated = cv2.dilate(binary, kern, iterations=1)
        unknown = (dilated > 127) & (eroded < 128)

        trimap = np.zeros(mask_np.shape, dtype=np.uint8)
        trimap[eroded > 127] = 255
        trimap[unknown] = 128
        return trimap
