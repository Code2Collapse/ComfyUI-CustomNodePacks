"""SAM 3.1 segmenter backend — fully independent.

Uses MEC's own vendored copy of Meta's SAM3 library at
``ComfyUI-CustomNodePacks/third_party/sam3_lib`` — no dependency on the
``comfyui-sam3`` pack, no dependency on the upstream ``sam3`` Python
package.

Weights live under ``ComfyUI/models/sam3.1/``.

Features
--------
* Points (positive + negative) — coords normalised to [0,1].
* Bounding boxes (positive only — model treats label=True as foreground).
* Open-vocabulary text prompts (e.g. "person in red").
* Mask-input refine pass — re-runs detection with the previous mask as
  input. Controlled by ``MEC_SAM31_REFINE`` env var (default off).
* Output is the union of all retained masks (>= confidence_threshold).

License
-------
The vendored library is Meta's SAM3 reference implementation. See
``third_party/sam3_lib`` and ``THIRD_PARTY_LICENSES/SAM3_LICENSE``.
"""
from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch

from ..utils import (
    backend_first_root,
    free_vram,
    interruptible_range,
    resolve_backend_weight,
)
from . import BaseSegmenter, register
from . import _core_sam3

logger = logging.getLogger("MEC.MaskMatting.SAM31")


# ──────────────────────────────────────────────────────────────────────
# Vendored library availability check.
# ──────────────────────────────────────────────────────────────────────
def _vendor_root() -> Path:
    # nodes/mask_matting/segmenters/sam31_backend.py -> pack/third_party/sam3_lib
    here = Path(__file__).resolve()
    return here.parents[3] / "third_party" / "sam3_lib"


def _have_vendor() -> bool:
    root = _vendor_root()
    return (root / "__init__.py").is_file() and (root / "model" / "sam3_image_processor.py").is_file()


def _import_vendor():
    """Import vendored sam3_lib via the pack's package namespace."""
    import importlib
    import sys

    pkg = __package__ or ""
    pack_pkg = ".".join(pkg.split(".")[:-3]) if pkg else ""
    if pack_pkg:
        try:
            mod = importlib.import_module(f"{pack_pkg}.third_party.sam3_lib")
            proc = importlib.import_module(f"{pack_pkg}.third_party.sam3_lib.model.sam3_image_processor")
            return mod, proc
        except ImportError:
            pass

    vendor_parent = str(_vendor_root().parent)
    if vendor_parent not in sys.path:
        sys.path.insert(0, vendor_parent)
    mod = importlib.import_module("sam3_lib")
    proc = importlib.import_module("sam3_lib.model.sam3_image_processor")
    return mod, proc


# ──────────────────────────────────────────────────────────────────────
# Backend
# ──────────────────────────────────────────────────────────────────────
@register
class SAM31Segmenter(BaseSegmenter):
    """SAM 3.1 — points + bbox + text + mask-refine, fully independent."""

    KEY = "sam3.1"
    DISPLAY = "SAM 3.1 (independent: text + points + bbox)"
    MODELS_KEY = "sam3.1"
    SUPPORTS_MODES = {"points", "bbox", "text", "video", "auto"}

    #: Widgets this backend reads; the node shows only these.
    PARAMS = (
        "text_prompt", "positive_points", "negative_points", "bbox", "neg_bbox", "frame_annotation", "object_id", "multimask",
    )
    # L7.125 (owner 2026-10-29): without the vendored library, ComfyUI's own SAM 3 (core 0.39+) runs it
    STATUS = "ready" if (_have_vendor() or _core_sam3.available()) else "missing-deps"

    DEFAULT_CONF = 0.20

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._processor = None
        self._video_predictor = None
        self._core = None                     # L7.125: ComfyUI's own SAM 3 when the library is not here

    def load(self) -> None:
        if self._model is not None:
            return
        use_core = not _have_vendor()
        if use_core and not _core_sam3.available():
            raise RuntimeError(
                "SAM 3.1 cannot run here: its library is not part of ComfyUI-CustomNodePacks (looked for it in "
                f"{_vendor_root()}) and this ComfyUI has no SAM 3 of its own (it arrived in ComfyUI 0.39; "
                "C2C_SAM_CORE=0 also turns that path off). Update ComfyUI to 0.39 or newer."
            )
        ckpt = resolve_backend_weight(self.MODELS_KEY, self.model_name) if self.model_name else None
        if (ckpt is None or not os.path.isfile(ckpt)) and self.model_name and os.path.isabs(self.model_name) \
                and os.path.isfile(self.model_name):
            ckpt = self.model_name      # L7.114: a checkpoint the viewer found in models/sam3/ or another SAM folder
        if ckpt is None or not os.path.isfile(ckpt):
            # Auto-discover any installed SAM 3.1 or SAM 3 checkpoint (models/sam3.1/ or models/sam3/) before failing
            # so ComfyUI's core SAM 3 runs real tracking instead of falling back to model-free GrabCut.
            from ..utils import list_backend_files, rank_sam31_candidates
            for alt_key in ("sam3.1", "sam3"):
                for cand in rank_sam31_candidates(list_backend_files(alt_key)):
                    p = resolve_backend_weight(alt_key, cand)
                    if p and os.path.isfile(p):
                        ckpt = p
                        logger.info("[SAM3.1] Using installed %s checkpoint: %s", alt_key, ckpt)
                        break
                if ckpt and os.path.isfile(ckpt):
                    break
        if ckpt is None or not os.path.isfile(ckpt):
            # L7.97: absolute folder + file. "(auto)" with nothing installed arrives here with no name: name the
            # first preset as the file to get.
            from ..utils import list_backend_presets
            root = os.path.abspath(backend_first_root(self.MODELS_KEY))
            presets = list_backend_presets(self.MODELS_KEY)
            want = self.model_name or (presets[0]["name"] if presets else "a SAM 3.1 checkpoint")
            raise FileNotFoundError(
                f"SAM 3.1 / SAM 3 checkpoint is not installed. Expected file '{want}' in folder: {root} "
                f"(or {os.path.abspath(backend_first_root('sam3'))}). Place it there, or pick a [preset:sam3.1] "
                "entry and tick auto_download to download it there."
            )

        if use_core:
            try:
                self._core = _core_sam3.get(f"{self.MODELS_KEY}/{os.path.basename(ckpt)}", ckpt)
            except _core_sam3.IncompatibleWeight as exc:
                # L9.547 P0-1: e.g. 1038lab's sam3.safetensors - try the next installed SAM 3.1 / SAM 3 file
                self._core, ckpt = self._next_compatible(ckpt, exc)
            self._model = self._core
            logger.info("[SAM3.1] running on ComfyUI's own SAM 3 (%s)", ckpt)
            return

        mod, proc_mod = _import_vendor()
        Sam3VideoPredictor = mod.Sam3VideoPredictor  # type: ignore[attr-defined]
        Sam3Processor = proc_mod.Sam3Processor  # type: ignore[attr-defined]

        bpe_path = _vendor_root() / "bpe_simple_vocab_16e6.txt.gz"
        if not bpe_path.is_file():
            raise FileNotFoundError(f"BPE tokenizer missing: {bpe_path}")

        logger.warning(
            "[SAM3.1] building model from %s (device=%s precision=%s)",
            ckpt, self.device, self.precision,
        )

        self._video_predictor = Sam3VideoPredictor(
            checkpoint_path=str(ckpt),
            bpe_path=str(bpe_path),
            enable_inst_interactivity=True,
        )
        detector = self._video_predictor.model.detector
        self._processor = Sam3Processor(
            model=detector,
            resolution=1008,
            device=str(self.device),
            confidence_threshold=self.DEFAULT_CONF,
        )
        self._model = self._processor

    # ── helpers ─────────────────────────────────────────────────────────
    def _next_compatible(self, bad: str, exc: Exception):
        """The first other installed SAM 3.1 / SAM 3 file ComfyUI's SAM 3 accepts, as (handle, path); re-raise
        ``exc`` when there is none."""
        from ..utils import list_backend_files, rank_sam31_candidates
        tried = {os.path.normcase(os.path.realpath(bad))}
        for alt_key in ("sam3.1", "sam3"):
            for cand in rank_sam31_candidates(list_backend_files(alt_key)):
                p = resolve_backend_weight(alt_key, cand)
                if not p or not os.path.isfile(p) or os.path.normcase(os.path.realpath(p)) in tried:
                    continue
                tried.add(os.path.normcase(os.path.realpath(p)))
                try:
                    h = _core_sam3.get(f"{alt_key}/{os.path.basename(p)}", p)
                except _core_sam3.IncompatibleWeight:
                    continue
                logger.warning("[SAM3.1] %s - using the installed %s instead.", exc, p)
                return h, p
        raise exc

    @staticmethod
    def _to_pil(frame_hwc: np.ndarray):
        from PIL import Image
        u8 = (frame_hwc * 255).clip(0, 255).astype(np.uint8)
        return Image.fromarray(u8)

    @staticmethod
    def _norm_points(points, W: int, H: int) -> List[List[float]]:
        out: List[List[float]] = []
        for p in points or []:
            x = float(p[0]) / max(W, 1)
            y = float(p[1]) / max(H, 1)
            out.append([max(0.0, min(1.0, x)), max(0.0, min(1.0, y))])
        return out

    @staticmethod
    def _xyxy_to_cxcywh_norm(box: Tuple[int, int, int, int], W: int, H: int) -> List[float]:
        """Convert pixel xyxy to normalized cxcywh (SAM 3.1 input format)."""
        x0, y0, x1, y1 = (float(v) for v in box)
        # Clamp + ensure x1>x0, y1>y0
        x0, x1 = sorted((x0, x1))
        y0, y1 = sorted((y0, y1))
        x0 = max(0.0, min(float(W), x0))
        x1 = max(0.0, min(float(W), x1))
        y0 = max(0.0, min(float(H), y0))
        y1 = max(0.0, min(float(H), y1))
        cx = (x0 + x1) * 0.5 / max(W, 1)
        cy = (y0 + y1) * 0.5 / max(H, 1)
        w = max(x1 - x0, 1.0) / max(W, 1)
        h = max(y1 - y0, 1.0) / max(H, 1)
        return [cx, cy, w, h]

    def _seg_one(self, frame_hwc: np.ndarray, pos, neg, bbox, neg_bbox, text):
        if self._core is not None:
            with torch.no_grad():
                return self._core.segment_union(frame_hwc, pos, neg, bbox, neg_bbox, text)
        H, W = frame_hwc.shape[:2]
        pil = self._to_pil(frame_hwc)
        proc = self._processor
        proc.set_confidence_threshold(self.DEFAULT_CONF)
        state = proc.set_image(pil)

        if text and text.strip():
            state = proc.set_text_prompt(text.strip(), state)

        # Combined pos+neg bbox prompts in a single forward pass.
        # SAM 3.1 vendored API takes [cx,cy,w,h] normalized boxes + bool labels
        # (True=include, False=exclude). Native support — no second pass needed.
        boxes_norm: List[List[float]] = []
        box_labels: List[bool] = []
        if bbox is not None:
            boxes_norm.append(self._xyxy_to_cxcywh_norm(bbox, W, H))
            box_labels.append(True)
        if neg_bbox is not None:
            boxes_norm.append(self._xyxy_to_cxcywh_norm(neg_bbox, W, H))
            box_labels.append(False)
        if boxes_norm:
            state = proc.add_multiple_box_prompts(boxes_norm, box_labels, state)

        pos_pts = self._norm_points(pos, W, H)
        neg_pts = self._norm_points(neg, W, H)
        if pos_pts or neg_pts:
            state = proc.add_point_prompt(
                pos_pts + neg_pts,
                [1] * len(pos_pts) + [0] * len(neg_pts),
                state,
            )

        # Optional refine pass.
        if _sam31_refine_on():
            try:
                m_logits = state.get("masks_logits")
                if m_logits is not None and m_logits.numel() > 0:
                    state = proc.add_mask_prompt(m_logits[0].squeeze(0), state)
            except Exception as exc:
                logger.warning("[SAM3.1] refine skipped: %s", exc)

        masks = state.get("masks", None)
        scores = state.get("scores", None)

        if masks is None or len(masks) == 0:
            return np.zeros((H, W), dtype=np.float32), 0.0

        m = masks.to(torch.float32).squeeze(1).max(dim=0).values
        m_np = m.cpu().numpy().astype(np.float32)
        score = float(scores.max().item()) if scores is not None and len(scores) else 0.0
        return m_np, score

    def detect_objects(self, frame_hwc: np.ndarray, text: str = "", pos=None, neg=None, boxes=None):
        """Every object SAM 3.1 keeps on one frame, separately (L7.114, the viewer's Find / click): the same prompts
        as _seg_one, without the union. Returns [{"mask": HxW float, "box": [x0, y0, x1, y1] px, "score": float}]."""
        self.load()
        if self._core is not None:
            with torch.no_grad():
                return self._core.detect(frame_hwc, text or "", pos or [], neg or [], boxes or [])
        H, W = frame_hwc.shape[:2]
        proc = self._processor
        proc.set_confidence_threshold(self.DEFAULT_CONF)
        state = proc.set_image(self._to_pil(frame_hwc))
        if text and text.strip():
            state = proc.set_text_prompt(text.strip(), state)
        if boxes:
            state = proc.add_multiple_box_prompts([self._xyxy_to_cxcywh_norm(b, W, H) for b in boxes],
                                                  [True] * len(boxes), state)
        pos_pts = self._norm_points(pos or [], W, H)
        neg_pts = self._norm_points(neg or [], W, H)
        if pos_pts or neg_pts:
            state = proc.add_point_prompt(pos_pts + neg_pts, [1] * len(pos_pts) + [0] * len(neg_pts), state)
        masks, scores, bxs = state.get("masks"), state.get("scores"), state.get("boxes")
        out = []
        if masks is None or len(masks) == 0:
            return out
        for i in range(len(masks)):
            m = masks[i].to(torch.float32).reshape(-1, H, W)[0].cpu().numpy()
            box = [float(v) for v in bxs[i].tolist()] if bxs is not None and len(bxs) > i else None
            out.append({"mask": m, "box": box, "score": float(scores[i]) if scores is not None else 0.0})
        return out

    # ── public ──────────────────────────────────────────────────────────
    def segment(self, image_bhwc, *, mode="auto",
                positive_points=None, negative_points=None,
                bbox=None, neg_bbox=None, text_prompt="", frame_annotation=0,
                object_id=0, max_frames=0, memory_size=8,
                start_frame=0, end_frame=-1, individual_objects=False,
                tracking_direction="forward", seed=0):
        try:
            self.load()
            B = image_bhwc.shape[0]
            tracked = self._track_clip_core(image_bhwc, positive_points, negative_points, bbox, neg_bbox,
                                            text_prompt, frame_annotation)
            if tracked is not None:
                return tracked
            outs: List[np.ndarray] = []
            score = 0.0
            for i in interruptible_range(B, label="sam3.1"):
                m, s = self._seg_one(
                    image_bhwc[i].cpu().numpy(),
                    positive_points or [], negative_points or [],
                    bbox, neg_bbox, text_prompt,
                )
                outs.append(m)
                score = max(score, s)
            mask_t = torch.from_numpy(np.stack(outs, 0))
            logger.warning(
                "[SAM3.1] segment done — B=%d sum=%.1f score=%.3f text=%r pts=+%d/-%d bbox=%s neg_bbox=%s",
                B, float(mask_t.sum()), score, (text_prompt or "")[:32],
                len(positive_points or []), len(negative_points or []),
                bbox, neg_bbox,
            )
            return {"mask": mask_t.float(), "score": float(score),
                    "info": {"backend": self.KEY}}
        except Exception:
            free_vram()
            raise

    def _track_clip_core(self, image_bhwc, positive_points, negative_points, bbox, neg_bbox, text_prompt,
                         frame_annotation):
        """L9.156: a clip on ComfyUI's own SAM 3 is segmented on its annotated frame and TRACKED from there (it used to
        apply the same pixel prompts to every frame). None = not applicable (one frame, the library path, or an empty
        seed - then the per-frame path runs as before)."""
        B = int(image_bhwc.shape[0])
        if self._core is None or B < 2:
            return None
        k = max(0, min(B - 1, int(frame_annotation or 0)))
        m, s = self._seg_one(image_bhwc[k].cpu().numpy(), positive_points or [], negative_points or [],
                             bbox, neg_bbox, text_prompt)
        seed = torch.from_numpy(np.asarray(m, dtype=np.float32))
        if float(seed.sum()) <= 0:
            return None
        if (getattr(self, "text_multi_object", False) and text_prompt and str(text_prompt).strip()
                and not positive_points and not negative_points and bbox is None and neg_bbox is None):
            # L9.547 S11 (opt-in): several text matches and nothing to pick among them - each match is tracked as its
            # own object and the MASK is their union (one merged seed lets the tracker drop or blend them)
            frame = image_bhwc[k].cpu().numpy()
            objs = [np.asarray(o["mask"], np.float32) for o in self._core.detect(frame, str(text_prompt).strip(),
                                                                                  [], [], [])]
            objs = [o for o in objs if float((o > 0.5).sum()) > 0]
            if len(objs) > 1:
                mask_t = None
                for o in objs:
                    t = _core_sam3.track_clip(self._core, image_bhwc, torch.from_numpy(o), k).float()
                    mask_t = t if mask_t is None else torch.maximum(mask_t, t)
                return {"mask": mask_t, "score": float(s),
                        "info": {"backend": self.KEY, "tracked": True, "seed_frame": k, "text_objects": len(objs)}}
        mask_t = _core_sam3.track_clip(self._core, image_bhwc, seed, k)
        return {"mask": mask_t.float(), "score": float(s),
                "info": {"backend": self.KEY, "tracked": True, "seed_frame": k}}

    def unload(self) -> None:
        if self._core is not None:
            _core_sam3.release()              # the shared checkpoint (the viewer loads it again when needed)
        self._core = None
        self._processor = None
        self._video_predictor = None
        self._model = None
        free_vram()


def _sam31_refine_on() -> bool:
    """L3.01: C2C setting 'SAM 3.1 refine pass'; MEC_SAM31_REFINE=1 still wins."""
    try:
        from ... import _c2c_settings as _S
        return bool(_S.get("c2c.matte.sam31Refine"))
    except Exception:  # noqa: BLE001
        return os.environ.get("MEC_SAM31_REFINE", "0") == "1"
