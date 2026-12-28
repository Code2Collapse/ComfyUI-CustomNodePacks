"""
MaskTrackerMEC – Unified video mask tracking / propagation / consistency.

Combines (via composition) the previously-separate video-tracking nodes:
    motion             → MotionMaskTrackerMEC      (per-frame motion detection)
    propagate          → MaskPropagateVideo        (one-frame seed → all frames)
    anchor             → TemporalAnchorMEC         (SDF-based mask interpolation)
    consistency_check  → TemporalConsistencyCheckerMEC (flicker scoring)
    stabilize          → MaskTemporalMEC           (L7.65 P07)
    spline_track       → SplineMaskTrackerMEC      (L7.65 P01; the former Spline Mask "track" mode)
    bbox_smooth        → BBoxSmooth                (L7.65 P01; the former Mask Edit "bbox_smooth" mode)

Single ``mode`` widget selects which engine runs. All modes share the
``mask`` + ``video`` (IMAGE) input pair.

Unified RETURN_TYPES (9 ports; 5-8 appended, so saved links keep their slots):
    0 MASK         masks            (per-frame mask batch)
    1 IMAGE        preview          (preview overlay or passthrough)
    2 FLOAT        score            (motion intensity / confidence / flicker score)
    3 STRING       info_json        (mode-specific diagnostic JSON; bbox_smooth: the smoothed boxes)
    4 STRING       metric           (which mode/metric produced the result)
    5 STRING       warning          (stabilize)
    6 BBOX         bboxes           (bbox_smooth)
    7 BBOX         primary_bbox     (bbox_smooth)
    8 SPLINE_DATA  spline_data_out  (the spline keyframes, passed through)
"""

from __future__ import annotations

import json

import torch

from . import _sam_choice
from ._is_changed_util import hash_args_and_kwargs
from .motion_mask_tracker import MotionMaskTrackerMEC
from .mask_propagate_video import MaskPropagateVideo
from .temporal_anchor import TemporalAnchorMEC
from .temporal_consistency_checker import TemporalConsistencyCheckerMEC


def _empty_mask_like(video: torch.Tensor | None,
                     mask: torch.Tensor | None) -> torch.Tensor:
    if video is not None and isinstance(video, torch.Tensor) and video.dim() == 4:
        return torch.zeros(video.shape[0], video.shape[1], video.shape[2],
                           dtype=torch.float32)
    if mask is not None and isinstance(mask, torch.Tensor):
        if mask.dim() == 3:
            return torch.zeros_like(mask, dtype=torch.float32)
        if mask.dim() == 2:
            return torch.zeros(1, mask.shape[0], mask.shape[1],
                               dtype=torch.float32)
    return torch.zeros(1, 64, 64, dtype=torch.float32)


def _empty_image_like(video: torch.Tensor | None) -> torch.Tensor:
    if video is not None and isinstance(video, torch.Tensor) and video.dim() == 4:
        return torch.zeros_like(video, dtype=torch.float32)
    return torch.zeros(1, 64, 64, 3, dtype=torch.float32)


class MaskTrackerMEC:
    """Unified video-mask tracker — motion / propagate / anchor / consistency.

    All modes accept the same (mask, video) pair plus mode-specific
    widgets. Heavy work runs on CPU/torch; optional cv2 paths kick in
    automatically when available.
    """

    # "stabilize" is the former Mask Temporal Stabilizer + Integrity node (L7.65 P07; engine
    # nodes/mask_matting/temporal_node.py), appended so saved mode values keep their meaning.
    # "spline_track" (card P07) and "bbox_smooth" (owner 2026-10-27, D7.65c) are the former Spline Mask "track" and
    # Mask Edit "bbox_smooth" modes (L7.65 P01), by the same engines (spline_mask_tracker.py, bbox_nodes.py)
    MODES = ["motion", "propagate", "anchor", "consistency_check", "stabilize", "spline_track", "bbox_smooth"]
    # L7.81: the per-method detection parameters (shown by detection_mode) sit in a "Detection" section (the "More"
    # bar of js/_c2c_node_layout.js in both renderers; A28: no core "advanced" flag, Nodes 2.0 would fold it twice)
    _DETECTION = ("pixel_diff_enabled", "pixel_diff_threshold", "flow_enabled", "flow_threshold", "flow_algorithm",
                  "bg_sub_enabled", "bg_model_frames", "bg_sub_threshold", "hist_enabled", "hist_grid_size",
                  "hist_threshold", "combine_method")

    @classmethod
    def INPUT_TYPES(cls):
        spec = cls._input_types()
        for name in cls._DETECTION:
            opts = spec["required"][name][1]
            opts["c2c_section"] = "Detection"
        return spec

    @classmethod
    def _input_types(cls):
        return {
            "required": {
                "mode": (cls.MODES, {
                    "default": "motion",
                    "tooltip": (
                        "motion: per-frame motion mask (pixel/flow/bg/hist).\n"
                        "propagate: seed mask on one frame, push to all frames.\n"
                        "anchor: SDF interpolation between anchor masks.\n"
                        "consistency_check: score flicker between consecutive frames.\n"
                        "stabilize: smooth a mask batch over time and flag frames that drop or jump.\n"
                        "spline_track: follow spline keyframes through the video (Lucas-Kanade).\n"
                        "bbox_smooth: smooth a list of boxes over time."
                    ),
                }),

                # ── motion-mode params ──
                "camera_compensation": ("BOOLEAN", {"default": True,
                    "tooltip": "[motion] subtract global camera motion"}),
                "stabilization_method": (["homography", "affine", "translation"], {
                    "default": "homography",
                    "tooltip": "[motion] camera-motion model"}),
                "detection_mode": (["combined", "pixel_diff", "optical_flow",
                                     "background_sub", "histogram_diff"], {
                    "default": "combined",
                    "tooltip": "[motion] active method(s)"}),
                "pixel_diff_enabled": ("BOOLEAN", {"default": True,
                    "tooltip": "[motion] enable pixel-diff method"}),
                "pixel_diff_threshold": ("FLOAT", {
                    "default": 0.05, "min": 0.001, "max": 1.0, "step": 0.001,
                    "tooltip": "[motion] pixel-diff threshold"}),
                "flow_enabled": ("BOOLEAN", {"default": True,
                    "tooltip": "[motion] enable optical flow"}),
                "flow_threshold": ("FLOAT", {
                    "default": 1.0, "min": 0.1, "max": 50.0, "step": 0.1,
                    "tooltip": "[motion] flow magnitude threshold"}),
                "flow_algorithm": (["farneback", "phase_correlation"], {
                    "default": "farneback",
                    "tooltip": "[motion] flow algorithm"}),
                "bg_sub_enabled": ("BOOLEAN", {"default": False,
                    "tooltip": "[motion] background subtraction"}),
                "bg_model_frames": ("INT", {
                    "default": 5, "min": 1, "max": 30, "step": 1,
                    "tooltip": "[motion] frames for bg model"}),
                "bg_sub_threshold": ("FLOAT", {
                    "default": 0.1, "min": 0.001, "max": 1.0, "step": 0.001,
                    "tooltip": "[motion] bg-diff threshold"}),
                "hist_enabled": ("BOOLEAN", {"default": False,
                    "tooltip": "[motion] histogram diff"}),
                "hist_grid_size": ("INT", {
                    "default": 16, "min": 4, "max": 64, "step": 4,
                    "tooltip": "[motion] histogram grid NxN"}),
                "hist_threshold": ("FLOAT", {
                    "default": 0.15, "min": 0.01, "max": 1.0, "step": 0.01,
                    "tooltip": "[motion] histogram L2 threshold"}),
                "combine_method": (["union", "intersection"], {
                    "default": "union",
                    "tooltip": "[motion] method combination"}),
                "grow_pixels": ("FLOAT", {
                    "default": 4.0, "min": 0.0, "max": 64.0, "step": 1.0,
                    "tooltip": "[motion] dilate result"}),
                "min_region_size": ("INT", {
                    "default": 100, "min": 0, "max": 10000, "step": 10,
                    "tooltip": "[motion] noise filter"}),
                "temporal_smooth": ("BOOLEAN", {"default": True,
                    "tooltip": "[motion] gaussian time smoothing"}),

                # ── propagate-mode params ──
                "source_frame": ("INT", {
                    "default": 0, "min": 0, "max": 99999,
                    "tooltip": "[propagate] frame where mask is drawn"}),
                "propagate_mode": (MaskPropagateVideo.PROPAGATION_MODES, {
                    "default": "static",
                    "tooltip": "[propagate] propagation method"}),
                "prop_flow_threshold": ("FLOAT", {
                    "default": 2.0, "min": 0.0, "max": 50.0, "step": 0.5,
                    "tooltip": "[propagate] optical-flow threshold"}),
                "fade_start": ("FLOAT", {
                    "default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01,
                    "tooltip": "[propagate] opacity at source frame"}),
                "fade_end": ("FLOAT", {
                    "default": 0.0, "min": 0.0, "max": 1.0, "step": 0.01,
                    "tooltip": "[propagate] opacity at last frame"}),
                "bidirectional": ("BOOLEAN", {"default": True,
                    "tooltip": "[propagate] forward+backward from source"}),

                # ── anchor-mode params ──
                "anchor_frames": ("STRING", {
                    "default": "0",
                    "tooltip": "[anchor] CSV frame indices for each anchor mask"}),
                "total_frames": ("INT", {
                    "default": 30, "min": 1, "max": 99999,
                    "tooltip": "[anchor] total output frames"}),
                "easing": (["linear", "ease_in", "ease_out", "smooth_step"], {
                    "default": "smooth_step",
                    "tooltip": "[anchor] easing curve"}),
                "sdf_iterations": ("INT", {
                    "default": 64, "min": 4, "max": 512, "step": 4,
                    "tooltip": "[anchor] SDF diffusion iterations"}),
                "flow_refinement": ("BOOLEAN", {"default": False,
                    "tooltip": "[anchor] optical-flow refine (needs video)"}),

                # ── consistency-check params ──
                "metric": (TemporalConsistencyCheckerMEC.METRICS, {
                    "default": "pixel_diff",
                    "tooltip": "[consistency_check] metric"}),
                "binarize_threshold": ("FLOAT", {
                    "default": 0.5, "min": 0.01, "max": 0.99, "step": 0.01,
                    "tooltip": "[consistency_check] mask binarize threshold"}),
            },
            "optional": {
                "mask": ("MASK", {
                    "tooltip": "Required by propagate (seed), anchor (anchor stack), "
                               "consistency_check (mask_iou). Optional for motion.",
                }),
                "video": ("IMAGE", {
                    "tooltip": "Video frame batch (B,H,W,C). Required by motion, "
                               "propagate, anchor flow_refinement, and pixel/flow consistency.",
                }),
                "sam_model": ("SAM_MODEL", {
                    "tooltip": "[propagate sam2_video mode] SAM2 model from another node; used instead of sam_model_name.",
                }),
                "points_json": ("STRING", {
                    "default": "", "multiline": True,
                    "tooltip": "[propagate sam2_video mode] point prompts",
                }),
                # [stabilize] - appended after the existing inputs so saved Mask Tracker values keep their positions
                "stabilize_temporal_mode": (["none", "gaussian", "raft_flow", "dis_flow"], {
                    "default": "none",
                    "tooltip": "[stabilize] none = integrity report only; gaussian = smooth across frames; "
                               "raft_flow = blend each frame with the flow-warped previous one (RAFT weights; when absent "
                               "or not downloadable it uses dis_flow and says so). dis_flow = the same with classical OpenCV DIS flow, "
                               "NO weights, approximate, CPU (about 2 s per 1080p frame)."}),
                "stabilize_blend": ("FLOAT", {
                    "default": 0.5, "min": 0.0, "max": 1.0, "step": 0.05,
                    "tooltip": "[stabilize] mix factor: 1.0 = pure warped-previous, 0.0 = current only."}),
                "stabilize_sigma": ("FLOAT", {
                    "default": 1.0, "min": 0.0, "max": 8.0, "step": 0.1,
                    "tooltip": "[stabilize] gaussian sigma (gaussian only)."}),
                "stabilize_device": (["cuda", "cpu"], {"default": "cuda", "tooltip": "[stabilize] where to run."}),
                "stabilize_drop_threshold": ("FLOAT", {
                    "default": 0.40, "min": 0.0, "max": 1.0, "step": 0.05,
                    "tooltip": "[stabilize] area ratio / IoU below this flags the frame."}),
                "stabilize_jump_threshold": ("FLOAT", {
                    "default": 0.15, "min": 0.0, "max": 1.0, "step": 0.01,
                    "tooltip": "[stabilize] centroid jump (normalized) above this flags the frame."}),
                # [spline_track] / [bbox_smooth] - appended (L7.65 P01), same specs as the Spline Mask / Mask Edit
                # widgets they replace, so a migrated value lands unchanged
                "spline_data": ("STRING", {
                    "default": "[]", "multiline": False,
                    "tooltip": "[spline_track] keyframes from the spline tracker canvas: "
                               "[{frame:int, points:[[x,y],…]}, …]."}),
                "spline_closed": ("BOOLEAN", {"default": True,
                    "tooltip": "[spline_track] closed loop (a filled shape) vs open path (a stroke)."}),
                "spline_samples_per_segment": ("INT", {"default": 20, "min": 2, "max": 128, "step": 1,
                    "tooltip": "[spline_track] curve resolution per segment."}),
                "spline_tracking_weight": ("FLOAT", {"default": 0.7, "min": 0.0, "max": 1.0, "step": 0.05,
                    "tooltip": "[spline_track] blend between the tracker and the keyframe interpolation "
                               "(1 = pure Lucas-Kanade, 0 = pure interpolation)."}),
                "spline_klt_window": ("INT", {"default": 21, "min": 5, "max": 51, "step": 2,
                    "tooltip": "[spline_track] Lucas-Kanade window size."}),
                "spline_feather_radius": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 64.0, "step": 0.5,
                    "tooltip": "[spline_track] gaussian edge feather."}),
                "spline_stroke_width": ("INT", {"default": 3, "min": 1, "max": 64, "step": 1,
                    "tooltip": "[spline_track] stroke width of an open spline."}),
                "bbox_json": ("STRING", {"default": "[]", "multiline": True,
                    "tooltip": "[bbox_smooth] JSON array of [x,y,w,h], one per frame."}),
                "bbox_radius": ("INT", {"default": 3, "min": 1, "max": 30, "step": 1,
                    "tooltip": "[bbox_smooth] smoothing window radius in frames."}),
                "bbox_method": (["median_then_exponential", "moving_average", "exponential", "median"], {
                    "default": "median_then_exponential", "tooltip": "[bbox_smooth] smoothing strategy."}),
                "bbox_alpha": ("FLOAT", {"default": 0.3, "min": 0.05, "max": 1.0, "step": 0.05,
                    "tooltip": "[bbox_smooth] exponential factor."}),
                # L9.262: appended LAST so saved values keep their positions; the pack's download consent (L7.97)
                "allow_download": ("BOOLEAN", {"default": False,
                    "tooltip": "[stabilize, raft_flow] let the node download torchvision's RAFT-small weights (about "
                               "4 MB) if they are not on this machine yet. Off: an existing copy is used; with none, "
                               "classical DIS flow (approximate, no weights) runs instead and the warning says so "
                               "(C2C setting 'Model-free fallbacks' off: the mask passes through unchanged). "
                               "[propagate, sam2_video] let sam_model_name fetch a '[download]' model."}),
                # L7.66: the SAM model dropdown (appended LAST; "none" = as before)
                _sam_choice.INPUT: _sam_choice.spec("propagate, sam2_video", "allow_download"),
            },
        }

    RETURN_TYPES = ("MASK", "IMAGE", "FLOAT", "STRING", "STRING", "STRING", "BBOX", "BBOX", "SPLINE_DATA")
    RETURN_NAMES = ("masks", "preview", "score", "info_json", "metric", "warning", "bboxes", "primary_bbox",
                    "spline_data_out")
    OUTPUT_TOOLTIPS = (
        "Per-frame mask batch (B,H,W).",
        "Preview overlay (propagate) or video passthrough.",
        "Mode-specific scalar: motion intensity / mean confidence / flicker score.",
        "Mode-specific JSON diagnostic payload.",
        "Mode/metric label string.",
        "[stabilize] frames whose mask dropped or jumped, in words; empty when none (and in the other modes).",
        "[bbox_smooth] the smoothed boxes, one [x,y,w,h] per frame; empty in the other modes.",
        "[bbox_smooth] the first smoothed box; [0,0,0,0] in the other modes.",
        "The spline keyframes (spline_data), passed through.",
    )
    FUNCTION = "execute"
    CATEGORY = "C2C/Video"
    DESCRIPTION = (
        "Unified video-mask tracker. Pick a mode and the corresponding "
        "engine runs. All modes share the (mask, video) input pair. "
        "Heavy work is chunked/vectorized; CPU fallback always available."
    )

    @classmethod
    def VALIDATE_INPUTS(cls, sam_model_name=_sam_choice.NONE):
        return _sam_choice.validate(sam_model_name)

    @classmethod
    def IS_CHANGED(cls, mode, camera_compensation, stabilization_method,
                   detection_mode, pixel_diff_enabled, pixel_diff_threshold,
                   flow_enabled, flow_threshold, flow_algorithm,
                   bg_sub_enabled, bg_model_frames, bg_sub_threshold,
                   hist_enabled, hist_grid_size, hist_threshold,
                   combine_method, grow_pixels, min_region_size,
                   temporal_smooth, source_frame, propagate_mode,
                   prop_flow_threshold, fade_start, fade_end, bidirectional,
                   anchor_frames, total_frames, easing, sdf_iterations,
                   flow_refinement, metric, binarize_threshold,
                   mask=None, video=None, sam_model=None, points_json="",
                   **kwargs):
        return hash_args_and_kwargs(
            mode, camera_compensation, stabilization_method, detection_mode,
            pixel_diff_enabled, pixel_diff_threshold, flow_enabled,
            flow_threshold, flow_algorithm, bg_sub_enabled, bg_model_frames,
            bg_sub_threshold, hist_enabled, hist_grid_size, hist_threshold,
            combine_method, grow_pixels, min_region_size, temporal_smooth,
            source_frame, propagate_mode, prop_flow_threshold, fade_start,
            fade_end, bidirectional, anchor_frames, total_frames, easing,
            sdf_iterations, flow_refinement, metric, binarize_threshold,
            mask, video, sam_model, points_json, **kwargs,
        )

    # ──────────────────────────────────────────────────────────────────
    def execute(self, mode,
                camera_compensation, stabilization_method, detection_mode,
                pixel_diff_enabled, pixel_diff_threshold,
                flow_enabled, flow_threshold, flow_algorithm,
                bg_sub_enabled, bg_model_frames, bg_sub_threshold,
                hist_enabled, hist_grid_size, hist_threshold,
                combine_method, grow_pixels, min_region_size,
                temporal_smooth,
                source_frame, propagate_mode, prop_flow_threshold,
                fade_start, fade_end, bidirectional,
                anchor_frames, total_frames, easing, sdf_iterations,
                flow_refinement,
                metric, binarize_threshold,
                mask=None, video=None, sam_model=None, points_json="", **appended):

        if mode == "stabilize":
            return self._with_viewer((*self._mode_stabilize(video, mask, appended), *self._no_boxes(appended)),
                                     video, mask, mode)
        if mode == "spline_track":
            return self._with_viewer(self._mode_spline_track(video, appended), video, mask, mode)
        if mode == "bbox_smooth":
            return self._mode_bbox_smooth(appended)
        if video is not None and (
            not isinstance(video, torch.Tensor) or video.ndim != 4
        ):
            raise ValueError("MaskTrackerMEC expects video IMAGE tensor [B,H,W,C]")
        if mask is not None and (
            not isinstance(mask, torch.Tensor) or mask.ndim not in (2, 3)
        ):
            raise ValueError("MaskTrackerMEC expects MASK tensor [H,W] or [B,H,W]")

        if mode == "propagate" and str(propagate_mode) == "sam2_video" and video is not None and mask is not None:
            sam_model = _sam_choice.pick(self, sam_model, appended.get(_sam_choice.INPUT),      # L7.66
                                         bool(appended.get("allow_download", False)))
        with torch.no_grad():
            res = (*self._execute_impl(
                mode, camera_compensation, stabilization_method, detection_mode,
                pixel_diff_enabled, pixel_diff_threshold, flow_enabled,
                flow_threshold, flow_algorithm, bg_sub_enabled, bg_model_frames,
                bg_sub_threshold, hist_enabled, hist_grid_size, hist_threshold,
                combine_method, grow_pixels, min_region_size, temporal_smooth,
                source_frame, propagate_mode, prop_flow_threshold, fade_start,
                fade_end, bidirectional, anchor_frames, total_frames, easing,
                sdf_iterations, flow_refinement, metric, binarize_threshold,
                mask, video, sam_model, points_json,
            ), "", *self._no_boxes(appended))
        if mode == "consistency_check":
            # L7.127: the per-pair scores also go to the node's chart (js/mask_track_consistency_chart.js)
            return self._with_viewer({"ui": {"mt_consistency": [res[3]]}, "result": res}, video, mask, mode)
        return self._with_viewer(res, video, mask, mode)

    @staticmethod
    def _with_viewer(res, video, mask, mode):
        """L7.124: the Matte viewer in QC mode (the video + the masks output + QC chips) - ui payload only, the outputs
        are untouched. The input mask is the QC reference only in stabilize (same frames in and out)."""
        if video is None:
            return res
        try:
            from .c2c_viewer.result import with_node_viewer
        except Exception:  # noqa: BLE001 - the viewer must never take Mask Track down
            return res
        out = res["result"] if isinstance(res, dict) else res
        masks = out[0]
        coarse = None
        if (mode == "stabilize" and isinstance(mask, torch.Tensor) and isinstance(masks, torch.Tensor)
                and mask.ndim == masks.ndim == 3 and mask.shape[0] == masks.shape[0]):
            coarse = mask
        return with_node_viewer(res, video, masks, coarse, source=f"track_{mode}")

    @staticmethod
    def _no_boxes(a):
        """The appended outputs of a mode that has no boxes: (bboxes, primary_bbox, spline_data passed through)."""
        return ([], [0, 0, 0, 0], a.get("spline_data", "[]"))

    @staticmethod
    def _mode_spline_track(video, a):
        """The former Spline Mask "track" mode, by its own engine: (masks, preview = the video, 0.0, tracker info,
        label, "", no boxes, the keyframes)."""
        if video is None:
            raise ValueError("Mask Track (spline_track): connect the video (IMAGE).")
        if not isinstance(video, torch.Tensor) or video.ndim != 4:
            raise ValueError("Mask Track (spline_track) expects the video as an IMAGE tensor [B,H,W,C].")
        from .spline_mask_tracker import SplineMaskTrackerMEC
        keyframes = str(a.get("spline_data", "[]"))
        with torch.no_grad():
            mask, info = SplineMaskTrackerMEC().execute(
                image=video, keyframes_json=keyframes, closed=bool(a.get("spline_closed", True)),
                samples_per_segment=int(a.get("spline_samples_per_segment", 20)),
                tracking_weight=float(a.get("spline_tracking_weight", 0.7)),
                klt_window=int(a.get("spline_klt_window", 21)),
                feather_radius=float(a.get("spline_feather_radius", 0.0)),
                stroke_width=int(a.get("spline_stroke_width", 3)))
        return (mask, video, 0.0, info, "spline_track", "", [], [0, 0, 0, 0], keyframes)

    @staticmethod
    def _mode_bbox_smooth(a):
        """The former Mask Edit "bbox_smooth" mode, by its own engine: info_json = the smoothed boxes as JSON (Mask
        Edit's bbox_json), bboxes = the same as a list, primary_bbox = the first smoothed box."""
        from .bbox_nodes import BBoxSmooth
        from .mask_edit_mec import _empty_mask
        smoothed_json, first_bbox = BBoxSmooth().smooth(
            bboxes_json=str(a.get("bbox_json", "[]")), smoothing_radius=int(a.get("bbox_radius", 3)),
            method=str(a.get("bbox_method", "median_then_exponential")), alpha=float(a.get("bbox_alpha", 0.3)))
        try:
            boxes = json.loads(smoothed_json)
        except (ValueError, TypeError):
            boxes = []
        if not isinstance(boxes, list):
            boxes = []
        return (_empty_mask(), _empty_image_like(None), 0.0, smoothed_json, "bbox_smooth", "", boxes, first_bbox,
                a.get("spline_data", "[]"))

    @staticmethod
    def _mode_stabilize(video, mask, a):
        """The former Mask Temporal Stabilizer + Integrity, by its own code: (masks, preview = the video, 0.0,
        integrity JSON, label, warning)."""
        if video is None or mask is None:
            raise ValueError("Mask Track (stabilize): connect the video (IMAGE) and the mask.")
        from .mask_matting.temporal_node import MaskTemporalMEC
        from ._download_policy import allow_downloads
        with allow_downloads(bool(a.get("allow_download", False))):
            out, integrity, warning = MaskTemporalMEC().run(
                video, mask, a.get("stabilize_temporal_mode", "none"), a.get("stabilize_blend", 0.5),
                a.get("stabilize_sigma", 1.0), a.get("stabilize_device", "cuda"),
                a.get("stabilize_drop_threshold", 0.40), a.get("stabilize_jump_threshold", 0.15))
        label = f"stabilize:{a.get('stabilize_temporal_mode', 'none')}"
        if "] not applied" in (warning or ""):     # audit 2026-11-27: never label a passthrough as raft_flow
            label += " (NOT applied - mask passed through, see warning)"
        elif "[raft_flow -> dis_flow]" in (warning or ""):   # L7.89: say which flow really ran
            label += " (ran as dis_flow: RAFT weights not available, classical approximate - see warning)"
        elif a.get("stabilize_temporal_mode") == "dis_flow" and '"flow_engine"' in (integrity or ""):
            label += " (classical OpenCV DIS, no weights, approximate)"
        return (out, video, 0.0, integrity, label, warning)

    def _execute_impl(self, mode,
                camera_compensation, stabilization_method, detection_mode,
                pixel_diff_enabled, pixel_diff_threshold,
                flow_enabled, flow_threshold, flow_algorithm,
                bg_sub_enabled, bg_model_frames, bg_sub_threshold,
                hist_enabled, hist_grid_size, hist_threshold,
                combine_method, grow_pixels, min_region_size,
                temporal_smooth,
                source_frame, propagate_mode, prop_flow_threshold,
                fade_start, fade_end, bidirectional,
                anchor_frames, total_frames, easing, sdf_iterations,
                flow_refinement,
                metric, binarize_threshold,
                mask=None, video=None, sam_model=None, points_json=""):

        if mode == "motion":
            return self._mode_motion(
                video, camera_compensation, stabilization_method,
                detection_mode, pixel_diff_enabled, pixel_diff_threshold,
                flow_enabled, flow_threshold, flow_algorithm,
                bg_sub_enabled, bg_model_frames, bg_sub_threshold,
                hist_enabled, hist_grid_size, hist_threshold,
                combine_method, grow_pixels, min_region_size,
                temporal_smooth,
            )
        if mode == "propagate":
            return self._mode_propagate(
                video, mask, source_frame, propagate_mode,
                prop_flow_threshold, fade_start, fade_end,
                bidirectional, sam_model, points_json,
            )
        if mode == "anchor":
            return self._mode_anchor(
                mask, anchor_frames, total_frames, easing,
                sdf_iterations, flow_refinement, video,
            )
        if mode == "consistency_check":
            return self._mode_consistency(
                metric, video, mask, binarize_threshold,
            )
        # L7.55: an unknown (stale / hand-edited) mode used to return an all-black mask; stop instead.
        raise ValueError(
            f"Mask Track (MEC): unknown mode {mode!r}. Valid modes: {', '.join(map(str, self.MODES))}."
        )

    # ── motion ───────────────────────────────────────────────────────
    def _mode_motion(self, video, *args):
        if video is None:
            # A22 L9.136: missing inputs stop the run (an all-black mask used to flow downstream as a result)
            raise ValueError("Mask Tracker (MEC): motion mode needs the video input connected.")
        impl = MotionMaskTrackerMEC()
        motion_mask, intensity, info = impl.execute(video, *args)
        return (motion_mask, video, float(intensity),
                info if isinstance(info, str) else json.dumps(info),
                "motion")

    # ── propagate ────────────────────────────────────────────────────
    def _mode_propagate(self, video, mask, source_frame, mode,
                        flow_threshold, fade_start, fade_end,
                        bidirectional, sam_model, points_json):
        if video is None or mask is None:
            raise ValueError("Mask Tracker (MEC): propagate mode needs both the video and the mask inputs connected.")
        impl = MaskPropagateVideo()
        masks, preview = impl.propagate(
            images=video, mask=mask, source_frame=int(source_frame),
            mode=str(mode), flow_threshold=float(flow_threshold),
            fade_start=float(fade_start), fade_end=float(fade_end),
            bidirectional=bool(bidirectional),
            sam_model=sam_model, points_json=str(points_json),
        )
        mf = getattr(impl, "last_model_free", None)
        info = json.dumps({"mode": mode, "source_frame": int(source_frame),
                           **({"approximate": True, "model_free": mf} if mf else {})})
        return (masks, preview, 1.0, info, f"propagate:{mode}" + (" (model-free optical flow)" if mf else ""))

    # ── anchor ───────────────────────────────────────────────────────
    def _mode_anchor(self, mask, anchor_frames, total_frames, easing,
                     sdf_iterations, flow_refinement, video):
        if mask is None:
            raise ValueError("Mask Tracker (MEC): anchor mode needs the mask input (the anchor mask stack).")
        impl = TemporalAnchorMEC()
        full_masks, confidence_list, info = impl.execute(
            anchor_masks=mask, anchor_frames=str(anchor_frames),
            total_frames=int(total_frames), easing=str(easing),
            sdf_iterations=int(sdf_iterations),
            flow_refinement=bool(flow_refinement), images=video,
        )
        try:
            conf = (sum(float(c) for c in confidence_list)
                    / max(1, len(confidence_list)))
        except (TypeError, ValueError):
            conf = 0.0
        preview = video if video is not None else _empty_image_like(None)
        return (full_masks, preview, float(conf),
                info if isinstance(info, str) else json.dumps(info),
                "anchor")

    # ── consistency_check ───────────────────────────────────────────
    def _mode_consistency(self, metric, video, mask, binarize_threshold):
        impl = TemporalConsistencyCheckerMEC()
        try:
            img_out, mask_out, flicker, report = impl.check(
                metric=str(metric), image=video, mask=mask,
                binarize_threshold=float(binarize_threshold),
            )
        except ValueError as exc:
            raise ValueError(f"Mask Tracker (MEC) consistency_check ({metric}): {exc}") from exc
        return (mask_out if mask_out is not None
                else _empty_mask_like(video, mask),
                img_out if img_out is not None
                else _empty_image_like(video),
                float(flicker),
                report if isinstance(report, str) else json.dumps(report),
                f"consistency_check:{metric}")


NODE_CLASS_MAPPINGS = {"MaskTrackerMEC": MaskTrackerMEC}
NODE_DISPLAY_NAME_MAPPINGS = {
    "MaskTrackerMEC": "Mask Track — Motion/Propagate/Anchor/Consistency/Stabilize",
}


# A28 (ORDERS 29, docs/audit/A28/PARAM_CNP_A.md "MaskTrackerMEC"): which controls show when, read by js/_c2c_node_layout.js.
# Display only: every input keeps its name, order, type and default, is saved and reaches the node's function as before.
# Each mode shows the group its dispatch reads (_execute_impl); the per-method switches only in detection_mode
# combined (motion_mask_tracker.py:566-569); allow_download only for stabilize + raft_flow (:410-411, L9.262).
try:
    from ._layout_decl import declare_layout, merge, sections
except ImportError:  # pragma: no cover - loaded outside the pack
    declare_layout = None
if declare_layout is not None:
    _MT_MOTION = {"mode": ["motion"]}
    _MT_DET = {"mode": ["motion"], "detection_mode": ["combined"]}

    def _mt_det(method):
        return {"c2c_section": "Detection", "c2c_show_if": {"mode": ["motion"], "detection_mode": ["combined", method]}}

    _MT = {
        "camera_compensation": {"c2c_show_if": _MT_MOTION},
        "stabilization_method": {"c2c_show_if": {"mode": ["motion"], "camera_compensation": {"truthy": True}}},
        "detection_mode": {"c2c_show_if": _MT_MOTION},
        "pixel_diff_threshold": _mt_det("pixel_diff"),
        "flow_threshold": _mt_det("optical_flow"),
        "flow_algorithm": _mt_det("optical_flow"),
        "bg_model_frames": _mt_det("background_sub"),
        "bg_sub_threshold": _mt_det("background_sub"),
        "hist_grid_size": _mt_det("histogram_diff"),
        "hist_threshold": _mt_det("histogram_diff"),
        "grow_pixels": {"c2c_show_if": _MT_MOTION},
        "min_region_size": {"c2c_show_if": _MT_MOTION},
        "temporal_smooth": {"c2c_show_if": _MT_MOTION},
        "prop_flow_threshold": {"c2c_show_if": {"mode": ["propagate"], "propagate_mode": ["optical_flow", "sam2_video"]}},
        "fade_start": {"c2c_show_if": {"mode": ["propagate"], "propagate_mode": ["fade", "scale_linear"]}},
        "fade_end": {"c2c_show_if": {"mode": ["propagate"], "propagate_mode": ["fade", "scale_linear"]}},
        "bidirectional": {"c2c_show_if": {"mode": ["propagate"], "propagate_mode": ["optical_flow", "sam2_video"]}},
        "points_json": {"c2c_show_if": {"mode": ["propagate"], "propagate_mode": ["sam2_video"]}},
        "spline_data": {"c2c_hidden": True},
        "allow_download": {"c2c_section": "Model setup",
                           "c2c_show_if_any": [{"mode": ["stabilize"], "stabilize_temporal_mode": ["raft_flow"]},
                                               {"mode": ["propagate"], "propagate_mode": ["sam2_video"]}]},
        "sam_model_name": {"c2c_show_if": {"mode": ["propagate"], "propagate_mode": ["sam2_video"]},
                           "c2c_hide_if_linked": ["sam_model"]},
    }
    for _n in ("pixel_diff_enabled", "flow_enabled", "bg_sub_enabled", "hist_enabled", "combine_method"):
        _MT[_n] = {"c2c_section": "Detection", "c2c_show_if": _MT_DET}
    for _mode, _names in (("propagate", ("source_frame", "propagate_mode")),
                          ("anchor", ("anchor_frames", "total_frames", "easing", "sdf_iterations", "flow_refinement")),
                          ("consistency_check", ("metric", "binarize_threshold")),
                          ("stabilize", ("stabilize_temporal_mode", "stabilize_blend", "stabilize_sigma",
                                         "stabilize_device", "stabilize_drop_threshold", "stabilize_jump_threshold")),
                          ("spline_track", ("spline_closed", "spline_samples_per_segment", "spline_tracking_weight",
                                            "spline_klt_window", "spline_feather_radius", "spline_stroke_width")),
                          ("bbox_smooth", ("bbox_json", "bbox_radius", "bbox_method", "bbox_alpha"))):
        for _n in _names:
            _MT[_n] = {"c2c_show_if": {"mode": [_mode]}}
    declare_layout(MaskTrackerMEC, _MT)
