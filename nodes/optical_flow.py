# FILE: nodes/optical_flow.py
# FEATURE: F3 — OpticalFlowMEC (RAFT primary, LK pyramid fallback, masked re-vector)
# INTEGRATES WITH: nodes/propainter_flow_refine.py (shared RAFT + LK kernels)
"""
Optical-flow re-vector node.

Computes dense forward flow between frame_a and frame_b. Uses RAFT (via
propainter_bridge) when available; otherwise pure-torch Lucas-Kanade pyramid.

Inside the supplied `mask`, the destination region of frame_a is re-vectored
toward frame_b using grid_sample. Outside the mask the original frame_a is
preserved untouched.

Hard rule:
    - NEVER blur to fake motion. Bad results -> assign DUMB_BLUR diag and
      rewrite. We never call torch.nn.functional.gaussian_blur or similar to
      hide flow holes.
"""
from __future__ import annotations

import logging

import torch
import torch.nn.functional as F

from .propainter_flow_refine import compute_flow

log = logging.getLogger("MEC.optical_flow")


try:  # L9.649: unwired outputs -> placeholders (nodes/_output_pruning.py)
    from ._output_pruning import prune_unwired_outputs as _c2c_prune, wanted as _c2c_wanted, placeholder_like as _c2c_ph
except ImportError:  # loaded by file path (no parent package): behave exactly as before
    _c2c_prune = lambda *_a, **_k: (lambda c: c)  # noqa: E731
    _c2c_wanted = lambda _i: True  # noqa: E731
    _c2c_ph = None

def _grid_from_flow(flow_bchw: torch.Tensor) -> torch.Tensor:
    B, _, H, W = flow_bchw.shape
    yy, xx = torch.meshgrid(
        torch.arange(H, device=flow_bchw.device, dtype=flow_bchw.dtype),
        torch.arange(W, device=flow_bchw.device, dtype=flow_bchw.dtype),
        indexing="ij",
    )
    grid = torch.stack((xx, yy), dim=0).unsqueeze(0).expand(B, -1, -1, -1)
    s = grid + flow_bchw
    nx = 2.0 * s[:, 0] / max(W - 1, 1) - 1.0
    ny = 2.0 * s[:, 1] / max(H - 1, 1) - 1.0
    return torch.stack((nx, ny), dim=-1)


# L7.89: display label -> compute_flow backend id. Order matters: the first one is the default.
_BACKENDS = {
    "auto (RAFT, else Lucas-Kanade)": "auto",
    "classical DIS (OpenCV, no weights, approximate)": "opencv_dis",
    "classical Farneback (OpenCV, no weights, approximate)": "opencv_farneback",
}


@_c2c_prune()  # L9.649: unwired outputs -> placeholders
class OpticalFlowMEC:
    DESCRIPTION = ("Dense optical flow re-vector. RAFT primary, LK pyramid fallback. "
                   "Re-vectoring is restricted to the mask region; rest is untouched.")
    CATEGORY = "MaskEditControl/VFX"
    FUNCTION = "revector"
    RETURN_TYPES = ("IMAGE", "IMAGE", "MASK")
    RETURN_NAMES = ("re_vectored", "flow_rgb", "consistency")
    OUTPUT_TOOLTIPS = (
        "frame_a moved along the flow toward frame_b (only inside the mask when one is wired).",
        "The a -> b flow as a picture: red = horizontal, green = vertical (0.5 = still), blue = speed.",
        "1 where the forward and backward flows agree (reliable), 0 where they do not (occlusion, errors).",
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "frame_a":          ("IMAGE", {"tooltip": "The frame to move (one frame or a batch)."}),
                "frame_b":          ("IMAGE", {"tooltip": "The frame to move it toward (same size and count)."}),
                "iters":            ("INT", {"default": 20, "min": 1, "max": 100,
                                             "tooltip": "RAFT refinement passes: more = finer flow, slower (the "
                                                        "Lucas-Kanade fallback without RAFT uses its own 5)."}),
                "consistency_thr":  ("FLOAT", {"default": 1.5, "min": 0.0, "max": 20.0,
                                               "step": 0.05,
                                               "tooltip": "Pixels: where the forward and backward flows disagree by "
                                                          "more than this, 'consistency' is 0."}),
            },
            "optional": {
                "mask":   ("MASK", {"tooltip": "Only re-vector inside this mask; the rest of frame_a stays."}),
                "scale":  ("FLOAT", {"default": 1.0, "min": -4.0, "max": 4.0,
                                     "step": 0.05,
                                     "tooltip": "Multiply the motion: 1 = all the way to frame_b, 0.5 = half way, "
                                                "-1 = the opposite way."}),
                # L7.89: appended last, default = the old behaviour (saved workflows load unchanged).
                "flow_backend": (list(_BACKENDS), {"default": next(iter(_BACKENDS)),
                                 "tooltip": "auto = RAFT when its weights are installed, else Lucas-Kanade (as "
                                            "before). The 'classical' choices use OpenCV only and need NO model "
                                            "weights; they are approximate (weak on flat areas, big motion, "
                                            "occlusions) - not RAFT inference."}),
            },
        }

    def revector(self, frame_a, frame_b, iters, consistency_thr,
                 mask=None, scale=1.0, flow_backend=None):
        backend = _BACKENDS.get(flow_backend, "auto") if flow_backend else "auto"
        flow_bhw2, warped, consistency, bwd_bhw2 = compute_flow(
            frame_a, frame_b, iters=iters, consistency_thr=consistency_thr, return_bwd=True, backend=backend,
        )
        # L9.196: re-vectoring a TOWARD b samples a at x + flow(b -> a); it used the forward flow (a -> b), which
        # moved a's content against the motion (measured: the result was further from b than a itself). The flow
        # output below stays the forward flow, as before.
        flow_bchw = bwd_bhw2.permute(0, 3, 1, 2).contiguous() * float(scale)

        a = frame_a.cpu()
        a_chw = a.permute(0, 3, 1, 2).contiguous()
        warped_chw = F.grid_sample(a_chw, _grid_from_flow(flow_bchw),
                                   mode="bilinear", padding_mode="border",
                                   align_corners=True)
        warped_bhwc = warped_chw.permute(0, 2, 3, 1).contiguous()

        if mask is not None:
            m = mask.cpu()
            if m.dim() == 4:
                m = m.squeeze(-1)
            m3 = m.unsqueeze(-1)
            re_vectored = a * (1.0 - m3) + warped_bhwc * m3
        else:
            re_vectored = warped_bhwc

        if not _c2c_wanted(1):  # L9.649: flow_rgb unwired -> not built
            return (re_vectored, _c2c_ph(flow_bhw2[..., :1].expand(*flow_bhw2.shape[:3], 3)), consistency)
        # Pack flow into IMAGE for downstream visualization (R=u, G=v, B=mag).
        u = flow_bhw2[..., 0]
        v = flow_bhw2[..., 1]
        mag = (u * u + v * v).sqrt()
        norm = mag.amax(dim=(1, 2), keepdim=True).clamp_min(1e-6)
        flow_rgb = torch.stack(
            (
                (u / norm * 0.5 + 0.5).clamp(0.0, 1.0),
                (v / norm * 0.5 + 0.5).clamp(0.0, 1.0),
                (mag / norm).clamp(0.0, 1.0),
            ),
            dim=-1,
        )
        return (re_vectored, flow_rgb, consistency)


NODE_CLASS_MAPPINGS = {"OpticalFlowMEC": OpticalFlowMEC}
NODE_DISPLAY_NAME_MAPPINGS = {"OpticalFlowMEC": "Optical Flow Re-Vector (MEC)"}


# A28 (ORDERS 29, docs/audit/A28/PARAM_CNP_A.md "OpticalFlowMEC"): which controls show when, read by js/_c2c_node_layout.js.
# Display only: every input keeps its name, order, type and default, is saved and reaches the node's function as before.
try:
    from ._layout_decl import declare_layout, merge, sections
except ImportError:  # pragma: no cover - loaded outside the pack
    declare_layout = None
if declare_layout is not None:
    declare_layout(OpticalFlowMEC, sections(Flow=["iters", "consistency_thr", "flow_backend"]))
