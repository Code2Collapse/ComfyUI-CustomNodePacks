"""Face Guide GNM (C2C) - the plate with only the chosen part of a tracked 3D head drawn over it (L9.688).

For a driving / reference video input (MiniMax H3's ref_video): the mesh lips follow the opening measured on the filmed lips
(face points + the lip borders in the picture), frame by frame. A measurement, not the truth: see the report.
Engine: nodes/gnm_guide/ (Google GNM v4 head + GLR v4 landmarks, both Apache-2.0; GPU drawing in PyTorch).

PORTED FROM: ComfyUI-MFM (https://github.com/alisson-anjos/ComfyUI-MFM, commit 342f8514b977938a80e21ffb2bbe223c2c9d0759, Apache-2.0)
Changes: see the header of each file in nodes/gnm_guide/. The node, its parts, looks and lip controls are new.
"""
from __future__ import annotations

import gc
import itertools
import logging
import os
import re
import time
from typing import Dict, Tuple

import numpy as np
import torch

from .gnm_guide import weights as WT

LOG = logging.getLogger("C2C.GNM")

# Kept here as text (not imported from the engine) so INPUT_TYPES costs nothing; test_l9688 checks they agree.
PARTS = ("mouth (lips, teeth, tongue)", "lips only", "lower face (nose tip to chin)", "jaw + chin", "nose", "eyes", "brows",
         "upper face", "whole face", "full head", "head + neck", "custom (vertex groups)")
LOOKS = ("studio", "clay", "grey", "normals", "depth", "region colours", "wireframe")
UNDER = ("plate", "blurred plate", "flat colour")
LIGHTS = ("studio light", "match the plate")
TEETH = ("as the head model opens them", "closed teeth", "none (dark mouth)")
MEASURE = ("picture + face points", "face points only")
LOST = ("show the plate", "hold the last good frame", "interpolate")

_CUT_OFF = 0.15                             # share of the face box outside the picture that is worth a warning
_NOT_SAME = 0.5              # likeness of the pictures below which a wired fit is of another clip

_RERUN = itertools.count()
_SKIPPED: Dict[str, Tuple[int, ...]] = {}


def parse_colour(text: str, name: str) -> Tuple[float, float, float]:
    m = re.fullmatch(r"\s*#?([0-9a-fA-F]{6})\s*", str(text))
    if not m:
        raise ValueError(f"Face Guide GNM: {name} is {text!r}; write a colour as #RRGGBB, for example #808080.")
    return tuple(int(m.group(1)[i:i + 2], 16) / 255 for i in (0, 2, 4))


def _adv(section: str, **rules) -> dict:
    return {"c2c_section": section, "c2c_group": "Advanced", **rules}


_NO_FIT = {"c2c_hide_if_linked": ["fit"]}


class GNMFaceGuideC2C:
    DESCRIPTION = (
        "Draws only the part you choose (mouth, lips, lower face, whole head ...) of a tracked 3D head over your clip; "
        "every other pixel stays exactly the clip's. Use it as a driving video: connect guide to ref_video_0 of a "
        "MiniMax H3 reference node, so the generated lips follow the filmed lips.\n\n"
        "The head is fitted to 729 face points on every frame on its own: no smoothing, so no lag, unless you ask for it. "
        "The report gives the lip opening of the plate and of the mesh for every frame, the lip error, and the frames "
        "where the face was lost (those show the untouched plate). A face that does not look like the chosen one is not used.\n\n"
        "Change part or look freely: the fit is remembered. The fit output feeds a second node, for example one for the "
        "mouth and one for the lower face.\n\n"
        "It is a HUMAN head model: it carries the motion of the mouth, not the anatomy of a creature. Needs the Google "
        "GNM / GLR model files (87 MB, Apache-2.0, allow_download) and the package ai-edge-litert."
    )
    CATEGORY = "C2C/Face"
    FUNCTION = "run_with_card"
    HAS_INTERMEDIATE_OUTPUT = True                        # core resends the panel data when the node is served from its cache
    RETURN_TYPES = ("IMAGE", "IMAGE", "MASK", "GNM_FIT", "STRING")
    RETURN_NAMES = ("guide", "mesh_only", "part_mask", "fit", "report")
    OUTPUT_TOOLTIPS = (
        "The clip with only the chosen part drawn over it. Same size and frame count. Connect to ref_video_0.",
        "The same part alone on mesh_background.",
        "How strongly each pixel was changed, 0 to 1. Where it is 0 the guide is the clip, bit for bit.",
        "The tracked head. Wire it into another Face Guide GNM to draw another part without tracking again.",
        "What was tracked, how exact the lips are, which frames were lost, then one line per frame.",
    )
    SEARCH_ALIASES = ["GNM", "MFM", "face mesh", "head mesh", "lip sync guide", "driving video", "mouth mesh", "ref_video"]

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE", {"tooltip": "The filmed clip (frames), or one picture. Any size. Use the wide clip with the whole head in "
                                    "it, and crop after this node: a crop that cuts off the brows or the head is tracked badly."}),
                "part": (list(PARTS), {"default": PARTS[0], "tooltip":
                         "What is drawn. mouth: lips, teeth, tongue and the inside of the mouth. lower face: from the nose tip "
                         "to the chin and jaw, with the mouth. custom: the vertex groups you name. Parts hidden behind other "
                         "parts of the head are not drawn."}),
                "look": (list(LOOKS), {"default": LOOKS[0], "tooltip":
                         "studio: skin, red lips, bright teeth, dark mouth (clearest for a video model). clay / grey: one "
                         "colour. normals / depth: control pictures. region colours: each face area its own colour. wireframe: "
                         "the mesh lines."}),
                "opacity": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip":
                            "How solid the mesh is over the clip. 1 = the clip does not show through."}),
                "edge_softness": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 15.0, "step": 0.1, "tooltip":
                                  "Width of the soft edge round the part, in % of the face size. 0 = a clean cut."}),
                "grow": ("FLOAT", {"default": 0.0, "min": -10.0, "max": 20.0, "step": 0.1, "tooltip":
                         "Makes the drawn part larger or smaller, in % of the face size. It shows more of the head round the "
                         "part; it never stretches the mesh."}),
                "allow_download": ("BOOLEAN", {"default": False, "c2c_section": "Model setup",
                                               "c2c_show_if_status": "model_missing", "tooltip":
                                   "Allow downloading the Google GNM head (54 MB) and the GLR landmark model (33 MB), both "
                                   "Apache-2.0, into models/gnm when they are missing."}),
            },
            "optional": {
                "face_mask": ("MASK", {"tooltip": "Which face to use: a mask over it (one for the clip, or one per frame). With "
                                                  "a mask per frame, a frame whose mask misses the face counts as lost, and the mask alone "
                                                  "decides which face it is, also after a scene cut."}),
                "fit": ("GNM_FIT", {"tooltip": "The fit output of another Face Guide GNM on the SAME clip: nothing is tracked "
                                               "again. Lip and smoothing controls of this node still work."}),
                "custom_groups": ("STRING", {"default": "upper_lip, lower_lip", "c2c_show_if": {"part": [PARTS[-1]]}, "tooltip":
                                  "Names of GNM vertex groups, separated by commas, for example: upper_lip_region, "
                                  "lower_lip_region, chin_region. A wrong name lists all valid ones."}),
                "under_part": (list(UNDER), {"default": UNDER[0], **_adv("Under the part"), "tooltip":
                               "What lies under the part. plate: the clip. blurred plate: the filmed mouth is filled in from "
                               "the skin around it first, so it cannot peek out beside the mesh. flat colour: under_colour."}),
                "under_colour": ("STRING", {"default": "#808080", **_adv("Under the part", c2c_show_if={"under_part": [UNDER[2]]}),
                                            "tooltip": "The colour under the part, #RRGGBB."}),
                "lighting": (list(LIGHTS), {"default": LIGHTS[0],
                                            **_adv("Appearance", c2c_show_if={"look": ["studio", "clay", "grey"]}), "tooltip":
                             "studio light: the same clear light in every clip. match the plate: brightness, tint and direction "
                             "are measured once on the filmed face (dark clips give a dark mesh)."}),
                "mesh_background": ("STRING", {"default": "#000000", **_adv("Appearance"), "tooltip":
                                    "Background of the mesh_only output, #RRGGBB."}),
                "supersample": ("INT", {"default": 3, "min": 1, "max": 4, "step": 1, "display": "slider", **_adv("Appearance"),
                                        "tooltip": "Samples per pixel in each direction. 3 gives clean edges; 1 is fastest."}),
                "lip_weight": ("FLOAT", {"default": 8.0, "min": 1.0, "max": 40.0, "step": 0.5, **_adv("Lips"), "tooltip":
                               "How much more the lip points count than the rest of the face in the last step of the fit, which "
                               "moves the lips and leaves the head still. 1 = no extra weight."}),
                "lip_opening_correction": ("BOOLEAN", {"default": True, **_adv("Lips"), "tooltip":
                                           "Moves the mesh lips to the opening measured on the clip, on every frame. The report "
                                           "gives the measured opening and what the mesh does, before and after."}),
                "lip_measure": (list(MEASURE), {"default": MEASURE[0],
                                                **_adv("Lips", c2c_show_if={"lip_opening_correction": [True]}), "tooltip":
                                "How the opening is measured. picture + face points: where the mouth is open, the border between "
                                "lips and teeth / dark mouth is also read from the picture. The face points alone can read an "
                                "open mouth 20 to 25 % too small (beard, visible teeth). face points only: if the first one looks "
                                "wrong on your clip."}),
                "lip_seal": ("FLOAT", {"default": 0.45, "min": 0.0, "max": 2.0, "step": 0.05,
                                       **_adv("Lips", c2c_show_if={"lip_opening_correction": [True]}), "tooltip":
                             "Openings up to this size count as closed lips, in % of the face size, unless the picture shows "
                             "the inside of the mouth. The face points show a small opening even on closed lips, which would "
                             "leave a line of teeth. The report lists every frame it changed. 0 = off."}),
                "mouth_open_scale": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 3.0, "step": 0.05, **_adv("Lips"), "tooltip":
                                     "Multiplies how far the lips open. 1 = as measured. With face points only, about 1.25 makes up for "
                                     "what they miss on bearded or teeth-showing mouths. Closed lips stay closed."}),
                "teeth": (list(TEETH), {"default": TEETH[0],
                                        **_adv("Lips", c2c_show_if={"part": [PARTS[i] for i in (0, 2, 8, 9, 10, 11)]}), "tooltip":
                          "Teeth and tongue are not tracked. as the head model opens them: the lower teeth drop with the guessed "
                          "jaw. closed teeth: the rows stay together while the lips part (a snarl, a smile). none: only the dark "
                          "inside of the mouth. To keep the filmed teeth, choose part = lips only."}),
                "head_smoothing": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 2.0, "step": 0.05, **_adv("Smoothing"), "tooltip":
                                   "Steadies the head position and turn over time. The lips are fitted again afterwards, so they "
                                   "stay on the filmed lips. 0 = off; 1 = about 3 frames to each side."}),
                "expression_smoothing": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 2.0, "step": 0.05, **_adv("Smoothing"),
                                         "tooltip": "Steadies the face shape over time. With lip_opening_correction on, the "
                                                    "opening still follows every frame. With it off, fast lip movements are "
                                                    "cut and closed lips open; the report says by how much. 0 = off."}),
                "lost_frames": (list(LOST), {"default": LOST[0], **_adv("Tracking"), "tooltip":
                                "Frames where the face is not found. show the plate: nothing is drawn. hold / interpolate: "
                                "the mesh is estimated from the neighbouring frames, and the report says so."}),
                "face_index": ("INT", {"default": 0, "min": 0, "max": 16, "step": 1,
                                       **_adv("Tracking", c2c_hide_if_linked=["fit", "face_mask"]), "tooltip":
                               "Which face, when there are several: 0 = the largest, 1 = the first from the left, 2 = the "
                               "second ... The report says which one was used."}),
                "landmark_views": ("INT", {"default": 5, "min": 1, "max": 8, "step": 1, "display": "slider",
                                           **_adv("Tracking", **_NO_FIT), "tooltip":
                                   "How many slightly different framings of each frame are measured and averaged. More = "
                                   "steadier points without any delay, and slower. 1 = fastest."}),
                "fit_width": ("INT", {"default": 1920, "min": 0, "max": 8192, "step": 8, **_adv("Tracking", **_NO_FIT), "tooltip":
                              "Wider clips are measured at this width (drawing is always at full size). 0 = full size. Raise it "
                              "when the face is small in a 4K frame."}),
            },
            "hidden": {"prompt": "PROMPT", "unique_id": "UNIQUE_ID"},
        }

    @classmethod
    def IS_CHANGED(cls, unique_id=None, **_kw):
        """mesh_only (1) and part_mask (2) are only made when wired, so which of them are wired is part of the key."""
        from ._prompt_links import output_links, running_prompt
        if unique_id is None:
            return "linked:all"
        uid = str(unique_id)
        links = output_links(running_prompt(uid), uid)
        if links is not None:
            return "linked:" + ",".join(str(s) for s in (1, 2) if s in links)
        return f"linked:unseen-after-skip:{next(_RERUN)}" if _SKIPPED.get(uid) else "linked:unseen"

    def run_with_card(self, image, prompt=None, unique_id=None, **kw):
        result, card = self.run(image, _prompt=prompt, _unique_id=unique_id, _card=True, **kw)
        return {"ui": {"c2c_gnm_guide": [card]}, "result": result}

    def run(self, image, part=PARTS[0], look=LOOKS[0], opacity=1.0, edge_softness=1.0, grow=0.0, allow_download=False,
            face_mask=None, fit=None, custom_groups="", under_part=UNDER[0], under_colour="#808080", lighting=LIGHTS[0],
            mesh_background="#000000", supersample=3, lip_weight=8.0, lip_opening_correction=True, lip_seal=0.45,
            lip_measure=MEASURE[0], teeth=TEETH[0],
            mouth_open_scale=1.0, head_smoothing=0.0, expression_smoothing=0.0, lost_frames=LOST[0], face_index=0, landmark_views=5,
            fit_width=1920, _prompt=None, _unique_id=None, _card=False):
        import comfy.model_management as mm
        import comfy.utils

        from . import _big_output
        from ._download_policy import allow_downloads
        from ._gpu_oom import is_gpu_oom
        from ._prompt_links import output_links
        from .gnm_guide import draw as DR, engine as EN

        img = image if image.ndim == 4 else image[None]
        T, H, W = (int(s) for s in img.shape[:3])
        bg = parse_colour(mesh_background, "mesh_background")
        under_rgb = parse_colour(under_colour, "under_colour") if under_part == UNDER[2] else (0.5, 0.5, 0.5)
        check = mm.throw_exception_if_processing_interrupted
        device = mm.get_torch_device()
        links = output_links(_prompt, _unique_id)
        want_mesh, want_mask = links is None or 1 in links, links is None or 2 in links
        if _unique_id is not None:
            _SKIPPED[str(_unique_id)] = tuple(s for s, w in ((1, want_mesh), (2, want_mask)) if not w)
        bar = comfy.utils.ProgressBar(1000)

        def tick(a, b):
            return lambda f: bar.update_absolute(int(1000 * (a + (b - a) * min(1.0, max(0.0, f)))), 1000)

        with allow_downloads(allow_download):
            head = EN.head_model(WT.ensure("head", check))
        self._check_free(mm, device)
        t0 = time.time()
        style = DR.Style(part=part, custom=custom_groups, look=look, opacity=float(opacity), edge=float(edge_softness),
                         grow=float(grow), under=under_part, under_rgb=under_rgb, supersample=int(supersample),
                         teeth=teeth != TEETH[2])
        DR.Scene(head, style, "cpu")                            # a wrong part or group name stops here, before the tracking
        cached, warn = "from the fit input", None
        if fit is not None:
            if not isinstance(fit, EN.GNMFit):
                raise ValueError("Face Guide GNM: the fit input must come from another Face Guide GNM (C2C).")
            if fit.frames != T or tuple(fit.size) != (W, H):
                raise ValueError(f"Face Guide GNM: the fit was made on a clip of {fit.frames} frames, {fit.size[0]} x "
                                 f"{fit.size[1]}, but image has {T} frames, {W} x {H}. Use the same clip for both.")
            like, same = EN.same_clip(fit, img)
            if like < _NOT_SAME:
                raise ValueError(f"Face Guide GNM: the fit was made on another clip (the pictures agree {like:.2f}, 1 = same). "
                                 "Wire the same clip into image here and in the node the fit comes from, or unwire fit.")
            if not same:
                warn = (f"WARNING: image is not the very clip the fit was made on (the pictures agree {like:.3f}). Right for a "
                        "graded copy of the same take; for another take the lips are WRONG: unwire fit.")
                LOG.warning("Face Guide GNM: %s", warn)
        else:
            fit, cached = self._fit(EN, mm, is_gpu_oom, img, head, device, face_mask, int(face_index), int(landmark_views),
                                    int(fit_width), allow_download, check, tick(0.0, 0.65))
        t1 = time.time()

        picture = bool(lip_opening_correction) and lip_measure == MEASURE[0]
        kw = dict(use_picture=picture, head_smoothing=float(head_smoothing), expression_smoothing=float(expression_smoothing),
                  lip_weight=float(lip_weight), opening_correction=bool(lip_opening_correction),
                  open_scale=float(mouth_open_scale), lip_seal=float(lip_seal), lost=lost_frames, check=check)
        try:
            mo = EN.motion(fit, head, device, **kw)
        except RuntimeError as exc:
            if not is_gpu_oom(exc) or torch.device(device).type == "cpu":
                raise
            self._empty(mm)
            mo = EN.motion(fit, head, "cpu", **kw)
        t2 = time.time()

        channels = int(img.shape[3])
        frame_bytes = H * W * 4
        big = _big_output.Outputs(T * frame_bytes * (channels + 3 * want_mesh + want_mask))
        guide = big.zeros((T, H, W, channels))
        mesh = big.zeros((T, H, W, 3)) if want_mesh else np.zeros((1, 1, 1, 3), np.float32)
        mask = big.zeros((T, H, W)) if want_mask else np.zeros((1, 1, 1), np.float32)
        for t in range(T):
            guide[t] = img[t].detach().to("cpu", torch.float32).numpy()
            if want_mesh:
                mesh[t] = bg
            big.rest()
        drawn = self._draw(EN, DR, mm, is_gpu_oom, img, fit, head, mo, style, lighting, device, guide, mesh if want_mesh else None,
                           mask if want_mask else None, bg, big, teeth == TEETH[1], check, tick(0.7, 1.0))
        t3 = time.time()
        bar.update_absolute(1000, 1000)

        stats = EN.mouth_stats(fit, mo)
        lines = [f"Part: {part}. Look: {look}. Under it: {under_part}. Drawn on {drawn} of {T} frames.",
                 f"Fit {cached}; {t1 - t0:.1f} s. Lips {t2 - t1:.1f} s. Drawing {t3 - t2:.1f} s."]
        if mouth_open_scale != 1.0:
            lines.append(f"mouth_open_scale {mouth_open_scale:g}: the mesh_open_px column includes it, the comparison with the "
                         "plate below does not.")
        if warn:
            lines.insert(0, warn)
        if fit.cut_off > _CUT_OFF:
            lines.insert(1 if warn else 0, f"WARNING: about {100 * fit.cut_off:.0f} % of the face lies outside the picture. The head and the lips "
                            "are then measured badly. Wire the wide, uncropped clip here and crop after this node.")
        if picture and not np.isfinite(fit.inside).any():
            picture = False
            lines.append("lip_measure: the picture could not be used on this clip (the mouth hardly opens, or lips and mouth "
                         "inside have the same colour); the face points were used.")
        if expression_smoothing > 0 and not lip_opening_correction and stats["biggest_cut_px"] > 0:
            lines.append(f"WARNING: expression_smoothing without lip_opening_correction cuts fast lip movements: up to "
                         f"{stats['biggest_cut_px']:.1f} px less opening than measured (frame {stats['biggest_cut_frame']}).")
        if head_smoothing or expression_smoothing:
            lines.append(f"Smoothing: head {head_smoothing:g}, expression {expression_smoothing:g}.")
        text = EN.report(fit, mo, stats, lines, picture)
        LOG.info("Face Guide GNM: %d frames, lost %d, lip error %.2f px, fit %s (%.1f s), drawing %.1f s", T,
                 int((~fit.seen).sum()), stats["lip_error_px"], cached, t1 - t0, t3 - t2)
        result = (torch.from_numpy(guide), torch.from_numpy(mesh), torch.from_numpy(mask), fit, text)
        if not _card:
            return result
        num = lambda a: [None if not np.isfinite(v) else round(float(v), 2) for v in a]                 # noqa: E731
        return result, {"frames": T, "lost": np.flatnonzero(~fit.seen).tolist(),
                        "estimated": np.flatnonzero(mo.estimated).tolist(), "plate_open_px": num(mo.plate_open),
                        "mesh_open_px": num(mo.mesh_open), "lip_error_px": num(mo.lip_error),
                        "points_open_px": num(mo.points_open), "closed_by_seal": np.flatnonzero(mo.openness < 1).tolist(),
                        "scene_cuts": fit.info.get("cuts", []), "stats": stats,
                        "faces_found": len(fit.info.get("faces", [])), "face_used": fit.info.get("face_used", 1)}

    @staticmethod
    def _check_free(mm, device) -> None:
        """Ask ComfyUI to make room (about 1.5 GB) by unloading idle models."""
        from .gnm_guide import engine as EN
        EN.KEEP.on = True                           # the pack's memory guard would drop this node's own CPU models as well
        try:
            if torch.device(device).type != "cpu":
                mm.free_memory(int(1.5 * 1024 ** 3), device)
        except Exception as exc:  # noqa: BLE001 - only a courtesy
            LOG.debug("Face Guide GNM: free_memory skipped (%s)", exc)
        finally:
            EN.KEEP.on = False

    @staticmethod
    def _empty(mm) -> None:
        gc.collect()
        try:
            mm.soft_empty_cache()
        except Exception:  # noqa: BLE001
            pass

    def _fit(self, EN, mm, is_gpu_oom, img, head, device, face_mask, face_index, views, fit_width, allow_download, check, tick):
        from ._download_policy import allow_downloads

        mk = None
        if face_mask is not None:
            mk = face_mask if face_mask.ndim == 3 else face_mask.reshape(-1, *face_mask.shape[-2:])
            if len(mk) not in (1, len(img)):
                raise ValueError(f"Face Guide GNM: face_mask has {len(mk)} frames, the clip {len(img)}. Give one mask, or one "
                                 "per frame.")
        key = EN.content_key(img, mk, {"index": 0 if mk is not None else face_index, "views": views, "width": fit_width})
        hit = EN.cache_get(key)
        if hit is not None:
            return hit, "remembered from an earlier run"
        with allow_downloads(allow_download):
            from .gnm_guide.landmarks import require_litert
            require_litert()
            WT.ensure("landmarks_meta", check)
            folder = os.path.dirname(WT.ensure("landmarks", check))
        with EN.LOCK:
            pool = EN.landmark_pool(folder)
            args = dict(face_mask=mk, face_index=face_index, views=views, fit_width=fit_width, check=check, tick=tick)
            try:
                fit = EN.fit_clip(img, head, pool, device, **args)
            except RuntimeError as exc:
                if not is_gpu_oom(exc) or torch.device(device).type == "cpu":
                    raise
                LOG.warning("Face Guide GNM: the GPU is full, fitting on the CPU (slower, same result)")
                self._empty(mm)
                fit = EN.fit_clip(img, head, pool, "cpu", **args)
        EN.cache_put(key, fit)
        return fit, "new"

    def _draw(self, EN, DR, mm, is_gpu_oom, img, fit, head, mo, style, lighting, device, guide, mesh, mask, bg, big, closed_teeth, check, tick):
        """Draws every frame of `mo`; on a full GPU the same frame is tried again in smaller tiles, at last on the CPU."""
        from dataclasses import replace

        W, H = fit.size
        centre, face = (W / 2, H / 2), fit.face_px
        near = 0.0
        if style.look == "depth":
            sub = head.subset(fit.landmark_vertices, "cpu")                 # 729 points: no work for a GPU that may be full
            b = sub.bind(torch.as_tensor(fit.identity, device=sub.device))
            ids = np.flatnonzero(mo.drawn)
            near = min(float(sub.pose(b, *(getattr(mo.pose[torch.as_tensor(ids[a:a + 64], device=mo.pose.trans.device)], k).cpu()
                                           for k in ("expression", "rot", "trans"))).verts[..., 2].min())
                       for a in range(0, len(ids), 64))
        todo = {int(t) for t in np.flatnonzero(mo.drawn)}
        total, count = max(1, len(todo)), 0
        dev, samples = torch.device(device), 1 << 22
        bg_t = None
        while todo:
            try:
                if lighting == LIGHTS[1] and style.light is None and style.look in ("studio", "clay", "grey"):
                    pick = sorted(todo)[::max(1, len(todo) // 6)][:8]
                    few = replace(mo, drawn=np.isin(np.arange(fit.frames), pick))
                    style = replace(style, light=DR.estimate_light(
                        head, dev, ((img[t], v, float(face[t])) for t, v in EN.head_vertices(fit, head, few, dev)), fit.focal,
                        centre))
                sc = DR.Scene(head, style, dev, samples)
                bg_t = torch.tensor(bg, dtype=torch.float32, device=dev)
                rest = replace(mo, drawn=np.isin(np.arange(fit.frames), sorted(todo)))
                for t, v in EN.head_vertices(fit, head, rest, dev, closed_teeth=closed_teeth):
                    check()
                    d = sc.draw(img[t], v, fit.focal, centre, float(face[t]), near, check)
                    if d is not None:
                        h, w = d.mask.shape
                        ys, xs = slice(d.y0, d.y0 + h), slice(d.x0, d.x0 + w)
                        plate = img[t, ys, xs, :3].to(dev, torch.float32)
                        new, a = DR.blend(plate, d).cpu().numpy(), d.mask.cpu().numpy()
                        guide[t, ys, xs, :3] = new
                        if mask is not None:
                            mask[t, ys, xs] = a
                        if mesh is not None:
                            mesh[t, ys, xs] = (bg_t * (1 - d.alpha[..., None]) + d.rgb * d.alpha[..., None]).cpu().numpy()
                        count += 1
                    todo.discard(t)
                    big.rest()
                    tick(1 - len(todo) / total)
            except RuntimeError as exc:
                if not is_gpu_oom(exc) or dev.type == "cpu":
                    raise
                sc = v = d = None                                                       # noqa: F841 - let go of the GPU
                self._empty(mm)
                samples //= 4
                if samples < 1 << 16:
                    LOG.warning("Face Guide GNM: the GPU is full, drawing the last %d frames on the CPU", len(todo))
                    dev = torch.device("cpu")
                    samples = 1 << 20
        return count


def layout_status() -> dict:
    """For allow_download's c2c_show_if_status: are the model files there? Looks only."""
    gone = WT.missing()
    return {"model_missing": bool(gone), "missing_files": gone}


try:
    from ._node_status import register_status
    register_status("GNMFaceGuideC2C", layout_status)
except Exception:  # pragma: no cover - loaded outside the pack
    pass

try:                                                    # ComfyUI's free-memory call also lets go of the landmark models
    from ._c2c_memguard import register as _mem_register

    def _release():
        import sys
        eng = sys.modules.get(f"{__package__}.gnm_guide.engine")
        if eng is not None:
            eng.release()

    def _loaded():
        import sys
        eng = sys.modules.get(f"{__package__}.gnm_guide.engine")
        return bool(eng is not None and (eng._HEAD or eng._POOL))
    _mem_register("cnp.gnm_guide", _release, _loaded)
except Exception:  # noqa: BLE001 - outside ComfyUI
    pass

NODE_CLASS_MAPPINGS = {"GNMFaceGuideC2C": GNMFaceGuideC2C}
NODE_DISPLAY_NAME_MAPPINGS = {"GNMFaceGuideC2C": "Face Guide GNM (C2C)"}
