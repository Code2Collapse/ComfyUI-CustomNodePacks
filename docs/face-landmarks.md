# Face Landmarks (`FacepointsLandmarksC2C`)

**Menu:** 🐺 C2C/🧰 Core/Face · **Parameters:** [NODE_REFERENCE](../NODE_REFERENCE.md#facepointslandmarksc2c)

**Needs model files** (not shipped), both in `models/facepoints/`:
- myned-ai/facepoints: `model.safetensors` (416 MB) + `config.json`. The weights are **CC BY-NC 4.0: non-commercial
  use only**. Always needed.
- YuNet (`face_detection_yunet_2023mar.onnx`, 0.2 MB, MIT, OpenCV Zoo). Needed only for `face_finder` =
  `yunet (finds faces)`.

They are downloaded only when you tick `allow_download` (the facepoints files come from the pinned commit 6d51ab4
and their SHA-256 is checked) and the C2C setting **Never download models** is off (`C2C_NO_DOWNLOADS=1` also
blocks it). The facepoints download uses the `huggingface_hub` package. The node draws with OpenCV (`opencv-python`). A
`yolo:` face finder also needs `ultralytics`. Tested with the real weights on CPU (677af0d, 90b1484); a GPU run is
NOT VERIFIED in the commit history.

## What it is for

It finds each face and places 620 points on it (Google's GNM Head mesh), each with the model's own error estimate.
It also gives the standard 68-point (iBUG) and 98-point (WFLW) sets and both pupils. The results come out in
standard formats: an OpenPose `POSE_KEYPOINT`, a dot control image, an overlay, a face mask and a JSON with every
set. It does not change the picture. The engine is a port of myned-ai/facepoints (code Apache-2.0); on a real face
its points differ from upstream's by at most 0.0002 px (677af0d).

## Using it with MiniMax H3

Connect `pose_keypoint` to **H3 Swap Control** (ComfyUI-MiniMaxSuite), and its `control_video` and `region_mask` to
**H3 Mask-Aware ControlNet**.

| | Can H3 take it from landmarks? |
|---|---|
| Head turn, chin height, mouth opening, eye direction | Yes, as drawn lines, through the H3 Fun ControlNet. On one talking clip the face points of the render were 6 px off the filmed ones with the lines, and 40-46 px without (768 px picture) |
| Jaw drop | Only if the mask lets the chin move: set `swap_scope` = `lower_face` (with `lips` the chin is locked) |
| Skin folds, cheeks, pores, the small textures that move in speech | **No.** Lines hold no texture. Use the filmed picture: a source latent with partial denoise, or H3 Detail Reinject (same actor) |
| The points or the 620 mesh directly | **No.** H3 has no such input; it would need training |

- `landmark_image` is dots for viewing. H3 has no control type made of dots.
- H3 works in blocks of 32 x 32 px. The card says "Crop closer" when the mouth is under 160 px (5 blocks) wide.
- Good faces score about 0.2 in `pose_keypoint`, and H3 Swap Control skips points under 0.3, so with both nodes at their
  defaults it draws nothing. The card says so and offers **Use detector style** (good faces then score about 0.8; run
  again). The same helps any other node that draws nothing. The default stays as it was, so saved workflows do not change.

## The first screen

Three controls, the card, and one button:

| On the node | Input | What it does |
|---|---|---|
| **Mask padding** | `mask_grow` (0) | Grows the `face_mask` output by this many pixels. The pose and the H3 lines do not change |
| **Stabilise** | `temporal_smoothing` (off) | Smooths small jitter of the points. Keep it off for fast talking |
| **Mask region** | `mask_part` (whole face) | Which part of the head `face_mask` covers. H3 Swap Control has its own scope |
| **Advanced (n), k changed** | all the others | Opens the groups. `k changed` counts values that are not the default, so a saved graph never hides a setting silently |

Input names, order and defaults are the old ones; only what is in view changed. A graph saved with a group open still
opens with it. For another face finder or more than one face: **Advanced**, then **Face finder**.

## The card on the node

- **Before a run** it says what is missing: the model files (with **Allow the download**), a connected picture, or a run.
- **During a run** it counts the frames.
- **After a run**: the face with its lines (for a video, the frame with the widest mouth), frames found, quality, face
  and mouth size, and the mouth opening per frame. Red bars are frames without a face: their points, lines and mask are
  empty. **Search harder** is offered there too.
- **Quality** is the model's own error estimate as a share of the face size: Good up to 6 %, Usable up to 8 %, Weak
  above. Set from two clips: clean footage measured 3.9-5.8 %, blurred or dark copies 6-8 %. It is an estimate, not a
  measured error.
- **No face**: **It is already a face crop** sets `face_finder` to the whole image; **Search harder** sets
  `finder_confidence` to 0.30.
- A red line appears only when H3 Swap Control is connected and would skip every point, with **Use detector style**.
- Hover an output for where it goes.

## When to pick it

- **Face Landmarks**: you need face points or a face-shaped mask for another node, on a still or a clip.
- **[Mask Placement](mask-placement.md)** (`MaskPlacementMEC`): its `track_mode` = `landmark_lock` follows a
  `POSE_KEYPOINT` stream - wire `pose_keypoint` from this node into its `landmarks` input.
- **[Face Fixer](face-fixer.md)**: you want the faces re-rendered with your model. It finds faces with a YOLO box
  only, no landmarks.

## Minimal wiring

```
Load Image / a video loader ─ image ─► Face Landmarks ─ pose_keypoint ──► Mask Placement (landmarks) or any
                                                      │                    OpenPose face consumer
                                                      ├ landmark_image ─► Preview Image (dots for viewing)
                                                      ├ overlay ────────► Preview Image
                                                      ├ face_mask ──────► mask / inpaint nodes
                                                      └ landmarks_json ─► a text viewer
```

First run: tick `allow_download` (**Advanced**, **Model setup**; shown only while a model file is missing), run
once, untick it.

## Key controls

- `face_finder`: `yunet (finds faces)` (default), `whole image (already a face crop)`, or `yolo: <file>` for each
  YOLO face model in `models/ultralytics/bbox/`. A wired `face_mask` replaces the finder: its box is used, one face.
  While `face_mask` is wired, `face_finder`, `max_faces`, `finder_confidence` and `track_video` are hidden.
- `max_faces` (1 by default, **Finding** section, as is `face_finder`): faces per frame, left to right. `finder_confidence` (0.6, **Finding** section): the
  finder's minimum score.
- `passes` (3, the released default) and `track_video` (on: each frame's box starts from the face's points in the
  previous frame) sit in the **Tracking** section.
- `landmark_set` (**Output** section): which points are drawn into `landmark_image` - `68 + iris (OpenPose face)`,
  `98 (WFLW)` or `620 dense (GNM Head)`. `pose_keypoint` is always the 68 points + 2 pupils.
- `confident_pct` (**Finding** section, 2.5): a point counts as sure when its calibrated error estimate is below
  this % of the face size; its confidence `c` is exactly 0.5 there. 2.5 is strict: good faces measure about 5 %, so
  their `c` is about 0.2.

58 more controls follow. Three are on the first screen (`mask_grow`, `temporal_smoothing`, `mask_part`); the rest sit under **Advanced** in six topics (Finding, Tracking, Mask, Creature, Appearance, Output), and a control shows only when it is used (for example the colour codes only with `appearance_scheme` = `custom`). The list below goes by name prefix. With every one at its default, the points, the
pose and the mask are what the node gave before these controls existed (bit-identical tests reported in 90b1484,
59d91e6 and 5935c7f); the default `screening_robust_detection` = auto only acts on frames where no face was found:
- **Appearance** (`appearance_`): `appearance_scheme`: the original colours, `white overlay`, `cyan overlay`, or `custom` (your own `#RRGGBB`). Colours never
  change the pose numbers. `appearance_line_width` sets the contour line width.
- **Strength** (`strength_`): overlay opacity, dot intensity, how strongly unsure points are drawn, the confidence
  below which a point counts as unsure, a multiplier for the `c` values in `pose_keypoint`,
  `strength_pose_confidence_mode` (`model error (as before)` or `detector style`: a good face about 0.8), and
  `strength_connection_lines` (0 = off: contour lines for the 68 and 98 sets).
- **Resolution** (`resolution_`): `resolution_processing` finds and crops faces on a smaller frame (points still come
  back in source pixels); `resolution_output` sets the size of the images, the mask and the coordinates, so
  everything stays aligned.
- **Screening** (`screening_`): minimum face confidence, minimum point confidence (pose `c` = 0, x / y kept), how
  unsure 620-set points are drawn (`dim (default)`, `fade`, `hide`, `keep`), rejected faces in the JSON, and
  `screening_robust_detection`: `auto (when a frame finds no face)` (default) retries a frame without a face on
  enhanced copies (light, colour, deblur, a 1.5x look), then with a nearby frame's box; `always` detects every frame
  on the enhanced copy; `off`. The copies are only shown to the detector; every output keeps the original footage.
- **Mask** (`mask_`): `mask_faces` (`all faces`, `largest face`, `face index` + `mask_face_index`), `mask_part`
  (`whole face (default)`, eyes, one eye, eyelids, brows, nose, lips, inner mouth / teeth, around the mouth, cheeks,
  chin + jaw, and the ESTIMATED `forehead`, `ears`, `hair`, `head + hair`, or a `custom list` typed in
  `mask_parts_custom`), `mask_head_refine` (fits the estimated parts to the picture with GrabCut), grow, shrink,
  feather, edge softness, threshold, hull smoothing, `mask_invert`, `mask_extend_up / down / left / right` (% of the
  face height, along the head's tilt when `mask_extend_follow_tilt` is on) with `mask_extend_falloff`, and
  `mask_preview` (tint or outline on the overlay; the MASK output is not changed).
- **Temporal** (`temporal_`): landmark smoothing for video, separate from `track_video`. A still point is averaged
  over about 1 / (1 − `temporal_strength`) frames (0.5: about 2, 0.8: about 5); faster moves are followed at once.
  Also: confidence-aware smoothing, a lag limit (`temporal_max_offset`), a scene-cut restart (`temporal_scene_cut`),
  a restart after a lost face, and `temporal_stable_order` (faces keep their place by identity). With smoothing or
  stable order on, a scene cut also drops the previous shot's tracking boxes. With identity tracking on,
  `mask_faces` = `largest face` stays on the face it picked first while that face is in view.

Measured with the real model on CPU (90b1484; evidence `docs/evidence/A27/face/` in the workspace): mean landmark
jitter 1.47 → 0.29 px on a shaky clip with `temporal_strength` 0.8; resized outputs aligned within 0.07 px.

## Reading the outputs

- `pose_keypoint`: one OpenPose entry per frame (`people`, `canvas_width`, `canvas_height`). Each person has
  `face_keypoints_2d` = 70 x `[x, y, c]` in output pixels: the 68 iBUG points, then the pupil of points 36-41 and the
  pupil of points 42-47 (zeros when the pupils were not found). The body and hand lists are empty.
- `landmark_image`: the chosen set as dots, white on black by default. Black wherever no face was accepted.
- `overlay`: the input with the points drawn. The 620 points are coloured by kind: `lmk` blue, `skin` orange, `lid`
  green, `teeth_u` magenta, `teeth_l` pink, `iris` yellow; unsure points are dim by default.
- `face_mask`: the filled hull of the face points (or the chosen parts), 0..1.
- `landmarks_json`:
  - top level: `format` (`c2c-facepoints-1`), `model`, `weights_licence`, `status` (whether the model was found and
    where), `image_size`, `classes_620`, `std_note`;
  - `frames[]`: per frame `faces` (each with `box`, `median_std_px`, `face_size_px`, `confidence`, `points_620` as
    `[x, y, std]`, `set_68`, `set_98`, `iris`; plus `identity`, `screened_pose_points` and `raw` (unsmoothed points)
    when those controls are used), `diagnostics` (`box_source`, `tracked_boxes`, `finder_boxes`, `faces_inferred`,
    `faces_accepted`, `faces_rejected`, `rejected_reasons`, `points_finite_in_frame`, `points_drawn_on_overlay`, and
    `robust` when enhanced detection ran), `rejected_faces` (with `screening_keep_rejected_faces`) and `scene_cut`;
  - `diagnostics`: each image output's `shape`, `min`, `max`, `lit_pixels`, `lit_fraction`, plus
    `frames_without_face`, `class_warnings` and `frames_found_by_enhanced_detection`;
  - `notes`: plain-language warnings (see below);
  - when any control differs from its default: `controls` (the changed values), `source_size`, `processing_size`,
    `output_scale` and `coordinates` (output pixels; source pixels = output / `output_scale`).

## Common mistakes

- **Model not installed and `allow_download` off** (or **Never download models** on): the run stops with "Model
  'myned-ai/facepoints (...)' is not installed and downloading is off. Expected file 'model.safetensors' in folder:
  ...". Put the files there, or tick `allow_download`.
- **A download fails its SHA-256 check**: the partial file is removed; run again to retry.
- **Black `landmark_image`**: no face was accepted in that frame. `notes` says "no face in N of M frame(s) (first:
  ...: the face finder found no face)" or "every face was rejected: ...". Try `face_finder` = `whole image (already
  a face crop)` for a face crop, a lower `finder_confidence`, or a larger processing resolution. A small face on a
  large frame gives a mostly black but correct image: check `lit_fraction`.
- **Expecting 620 points in `pose_keypoint`**: it always holds the 68 + 2 pupils. `landmark_set` changes the drawing
  only; the full 620 set is in `landmarks_json`.
- **Connection lines with the 620 set**: none are drawn (the dense points have no published contour order);
  `notes` says so.
- **`mask_face_index` past the number of faces**: `face_mask` is empty in those frames and `notes` names them.
- **A colour that is not `#RRGGBB`** (with `appearance_scheme` = `custom`): "'...' is not a colour - write it as
  #RRGGBB (e.g. #FF8C00)".
- **Commercial work**: the facepoints weights are CC BY-NC 4.0, non-commercial use only.

Memory: the loaded model (about 416 MB of weights) is moved back to the CPU after each run and is released when
ComfyUI frees memory for another model (18899f3).
