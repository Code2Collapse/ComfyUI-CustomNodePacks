# Duplicated helper code: CNP vs the other 8 packs (L9.160)

Date: 2026-12-06. Status: report only, no source changed. Method: AST scan (scanner in the check log) of every `.py`
in the 9 packs, top-level functions whose name matches an image/tensor/colour/video/mask/IO pattern; excluded dirs:
`.git, __pycache__, third_party, tests, node_modules, c2c_core, mmx_vendor, vendor` (so the `tools/sync_vendored.py` py-core copies
are NOT counted). A group = same function name defined in CNP and >=1 other pack. Body identity = hash of `ast.dump`
(args + body, docstring dropped), so whitespace/comment-only drift counts as identical. Diff summary = +added/-removed
lines of each copy versus the CNP copy (`difflib`, 0 context). Line numbers = working tree of the live checkouts on 2026-12-06.

Totals: 1519 .py files scanned, 1941 matching helper defs, **101 name groups shared with CNP, 44 byte-identical (AST)**.
Limits: same-named but unrelated functions are reported (category `name-collision`); renamed copies (same body, other name) are NOT found; JS helpers not scanned (NOT RUN).

## Licence direction

Apache-2.0: CNP, WNE, WAPV2, GLM_Image, WanAnimalPreprocessor, OmniScale, LTX-Enhanced. GPL-3.0: NukeMaxNodes, MiniMaxSuite.
Rule: Apache CNP -> GPL pack is allowed; GPL -> CNP is NOT. So where a GPL pack holds the only/better variant, CNP must NOT adopt it
unless the author confirms it was first written in CNP/Apache (porting-policy memory: owner's own NukeMax/MMX code -> Apache CNP OK, needs per-case owner confirmation -> NEEDS_OWNER if used).
Every recommendation below keeps CNP's copy as canonical, so flow is always Apache -> others.

## Recommendation per category

### colour (15 groups)

Canonical home: new `c2c_core/colour.py` (srgb<->linear, luma Rec.709, Lab/HSV). Pure torch/numpy, no ComfyUI import -> fits py-core group of sync_vendored. **Drift is real** (13 AST variants of `_luma` across 15 sites; the visible coefficients checked by grep are all Rec.709 0.2126/0.7152/0.0722, so the drift is in formulation - tensor layout, keepdim, dtype, clamp - not verified one by one), so unify only behind a test that pins each caller's current output (defaults bit-identical rule).

| helper | packs (licence) | variants | sites: pack/file:line (lines, diff vs CNP) |
|---|---|---|---|
| `_luma` | CustomNodePacks(A), LTX-Enhanced(A), MiniMaxSuite(G), NukeMaxNodes(G) | 13 (drifted) | CustomNodePacks/nodes/control_forge.py:100 (2L)<br>CustomNodePacks/nodes/video_comparer.py:123 (2L)<br>CustomNodePacks/nodes/_compare_metrics.py:40 (2L)<br>CustomNodePacks/nodes/_inpaint_pro_extras.py:40 (5L)<br>NukeMaxNodes/nukemax/nodes/color/grade_io.py:348 (3L, +3/-2)<br>NukeMaxNodes/nukemax/nodes/essentials/__init__.py:108 (2L, +2/-2)<br>NukeMaxNodes/nukemax/nodes/essentials2/__init__.py:45 (2L, +2/-2)<br>NukeMaxNodes/nukemax/nodes/essentials3/__init__.py:50 (2L, +2/-2)<br>NukeMaxNodes/nukemax/nodes/ocio_color/clip_repair.py:20 (2L, +2/-2)<br>NukeMaxNodes/nukemax/nodes/plate/plate_tools.py:43 (2L, +2/-2)<br>MiniMaxSuite/mmx_nodes/sequence_diff.py:85 (2L, +2/-2)<br>MiniMaxSuite/mmx_utils/seam_correction.py:84 (3L, +3/-2)<br>MiniMaxSuite/mmx_utils/spectrum_h3/objective_media_bounded.py:39 (6L, +6/-2)<br>LTX-Enhanced/benchmarks/metrics.py:28 (7L, +7/-2)<br>LTX-Enhanced/ltx_enhanced/hdr/source_audit.py:31 (2L, +2/-2) |
| `linear_to_srgb` | CustomNodePacks(A), MiniMaxSuite(G), NukeMaxNodes(G), WanNodeExperiments(A) | 7 (drifted) | CustomNodePacks/nodes/vae_clean.py:79 (4L)<br>CustomNodePacks/nodes/frequency_grain/_ops.py:57 (3L)<br>NukeMaxNodes/nukemax/core/color.py:63 (5L, +4/-3)<br>NukeMaxNodes/nukemax/nodes/plate_match.py:111 (3L, +3/-4)<br>NukeMaxNodes/nukemax/nodes/color/_nkd_color_core.py:31 (3L, +3/-4)<br>WanNodeExperiments/nodes/wan_director/features/_local_vae_hdr.py:263 (5L, +5/-4)<br>MiniMaxSuite/mmx_utils/color_space.py:73 (16L, +16/-4)<br>MiniMaxSuite/mmx_utils/hdr_math.py:163 (4L, +3/-3) |
| `luma` | CustomNodePacks(A), LTX-Enhanced(A), MiniMaxSuite(G), NukeMaxNodes(G) | 5 (drifted) | CustomNodePacks/nodes/vae_clean.py:85 (4L)<br>CustomNodePacks/nodes/tiling/_motion.py:15 (6L)<br>NukeMaxNodes/nukemax/nodes/_comp_linear.py:94 (5L, +5/-4)<br>MiniMaxSuite/mmx_utils/body_double.py:44 (3L, +3/-4)<br>LTX-Enhanced/ltx_enhanced/hdr/masks.py:21 (3L, +3/-4) |
| `srgb_to_linear` | CustomNodePacks(A), MiniMaxSuite(G), NukeMaxNodes(G), WanNodeExperiments(A) | 8 (drifted) | CustomNodePacks/nodes/vae_clean.py:69 (8L)<br>CustomNodePacks/nodes/frequency_grain/_ops.py:53 (2L)<br>NukeMaxNodes/nukemax/core/color.py:56 (5L, +4/-7)<br>NukeMaxNodes/nukemax/nodes/plate_match.py:106 (3L, +3/-8)<br>NukeMaxNodes/nukemax/nodes/color/_nkd_color_core.py:26 (3L, +3/-8)<br>WanNodeExperiments/nodes/wan_director/features/_local_vae_hdr.py:270 (5L, +5/-8)<br>MiniMaxSuite/mmx_utils/color_space.py:63 (8L, +8/-8)<br>MiniMaxSuite/mmx_utils/hdr_math.py:157 (4L, +4/-8) |
| `_available_audio_decoders` | CustomNodePacks(A), OmniScale(A) | identical | CustomNodePacks/nodes/magnific/tensors.py:260 (9L)<br>OmniScale/omniscale/tensors.py:313 (9L, identical) |
| `_ease_linear` | CustomNodePacks(A), WanAnimatePreprocessV2(A) | identical | CustomNodePacks/nodes/temporal_anchor.py:71 (2L)<br>WanAnimatePreprocessV2/nodes_extras/face_pose_delta.py:58 (2L, identical) |
| `_hsv_to_rgb` | CustomNodePacks(A), NukeMaxNodes(G) | 3 (drifted) | CustomNodePacks/nodes/layer_effects/_blend.py:109 (11L)<br>NukeMaxNodes/nukemax/nodes/nuke_grade.py:206 (13L, +13/-11)<br>NukeMaxNodes/nukemax/nodes/essentials2/__init__.py:92 (11L, +11/-11) |
| `_lab_to_rgb` | CustomNodePacks(A), NukeMaxNodes(G) | 2 (drifted) | CustomNodePacks/nodes/propainter_temporal_inpaint.py:246 (12L)<br>NukeMaxNodes/nukemax/nodes/ocio_color/ocio_grade.py:267 (8L, +8/-12) |
| `_linear_to_srgb` | CustomNodePacks(A), NukeMaxNodes(G) | 2 (drifted) | CustomNodePacks/nodes/hdr_color_science.py:347 (4L)<br>NukeMaxNodes/nukemax/nodes/color/color_science.py:40 (7L, +7/-4) |
| `_rgb_to_hsv` | CustomNodePacks(A), NukeMaxNodes(G) | 4 (drifted) | CustomNodePacks/nodes/layer_effects/_blend.py:88 (19L)<br>CustomNodePacks/nodes/mask_toolkit/_ops.py:54 (17L)<br>NukeMaxNodes/nukemax/nodes/nuke_grade.py:191 (13L, +13/-19)<br>NukeMaxNodes/nukemax/nodes/essentials2/__init__.py:76 (14L, +12/-17) |
| `_rgb_to_lab` | CustomNodePacks(A), NukeMaxNodes(G) | 3 (drifted) | CustomNodePacks/nodes/propainter_temporal_inpaint.py:230 (14L)<br>CustomNodePacks/nodes/mask_toolkit/_ops.py:73 (20L)<br>NukeMaxNodes/nukemax/nodes/ocio_color/ocio_grade.py:239 (17L, +17/-14) |
| `_srgb_oetf` | CustomNodePacks(A), MiniMaxSuite(G) | 2 (drifted) | CustomNodePacks/nodes/_c2c_preview_encode.py:24 (4L)<br>MiniMaxSuite/mmx_utils/hdr_dataset.py:206 (3L, +3/-4) |
| `_srgb_to_lab` | CustomNodePacks(A), MiniMaxSuite(G) | 2 (drifted) | CustomNodePacks/nodes/_compare_metrics.py:62 (10L)<br>MiniMaxSuite/mmx_utils/h3_session.py:299 (10L, +7/-7) |
| `_srgb_to_linear` | CustomNodePacks(A), NukeMaxNodes(G) | 2 (drifted) | CustomNodePacks/nodes/hdr_color_science.py:353 (4L)<br>NukeMaxNodes/nukemax/nodes/color/color_science.py:31 (7L, +7/-4) |
| `color_match` | CustomNodePacks(A), WanNodeExperiments(A) | 2 (drifted) | CustomNodePacks/nodes/smart_crop.py:348 (38L)<br>WanNodeExperiments/nodes/color_utils.py:119 (16L, +15/-37) |

### image/tensor (19 groups)

Canonical home: `c2c_core/image.py` (pil2tensor/tensor2pil/to_bhwc/to_u8/round_to_multiple). Can join sync_vendored py-core. `_resize*`/upscale variants differ in interpolation/antialias - keep per-pack, only share the conversion primitives.

| helper | packs (licence) | variants | sites: pack/file:line (lines, diff vs CNP) |
|---|---|---|---|
| `_resize` | CustomNodePacks(A), LTX-Enhanced(A), MiniMaxSuite(G), NukeMaxNodes(G), WanNodeExperiments(A) | 6 (drifted) | CustomNodePacks/nodes/pixel_aspect.py:59 (9L)<br>NukeMaxNodes/nukemax/nodes/comp/pixel_aspect.py:40 (5L, +2/-6)<br>WanNodeExperiments/nodes/video/video_import.py:111 (12L, +12/-9)<br>MiniMaxSuite/mmx_nodes/av_noise_mask.py:181 (4L, +4/-9)<br>MiniMaxSuite/mmx_nodes/remake.py:63 (4L, +4/-9)<br>LTX-Enhanced/ltx_enhanced/padding.py:213 (9L, +9/-9) |
| `_pil_to_tensor` | CustomNodePacks(A), MiniMaxSuite(G), OmniScale(A) | 2 (drifted) | CustomNodePacks/nodes/magnific/tensors.py:164 (3L)<br>MiniMaxSuite/mmx_nodes/director/minimax_media.py:983 (3L, +3/-3)<br>OmniScale/omniscale/tensors.py:207 (3L, identical) |
| `_resize_image` | CustomNodePacks(A), MiniMaxSuite(G), WanNodeExperiments(A) | 5 (drifted) | CustomNodePacks/nodes/inpaint_suite.py:639 (7L)<br>CustomNodePacks/nodes/c2c_viewer/qc.py:72 (5L)<br>CustomNodePacks/_deprecated/inpaint_suite.snapshot.py:607 (15L)<br>WanNodeExperiments/nodes/wan_director/director_node.py:229 (27L, +27/-7)<br>MiniMaxSuite/mmx_nodes/subject_crop.py:33 (8L, +8/-7) |
| `_round_to_multiple` | CustomNodePacks(A), MiniMaxSuite(G), WanNodeExperiments(A) | 2 (drifted) | CustomNodePacks/nodes/mec_face_fixer.py:174 (2L)<br>WanNodeExperiments/nodes/flow/flow_core.py:39 (2L, +2/-2)<br>MiniMaxSuite/mmx_utils/optical_flow.py:17 (2L, +2/-2) |
| `_floor_to_8` | CustomNodePacks(A), OmniScale(A) | identical | CustomNodePacks/nodes/magnific/tensors.py:117 (2L)<br>OmniScale/omniscale/tensors.py:160 (2L, identical) |
| `_keep_bands_to_tensor` | CustomNodePacks(A), OmniScale(A) | identical | CustomNodePacks/nodes/magnific/tensors.py:157 (5L)<br>OmniScale/omniscale/tensors.py:200 (5L, identical) |
| `_np2d` | CustomNodePacks(A), WanAnimatePreprocessV2(A) | identical | CustomNodePacks/nodes/face_pose_delta.py:68 (23L)<br>WanAnimatePreprocessV2/nodes_extras/face_pose_delta.py:105 (23L, identical) |
| `_to_bhwc` | CustomNodePacks(A), MiniMaxSuite(G) | 2 (drifted) | CustomNodePacks/nodes/mec_paint_suite.py:61 (9L)<br>MiniMaxSuite/mmx_utils/depth_backends.py:32 (4L, +4/-9) |
| `_to_pil` | CustomNodePacks(A), MiniMaxSuite(G) | 5 (drifted) | CustomNodePacks/nodes/mask_matting/segmenters/experimental_backend.py:54 (3L)<br>CustomNodePacks/nodes/mask_matting/segmenters/salient_backend.py:68 (4L)<br>CustomNodePacks/nodes/mask_matting/segmenters/wave2_backends.py:58 (4L)<br>MiniMaxSuite/mmx_nodes/director/minimax_preview.py:126 (21L, +21/-3)<br>MiniMaxSuite/mmx_utils/h3_writer/media.py:78 (12L, +11/-2) |
| `_to_u8` | CustomNodePacks(A), WanAnimatePreprocessV2(A) | 2 (drifted) | CustomNodePacks/nodes/control_forge.py:104 (2L)<br>WanAnimatePreprocessV2/nodes_extras/_face_sr.py:71 (6L, +6/-2) |
| `_try_imageio_load` | CustomNodePacks(A), NukeMaxNodes(G) | identical | CustomNodePacks/nodes/exr_io.py:118 (7L)<br>NukeMaxNodes/nukemax/nodes/io/exr_c2c.py:105 (7L, identical) |
| `_try_imageio_save` | CustomNodePacks(A), NukeMaxNodes(G) | identical | CustomNodePacks/nodes/exr_io.py:264 (14L)<br>NukeMaxNodes/nukemax/nodes/io/exr_c2c.py:205 (14L, identical) |
| `_upload_image_tensor` | CustomNodePacks(A), OmniScale(A) | identical | CustomNodePacks/nodes/magnific/nodes.py:635 (3L)<br>OmniScale/omniscale/nodes.py:736 (3L, identical) |
| `pad_images` | CustomNodePacks(A), LTX-Enhanced(A) | 2 (drifted) | CustomNodePacks/nodes/av_handles.py:257 (8L)<br>LTX-Enhanced/ltx_enhanced/padding.py:231 (10L, +10/-8) |
| `pil2tensor` | CustomNodePacks(A), GLM_Image(A) | 2 (drifted) | CustomNodePacks/nodes/_vendored_resize.py:36 (2L)<br>GLM_Image/glm_utils.py:5 (2L, +1/-1) |
| `resize_image` | CustomNodePacks(A), MiniMaxSuite(G) | 4 (drifted) | CustomNodePacks/nodes/facepoints_controls.py:183 (6L)<br>CustomNodePacks/nodes/c2c_viewer/_common.py:61 (7L)<br>MiniMaxSuite/mmx_nodes/director/minimax_media.py:1208 (54L, +54/-6)<br>MiniMaxSuite/mmx_utils/image_studio.py:170 (32L, +32/-6) |
| `tensor2pil` | CustomNodePacks(A), GLM_Image(A) | 2 (drifted) | CustomNodePacks/nodes/_vendored_resize.py:28 (6L)<br>GLM_Image/glm_utils.py:8 (2L, +2/-6) |
| `to_bhwc` | CustomNodePacks(A), NukeMaxNodes(G) | 3 (drifted) | CustomNodePacks/nodes/smart_crop.py:84 (7L)<br>CustomNodePacks/nodes/mask_matting/utils.py:352 (8L)<br>NukeMaxNodes/nukemax/core/color.py:49 (5L, +5/-7) |
| `upscale_image` | CustomNodePacks(A), OmniScale(A) | 3 (drifted) | CustomNodePacks/nodes/magnific/api.py:663 (6L)<br>OmniScale/omniscale/api.py:553 (6L, +1/-1)<br>OmniScale/omniscale/rest.py:498 (5L, +5/-6) |

### video/frames (20 groups)

Readers: CNP video subsystem (`c2c_video`) is canonical; LTX-Enhanced/WNE copies should import or vendor it. Frame/second parsers are tiny pure functions -> `c2c_core/frames.py`, sync_vendored eligible.

| helper | packs (licence) | variants | sites: pack/file:line (lines, diff vs CNP) |
|---|---|---|---|
| `_first_frame_pil` | CustomNodePacks(A), OmniScale(A) | 2 (drifted) | CustomNodePacks/nodes/magnific/tensors.py:28 (11L)<br>OmniScale/omniscale/tensors.py:71 (4L, +0/-7) |
| `_frames_of` | CustomNodePacks(A), OmniScale(A) | 3 (drifted) | CustomNodePacks/nodes/video_comparer.py:788 (12L)<br>CustomNodePacks/nodes/tiling/_nodes.py:145 (5L)<br>OmniScale/omniscale/nodes.py:781 (5L, +5/-12) |
| `_parse_keyframes` | CustomNodePacks(A), WanAnimatePreprocessV2(A) | 2 (drifted) | CustomNodePacks/nodes/face_pose_delta.py:379 (23L)<br>CustomNodePacks/nodes/spline_mask_tracker.py:173 (36L)<br>WanAnimatePreprocessV2/nodes_extras/face_pose_delta.py:494 (23L, identical) |
| `_upload_video` | CustomNodePacks(A), OmniScale(A) | identical | CustomNodePacks/nodes/magnific/nodes.py:640 (5L)<br>OmniScale/omniscale/nodes.py:1301 (5L, identical) |
| `_video_models_quiet` | CustomNodePacks(A), OmniScale(A) | identical | CustomNodePacks/nodes/magnific/nodes.py:296 (5L)<br>OmniScale/omniscale/nodes.py:240 (5L, identical) |
| `frame_stats` | CustomNodePacks(A), MiniMaxSuite(G) | 2 (drifted) | CustomNodePacks/nodes/helpers/_helper_features.py:272 (22L)<br>MiniMaxSuite/mmx_utils/h3_session.py:318 (7L, +7/-22) |
| `generate_video_args` | CustomNodePacks(A), OmniScale(A) | identical | CustomNodePacks/nodes/magnific/api.py:691 (49L)<br>OmniScale/omniscale/api.py:581 (49L, identical) |
| `library_video_references` | CustomNodePacks(A), OmniScale(A) | identical | CustomNodePacks/nodes/magnific/api.py:321 (12L)<br>OmniScale/omniscale/api.py:318 (12L, identical) |
| `mask_frame` | CustomNodePacks(A), OmniScale(A) | identical | CustomNodePacks/nodes/magnific/tensors.py:83 (8L)<br>OmniScale/omniscale/tensors.py:126 (8L, identical) |
| `parse_frame_ranges` | CustomNodePacks(A), MiniMaxSuite(G) | 2 (drifted) | CustomNodePacks/nodes/helpers/_helper_features.py:229 (28L)<br>MiniMaxSuite/mmx_utils/frame_ranges.py:55 (3L, +3/-28) |
| `parse_keyframes` | CustomNodePacks(A), MiniMaxSuite(G) | 2 (drifted) | CustomNodePacks/nodes/helpers/_helper_features.py:392 (13L)<br>MiniMaxSuite/mmx_nodes/latent_blend_frames.py:41 (14L, +14/-13) |
| `parse_video_models` | CustomNodePacks(A), OmniScale(A) | identical | CustomNodePacks/nodes/magnific/api.py:1100 (55L)<br>OmniScale/omniscale/api.py:1014 (55L, identical) |
| `propagate_keyframe_deltas` | CustomNodePacks(A), WanAnimatePreprocessV2(A) | identical | CustomNodePacks/nodes/face_pose_delta.py:243 (67L)<br>WanAnimatePreprocessV2/nodes_extras/face_pose_delta.py:280 (67L, identical) |
| `seconds_to_frames` | CustomNodePacks(A), MiniMaxSuite(G) | 3 (drifted) | CustomNodePacks/nodes/_frame_grid.py:200 (18L)<br>CustomNodePacks/nodes/c2c_video/nodes_load.py:354 (5L)<br>MiniMaxSuite/mmx_nodes/director/ng/core/frames.py:6 (2L, +2/-18) |
| `upscale_video` | CustomNodePacks(A), OmniScale(A) | 3 (drifted) | CustomNodePacks/nodes/magnific/api.py:779 (2L)<br>OmniScale/omniscale/api.py:669 (2L, +1/-1)<br>OmniScale/omniscale/rest.py:798 (27L, +27/-2) |
| `upscale_video_args` | CustomNodePacks(A), OmniScale(A) | identical | CustomNodePacks/nodes/magnific/api.py:761 (16L)<br>OmniScale/omniscale/api.py:651 (16L, identical) |
| `video_bytes_to_comfy` | CustomNodePacks(A), OmniScale(A) | 2 (drifted) | CustomNodePacks/nodes/magnific/tensors.py:315 (9L)<br>OmniScale/omniscale/tensors.py:441 (10L, +6/-5) |
| `video_model_choices` | CustomNodePacks(A), OmniScale(A) | identical | CustomNodePacks/nodes/magnific/api.py:1166 (2L)<br>OmniScale/omniscale/api.py:1084 (2L, identical) |
| `video_models` | CustomNodePacks(A), OmniScale(A) | 2 (drifted) | CustomNodePacks/nodes/magnific/api.py:1161 (3L)<br>OmniScale/omniscale/api.py:1075 (7L, +6/-2) |
| `video_to_mp4_bytes` | CustomNodePacks(A), OmniScale(A) | 2 (drifted) | CustomNodePacks/nodes/magnific/tensors.py:326 (12L)<br>OmniScale/omniscale/tensors.py:459 (20L, +11/-3) |

### audio-io (5 groups)

Byte-identical decoder-probe chain (av/soundfile/torchaudio). Canonical CNP; candidate for `c2c_core/audio_io.py` + sync_vendored (pure python, optional imports guarded).

| helper | packs (licence) | variants | sites: pack/file:line (lines, diff vs CNP) |
|---|---|---|---|
| `_decode_audio_av` | CustomNodePacks(A), OmniScale(A) | identical | CustomNodePacks/nodes/magnific/tensors.py:207 (19L)<br>OmniScale/omniscale/tensors.py:260 (19L, identical) |
| `_decode_audio_soundfile` | CustomNodePacks(A), OmniScale(A) | identical | CustomNodePacks/nodes/magnific/tensors.py:199 (6L)<br>OmniScale/omniscale/tensors.py:252 (6L, identical) |
| `_decode_audio_torchaudio` | CustomNodePacks(A), OmniScale(A) | identical | CustomNodePacks/nodes/magnific/tensors.py:193 (4L)<br>OmniScale/omniscale/tensors.py:246 (4L, identical) |
| `_mp3_capable_decoders` | CustomNodePacks(A), OmniScale(A) | identical | CustomNodePacks/nodes/magnific/tensors.py:271 (9L)<br>OmniScale/omniscale/tensors.py:324 (9L, identical) |
| `audio_bytes_to_comfy` | CustomNodePacks(A), OmniScale(A) | identical | CustomNodePacks/nodes/magnific/tensors.py:297 (16L)<br>OmniScale/omniscale/tensors.py:350 (16L, identical) |

### mask (12 groups)

Small mask utils; identical ones -> `c2c_core/mask.py` (sync_vendored eligible). Drifted ones (`_resize_mask`, `gaussian_blur_mask`) keep local until behaviour is pinned by tests.

| helper | packs (licence) | variants | sites: pack/file:line (lines, diff vs CNP) |
|---|---|---|---|
| `_build_feather_mask` | CustomNodePacks(A), WanNodeExperiments(A) | identical | CustomNodePacks/nodes/_vae_tiled.py:292 (25L)<br>WanNodeExperiments/nodes/wan_director/features/_local_vae_hdr.py:181 (25L, identical) |
| `_grow_mask` | CustomNodePacks(A), MiniMaxSuite(G) | 2 (drifted) | CustomNodePacks/nodes/motion_mask_tracker.py:58 (9L)<br>MiniMaxSuite/mmx_utils/plate_restore.py:193 (17L, +16/-8) |
| `_mask_array` | CustomNodePacks(A), OmniScale(A) | identical | CustomNodePacks/nodes/magnific/tensors.py:93 (12L)<br>OmniScale/omniscale/tensors.py:136 (12L, identical) |
| `_mask_like` | CustomNodePacks(A), NukeMaxNodes(G) | 3 (drifted) | CustomNodePacks/nodes/tiling/_identity.py:364 (11L)<br>NukeMaxNodes/nukemax/nodes/plate_match.py:45 (18L, +16/-9)<br>NukeMaxNodes/nukemax/nodes/essentials/__init__.py:88 (6L, +6/-11) |
| `_masked_attention` | CustomNodePacks(A), WanNodeExperiments(A) | identical | CustomNodePacks/nodes/prompt_relay/_patches.py:29 (11L)<br>WanNodeExperiments/nodes/prompt_relay/_patches.py:29 (11L, identical) |
| `_resize_mask` | CustomNodePacks(A), MiniMaxSuite(G) | 4 (drifted) | CustomNodePacks/nodes/inpaint_suite.py:648 (7L)<br>CustomNodePacks/_deprecated/inpaint_suite.snapshot.py:624 (17L)<br>MiniMaxSuite/mmx_nodes/subject_crop.py:43 (6L, +6/-7)<br>MiniMaxSuite/mmx_nodes/subject_track.py:455 (5L, +5/-7) |
| `create_mask_fn` | CustomNodePacks(A), WanNodeExperiments(A) | identical | CustomNodePacks/nodes/prompt_relay/_core.py:64 (51L)<br>WanNodeExperiments/nodes/prompt_relay/_core.py:64 (51L, identical) |
| `gaussian_blur_mask` | CustomNodePacks(A), MiniMaxSuite(G) | 2 (drifted) | CustomNodePacks/nodes/mask_matting/_vfx.py:185 (28L)<br>MiniMaxSuite/mmx_utils/feather_composite.py:10 (16L, +16/-28) |
| `mask_box` | CustomNodePacks(A), MiniMaxSuite(G) | 2 (drifted) | CustomNodePacks/nodes/facepoints_landmarks.py:223 (8L)<br>MiniMaxSuite/mmx_utils/identity_qc.py:122 (11L, +9/-6) |
| `mask_has_selection` | CustomNodePacks(A), OmniScale(A) | identical | CustomNodePacks/nodes/magnific/tensors.py:111 (4L)<br>OmniScale/omniscale/tensors.py:154 (4L, identical) |
| `mask_to_png_bytes` | CustomNodePacks(A), OmniScale(A) | identical | CustomNodePacks/nodes/magnific/tensors.py:107 (2L)<br>OmniScale/omniscale/tensors.py:150 (2L, identical) |
| `url_to_image_and_mask` | CustomNodePacks(A), OmniScale(A) | identical | CustomNodePacks/nodes/magnific/tensors.py:169 (11L)<br>OmniScale/omniscale/tensors.py:222 (11L, identical) |

### api-client/misc (15 groups)

Mostly CNP <-> OmniScale (OmniScale was split out of CNP, A17): API client/payload helpers. Canonical home OmniScale (it owns the paid API client); CNP should drop its copy only after the stand-down decision (see cnp-magnific-standdown memory) -> owner decision, NOT sync_vendored (feature code, not core).

| helper | packs (licence) | variants | sites: pack/file:line (lines, diff vs CNP) |
|---|---|---|---|
| `_check_unpatched` | CustomNodePacks(A), WanNodeExperiments(A) | identical | CustomNodePacks/nodes/prompt_relay/_patches.py:177 (7L)<br>WanNodeExperiments/nodes/prompt_relay/_patches.py:176 (7L, identical) |
| `_decodes_probe` | CustomNodePacks(A), OmniScale(A) | identical | CustomNodePacks/nodes/magnific/tensors.py:282 (6L)<br>OmniScale/omniscale/tensors.py:335 (6L, identical) |
| `_hostname_from_host_header` | CustomNodePacks(A), OmniScale(A) | identical | CustomNodePacks/nodes/magnific/security.py:70 (14L)<br>OmniScale/omniscale/security.py:70 (14L, identical) |
| `_image_models_quiet` | CustomNodePacks(A), OmniScale(A) | identical | CustomNodePacks/nodes/magnific/nodes.py:289 (5L)<br>OmniScale/omniscale/nodes.py:233 (5L, identical) |
| `convert_pixel_to_latent_lengths` | CustomNodePacks(A), WanNodeExperiments(A) | identical | CustomNodePacks/nodes/prompt_relay/_core.py:201 (30L)<br>WanNodeExperiments/nodes/prompt_relay/_core.py:201 (30L, identical) |
| `from_relative` | CustomNodePacks(A), WanAnimatePreprocessV2(A) | identical | CustomNodePacks/nodes/face_pose_delta.py:152 (7L)<br>WanAnimatePreprocessV2/nodes_extras/face_pose_delta.py:189 (7L, identical) |
| `image_models` | CustomNodePacks(A), OmniScale(A) | 2 (drifted) | CustomNodePacks/nodes/magnific/api.py:1091 (3L)<br>OmniScale/omniscale/api.py:1001 (7L, +6/-2) |
| `image_upload_payload` | CustomNodePacks(A), OmniScale(A) | 2 (drifted) | CustomNodePacks/nodes/magnific/tensors.py:54 (18L)<br>OmniScale/omniscale/tensors.py:90 (25L, +8/-1) |
| `library_image_references` | CustomNodePacks(A), OmniScale(A) | identical | CustomNodePacks/nodes/magnific/api.py:315 (4L)<br>OmniScale/omniscale/api.py:312 (4L, identical) |
| `parse_image_models` | CustomNodePacks(A), OmniScale(A) | identical | CustomNodePacks/nodes/magnific/api.py:60 (27L)<br>OmniScale/omniscale/api.py:57 (27L, identical) |
| `to_relative` | CustomNodePacks(A), WanAnimatePreprocessV2(A) | identical | CustomNodePacks/nodes/face_pose_delta.py:143 (7L)<br>WanAnimatePreprocessV2/nodes_extras/face_pose_delta.py:180 (7L, identical) |
| `unpack_int` | CustomNodePacks(A), OmniScale(A) | identical | CustomNodePacks/nodes/magnific/metadata.py:172 (3L)<br>OmniScale/omniscale/metadata.py:172 (3L, identical) |
| `unpack_json` | CustomNodePacks(A), OmniScale(A) | identical | CustomNodePacks/nodes/magnific/metadata.py:177 (2L)<br>OmniScale/omniscale/metadata.py:177 (2L, identical) |
| `unpack_text` | CustomNodePacks(A), OmniScale(A) | identical | CustomNodePacks/nodes/magnific/metadata.py:167 (3L)<br>OmniScale/omniscale/metadata.py:167 (3L, identical) |
| `urls_to_batch` | CustomNodePacks(A), OmniScale(A) | identical | CustomNodePacks/nodes/magnific/tensors.py:340 (15L)<br>OmniScale/omniscale/tensors.py:481 (15L, identical) |

### misc (4 groups)

Review individually.

| helper | packs (licence) | variants | sites: pack/file:line (lines, diff vs CNP) |
|---|---|---|---|
| `_input_root` | CustomNodePacks(A), NukeMaxNodes(G) | identical | CustomNodePacks/nodes/vault_media.py:27 (3L)<br>NukeMaxNodes/nukemax/nodes/color/grade_io.py:44 (3L, identical) |
| `_standard_decode` | CustomNodePacks(A), WanNodeExperiments(A) | 2 (drifted) | CustomNodePacks/nodes/_vae_tiled.py:177 (9L)<br>WanNodeExperiments/nodes/wan_director/features/_local_vae_hdr.py:208 (26L, +26/-9) |
| `decode_wan_spatial_tiled` | CustomNodePacks(A), WanNodeExperiments(A) | 2 (drifted) | CustomNodePacks/nodes/_vae_tiled.py:213 (77L)<br>WanNodeExperiments/nodes/wan_director/features/_local_vae_hdr.py:77 (84L, +64/-57) |
| `normals_from_depth` | CustomNodePacks(A), MiniMaxSuite(G) | 2 (drifted) | CustomNodePacks/nodes/_control_backends.py:525 (16L)<br>MiniMaxSuite/mmx_utils/depth_backends.py:151 (13L, +5/-8) |

### name-collision (11 groups)

Same name, unrelated body (generic method-like names). No action.

| helper | packs (licence) | variants | sites: pack/file:line (lines, diff vs CNP) |
|---|---|---|---|
| `decode` | CustomNodePacks(A), MiniMaxSuite(G), NukeMaxNodes(G), WanNodeExperiments(A) | 6 (drifted) | CustomNodePacks/c2c_distributed/vae_parallel.py:250 (45L)<br>NukeMaxNodes/nukemax/nodes/hdr/generated_hdr.py:134 (8L, +8/-45)<br>WanNodeExperiments/unianimate/dwpose/jit_pose.py:337 (18L, +18/-45)<br>WanNodeExperiments/wanwrapper/unianimate/dwpose/jit_pose.py:337 (18L, +18/-45)<br>MiniMaxSuite/mmx_nodes/director/ng/adapters/stills.py:81 (5L, +5/-45)<br>MiniMaxSuite/mmx_utils/hdr_log.py:49 (5L, +5/-45)<br>MiniMaxSuite/mmx_utils/hdr_math.py:49 (14L, +14/-45) |
| `unpack` | CustomNodePacks(A), LTX-Enhanced(A), MiniMaxSuite(G), OmniScale(A) | 3 (drifted) | CustomNodePacks/nodes/magnific/metadata.py:152 (13L)<br>MiniMaxSuite/mmx_utils/tiled_diffusion.py:133 (10L, +10/-13)<br>OmniScale/omniscale/metadata.py:152 (13L, identical)<br>LTX-Enhanced/ltx_enhanced/tiled_call.py:98 (7L, +7/-13) |
| `to_json` | CustomNodePacks(A), OmniScale(A), WanAnimatePreprocessV2(A) | 2 (drifted) | CustomNodePacks/nodes/magnific/metadata.py:141 (5L)<br>WanAnimatePreprocessV2/_curve_export.py:57 (11L, +11/-5)<br>OmniScale/omniscale/metadata.py:141 (5L, identical) |
| `_convert` | CustomNodePacks(A), NukeMaxNodes(G) | 3 (drifted) | CustomNodePacks/nodes/c2c_video/save_encode.py:213 (9L)<br>NukeMaxNodes/nukemax/nodes/color/color_science.py:96 (29L, +29/-9)<br>NukeMaxNodes/nukemax/nodes/io/ocio_rw.py:38 (5L, +5/-9) |
| `_frames` | CustomNodePacks(A), NukeMaxNodes(G) | 2 (drifted) | CustomNodePacks/nodes/foot_anchor_scale.py:334 (11L)<br>NukeMaxNodes/nukemax/nodes/comp/wrap_time.py:37 (7L, +7/-11) |
| `_image` | CustomNodePacks(A), MiniMaxSuite(G) | 3 (drifted) | CustomNodePacks/nodes/civitai_detail.py:121 (10L)<br>MiniMaxSuite/mmx_nodes/tagged_refs.py:31 (4L, +4/-10)<br>MiniMaxSuite/mmx_nodes/director/ng/nodes/storyboard_node.py:36 (3L, +3/-10) |
| `_read` | CustomNodePacks(A), MiniMaxSuite(G) | 5 (drifted) | CustomNodePacks/nodes/group_presets.py:77 (10L)<br>CustomNodePacks/nodes/style_presets.py:221 (10L)<br>CustomNodePacks/nodes/wizard.py:169 (10L)<br>MiniMaxSuite/mmx_nodes/director/ng/adapters/control_media.py:22 (9L, +9/-10)<br>MiniMaxSuite/mmx_nodes/director/ng/adapters/presets.py:36 (3L, +3/-10) |
| `_unpack` | CustomNodePacks(A), MiniMaxSuite(G) | 2 (drifted) | CustomNodePacks/nodes/_inpaint_preview_live.py:62 (7L)<br>MiniMaxSuite/mmx_nodes/director/minimax_director.py:70 (15L, +15/-7) |
| `frames` | CustomNodePacks(A), OmniScale(A) | identical | CustomNodePacks/nodes/magnific/references.py:10 (14L)<br>OmniScale/omniscale/references.py:10 (14L, identical) |
| `generate_image` | CustomNodePacks(A), OmniScale(A) | 2 (drifted) | CustomNodePacks/nodes/magnific/api.py:593 (15L)<br>OmniScale/omniscale/api.py:477 (15L, +1/-1) |
| `generate_video` | CustomNodePacks(A), OmniScale(A) | 2 (drifted) | CustomNodePacks/nodes/magnific/api.py:742 (6L)<br>OmniScale/omniscale/api.py:632 (6L, +1/-1) |

## sync_vendored eligibility summary

Eligible (pure, no ComfyUI/server import, would land under the existing py-core group): colour, image/tensor conversion, frame parsing, audio decoder probe, identical mask utils.
py-core currently vendors only into MiniMaxSuite and NukeMaxNodes; adding Apache packs (WNE, LTX-Enhanced, OmniScale, WAPV2) as destinations is a new GROUPS entry - owner/ledger item, not done here.
Not eligible: API-client helpers (feature code), drifted resize/upscale variants (behaviour differs; merging would change outputs).
