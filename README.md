<p align="center">
  <img src="https://i.pinimg.com/736x/5d/52/19/5d5219ef27c1530bea027ff95d352e05.jpg" alt="MEC Logo" width="120" />
</p>

> ### 📖 Full node & parameter reference
> **[NODE_REFERENCE.md](NODE_REFERENCE.md)** documents **every node in this pack**:
> each input's type, default, valid range and what it actually does, plus every
> output. It is generated directly from the live `NODE_CLASS_MAPPINGS`, so the
> descriptions there are the *same strings* you see as tooltips in ComfyUI and
> cannot drift out of date. Start there when you want to know what a knob does;
> read on here for how the pieces fit together.


<h1 align="center">ComfyUI-CustomNodePacks</h1>

<p align="center">
  <strong>MaskEditControl (MEC) + FolderIncrementer + VFX Suite</strong><br/>
  Production-grade mask editing, SAM1/2/3 segmentation, alpha matting, inpainting, diagnostics,<br/>
  temporal mask interpolation, luminance keying, color science, EXR I/O, render-pass<br/>
  compositing, plate tools, VAE merging &amp; analysis, and auto-versioned file output for ComfyUI.
</p>

<p align="center">
  <a href="#installation">Installation</a> •
  <a href="#nodes">Node Reference</a> •
  <a href="#workflows">Workflows</a> •
  <a href="#troubleshooting">Troubleshooting</a> •
  <a href="#acknowledgements">Acknowledgements</a> •
  <a href="#license">License</a>
</p>

---

> ⚠️ **Non-Commercial Model Notice**: The **RMBG-2.0** model weights
> (`briaai/RMBG-2.0`) are subject to the **BRIA AI RMBG License**, which
> restricts commercial use. If you use Mask + Matting's `remove background` backend with
> `bg_model` = `rmbg_2.0` for commercial purposes you **must obtain a commercial
> licence from Bria AI** at <https://bria.ai>. Several other optional models are
> **non-commercial** too: RMBG-1.4 (the `dis` backend, Bria licence), MatAnyone /
> MatAnyone 2, ProPainter (S-Lab licence), DepthCrafter (research only, code and
> weights), the larger Depth Anything 3 models, and Facepoints' landmark weights
> (CC BY-NC 4.0). SAM 3 uses Meta's SAM licence. For commercial work use the
> Apache-2.0 / MIT paths (SAM 2.1, BiRefNet, ViTMatte, SeC, guided filter) and
> check each model card. See [NOTICE](NOTICE) for attribution and licences.

---

## Overview

- **2027-01-02 Element Composite keeps lamps (L9.700):** with `preserve_hdr` on, colour matching no longer darkens light that is brighter than anything around the edit. It gets the same gain as the brightest matched part, so it keeps its strength and colour. With the switch off (default) the result is bit for bit as before.
- **2027-01-02 Sequence patterns in the editors (L9.700):** the frame strip and mask editor now open `shot.####.exr`, `%04d` and `$F4` paths (they said "Nothing found" although the node loaded them), and they refresh when any frame of the sequence is rendered again, not only the one in the path.
- **2027-01-02 Model lists (L9.698):** the GGUF list in the diagnostics sidebar shows real file sizes (they were all 0), and a Civitai text search without a chosen sort is ranked by match instead of by downloads. Browsing without text, and any sort you pick, work as before.
- **2027-01-01 EXR in and out without losing anything (L9.700):** Load Video (C2C) and Load Images Path (C2C) can load an EXR as its data window (as before), as the display frame, or with overscan, at one fixed size for the clip (`exr_window`), and can divide colour by alpha (`exr_alpha`). Save Video (C2C) can write the source's windows back (`exr_window_out`), take premultiplied colour (`input_alpha`), number files from any frame (`start_frame`, the timecode stays) and copy a fixed list of camera and lens values (`keep_source_header`; no serial numbers, owner or GPS). Save Image (C2C) can write premultiplied EXR (`exr_alpha_out`). All defaults keep the old files. Tested with synthetic EXR files, not yet with Nuke. The MiniMax Suite and NukeMax need their shared-core update before they read the new window modes.
- **2027-01-01 Model Browser: disk size, and the wait time on detail pages (L9.699):** the folder list gives the full size of each disk beside the free space, and when Civitai limits requests a model or version page now says how many seconds to wait, as the search already did.
- **2027-01-01 Clean Plate Pro with a moving camera (L9.700):** the new fill mode `temporal_registered` matches the frames of a pan, turn or zoom and takes the background from frames that show it. The new output `unseen_mask` shows where no frame did. It works for one flat plane; when depth makes the frames slide apart, the node stops and names them. The old median can now leave the object out (`median_ignores_mask`). In tests on made-up clips the fill was off by about 0.003. On a laptop CPU a 4K frame with a large hole takes about 40 s.
- **2027-01-01 VFX Merge and Optical Lens Distort (L9.700):** Merge can keep values below 0 (`negative_values`) and blend display pictures in linear light (`merge_space`). The lens node has an exact inverse (`inverse_mode`; the old sign flip was up to 15 px off) and gives the warp as a 32-bit ST map for NukeMax or Nuke. The Nuke direction has not been tried in Nuke yet.
- **2027-01-01 Element Composite and ProPainter keep HDR light (L9.700):** the new switch `preserve_hdr` (off by default) keeps light above white, and pixels outside the mask stay the plate's, bit for bit. With the switch off, the report now says how many pixels lost light. Note: in Element Composite the default colour match still dims a lamp inside the mask; the report warns, and `color_match` affine or off avoids it. Tested on made-up pictures, not yet on a real plate.
- **2027-01-01 Model Browser and player: disk, broken files, waiting times (L9.699, L9.698):** a download that does not fit on the disk (with 1 GB to spare) stops before it starts. Local results name `.safetensors` files that are cut off or are not models, and show known duplicates and saved Civitai data, without hashing anything. The routes also give free space per folder, GPU memory, the waiting time after a rate limit, and how far a video preview is.
- **2027-01-01 Load Video player: sound, and data for a filmstrip and a waveform (L9.698):** the preview now carries the clip's sound, in time with the picture, so the mute button and the volume slider work (they had nothing to play before). Clips longer than 10 minutes keep a silent preview. Two new routes give the timeline a strip of small pictures and a sound waveform of the whole clip, cached on disk. On a 10 second 4K clip: strip of 40 pictures 1.4 s, waveform 0.5 s, sound adds about 2 s to the first preview.
- **2027-01-01 Model Browser: Civitai downloads fetch the right file, Hugging Face pages and file lists work (L9.699):** the Civitai download used the file number where the site expects the version number, so it met the login page or asked for another model; it now uses the version, picks the exact file you clicked, and keeps the real file name. Hugging Face page 2 and later no longer repeat page 1. Hugging Face results list model files only, with format, quant and ComfyUI folder, and a new detail route adds sizes, SHA-256, licence, access and the model card. A download no longer replaces a different model that has the same file name, and the same file is not fetched twice.
- **2027-01-01 Face Guide GNM: no cut line under a creature's nose (L9.692):** on a creature made from a picture, the actor's nose tip hid part of the lip under it on some frames and left a short straight line there. The nose and the skin right under it now stay one piece of the picture and move with the head. Lips and measured opening are unchanged. Files that are whole heads (the 67 that come with the pack) draw as before.
- **2027-01-01 Face Guide GNM comes with 67 creatures (experimental, L9.692):** the `creature` menu now has apes, cats, dogs, bears, hoofed animals, rodents, reptiles, fish, birds and monsters (orc, goblin, troll, demon, vampire, undead, alien, insectoid, werewolf, minotaur, dragon, gargoyle, skull, robot). Each is a whole head with skin, eyes, ears or horns and its own teeth and tongue, 0.2 to 0.6 MB, all computed: no pictures were used. Their lips carry the actor's opening exactly as a hand-made file does: shut is shut, error at the 29 lip columns up to 0.02 px, and up to 35 degrees of head turn no holes open in the skin and no eyeball shows through beside its lids (checked on two head shapes). To add one, copy an entry in `nodes/gnm_guide/creature_set.py` and run `creature_make.py`. Limits: seen from the front a long muzzle or beak looks short, the first opening of the creature list takes a few seconds, big eyes do not blink fully, and no video model render has been made with them yet. Your own files and every default work as before. The menu choices start with `c2c:`.
- **2027-01-01 Mask Ops: small and thin objects no longer vanish in the matte (L9.157):** with `pipeline = onyx` and a matter such as ViTMatte, a mask part narrower than the edge band had no sure foreground, so the matte removed most of it. Such parts now keep a thin core. DAVIS 2017 val, 30 clips, SAM 3.1 + ViTMatte seeded with the first-frame mask: J&F .878 to .892, no object worse by more than .002. On 25 VideoMatte hair clips the matte error is unchanged (SAD .310 to .308). Results change only for masks that hold such parts. Cost: about 13 ms per 4K frame.
- **2027-01-01 Image Adjust Pro: `colour_mode = oklab` (L9.422):** contrast, vibrance and saturation can now work in Oklab. The hue does not move, and strong colours ease up to the limit instead of clipping. Measured on 72 frames from six clips (contrast .3, vibrance .5, saturation .3, output limited to 0..1): hue shift 0.0 degrees on average (classic 3.9), newly clipped pixels 1.7 % (classic 36 %). It is slower: about 0.6 s per 4K frame on an RTX 4060 laptop, classic 0.12 s. `classic` stays the default and is unchanged.
- **2027-01-01 Mask Ops: a little faster on 4K clips, same pixels (L7.155):** the frames for the tracker and the temporal median are prepared without extra copies and sorting. Measured on 24 frames of 2880x2880: 38.9 s to 36.0 s per run (about 7 %), all outputs bit for bit the same, peak GPU memory 4 GB.
- **2027-01-01 Face Guide GNM: the mouth delay can change over the clip (L9.692):** new last input `mouth_delay_frames`, for example `60: 0, 80: 0.4`. On our one test clip MiniMax H3 had the lips on time in the first half and about 0.4 frame early in the second, which one number cannot correct. Empty = as before.
- **2027-01-01 Face Guide GNM: `creature_keys` fit any size of the clip (L9.692):** an entry `"width": 1536` says on which picture width the numbers were written; the node scales them to the clip. Keys without it work as before. When keys lie beside the mouth, the report now says how to fix it.
- **2027-01-01 Face Guide GNM: the creature's lower lip fills out on an "oo" (L9.692):** a creature file can say how far a rounded mouth pushes its lower lip out (`lips.full`: push, height of the lip, half width). The measured opening stays exactly the same. Files without the setting draw as before; a file with it needs this version. The "oo" itself is still found by mouth width, so a very narrow one may need a hand correction.
- **2027-01-01 Face Guide GNM can draw a creature mouth (experimental, L9.692):** new last inputs `creature`, `creature_strength`, `creature_draw`, `creature_teeth`, `creature_adjust`, `creature_keys` and `mouth_delay`. A creature file (your own, in the ComfyUI user folder `c2c/creatures`) is placed on the tracked face and its lips follow the lips measured on the clip; closed frames are fully closed. The outline ends under the lower lip, so a beard can come from your reference picture. `mouth_delay` holds only the mouth back by parts of a frame. Limits: the teeth are one fixed picture, very narrow "oo" mouths need hand keys, a pushed-out lower lip is not carried, and only small head turns were tested. With `creature` = human and `mouth_delay` = 0 the output is the same as before.
- **2027-01-01 Face Landmarks creature presets (L9.692):** With `creature_deform_landmarks` on, the 98-point set now moves with the creature, as the 68 and 620 points already did; eyes, pupils and inner lips stay exactly on the actor. This changes the drawn 98-point picture in saved graphs that use that switch. Masks and every other output are unchanged. The hints now say these presets are 2D mask areas, and the fang length hint is correct.
- **2026-12-31 Fluid Shot: occlusion-safe flow, no pixel shift, clean motion blur (L9.691):** new engine "best flow (occlusion-safe)" for the in-between frames, 47.4 dB against 34.6 dB for the default on a fast pan and 44.3 against 36.9 on an object over a moving background (synthetic test scenes). New encoder input `pad_to_multiple` keeps models that crop to blocks of 16 or 32 from shifting the picture; new decoder input `count_change` for models that return fewer or more frames; new restore mode "flow_motion_blur (clean)". Source frames come back bit-identical. The defaults are unchanged. **Bug fix that changes pixels:** RAFT received the wrong value range (flow error 1.99 px, now 0.07 px on a pan) and returned NaN when a side was 120 px or less. This affects the engines `raft_bidirectional` and `auto`, and Optical Flow: pans and rotations are better, but objects passing over a background are 1 to 2.4 dB lower with `raft_bidirectional`; use the new engine there.
- **2026-12-31 SAM 3 can remember pictures between runs, off by default (L9.576):** new setting "SAM 3: keep image results (MB)" in the Masks group. With a value above 0 (try 256), new clicks, words or thresholds on the same picture skip SAM's slowest step; the masks are identical. It helps slower graphics cards most: on a laptop GPU that step took about 3 % of its normal time on a repeat. On a 96 GB workstation card a repeat click was only 26-51 ms faster, and a new picture costs about 6 ms more. With the default 0 nothing changes.
- **2026-12-31 Face Guide GNM: the mouth is one piece (L9.680):** in wide or twisted expressions the dark inside of the mouth could come through the skin beside the lips and was drawn as part of the mouth (one frame in 141 on a real shot, two with `mouth_open_scale` 1.25). The `mouth` part is now always one piece. Other parts and all inputs are unchanged.
- **2026-12-31 Face Guide GNM keeps its panel on a cached run (L9.688):** after reloading a workflow whose result ComfyUI reuses, the panel now shows the lip curve again instead of "No run yet".
- **2026-12-31 Mask Tools `combine` works with one mask (L9.688):** when the second mask is not connected or its node is bypassed, the first mask now passes unchanged and the report says so. Before, the run stopped with an error.
- **2026-12-31 New node: Face Guide GNM (C2C) (L9.688):** draws only the part you choose (mouth, lips, lower face, whole head ...) of a tracked 3D head over your clip, as a driving video for `ref_video_0` of a MiniMax H3 reference node. Every other pixel stays the clip's, bit for bit; the lip opening is measured on every frame (face points and the lip borders in the picture) and the mesh is set to it, without smoothing. It needs two Google model files (87 MB, `allow_download`) and the package `ai-edge-litert`. Wire the wide clip, not a tight face crop; the report warns when the face is cut off. See [Face Guide GNM](#face-guide-gnm-c2c-l9688).
- **2026-12-30 Updates reach the browser (L9.687):** ComfyUI sends no cache rule for `.mjs` files, so after an update a browser could keep running old copies of this pack's editors and cards. The pack now tells the browser to re-check them on every load. Restart ComfyUI, then clear the browser cache once to drop copies stored earlier.
- **2026-12-30 Save Video keeps a Rec.709 label (L9.680):** with Load Video's colour off and Save Video on "auto (from Load)", a Rec.709 movie was written with an sRGB label. The pixels were right, but colour-managed players can show the two labels differently. The file now keeps its own Rec.709 label; for a PQ or HLG source the node report says what to set.
- **2026-12-30 Face Landmarks is simpler:** a setting shows only when it does something (the colour codes only with `appearance_scheme` = custom, size fields only with a custom size, smoothing fields only with smoothing on), 11 groups became 6, and `appearance_scheme` has two one-click looks, white overlay and cyan overlay. Names, order and defaults are unchanged, so saved workflows give the same output.
- **2026-12-30 Several names in one SAM 3 prompt work (L9.589):** "horse, person" searched only for the first name; every comma-separated name is now found in Mask by Name and in the SAM 3 text prompts of MaskOpsMEC (measured with SAM 3.1 on DAVIS: "dog, person" IoU 0.55 -> 0.97). A prompt with one name gives the same mask as before. Mask by Name has a new last input `min_presence` (0 = off) that ignores a name which is not in the picture.
- **2026-12-29 Clear message for a wrong stitch wire (L9.485):** Face Stitch Back Pro and VFX Element/Face Seamless Composite Pro now say which output to connect when `stitch_data` is empty or comes from the wrong node, instead of a JSON error.
- **2026-12-29 One click works without SAM weights (L7.89):** when no SAM model is installed, a single click on cloth, fur or skin texture now finds the object instead of a few pixels (173 DAVIS objects, one click each: mean IoU 0.19 -> 0.42; approximate; install SAM 3 for final work). Mask by Touch and Segment (C2C) also take clicks and boxes without SAM 3 now, clips included, and say so in their output; words still need SAM 3. Mask by Touch and Mask by Name also find a checkpoint in `models/sam3.1`.
- **2026-12-29 Fluid Shot Encoder: a matte stays in step with its plate (L9.682):** wire the plate encoder's `video_info` into the matte encoder's `video_info` (or `time_map` into the new last input `follow_time_map`) and both clips get the same in-betweens on the same frames, the matte warped with the plate's own motion. Different frame counts stop with a clear message.
- **2026-12-29 Video Comparer (L9.589):** `align_b` lines B up with A before comparing (shift, zoom + shift, affine), A and B are passed on as outputs, an Erase mix can be saved from the full-precision frames as PNG 8 / 16-bit, layered PSD or EXR (server side; the brush in the player follows), and saved Image Comparer workflows now change over on load.
- **2026-12-29 Film Grain (L9.589):** nine ready looks (`stock`), one seed per frame so a clip rendered in parts keeps the same grain (`seed_mode`, `frame_offset`), grain in stops for scene-linear EXR plates (`grain_space`), and `auto`: fit the grain to the picture or copy the grain of another picture (`grain_from`). Old workflows give exactly the same result.
- **2026-12-29 Mask Refiner quick clean (L9.589):** new `clean_preset` with seven one-click clean-ups (anti-speck, fill holes, smooth contours, tight edge, soft edge, clean all, video steady), the ten settings behind them, and a `mask_inverted` output. Off by default; old workflows give the same result.
- **2026-12-29 Mask by Touch and WebP fixes (L9.589):** Mask by Touch now masks every box in the list (it used only the first) and says what is wrong when the point or box text cannot be read (it gave an empty mask). Save Image writes WebP with the colour under transparent pixels kept.
- **2026-12-29 Lossless frames for video mask tracking (L7.155):** Mask + Matting and Unified Segmentation handed frames to SAM 2 / SeC as JPEG, which changed pixels by up to 16 of 255 steps. They are now stored without loss. Cost: about 0.12 s more per 1080p frame.
- **2026-12-28 Mask + Matting: faster edge steadying, better advice for hair (L7.155):** the step that steadies the matte between frames is about 2-3 times faster (16 frames at 1080p: 5.0 s to 1.7 s) with bit-identical results. `band_scale` now says what it does: 3-4 for hair, fur and soft focus lowered the edge error 12-16 % in our test. The node also tells the page which sockets the current settings need, for the coming "show only what is needed" view (L7.154).
- **2026-12-28 Pick the SAM model on the node (L7.66):** Mask + Matting, Mask Placement, Mask Tracker and SAM Mask Generator have a `sam_model_name` dropdown and load the model themselves, only when the chosen mode uses SAM. Nodes that pick the same file share one copy. A wired `sam_model` still wins, so saved workflows run as before; the SAM Model Loader is now listed under deprecated nodes.
- **2026-12-28 Box tools are modes of Mask Tools (L7.66):** BBox From Mask, To Mask, Pad and Crop are now `box: from mask`, `box: to mask`, `box: pad` and `box: crop` in **Mask Tools (C2C)**. The node also gives the box around its matte (box, x, y, width, height) in every mode. Results are identical and saved workflows switch over by themselves. No legacy nodes are left in the menu.
- **2026-12-28 Exact blur on small masks (L9.679):** Latent Mask Ops blurred masks up to about 160 px at reduced GPU precision for some clip lengths (up to 25 steps at 16 bit). It now always uses full 32-bit float.
- **2026-12-28 One node to combine masks (L7.66):** Mask Composite Advanced is now part of **Mask Combine (C2C)**, which gained plain subtract, hard xor, blend, invert first / others and threshold, for any number of masks. Results are identical; saved workflows and API prompts switch over by themselves.
- **2026-12-28 Mask Math and Mask Preview Overlay are now modes of Mask Tools (L7.66):** pick `math` or `preview overlay` in **Mask Tools (C2C)**; only the controls that mode uses are shown, and the results are identical. Saved workflows and API prompts with the two old nodes switch over by themselves, with their values and links. See [docs/MIGRATION.md](docs/MIGRATION.md).
- **2026-12-28 Every node and input is explained (L10.13):** the last 195 inputs without a tooltip and the 35 nodes without a description now have one, and [NODE_REFERENCE.md](NODE_REFERENCE.md) and the node list below cover all 143 nodes. No input, default or result changed.
- **2026-12-28 Body-part layers survive a full GPU (L9.547):** with a lot of free GPU memory the Sapiens2 part layers are kept there. If another program took that memory first, newer PyTorch stopped the node instead of using normal memory. It now falls back. Results are unchanged.
- **2026-12-28 Stop button reaches the last mask and matting loops (L9.525):** ViTMatte tiles, the guided filters, multi-scale fusion, the anchor-frame search, SAM 3 prompt and object groups, mask cuts, refine passes and the colour check now react to Stop between steps. Results are unchanged.
- **2026-12-28 Test clean-up fixes (L9.662):** Mask + Matting: `bidirectional_merge = crossfade` blends passes that agree by 0.5 again (at 0.7 the mask jumped), `sapiens_pipeline`, `sapiens_op` and `offload` are visible again. Video writer: joined Matroska files keep every frame and its timing, and `ffv1` is always 10-bit (it rounded to 8 bits before); 8-bit and 10-bit `ffv1` chunks are refused with a clear message instead of joining into a broken file.
- **2026-12-27 Load Image (C2C) takes a separate mask file (L9.653):** new optional `mask_file` at the end of the Advanced inputs. A 16-bit PNG / TIFF or an EXR keeps its fine steps, white = selected, and it goes through the same crop / rotate / pad as the image. Empty = the image's own alpha, as before.
- **2026-12-28 Pictures with an alpha channel (L7.28):** Mask Refine and Optical Flow stopped with a tensor size error on an RGBA picture. The colour now steers them, exactly as for the same RGB picture, and alpha is passed on. RGB results are unchanged.
- **2026-12-27 Edit Lock really locks during sampling, latent masks follow the clip (L9.660, P0):** the per-step lock of Edit Lock (C2C) never ran with any model, because it asked ComfyUI for a function that does not exist. With a VAE wired it now works: outside the mask the sampled latent ends equal to the plate's latent, in the model's own latent scale, and for video+audio models (MiniMax H3) on the video part only. **Workflows with a VAE wired into Edit Lock give different results from now on**; unwire the VAE for the old behaviour. A plate that does not fit the sampled latent (other size or length) leaves the lock off with a console warning. Latent Mask Ops (C2C) follows MiniMax H3's frame groups when the empty latent is longer than the mask (136 frames asked, 141 made), and with only a video VAE wired and the preset on auto it now groups frames in time (Wan: 17 frames -> 5 latent frames, was 17). UNIT TESTED on CPU with ComfyUI 0.46.3's own sampler loop and stub models; image quality with real weights NOT VERIFIED.
- **2026-12-27 Inpaint Crop/Stitch Pro resize filters restored, HDR kept (L9.658, L9.659, P1):** Inpaint Crop Pro and Inpaint Stitch Pro use the resize filters they shipped with before 2026-12-17 again: on SDR, nearest, bilinear, bicubic and area are bit-identical to those older results, while lanczos, box and hamming use the old filters without the old 8-bit rounding and clipping (lanczos can overshoot 0-1 at hard edges). Results made since 2026-12-17 with these nodes change back. In Mask + Matting, a later keyframe that only holds a paint touch-up paints that frame again instead of re-prompting the tracker. The `context` blend and `smart` colour match of Inpaint Stitch Pro keep an HDR plate instead of clipping it to 0-1 (SDR bit-identical), and the Model Manager cache is released by the memory guard. Correction to L9.654: chunked float lanczos differs from the whole-batch result by at most 7.2e-6 in our tests, not 5.1e-6. Inputs, outputs and defaults are unchanged. UNIT TESTED on CPU; not run on a GPU.
- **2026-12-27 Mask, resize, save and VFX maths fixes (L9.657, P1):** Mask Finish `Original` now leaves masks alone whatever values are left over, and expand/erode is much faster (radius 64 on one 1080p frame on CPU: 113 s -> 5 s, bit-identical). These results change because they were wrong: float resizes smeared the pixels at the image border (only border pixels change), Merge Pro `under` used the wrong alpha and `screen` clipped HDR, and the ACES tone map turned negative light toward white. Save Image (C2C) keeps the workflow in 16-bit PNG and reports a failed EXR, PNG or TIFF write; Image Resize (C2C) `cover` accepts single and other-size masks; Save Video (C2C) accepts transposed stereo audio when FFmpeg is not used and needs less memory for RGBA. Load Video (C2C) uses the larger of the model preset and VAE size multiples, so MiniMax H3 stays on 32 px. Blurs no longer fail on small crops, Keep Detail runs long clips in chunks (bit-identical), and large defocus kernels use a faster FFT on the CPU (within float error). The Precision Guard no longer warns about HDR clamping for 16-bit EXR and also covers KJNodes Image Resize v2 and the MVEx subject crop nodes. Inputs and defaults are unchanged. UNIT TESTED on CPU; not measured on a GPU.
- **2026-12-26 Latent Mask Ops, LaMa Inpaint and Edit Lock fixes (L9.656, P0):** Latent Mask Ops (C2C) dilates and erodes much faster (radius 64 on one 1080p frame on CPU: 112 s -> 2.5 s) and sends frames to the GPU in chunks, both bit-identical. These results change because they were wrong: `erode_then_coverage` with a negative `expand_px` eroded twice, and MiniMax H3 latents of clip lengths off the 17-frame grid now follow the frame groups the H3 VAE really encodes. A new last toggle `h3_token_grid` (off by default, so the output shape stays as before) builds the mask on H3's own height/16 x width/16 grid with one value per 2x2 token. LaMa Inpaint no longer crashes on soft masks below 0.5 (the image passes through) and its model can be released when ComfyUI needs memory. Edit Lock puts per-frame masks on the time axis of 5D video latents. UNIT TESTED on CPU; VRAM use not measured on a GPU.
- **2026-12-26 HDR kept in Mask Ops, inpaint crop/stitch and Anatomy Align Guide (L9.655, P0):** Mask Ops (MEC) preview, foreground, despilled, clean foreground and clean plate no longer clip HDR plates to 0-1; only the AI models get a clamped copy. Inpaint crop and stitch keep the HDR range (no seam at the crop edge), and GPU mode works frame by frame and returns CPU outputs. The Anatomy Align Guide warps the float reference instead of an 8-bit copy, so its guide and aligned reference change slightly on normal images (at most about 0.012 in our tests); all other SDR outputs tested are bit-identical. RVM, BackgroundMattingV2 and Mask Temporal upload one frame at a time, and the CoTracker3, LocateAnything and Sapiens2 model caches can now be released when ComfyUI needs memory. Inputs and defaults are unchanged. UNIT TESTED on CPU; VRAM use not measured on a GPU.
- **2026-12-26 Stream save and Precision Guard fixes (L9.654, P0):** stopping a streamed decode no longer hangs for 60 s; Save Video (C2C) accepts joint audio/video latents (MiniMax H3) and saves the video part; the Precision Guard rejects a repair that adds NaN/Infinity, writes valid JSON, and checks the side-effect mark every time. Float lanczos on a batch too large for free memory now runs in chunks instead of dropping to 8 bits; chunked results differ from the whole-batch result only by float rounding (at most 5.1e-6), and batches that fit are bit-identical to before. Inputs and defaults are unchanged. UNIT TESTED on CPU.
- **2026-12-25 VRAM released after Anatomy Align Guide (L9.648):** VFXAnatomyAlignGuideC2C parks its face detector on the CPU after use, so it no longer keeps about 429 MB of VRAM (measured 429 MB -> 32 MB on an RTX PRO 6000). Outputs are bit-identical; inputs and defaults are unchanged. HARDWARE VERIFIED.
- **2026-12-25 Unwired outputs skipped (L9.649):** 20 multi-output nodes (ControlAOV, MaskPlacement, MaskRefine, FaceCropPro and others) now return tiny placeholders for outputs nothing is connected to. Connected outputs are bit-identical, inputs are unchanged, and wiring a new output re-runs the node. If the wiring is unknown (API run, Vault), every output is computed. UNIT TESTED.
- **2026-12-24 Latent mask matches the shown mask (L9.652):** Latent Mask Ops (C2C) has a new last toggle that builds the LATENT-grid mask from the final feathered, edge-remapped mask (after protect) so it matches the pixel mask you see. Off by default, so saved workflows are bit-identical. UNIT TESTED.
- **2026-12-24 Digit-named movies load as video (L9.651, P0):** Load Video (C2C) treats a movie whose name ends in digits (for example `SC_78_xxx_crp_3164.mov`) as one video in every source mode instead of grouping it into an image sequence that OpenImageIO cannot read; real EXR/PNG/DPX/TIFF sequences still group. Uploading one such movie no longer turns it into a pattern. Inputs and defaults are unchanged. UNIT TESTED.
- **2026-12-24 Faster exact mask dilate (L9.647, P0):** VFX Element Replace Prep (C2C) and four matte/inpaint helpers now grow masks with two 1-D max passes instead of one large square 2-D pass. Output is bit-identical to before (checked on radii 0-100, odd/even sizes, soft masks); on CPU at 8x512x512, target 1280, the node runs in about 19 s instead of more than 590 s. Inputs and defaults are unchanged.
- **2026-12-23 Mask Matting RAM fix (L9.646, P0):** Mask Ops (MEC) now builds only the outputs you wire. An unwired heavy output (preview, foreground, despilled, luma, object alphas, heatmap, comp masks, trimap) costs about 0 bytes, and the double rebuild of derived outputs is gone. Wired outputs are bit-identical to before, and wiring a new output re-runs the node. Measured on CPU, 8 frames at 1280x720 with only mask wired: peak RAM 493 MiB, against 1250 MiB before. Live 4K shot: NOT VERIFIED yet.
- **2026-12-23 Mask Matting auto clean plate (L9.577, opt-in `auto_clean_plate`, default off):** builds a clean background plate from the clip itself, aligns jittery frames sub-pixel (about 0.08 px or better on synthetic tests), refuses real scene cuts at the right frame and ignores flashes and gain ramps. A plate batch that is neither 1 frame nor the clip length now raises an error. Tested on synthetic CPU clips only; image quality on real footage is NOT VERIFIED.
- **2026-12-23 Precision Guard repairs every node type (L9.643, guard repair mode only):** any node, from any pack, that snaps a deep (16-bit / HDR) image to 8 bits is now repaired too, not only the listed node types. Each repair is checked against the plain result and kept only when it really gains precision; output, save, preview, API/paid, seeded, list, slow (> 1 s) and side-effect nodes are never re-run. Setting `c2c.precision.universal` (default on, acts only in repair mode); guard off stays bit-identical. UNIT TESTED; not yet checked on a live server.
- **2026-12-23 New node: Latent Stats Normalizer (C2C) (L9.422 Q2, EXPERIMENTAL):** clamps per-channel latent mean/std drift before the VAE decode, for any model (4/16/24/... channels, image or video latents, H3 audio+video latents). The reference is the first frames or a reference latent; inside the tolerance band nothing moves; strength 0 passes the latent through untouched. For an fp32 decode use the existing VAE Decode (C2C) `force_fp32`. Synthetic CPU A/B only: drift 1.6-1.8 -> 0.1 reference-std units; no image-quality claim until a real-model A/B.
- **2026-12-23 Color Match (C2C) `mkl` fixed on dark plates (L9.644):** on dark, low-contrast footage the MKL method could push colours to green/magenta, even when the target and the reference were the same image. A numerical floor in the matrix square root was too large; matching a plate to itself now returns it unchanged (error below 1e-8). Other methods are unchanged. UNIT TESTED; found live by Neon.
- **2026-12-23 Precision Guard works beside packs that re-wrap the executor (L9.642):** another pack (seen live: ComfyUI-Apt_Preset's execution timer) re-wraps core `execution.execute` with a renamed first parameter; the guard used to skip its per-node hook and switched float lanczos off. That one position is no longer name-checked; every other check is unchanged. UNIT TESTED (must-fail case included); not yet re-checked on a live server.
- **2026-12-22 Precision Guard: float lanczos on by default, repair cost counts detection (L9.635, L9.638):** the 32-bit float lanczos resize is now on by default, so a lanczos resize keeps values above 1.0 and finer than 8 bits (measured on core's real ImageScale: 5812 levels and a maximum of 1.601 against 205 levels and 1.0 before). Existing workflows that use a lanczos resize give slightly different pixels. A user who turned the setting off stays off, and C2C_PRECISION_LANCZOS=0 or C2C_PRECISION=0 turns it off. In `repair` mode the learned repair cost now also counts the detection time, so the "max cost" limit compares against the node's real time with repair on against off: with slow detection on CPU the learned cost was within 10 % of the measured ratio (before: up to 2.3 times too low), and on the GPU machine at 1080p Image Blend learned 15-19x where the real ratio was 13-15x (before: 5.5-8.6x). Sharpen Image still reads up to 20 % low on the GPU. The precision record gains one optional field, `cost_detect_ms`. Node ids, inputs and outputs are unchanged.
- **2026-12-22 Stop button now reaches 37 more heavy loops (L9.525 CNP batch 2):** 37 more per-frame, per-chunk or per-item loops in 19 node files (video comparer IO, foot anchor, Segment (C2C), VAE bench, mask z-order, Mask Placement, ProPainter, body resize, mask failure explainer, LoRA A/B, tiling, facepoints detect, VFX element replace, layer effects, FluidShot audio and others) now check for Stop at the start of each pass, so a stopped run ends within one frame or item instead of finishing the loop. 90 loops were left alone on purpose, each with a written reason (bounded pyramid levels, encoder flush, fixed small tuples, cleanup that must not stop half way, server routes). Also: stopping while a preview video is being written now deletes the half-written .mp4/.webm instead of leaving it behind, and the audio reader closes its file on Stop. Outputs are unchanged: 20 of 20 CPU cases are identical to before, and each changed file is code-identical to before once the checks are removed; node count is unchanged (142 in the checked set). Loops that need model weights were checked by code comparison only.
- **2026-12-22 Mask Placement: SAM re-prompt on drift (L9.637, experimental) + drift readings for the editor:** two new optional settings after the old ones: `drift_sam_reprompt` (off by default) and `drift_sam_keyframe_near` (5). With `drift_monitor` set to `report + re-anchor` and `track_mode` `object_track`, a frame where the track drifts past the threshold or is lost first asks SAM 3 (an already-installed or already-loaded model only; nothing is downloaded) for the object near the placement, and accepts the answer only if it matches the anchor's appearance (correlation 0.6, not yet tuned); otherwise the keyframe re-match runs as before. Each attempt and each rejected answer is listed with a plain reason under `info.drift.sam_reprompt`. While the object stays lost, SAM is asked again on every frame (about 1.2 s per frame on a GPU). Honest result: on synthetic clips with a stub SAM the placement error at the re-anchored frame fell from 18.2 px to 0.7 px; in real SAM 3.1 runs on gpu96 it gave the same placement as the existing keyframe re-anchor, so no real-footage benefit is shown yet. When the drift monitor is on, the node also sends its drift readings to the editor (`ui.mp_drift`) so the drift timeline fills in. With the defaults every output, the `info` text and the preview are byte-identical to before; node id, inputs, outputs and their order are unchanged.
- **2026-12-22 Precision Guard: honest repair cost limit (L9.634):** in `repair` mode the "max cost" limit was checked against a fixed estimate (about 4.1x to 4.2x of the node's own time for the affine-range repair), but on a CUDA GPU the real cost measured 5.3x to 9.3x, so repairs slower than your limit still ran. The limit is now checked against the larger of two numbers: a per-device estimate (on CUDA taken from the 4K measurements: Sharpen Image 2.4, Image Blend 5.0 per extra run; the CPU numbers are unchanged) and the cost measured on earlier repairs of the same node type, recipe and device type. The measured costs are kept in memory only (at most 256 entries, never written to disk, cleared on restart). The first repair of a node type on a device still decides on the estimate alone and can take longer than the limit; its record then says so (`cost_note`), and the next one is refused with reason `cost` (on a GPU the first measurement is a warm-up, so from the third repair on). The record gains optional fields `cost_x_gate`, `cost_basis`, `device`, `cost_x_measured` and `cost_note`; `cost_x` keeps its meaning. With mode `off` or `detect` nothing changes, and on the CPU the first repair gives identical outputs and decisions to before (7 compared cases). The 1080p GPU multipliers in [docs/precision-guard.md](docs/precision-guard.md) are marked as noisy. Checked on CPU and on a CUDA GPU (gpu96, synthetic HDR inputs; Image Blend 1080p at max 8: two repairs, then refused).
- **2026-12-22 C2C Farm: per-job SLA, telemetry file and failure webhook (L9.450 #16):** C2C Submit gets three new optional settings after the old ones: `sla_minutes` (0 = off; a job this node spooled that is still not finished that many minutes after submission is cancelled on the farm and reported as an SLA breach, also with `wait_for_completion` off; a reused job is never cancelled from here), `telemetry_jsonl` (a `.jsonl` file name inside `output/c2c_farm_telemetry/`; one JSON line per finished job with status, error, durations, SLA result, sampled backend VRAM peak and client-observed per-node times) and `failure_webhook_id` (an outbound webhook from the C2C webhook settings; a failed job or an SLA breach is POSTed there as event `farm_job_failed`, signed when the endpoint has a secret). A new last output `telemetry_json` carries the record when the node waited. C2C Job History gets `telemetry_jsonl` (summary: jobs per status, SLA breaches, duration p50 / p95 / max, VRAM peak, slowest node types) and `export_jsonl` (audit-log rows as JSON lines), with a new last output `telemetry_report`. The record never holds the workflow, URLs, hosts or secrets; paths outside the telemetry folder, other extensions and unknown webhook ids are refused before anything is spooled. With the new settings empty (the default), every old output, the inputs and the cache key are identical to before and no network call is made; the new outputs are empty. Checked on CPU with fake backends and a local 127.0.0.1 webhook receiver only, not on a real farm.
- **2026-12-22 Mask Placement: drift monitor and re-anchor for object_track (L9.450 #13, experimental):** Mask Placement gets three new optional settings after the old ones: `drift_monitor` (`off` default, `report`, `report + re-anchor`), `drift_threshold_px` (2.0) and `reanchor_keyframes_json` (a list of `{"frame": f, "corners": [[x, y], x4]}` in frame pixels, TL, TR, BR, BL). They act with `track_mode` `object_track` only. `report` adds a `drift` block to `info`: the per-frame median forward-backward error, its sum since the last lock, and the error against each keyframe. `report + re-anchor` also locks the placement to each keyframe you give, and when the summed error reaches the threshold or the track is lost, it re-matches the nearest keyframe (or the anchor frame) into that frame; frames where that fails are listed in `reanchor_failed_frames`. No model is loaded and SAM is not re-prompted. On a synthetic rotating, zooming plate with frames 10-13 blanked, the old tracker kept the stale placement (centre error 7.9 px at frame 14, 24.2 px at frame 25); with re-anchor it re-matched at frame 14 and stayed at about 0.56 px. Malformed keyframe JSON or a negative threshold stops with a plain message. With `drift_monitor` off (the default) every output, the `info` text and the preview are byte-identical to before; node id, inputs, outputs and their order are unchanged. Checked on CPU with synthetic clips only.
- **2026-12-22 Stop button now reaches 69 more heavy loops (L9.525 CNP batch 1):** ComfyUI's Stop only takes effect where a node checks for it, and 69 per-frame, per-chunk or per-item loops in 43 node files had no check, so a long run kept going after Stop until the node finished. Each of these loops now checks Stop at the start of every pass, for example in Segment (C2C), Spline Mask Tracker, Face Crop Pro, VFX Element Replace Pro, the Video Stabilizer, DepthCrafter / NormalCrafter, the ProPainter and inpaint nodes, the Image and Video Mask Editors, Video Comparer previews and Vector Roto. Measured on CPU with ComfyUI's real interrupt flag: every probed loop (34 cases, plus 19 more in an independent check) stopped at its first pass, against 0 on the previous version; a video being written or read is closed on Stop, so the file is not left locked. A check costs about 0.34 µs when Stop is not pressed. With Stop not pressed, the outputs are identical to before in all 34 compared cases and in the 19 cases of the independent check. Node ids, inputs, outputs and defaults are unchanged. Loops not yet covered (mask matting, video I/O, Precision Guard and others) follow in a later batch.
- **2026-12-22 Mask finish for every node with a MASK slot (L9.632):** the mask finish options Neon added to the node menu now work: on any node with a MASK input or output you can pick `soft` (separable Gaussian blur), `hard_binary` (threshold), `core_hard_edge_soft` (hard core, soft edge) or `none`, with grow/shrink, invert and whether to apply it to the node's inputs, outputs or both. The finish runs in float32 on the mask's own device and returns the original shape and float type. An input finish works on a copy, so the node that made the mask keeps its cached result unchanged. Changing a setting re-runs only that node and the nodes after it. It works inside subgraphs and on core V3 nodes (checked on Grow Mask and Invert Mask). With no setting on a node, the outputs and cache keys are byte-identical to before, with or without the Precision Guard and in either install order. A broken setting gives one warning and passes the mask through. Turn it off with `C2C_MASK_FINISH_DISABLE=1`. The front end reads `/c2c/mask_finish/config`. Checked on CPU with core 0.46.3 and on gpu96 with core 0.47.0, synthetic masks only. Threshold, expand and feather values typed as text (for example "0.5") are read the same way as the badge reads them, so what the badge shows is what runs.
- **2026-12-22 Precision Guard: no console error on a new workflow (L9.633):** a fresh workflow that asks for its last precision record before its first run now gets an empty answer instead of a "not found" error, so the browser console stays clean. Looking up a specific run that does not exist still reports "not found".
- **2026-12-22 Precision Guard on CUDA: device fix and GPU measurements (L9.605 S8):** a repaired result now goes back to the device of the plain result. Before, a node that took a CUDA image and returned a CPU image was reported as `quantised` and kept its plain result; now it is repaired like a CPU input (measured 6.74 -> 8.14 effective bits, envelope ok). Measured on an RTX PRO 6000 Blackwell with core 0.47.0: detect costs about 0.16 ms per call (4K fp32 and 1080p fp16); repair (Sharpen, Blend) costs 5.3x to 7.1x the plain run at 4K and 1080p; float Lanczos on CUDA takes 0.01x the core time. When free VRAM is too low the repair is skipped with a `vram` reason (a CPU input gives `ram`) and the plain result is kept, with no out-of-memory error. In three end-to-end workflows with the guard off and on, effective bits went 5.17 -> 15.02, 5.53 -> 10.26 (max error 50.39 -> 1.73 LSB8) and -1.92 -> 16.95, with the same peak VRAM. Repair and float Lanczos stay experimental and opt-in; with the guard off (the default) nothing changes. Not measured: LayerStyle and KJNodes nodes on GPU, subgraphs, other GPUs. Details and switches: `docs/precision-guard.md`.
- **2026-12-22 Magnific requests no longer carry hidden controls (L9.415 item 8):** Magnific Upscale Image now sends only the slider family that matches `precision`: creativity, HDR, resemblance and fractality (plus the engine) in `creative`, and sharpness, grain and ultra detail in `precision`. Before, both families were sent and the server ignored the one that did not match. Magnific Skin Enhancer sends `skin_detail` only for the `faithful` version and `optimized_for` only for `flexible`, and the cost estimate does the same. The Generate Music `seed` is still never sent, because the music API takes no seed. It only forces a new run. Inputs, outputs, defaults and ids are unchanged, so saved workflows load as before. This was checked by capturing the request with a stub client, without sending any real (paid) request.
- **2026-12-22 MaskOps BackgroundMattingV2 matter runs at any frame size (L9.625, by Neon):** frames whose width or height is not a multiple of 4 (1080x1918, 720x1279) and small frames (64x96, 128x128) no longer stop with a raw TorchScript error: the frame and plate are padded to a multiple of 4 and cropped back exactly, and refinement is kept inside the frame for that call. Below HD the model's backbone runs at a larger scale (1.0 up to a 512 px shorter side, 0.5 up to 1024 px; HD and 4K keep the model default), restored after each call. A plate of another size is resized to the frame; a wrong plate or mask frame count, NaN/Inf values or a wrong channel count get a short message naming the input. Without a plate, the plate synthesised from the coarse mask no longer holds the subject (it gave an empty alpha at every size before); the eroded mask core is kept as subject and the model only refines the edge band, which adds little over the coarse mask, as the tooltip now says. Frames with a shorter side under 80 px get a warning in `info`. Inputs, outputs, defaults and ids are unchanged. Checked on CPU with the upstream mobilenetv2 TorchScript weights and synthetic scenes only.
- **2026-12-22 Save Video (C2C) DPX 10-bit and 12-bit keep their levels (L9.629, by Neon):** DPX image sequences at 10 or 12 bits were written far too dark: white came back as 0.0147 (10-bit) or 0.0623 (12-bit) with only 16 or 256 levels, because the frame was scaled to the bit depth before OpenImageIO, which packs a full-range 16-bit buffer to the DPX bit depth itself. Now the full 0..65535 range is passed, so 0, 0.25, 0.5, 0.75 and 1.0 read back within one code value at 10, 12 and 16 bits (checked on CPU with OpenImageIO). 16-bit DPX and every other format are unchanged; node inputs, outputs, defaults and ids are unchanged. DPX files written at 10 or 12 bits before this fix stay dark and need to be saved again.
- **2026-12-22 Fluid Shot Encoder/Decoder: production speed ramps (L9.631):** the encoder gets new optional settings after the old ones: `mode` (`auto_flow` default = today's motion-based retime, `uniform` with `slow_factor`, `manual_curve` from `ramp_curve_json`, `external_curve` from a pasted Nuke TimeWarp/OFlow curve or a Resolve/AE CSV or JSON map in `external_curve_text`), `interp_engine` (Farneback default; DIS, RAFT, RIFE if its weights are already in models/frame_interpolation, or duplicate for analysis only; a missing engine falls back with a note instead of failing), `frame_grid` (none, MiniMax H3, Wan, LTX: the output is padded by holding the last frame to a legal frame count), `max_out_factor`, and `mask`, `roi_mask`, `audio`, `video_info` inputs that are retimed with the frames. New outputs after `normalized_images` and `time_map`: `normalized_mask`, `normalized_audio`, `video_info`, `motion_report_json`. The decoder's `time_map` is now optional (same name and slot) and a `time_map_json` text or a .json file inside ComfyUI's input, output or temp folder can stand in for it; new `restore_mode` (`exact_pick` default, `shutter_blend`, `flow_motion_blur` with `shutter_angle`, 180 default) and new `mask`, `video_info`, `time_map_json` outputs. Every source frame comes back bit-exact with `exact_pick`, grid padding included; HDR values above 1 or below 0 are kept, never clamped. At the default settings every output of saved workflows is byte-identical to before (checked on 341 results over 7 test clips). Measured on CPU with small synthetic clips only. When an engine falls back, the note in `motion_report_json` is one short line with file names only, so a shared report does not include your folder paths.
- **2026-12-22 Save Video (C2C) previews keep transparency (L9.404):** when Save Video writes a format with alpha (for example ProRes 4444 with channels RGBA or auto, and the frames really have alpha), its preview and A/B source previews are now VP9 WebM files with alpha (yuva420p) instead of opaque H.264 MP4, so the node's player shows the checkerboard through transparent areas; this also covers `preview first`. The response carries `alpha: true` and `.webm` file names. The written file is unchanged. RGB saves give exactly the same preview files and fields as before. If the alpha encoder (libvpx-vp9) is missing, the preview falls back to today's MP4 and the node shows one warning. Measured on a CPU test clip: alpha in the preview within 0.5 codes (median) of the source.
- **2026-12-22 Precision Guard repairs LayerStyle colour nodes on deep SDR inputs (L9.605 S7, experimental):** with the Precision Guard in `repair` mode, the LayerStyle nodes LayerColor: Gamma, Levels, Exposure, RGB, Brightness & Contrast and Brightness Contrast V2 (brightness only: `contrast` 1 and `saturation` 1) and ColorTemperature can now be repaired by a new "curve" recipe: the guard runs the node twice more on a test pattern, reads its per-channel 8-bit curve and applies it to the full-precision input. Measured on CPU (lowest result over a 16-bit ramp, a 16-bit natural-looking image and 1080p), effective bits plain -> repaired: Gamma 6.64 -> 8.05, Levels 5.92 -> 7.42 (one channel; 8.18 RGB), Exposure 7.05 -> 8.41, RGB 7.01 -> 11.0, Brightness & Contrast / V2 6.08 -> 7.67, ColorTemperature 6.26 -> 7.57; the envelope check against the plain run had 0 outliers. Cost: 4.2x to 5.6x the plain run the first time (3 calls); the curve is remembered per node type, settings and size, so later runs measured 1.45x to 1.95x at 1080p. A node whose two test runs differ by more than 1 LSB (channel mixing; contrast, saturation, HSV / LAB / YUV measured 2 to 57 LSB) keeps its plain result and the recipe is switched off for that node type; curves steeper than 2 LSB per level are refused; HDR inputs are not repaired by this recipe. LayerStyle is only called, never copied. With the guard off (the default) nothing changes.
- **2026-12-22 MaskOps reuses its first pass when only later settings change (L9.587 S6):** a plain MaskOpsMEC run now keeps its segmentation (pass 1) and reuses it when you change only matting, refine or finishing settings (for example trimap, despill, edge radius, light wrap). Every output on a reuse is identical to a full run, and the live progress shows `cache_hit`. Measured on CPU: 360p x 6 frames 7.07 s -> 0.89 s; 1080p x 81 frames 48.4 s -> 40.2 s (cascade) and 41.8 s -> 37.0 s (ONYX model-free), where the matting pass is most of the time. It holds at most 2 entries and 1 GB (`C2C_MASKOPS_CACHE_MB`, `0` = off), and stores nothing while free RAM would drop below 2 GB or 10 %. Not measured with real SAM weights. Inputs, outputs and defaults are unchanged.
- **2026-12-22 Load Video (C2C) preview sized to the node (L9.415 item 3):** the preview route `GET /c2c/video/preview` takes an optional `preview_w` (long side in pixels, clamped to 256-1920), so a wide node can get a sharper preview and a narrow one a lighter file. Without it the preview is 640 px on the long side as before and the same cached file is used. Each size is cached separately. The front end that sends `preview_w` is Neon's cc91e44.
- **2026-12-22 Precision Guard float Lanczos: faster resize (L9.605 S5):** when the Precision Guard is on, its float Lanczos resize (used to keep more than 8 bits through resizes) now runs at or below core speed for RGB, masks and medium to large RGBA / LA images. Measured warm on CPU against core `comfy.utils.lanczos`: RGBA 448 to 768 px downscales 0.58-0.98x core time (1.4-2.0x before), RGBA 2048 -> 1024 0.68-0.73x, RGB 512 -> 256 0.52x. Exception: very small or 7 px thin RGBA / LA items (8x8 to 64x64, 7x1000 / 1000x7) still take 1.2-2.3x core, 0.25-0.7 ms, because of the fixed cost of the alpha handling. Infinite colour or alpha values no longer turn into NaN, and an SDR image with NaN pixels is clamped to 0..1 again (the NaN stays). With the guard off (the default) the output is bit-identical to core.
- **2026-12-22 Video: HDR clip warning on integer saves and opt-in float decode (L9.605 S6):** when the Precision Guard is on (mode detect or repair, I/O advisor on), Save Video (C2C) now logs an `io_hdr_clamp` warning and adds it to the node's warnings if the data that reaches an integer format (anything but EXR or 32-bit float) is HDR: above 1.5 or below -0.5, judged on the range after the output transform and on where the input came from. It is the same rule the Precision Guard advisor uses. The written file is unchanged: values outside 0..1 are still clipped, so save an EXR sequence (float) to keep them. With the guard off (the default), the save result is the same as before. Load Video (C2C) can read planar float streams (for example EXR inside MOV or MKV, also gray and big-endian float formats) without clamping at 1.0, but only when the environment variable `C2C_VIDEO_FLOAT_DECODE=1` is set; by default decoding is unchanged. On a test clip the opt-in path kept the range -0.25..4.0 exactly. Half-float formats are covered by unit tests only, not by a real stream.
- **2026-12-22 MaskOps live progress details and track health drift / bleed (L9.587 S7):** while MaskOps runs, its live progress messages now also carry the pass number, the planned number of passes, the model name, the device, GPU memory in use, frames per second, the remaining time and whether a cached result was used. The track health record (`GET /c2c/maskops/track_health`) now also lists, per frame, the matte area as a share of the subject's bounding box and, when Protect ran, the share of the target matte that overlapped the protected area before it was subtracted, with a preview image of the worst frame. These fields also appear in the info output's track health on runs that use anchors. They are diagnostics only: the mask and alpha outputs are unchanged.

- **2026-12-21 Precision Guard repair (L9.605 part 4, experimental, off by default):** a third mode, `repair`, re-runs a few listed nodes (core Sharpen Image and Image Blend for HDR inputs, Constrain Image for Video, KJ Batch Uncrop) on transformed copies of their input to keep more than 8 bits, or HDR values above 1, where the node itself would drop them. Every repair is checked against the plain result and is thrown away if it differs too much. The bits shown are a statistic over test images, not a guarantee. Defaults are unchanged (`off`); details and measurements: [docs/precision-guard.md](docs/precision-guard.md).

- **2026-12-21 Precision Guard (L9.605) subgraph fix:** a warning from a node inside a subgraph now shows on the subgraph node itself, and turning the check off on a subgraph node also turns it off for the nodes inside it.

- **2026-12-21 Precision Guard I/O advisor (L9.605, off by default):** when the guard is on, it now also checks loaders and savers. It warns when a loader reads a 10/16-bit or HDR file as 8-bit, when a save format keeps only 8 bits or clips HDR, and when a 10-bit format is fed 8-bit data. It offers a one-click fix where a safe one exists. **MaskOps (L9.611):** running the same MaskOps settings twice now gives the same matte; before, the classic tracker drew from a shared random generator and the second run could differ.

- **2026-12-21 Same input, same mask (L9.612, L9.613):** Background Remover, SAM Mask Generator, SAM Multi-Mask Picker, the SAM + ViTMatte and SeC + MatAnyone pipelines, the Image Mask Editor's smart click and Face Landmarks now give the same result every time for the same input, even without a model. Before, the model-free cut-out could change between runs. **Face Inspector preview (L9.603):** it now works on a freshly started ComfyUI before the first queue; before, it failed with a server error.

- **2026-12-21 Foot Anchor / pose built-in SAM 3 path (L9.614):** the built-in SAM 3 person seed called Core SAM 3 with the wrong arguments, so it always fell back to YOLO without saying so. The calls now match Core SAM 3; any fallback is logged with its reason, and Stop is no longer swallowed. Unchanged when SAM 3 weights are absent (same output hash).

- **2026-12-21 Mask by Name threshold (L9.616):** the `threshold` widget now really sets SAM 3's detection cut. Before, anything below 0.5 did nothing because a fixed 0.5 cut ran first. **Saved workflows at the default 0.35 will now also find weaker matches (score 0.35-0.5)** - owner decision, no migration. Other SAM 3 nodes are unchanged.

- **2026-12-21 Safety and correctness fixes (L9.607):** the Completion FX clip routes accept only plain clip file names inside the clip folder, refuse remote upload/delete, cap upload size, check the file is a video and never overwrite an existing clip; the clip folder is shown as `user/c2c_completion_clips`. Mask by Touch preview clamps expand/feather to the widget ranges and runs one preview at a time; its folder listings no longer block the server. Face Landmarks: the cache key covers every frame and the face mask (old cache entries are ignored once), float64 results stay float64, a broken cache folder counts as a miss, and points drawn are counted even when the overlay is not wired. VFX Clean Plate / Beauty / Despill can be cancelled mid-run and fall back to Python for inputs the native kernel cannot take; the edge-extend fringe no longer turns black. Mask temporal smooth no longer crashes on odd frame sizes. Mask Combine single-mask `screen` matches the old output again. No inputs or outputs changed.

- **2026-12-21 SAM 3 input range (L9.615):** Mask by Name, Mask by Touch and the touch preview gave SAM 3 pixel values 0-255 instead of 0-1, so masks were weaker or had extra detections. Measured on real SAM 3.1 weights (8 images): text masks now match core SAM 3 exactly (IoU 1.000 on 25 cases, was 0.957; teeth 2 detections, was 7); one click case went from IoU 0.15 to 0.99. **Masks in saved workflows using these nodes will change (to match core).**

> **Recent changes (2026-12-22, L9.630).** **SAM 3 (core) no longer crashes when two jobs use it at once with dynamic VRAM**: a viewer action (touch preview, body-mask Find) that ran while a prompt used the same SAM 3 model could fail with a `KeyError` or return a mask computed from weights that were being moved. Now the calls on one SAM 3 model take turns. Measured on an RTX PRO 6000 with sam3.1_multiplex_fp16 and dynamic VRAM, two threads with 8 calls each: before, 6 errors and no result equal to a single-thread run; after, 0 errors and 16 of 16 results identical to a single-thread run. Node inputs, outputs, defaults and ids are unchanged.

> **Recent changes (2026-12-22, L9.628).** **SAM 3 (core) no longer loses its model in the middle of a run**: when the viewer switched to another SAM 3 checkpoint, or the backend asked to free the shared handle, while a viewer track or a matte was still using it, the models were dropped at once and the running call failed reading an empty model. Now a handle that is in use keeps its models until its last user finishes and then frees them; an idle handle is freed at once as before. Node inputs, outputs, defaults and ids are unchanged.

> **Recent changes (2026-12-22, L9.607 Rust core).** **Optional Rust core (`c2c_rust_core`, `PARITY_VERSION` 2) now matches the Python path**: mask morphology, trimap and hole fill/despeckle give bit-identical results, temporal bidirectional median smoothing is bit-identical against the installed OpenCV remap, the guided filter is within float rounding and the despill/edge-extend kernel within 7.2e-7 at 1080p HDR (measured on CPU, OpenCV 5.1). Wheels older than parity version 2 are not used, and without a wheel the Python path runs as before. **VFX Click Clean-Plate Pro and VFX 2D Beauty Skin Prep have a new optional `preserve_hdr` input (default off)**: when on, the beauty node keeps values above 1.0, and clean-plate fills stay inside the value range of the known pixels around the hole and scale with the input (the OpenCV fallback is equivariant to within about 3/65535 of that range in a 720-case sweep, observed, not a proven bound). With `preserve_hdr` off the outputs are bit-identical to before (386 default-setting output hashes compared). Node ids, other inputs, outputs and defaults are unchanged. Details: `rust_core/BUILD.md`.

> **Recent changes (2026-12-22, L9.576 S1).** **SAM 3 (core) runs its image encoder less often within one call**: points, boxes, word prompts with clicks or boxes, Mask By Name / Mask By Touch and the pose built-ins used to run the encoder again for the same image inside one call. Now a call keeps the last encoder result (one slot, about 16 MB of VRAM) and frees it when the call returns. Measured on an RTX PRO 6000: one point 2 encoder runs -> 1 (66.7 -> 39.3 ms on the standard model loader, 115.8 -> 90.3 ms with dynamic VRAM); words with K matches 1+2K -> 1+K. Masks, scores and boxes are bit-identical to before in every tested case. The slot is skipped when the model has patches or hooks, and `C2C_SAM_EMBED_CACHE_MB=0` turns it off. Node inputs, outputs, defaults and ids are unchanged. A cache that persists across calls is not part of this change.

> **Recent changes (2026-12-21, L9.620).** **SAM 3 (core) model no longer turns into None for a node or the viewer still using it**: when the memory guard freed a loaded SAM 3 handle, anyone holding that handle outside a run read `model` / `clip` as None and failed. Now a freed handle reloads itself on the next read, and the guard skips a handle that is busy, pinned to the running prompt, or loading. When nothing holds it, memory is still freed. The viewer Detect cache no longer unloads the handle it just got back. Node inputs, outputs, defaults and ids are unchanged. Known limit (tracked separately): an explicit offload/release of SAM 3 by another node can still unload a handle someone else holds, same as before.

> **Recent changes (2026-12-21, L9.603 N5).** **Completion FX clip upload: a "too large" error now says which limit was hit and where it came from.** The 413 message names the source (the environment variable `C2C_UPLOAD_MAX_MB`, the C2C setting "Largest upload (MB)", or the default of 20000 MB) and shows small limits in KB instead of "0 MB". The JSON keeps `ok`, `error` and `saved` and adds `message`, `limit_bytes`, `limit_source` and `limit_text`. Load Video (C2C) uploads use the same writer, so their error text reads the same way. Limits, order of precedence and accepted uploads are unchanged.

> **Recent changes (2026-12-21, L9.607 X17 + X11).** **Load Video (C2C) / Load Images inside a C2C Vault or any expanded group now output frames**: an expanded node (id like `7.0.0.12`, not in the original prompt) or an empty prompt used to count as "nothing linked", so IMAGE and MASK came out empty. When the links cannot be read, IMAGE and MASK are now decoded; LATENT (needs a VAE) is produced only when it is clearly connected, so there is no false "latent connected but no VAE" error. Normal prompts behave as before; Face Landmarks uses the same shared check. **VFX Element Composite Pro: `feather_mode` = `outward_classic` again gives the exact composite from before `feather_mode` existed** (the old code restored as is, checked pixel-for-pixel in 6 test cases). The default `inward` path, inputs, defaults and node ids are unchanged.

> **Recent changes (2026-12-21, L9.621).** **BackgroundMattingV2 matter loads the official TorchScript file**: it no longer calls `torch.hub` (upstream has no `hubconf.py`, so that path always failed). It loads the file picked on the node, or else the first `torchscript_*.pth` in `models/bgmattingv2/` (`torchscript_resnet50_fp32.pth` first). With no file, the error says to download `torchscript_resnet50_fp32.pth` from the upstream v1.0.0 release (MIT) into that folder; a bare-weights `pytorch_*.pth` gets a plain message. Nothing is downloaded automatically. It is now opt-in, so the automatic edge-refine pickers no longer choose it silently. `info` gains a `weights` field; labels, defaults, inputs and outputs are unchanged. Not run with the real upstream weights yet.

> **Recent changes (2026-12-21, L9.618).** **Precision Guard follow-ups**: core 0.47 "Sharpen Image/Mask" and "Blur Image/Mask" (image-or-mask nodes) are checked again as on core 0.46.3; a mask through them is never measured or repaired. Records of save nodes now describe the written file (an 8-bit file shows as 8-bit, a clamping format shows the clipped range), so "fine -> fine" no longer appears for an 8-bit save. EXR advice names the first installed EXR writer (EXR Sequence Write (Nuke), NukeMax Write EXR Pro, or Save EXR (MEC)) and offers no EXR action when none is installed. `GET /c2c/precision/last` takes an optional `workflow_id=` and returns `workflow_id` in its body. The "vetoed" reason and the detect hint now look only at the repair recipe the current settings select, and 8 good repairs in a row clear a recipe's marginal-failure count. No node inputs or outputs changed. Details: [docs/precision-guard.md](docs/precision-guard.md).

> **Recent changes (2026-12-21, L9.602).** **MaskOps colour band matte: per-part control.** With `colour_band_matte` on, the edge colours are grouped into up to 4 parts (largest first, labelled "skin" where the colour is in the skin range, otherwise "part N"); the node reports them in `info` (`onyx.colour_band_matte.parts`: id, label, mean colour, share). Two inputs appended at the end (shown only when the colour band is on): `colour_parts` (JSON, empty = every part at full strength; e.g. `{"parts":[{"id":1,"enabled":false}]}` keeps the plain matte on that part) and `colour_band_strength` (0-1, default 1 = before; 0 = colour band off). Defaults give the same matte as before. `GET /c2c/maskops/colour_parts?id=<node id>` returns the last run's parts (local only).

> **Recent changes (2026-12-21, L9.605 part 1).** **Precision Guard (detect)**: a new setting (Settings > C2C > Colour management > "Precision guard", default `off`) checks every node output and reports which node dropped your image to 8-bit levels or clipped HDR values above 1. It never changes an image; it samples about 4096 pixels per output (about 1-2 ms per node at 1080p, measured on CPU). Warnings appear only when the source is deeper than 8 bits or HDR. Badges in the graph come with the next front-end update. `C2C_PRECISION=0` switches it off completely. What each result means: [docs/precision-guard.md](docs/precision-guard.md). No node inputs or outputs changed.

> **Recent changes (2026-12-21, L9.584-L9.596).** **MaskOps**: with a preview frame range, refine / smooth / exclude / foreground decontam now work only on the frames shown, and an exclude pass rebuilds preview, foreground and edge outputs from the new matte. Text-prompted `exclude` (subtract) now refuses a runaway frame (over 3.5x the seed area or half the frame) and says so in `info`; `edge_mode = hard` stays hard after later passes; ONYX skips a redundant propagate pass. A wired exclude mask with the wrong frame count now raises a clear error. **Save Video**: the sanity guard ignores a NaN alpha that `channels = auto` drops anyway, a refused save keeps the two newest proxies, and a refused preview leaves no temp file. **Flame graph** shows node names for nodes inside subgraphs. **Autobatch** remembers its learned out-of-memory chunk size per GPU across restarts (`C2C_AUTOBATCH_OOM_PERSIST=0` turns it off; reset with `POST /c2c/autobatch/oom_reset`). No inputs changed.

> **Recent changes (2026-12-21, L9.592 + L9.593).** **MaskOps messages and QC**: when a second pass needs a text prompt, the error now names only the text-capable segmenters you can run here. A MaskOps / ONYX run shows ONE "MaskFailure" progress bar instead of one per step (20 on a 6-frame clip). The matte viewer QC flicker score no longer turns red on a clean hard (binary) matte of a smoothly moving subject, while a real 1-pixel edge crawl still reads red. Node inputs and outputs are unchanged.

> **Recent changes (2026-12-21, L9.600).** **Load Video (C2C) shows the real HDR peak of float EXR sources**: the probe now sends `hdr_peak`, the brightest finite value of the first selected frame (it follows skip_first_frames), so the HDR chip on the player is right before you run anything. It is computed once per file and frame and cached; non-EXR sources send nothing new. Node inputs and outputs are unchanged. Full test suite on Linux: 0 new failures (5 fewer than main).

> **Recent changes (2026-12-17, L9.583).** **Facepoints preview and a running workflow no longer fight over the model**: the live preview and a queued Face Landmarks run now take turns with the face detector (before, the preview could move the model off the GPU in the middle of a run, which failed with a CPU/GPU type error). If a long run holds the model for more than 30 s, the preview answers "busy" instead of hanging, and a preview never swallows a Cancel meant for the queued run. Full test suite on Linux: 0 new failures.

> **Recent changes (2026-12-17, L9.579 + L9.580).** **Save Video (C2C) sanity guard and review slate** (two inputs appended last; defaults write the same files as before). `sanity_guard` (warn / off / error) samples every frame before writing and warns about NaN / infinite values, values outside 0-1 going into an 8-16-bit file (clipped highlights), values too big for EXR half, and frames that do not look like their colour space; `error` refuses to write instead. Pixels are never changed. `review_slate_frames` (default 0) puts slate frames at the start of the review copy only (never the master): shot, version, date, artist, frame range, size / fps, colour space, and the seeds, sampler, steps, cfg, model and LoRA file names found in the graph. Prompt text, paths and key-like values are never printed. Full test suite on Linux: 0 new failures.

> **Recent changes (2026-12-17, L9.575).** **Facepoints live preview works after a queued run**: the inspector preview no longer fails with HTTP 500 "Inference tensors do not track version counter" once the workflow has run on the GPU (the cached detector's weights are re-made as normal tensors when the preview moves them). The preview route also returns the node's `face_mask` (`"output": "face_mask"`), so creature zones and mask parts show live. Node outputs are unchanged. Full test suite on Linux: 0 new failures.

> **Recent changes (2026-12-17, L9.568).** **Sapiens2 part layers crop each person separately**: when one MaskOps object holds several separated people (for example `person:4` tracked as one object), Sapiens2 part layers now run one crop per person (up to 16; specks under 2 % join the nearest person) instead of one wide crop, so each person gets more pixels; the layers still add up to the alpha. Normals, pointmap and depth are unchanged; the geometry info now warns that depth across those people is one range over the whole object and suggests one object per person. A clip whose objects never split gives the same output as before. Not checked on real Sapiens2 weights yet.

> **Recent changes (2026-12-17, L9.567).** **MaskOps settings that fought each other**: `finish_mode = hard_binary` now really gives a 0/1 mask and alpha even after edge_snap, chroma_guard, temporal_median and the Sapiens2 "cut alpha to selection" (they left up to 5,500 soft pixels on a 5-frame test clip), and the mask follows the cut alpha; `keep_model_loaded` is shown on the ONYX pipeline (Sapiens2 reads it); `info.warnings` names overlapping temporal filters and despill + foreground decontamination turned on together; on ONYX, `info.trimap` says subject_preset is ignored instead of listing numbers that were never used. Other finish modes give the same pixels as before.

> **Recent changes (2026-12-17, L9.565).** **Sapiens2 parts and the viewer colour QC survive a full GPU**: Sapiens2 crops now halve their batch on a CUDA out-of-memory error (4 -> 2 -> 1) and finish on the CPU in float32 as a last resort, instead of failing the node; Stop still works. The colour QC retry on the CPU passes the device explicitly and no longer changes `C2C_COLOUR_BAND_GPU` for the rest of the session. Default outputs are unchanged (full test suite on Linux: 0 new failures, 3 fixed).

> **Recent changes (2026-12-16, L9.562).** **MaskOps (ONYX), the mask failure explainer and the viewer QC use the GPU and show progress**: cut-object subtraction runs on the GPU in VRAM-sized chunks (1.50 s to 0.62 s at 1920 x 1920, measured on an RTX 4060), core SAM 3 tracked masks skip two full-size float copies (24 ms to 12 ms a frame at 1920 x 1920, same pixels), and the explainer and QC maths run on the GPU in chunks sized to the free VRAM, falling back to the CPU on an out-of-memory error. Every stage now moves the node's progress bar and writes one timed log line, and Stop is checked per chunk. Masks, counts and decisions are identical to the CPU path; float means agree to rounding. Switches: `C2C_MORPH_GPU=0`, `C2C_COLOUR_BAND_GPU=0`.
>
> **Recent changes (2026-12-16, L9.561).** **Matte viewer QC and MaskOps colour-band matte are fast again**: the colour agreement number used a box filter whose cost grew with the square of its radius on the CPU (about 83 s for 17 frames, minutes on a busy machine, with no progress shown). It now uses running sums on the GPU (about 6 s for the same 17 frames, measured) and checks the Stop button every step. Values are the same to float rounding.

> **Recent changes (2026-12-16, L9.560).** **Mask + Matting (MaskOpsMEC) body parts and geometry with Sapiens2** (Meta, Sapiens2 License: no surveillance, biometric or impersonation use). New folded section "Part layers (Sapiens2)": `part_layers` (off / 0.4b / 0.8b / 1b / 5b) splits each matte into one soft layer per body part (29 classes; layers that the model never makes the top class are dropped, their coverage kept), `part_select` picks parts or groups (`@skin`, `@head`, `@hands`, `@clothes` ...), `part_apply` can cut the alpha to the selection, `cryptomatte_path` writes Cryptomatte EXRs. `geometry_layers` (normals / pointmap / both) with `geometry_model` 0.4b-5b adds normals, pointmap and depth outputs and EXRs (depth is near-to-far inside each person, not which person is nearer: measured, Sapiens2 cannot rank people by distance). Five outputs are appended last (`part_alphas`, `part_names`, `normals`, `pointmap`, `depth`), so saved workflows keep their links; everything is off by default and the output is then unchanged. Weights download only with `auto_download`. Checked with real 0.4b / 0.8b weights on CPU (0.4b parts 13.7 s per frame); 1b/5b and image quality not A/B-tested.

> **Recent changes (2026-12-14, hardening L9.111).** **Local-only routes**: the diagnostics write routes (settings, clear, reload patterns, custom patterns, error-assistant tier test, local LLM download and cancel), deleting and seeding style presets, and writing parameter history (now capped at 2 MB a request) answer only the ComfyUI page on this machine. A webhook registered **without a secret** can be triggered only from this machine; with a secret nothing changes. **ViTMatte Refiner** refines every frame of a batch (it returned frame 0 only); a one-frame input gives the same result as before. **Inpaint Paste Back / Stitch Pro** stop with a clear message when the number of images does not match the stitcher (it raised an IndexError or dropped frames). A cut-off local LLM download is no longer kept as a finished model. The Stop button now reaches the frame loops of Fluid Shots, Face Fixer, the Inpaint and Paint suites, ProPainter flow/temporal, Sharpest Frame, Spline Mask Tracker, Temporal Consistency Checker and EXR save. Outputs for valid inputs are unchanged.

> **Recent changes (2026-12-14, later).** **Stop button in long frame loops**: 25 slow per-frame loops (video decode/encode and preview proxies, SeC/SAM tracking, depth backends, matte refine, film grain, Wan tiled decode, LoRA A/B scoring and others) now check the Stop button on every frame or tile, so a stopped run ends within one frame instead of at the end of the loop. Outputs are unchanged.

> **Recent changes (2026-12-14, pack legend).** New optional **pack legend chip** in the C2C OmniPill (Stats & Status): one coloured dot per C2C pack in the open workflow, subgraphs included, with a hover tooltip giving the node count. Off by default; switch it on in Settings > C2C > Appearance > "Pack legend chip in OmniBar" (takes effect without a reload). Checked live in both renderers and inside a subgraph.

> **Recent changes (2026-12-14).** Widget cards no longer appear on nodes that already have their own section layout (Save Video (C2C), Inpaint Crop Pro, Mask Placement and similar), so those nodes show one set of controls again instead of two. Saved workflows load the same values. Checked live in both renderers and inside a subgraph.

> **Recent changes (2026-12-14).** **Auto-batching and out-of-memory**: when a chunked run runs out of graphics memory, C2C halves the chunk, empties the CUDA cache, warns once (not once per halving) and remembers the safe chunk size for the next run. Without an out-of-memory error the output is the same as before.

> **Recent changes (2026-12-11).** **24 new movie scenes for the end of a run**, 34 film scenes in all: John Wick, Joker, The Lord of the Rings, Batman, Superman, The Flash, Avengers, Doctor Strange, Spider-Verse, Jurassic Park, Dune, Godzilla, Akira, Mad Max: Fury Road, Terminator 2, Interstellar, Inception, Back to the Future, Pirates of the Caribbean, Kill Bill, Everything Everywhere All at Once, Alien, Oppenheimer and Blade Runner 2049. The web swing is now Spider-Man, in one of two suits. The saber duel and the light grid race were redrawn. Every scene is drawn in code; no film pictures, music or logo files are included, and this pack is not connected with the films or their owners. A scene is loaded only when it plays; the first play of some scenes can start a moment later while the graphics card gets ready. Choose one in **Settings > C2C > Celebrations** or right-click the canvas > *Finish scene* > *Film scenes*. The default is still the effect on the wires. Guide: [docs/finish-effects.md](docs/finish-effects.md). **C2C Align** has an on/off switch and an options card (snap distance, snap mode, equal spacing, colour, thickness, pause key, shortcuts, groups, minimum gap): **C2C button > Align**, right-click the canvas > *C2C Align*, or **Settings > C2C > Align & guides**. While ComfyUI's own smart guides are on, C2C draws no lines and does not snap during a drag; one button in the card switches to the C2C guides. Guide: [docs/align-and-guides.md](docs/align-and-guides.md). In Nodes 2.0, resizing a node from a top corner with the guide lines on no longer moves it sideways.
>
> **Recent changes (2026-12-10).** **Finish effects are back, and there are new ones.** Ten **film scenes** play full screen after a run: saber duel, light grid race, web swing with the COMPLETED board, code rain, neon noir corridor, night drive, golden blade, beam trap, ring world and voxel night. All are our own drawings, made in code. The **32 earlier effects** (confetti, tron, saber-duel, matrix, portal, ...) are selectable again under their old names, so an old saved choice plays its own effect; a few figures, emblems and phrases in them are now our own. The five small wire riders (pacman, coin, ring, star, invader) are back too. Choose in **Settings > C2C > Celebrations** (*Choose and preview...* shows a picture of each one) or right-click the canvas > *Finish scene*. You can set the title text, length, intensity, picture size, a random set and "only when the queue is done". The default stays the effect on the wires, with sound off. A click or Esc skips a scene and still reaches what is under it; reduced motion and Lite mode play nothing.
>
> **Recent changes (2026-12-05).** **Anamorphic / pixel aspect in Load Video (C2C) and Save Video (C2C)**: Load reads the clip's pixel aspect (SAR) and shows a PAR chip; the new `par_mode` option can resample to square pixels in float. Save keeps a squeezed master's SAR by default, or can re-squeeze to the source or tag a custom PAR. Previews draw at the true display aspect. Defaults give the same output as before.
>
> **Recent changes (2026-12-03).** **Widget cards** on C2C nodes: drag a number to scrub it, double-click to type, long choice lists become a dropdown, and a **?** badge opens a help card (Settings > Appearance; both can be switched off). **Wire styles**: 45 noodle styles and 8 completion effects drawn above the nodes, which switch to one plain line while you pan or drag so the canvas stays fast. **Mask + Matting (MaskOpsMEC)**: several objects that add or cut, keep/take-away points and boxes, brush, erase and lasso, per-frame keyframes, undo/redo (W P R B E L keys), plus a new `output_mode` (soft / hard / both) and a `binary_mask` output appended last, so saved workflows keep their links. New experimental **Frequency-Energy CFG (C2C)** guidance node. Tested with unit tests and live in both renderers; not yet A/B-tested on real models.
>
> **Recent changes (2026-11-30).** New Varanasi pipeline nodes: **Foot-Anchored Pose & Mask Scale** (scale one person's pose, e.g. 1.15x taller, around the planted foot; mask grows to match, other people untouched), **Sharpest Frame + Tracking Proxy** (pick the cleanest seed frame for SeC / MatAnyone) and **Sectional Split Mask** (patch-grid latent mask + feathered composite mask that keeps beads and the other actor original). New house palette: midnight navy ground with an icy wolf-eye blue accent. Tested on synthetic data and live in both renderers; not yet run on production footage.
>
> **Recent changes (2026-11-29).** AI + VFX audit pass merged: masking/matting correctness fixes, route hardening (POST routes local-only), verified model repo IDs, licence/NOTICE updates, shared theme/i18n unified across packs. 100% input + output tooltip coverage. See docs/audit_2026-11-27/.

<!-- C2C:NODE-COUNTS:BEGIN -->
**ComfyUI-CustomNodePacks** registers **137** nodes across these families:

| Family | Nodes |
|--------|------:|
| Vault | 6 |
| Folder Incrementer | 3 |
| Render farm | 3 |
| C2C Distributed | 4 |
| Fluid Shots/Audio | 3 |
| C2C video | 3 |
| MaskEditControl | 9 |
| Image Mask Editor | 1 |
| Model analysis | 1 |
| LoRA Inspect | 1 |
| Face Fixer | 1 |
| Mask + Matting | 5 |
| Layer Effects | 1 |
| Mask toolkit | 1 |
| Frequency / Grain | 3 |
| Tiled refinement | 4 |
| Magnific | 15 |
| AV Handles | 1 |
| Save Video | 1 |
| SAM Multi-Mask Picker | 1 |
| SAM Loader/Generator | 2 |
| Mask Placement | 1 |
| Foot-Anchored Pose Scale | 1 |
| Sharpest Frame Proxy | 1 |
| Sectional Split Mask | 1 |
| Mask Combine | 1 |
| Semantic Segment | 1 |
| NukeNodeMax | 1 |
| Video Stabilizer | 1 |
| C2C helpers | 8 |
| Prompt Relay | 3 |
| AsymFlow sampler | 1 |
| Frequency-Energy CFG | 1 |
| Latent Stats Normalizer | 1 |
| HDR Color Science | 1 |
| LocateAnything | 2 |
| Segment (C2C) | 1 |
| Facepoints | 1 |
| Face Guide GNM | 1 |
| Image Suite | 13 |
| Latent Mask Ops | 1 |
| Olm VFX Color/LUT/Scopes | 4 |
| Pixaroma Pro & DragCrop | 4 |
| Face Crop & Stitch Pro | 2 |
| VFX Comp & Optics Pro | 4 |
| VFX Element Replace Pro | 4 |
| VFX 2D Prep Pro (Rust) | 2 |
| Flow-DiT Pro Guidance | 1 |
| Nano Banana | 1 |
| Control AOV | 1 |
| Restored VFX | 3 |

Startup log line to verify the pack loaded:

`[C2C] CustomNodePacks: 137 nodes loaded (Vault 6, Folder Incrementer 3, Render farm 3, C2C Distributed 4, Fluid Shots/Audio 3, C2C video 3, MaskEditControl 9, Image Mask Editor 1, Model analysis 1, LoRA Inspect 1, Face Fixer 1, Mask + Matting 5, Layer Effects 1, Mask toolkit 1, Frequency / Grain 3, Tiled refinement 4, Magnific 15, AV Handles 1, Save Video 1, SAM Multi-Mask Picker 1, SAM Loader/Generator 2, Mask Placement 1, Foot-Anchored Pose Scale 1, Sharpest Frame Proxy 1, Sectional Split Mask 1, Mask Combine 1, Semantic Segment 1, NukeNodeMax 1, Video Stabilizer 1, C2C helpers 8, Prompt Relay 3, AsymFlow sampler 1, Frequency-Energy CFG 1, Latent Stats Normalizer 1, HDR Color Science 1, LocateAnything 2, Segment (C2C) 1, Facepoints 1, Face Guide GNM 1, Image Suite 13, Latent Mask Ops 1, Olm VFX Color/LUT/Scopes 4, Pixaroma Pro & DragCrop 4, Face Crop & Stitch Pro 2, VFX Comp & Optics Pro 4, VFX Element Replace Pro 4, VFX 2D Prep Pro (Rust) 2, Flow-DiT Pro Guidance 1, Nano Banana 1, Control AOV 1, Restored VFX 3) - 0 failed`
<!-- C2C:NODE-COUNTS:END -->

With **ComfyUI-OmniScale** installed next to this pack, the 15 Magnific nodes are registered by OmniScale instead,
so this pack then loads 88.


### Who is this for?

- **VFX / compositing artists** who need Nuke-quality mask control inside ComfyUI
- **Video creators** who need temporally consistent masks across hundreds of frames
- **Inpainters** who want crop → inpaint → stitch pipelines with edge-aware blending
- **Anyone** tired of SAM giving 3 masks and not knowing which one to pick
- **Beginners** who want one-click background removal or a node that tells them *why* their mask failed

---

## Installation

### 1. Clone the repo

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/Code2Collapse/ComfyUI-CustomNodePacks.git
```

Or install via **ComfyUI Manager** → search "CustomNodePacks".

> **Folder name.** A git clone creates `custom_nodes/ComfyUI-CustomNodePacks`. ComfyUI Manager and `comfy node
> install` use the Comfy Registry id instead, which is `comfyui-customnodepacks` (all lowercase, fixed since the first
> registry release), so those installs create `custom_nodes/comfyui-customnodepacks`. Both folders hold the same pack
> and both work: nothing in the pack depends on the folder name. Install it **once**. ComfyUI Manager recognises a
> git clone as this pack, so it will not add a second copy.

### 2. Install dependencies

> **⚠️ IMPORTANT: Check your existing package versions before installing.**
>
> ComfyUI bundles its own `torch`, `torchvision`, `numpy`, and `Pillow`. Blindly running `pip install -r requirements.txt` can **overwrite** them with incompatible versions and break your ComfyUI installation.
>
> **Recommended approach:** Open `requirements.txt`, comment out anything already installed, and only install what you're missing:
>
> ```bash
> # Check what you already have:
> pip list | grep -i "opencv\|scipy\|safetensors\|transformers"
>
> # Then install only what's missing:
> pip install opencv-python>=4.7.0 scipy>=1.10.0 safetensors>=0.4.0
> ```

The `requirements.txt` lists:

| Package | Required? | Purpose |
|---------|-----------|---------|
| `opencv-python` | **Yes** | Edge detection, morphological ops, guided filter |
| `scipy` | **Yes** | Gaussian filters, signal processing |
| `safetensors` | **Yes** | Safe model weight loading |
| `transformers` | Optional | ViTMatte neural matting (best quality edges) |
| `pillow` | Optional | Image I/O for ViTMatte |

Core packages (`torch`, `torchvision`, `numpy`) are already provided by ComfyUI — do **not** reinstall them.

### 3. Place SAM model checkpoints

Download SAM 2.1 / SAM 3 weights and place them in:

```
ComfyUI/models/sams/        ← SAM 3
ComfyUI/models/sam2/        ← SAM 2.1
```

| Model | File | Source |
|-------|------|--------|
| SAM2.1 Large | `sam2.1_hiera_large.pt` | [Meta AI](https://github.com/facebookresearch/sam2) |
| SAM3 | `sam3_hiera_large.pt` | [Meta AI](https://github.com/facebookresearch/sam3) |

Pick the model in `sam_model_name` on the node that uses it; the model type is detected from the filename. The separate **SAM Model Loader** node (deprecated) still works, and is only needed for its extra options (`offload_to_cpu`, `dtype`, `device`).

> **Note:** Legacy SAM 1 (ViT-H/L/B) and the original SAM 2.0 line are no longer supported. Only SAM 2.1 and SAM 3 are exposed.

### 4. (Optional) ViTMatte matting

For the highest-quality edge refinement (hair, fur, glass, lace):

```bash
pip install transformers pillow
```

ViTMatte (~400 MB) is used from an installed copy: `ComfyUI/models/vitmatte/<name>/`, another pack's
`models/*/vitmatte-small-composition-1k`, or the Hugging Face cache. It is downloaded only when you tick MaskOps'
`auto_download`; without it MaskOps uses a guided filter and labels the result approximate. See
[Model weights and downloads](#model-weights-and-downloads).

### Model weights and downloads

No node downloads model weights unless you allow it (owner decision 2026-10-12). Before anything is called missing,
the node looks for an installed copy in its own folder, in every model folder ComfyUI knows (other packs' folders
too), in another pack's copy of a Transformers model (`models/<anything>/<repo name>`) and in the Hugging Face cache,
and reuses it. The pack creates no model folders at start-up; a folder is created only when a permitted download
saves into it.

| Node | Switch (default off) | Without the model |
|------|----------------------|-------------------|
| Mask + Matting, backend `remove background` (was Background Remover) | `auto_download` | model-free cut-out from the frame border, labelled approximate |
| Semantic Segment | `allow_download` | `skin` by colour, labelled approximate; other classes need the model |
| SAM Model Loader, SAM Mask Generator, SAM Multi-Mask Picker, Mask Placement | `allow_download` | GrabCut stand-in, labelled approximate |
| Mask + Matting, backend `SeC + MatAnyone2` (was SeC + MatAnyone) | `auto_download` | GrabCut + optical-flow tracking and a guided-filter matte, labelled approximate |
| LocateAnything | `allow_download` | none (reading a text prompt needs the model): the node names the folder |
| Face Landmarks (Facepoints) | `allow_download` | none (the landmarks need the model): the node names `models/facepoints`; weights CC BY-NC 4.0 (non-commercial) |
| Face Guide GNM | `allow_download` | none (the head and the face points need the models): the node names `models/gnm`; GNM v4 head + GLR v4 small, Apache-2.0, 87 MB |
| MaskOps | `auto_download` | its labelled model-free segmenter / matter |

When a model is missing and downloading is off, the message names the model, the **absolute** folder and the file,
for example `Expected file 'sam2.1_hiera_base_plus.safetensors' in folder: D:\ComfyUI\models\sam2`. Put the file
there, or tick the switch to download it there. LocateAnything goes to `models/LLM/LocateAnything-3B`.

Each of these nodes reports a `model_status` line in its `info` output (SAM Model Loader: in its `SAM_MODEL`):
`loaded - found at <path>`, `needs permission - model-free result` (missing, downloading off),
`missing - model-free result` (missing for another reason) or, on Mask Placement, `not used (source_mask wired)`.

A saved SAM Model Loader choice `[download] ...` no longer downloads by itself: tick `allow_download`.

#### Model Browser downloads (Ctrl+Alt+M)

The Model Browser searches the models already on disk, Civitai and Hugging Face, and downloads into a ComfyUI model
folder you pick (only folders ComfyUI knows; anything else is refused). Downloads run as a queue with progress, speed
and time left, and can be paused, resumed (they continue where they stopped) or cancelled. A finished file is checked
against the SHA-256 the site publishes and removed if it does not match. When a version lists several files, the
`.safetensors` one is preferred. The GGUF models you download from the C2C Diagnostics sidebar (llama.cpp) use the same
queue, so they also resume, are hash-checked and appear in this list. That GGUF list is `data/llm_catalog.json`: 37
models whose repository, file, size and SHA-256 were read from the Hugging Face API
(`tools/c2c_llm_catalog_verify.py` in the workspace re-checks them). Each entry shows its download size and the memory
it needs, and ★ marks the largest general model that fits the memory free right now. Free GPU memory only counts
when your llama-cpp-python build can use the GPU.
The catalog also lists three small Hugging Face model folders (Qwen3 0.6B / 1.7B, Qwen2.5 1.5B Instruct) for the
local transformers backend. A folder is downloaded only when you ask (C2C AI Backends panel > Download a model
folder, from this machine only) into `models/LLM/<name>`, every file checked; it appears under that name only once all files pass.

- `CIVITAI_API_KEY`, `HF_TOKEN`: your tokens for restricted or gated files. They are sent as a header, never in a URL
  or a log.
- `C2C_CIVITAI_API_BASE`, `C2C_CIVITAI_DOWNLOAD_BASE`, `C2C_HF_API_BASE`, `C2C_HF_BASE`: a mirror or proxy instead
  of the public sites (defaults: civitai.com and huggingface.co).


### 5. Restart ComfyUI

Look for `[C2C] CustomNodePacks: 137 nodes loaded (...)` in the console to confirm (the number changes between versions).

---

## Detailed Documentation

> **📚 Start here: [`docs/README.md`](docs/README.md)** — the central
> documentation index with quick-nav by task, pack-by-pack reference,
> and image-vs-video pipeline guidance.

Every node's parameters, modes, and outputs are documented in depth in the `docs/` folder:

| Guide | Nodes | What's inside |
|-------|------:|---------------|
| [**Documentation Index**](docs/README.md) | — | Central nav: quick lookup by task, pack-by-pack reference, image-vs-video helpers, every keyboard shortcut in one table |
| [Inpaint Suite](docs/inpaint-suite.md) | 2 | Inpaint Crop Pro (modes pro / smart aspect / mask prepare) and Inpaint Stitch Pro (blend / paste back / smart / context blend) |
| [**ProPainter Suite**](docs/propainter.md) ★ new | 5 | Temporal video inpaint, stitch (drop-in for legacy), seam-only refine, object remove (needs ProPainter), RAFT flow refine |
| [**Face Fixer**](docs/face-fixer.md) | 1 | YOLO11 face detection → per-face KSampler → smart blend with `[SEP]/[ASC]/[DSC]/[SKIP]` wildcard prompts (connect `clip` for per-face prompts); seven controls shown, the rest in Detection / Blend / Face prompts sections; how-to in the link |
| [**Paint Suite**](docs/paint-suite.md) ★ new | 1 | Interactive paint canvas (hardness/expansion/blur stages); the context inpainter (color match, lightness rescue, differential diffusion) is Inpaint Stitch Pro's `context blend` mode |
| [**Mask + Matting Pipeline**](docs/mask-matting-pipeline.md) ★ new | 1 | Combined `MaskOpsMEC` (Mask + Matting) — pick segmenter (SAM2.1/SAM3/SeC/…) + matter (ViTMatte/RVM/MatAnyone2/…) + slot-based prompts; opens with a viewer: Find, click the subject, preview, render, QC; optional `anchor_frame_auto` (middle / sharpest frame, masks both ways) and `video_cross_check` (SeC vs SAM 3 per frame, flags disagreements; cascade only, unit tested) |
| [**Video Stabilizer**](docs/video-stabilizer.md) | 1 | Feature tracking, OpenCV dense flow or RAFT optical flow (experimental), 4 presets, measured accuracy table; padding-mask output wires into Inpaint Crop Pro |
| [**Image Mask Editor**](docs/image-mask-editor.md) ★ new | 1 | Native-resolution mask editor over the image that reaches the node: brush/eraser/shapes/polygon/lasso/bucket, colour range (RGB/HSV/LAB), SAM clicks and boxes, ViTMatte edge-refine brush, batch frame strip, masks survive restarts, non-destructive grow/feather/threshold; modes paint (+ colour layer) / points + box / shape / spline / roto / video |
| [**VAE precision**](docs/vae-precision.md) ★ new | 2 | Where VAE round trips lose precision (measured) and the options that restrict it: fp32 and unclamped decode, tiled video decode, round-trip meter, original-pixel write-back |
| [Mask Editing](docs/mask-editing.md) | 8 | Transform XY, Draw Frame (12 shapes), Draw Shape (unified dropdown), Composite Advanced (8 ops), Math (11 ops), Batch Manager, Preview Overlay, Spline Mask Editor |
| [SAM & Segmentation](docs/sam-segmentation.md) | 8 | Model Loader, Mask Generator, Multi-Mask Picker, Unified Segmentation, Semantic Segment, and Mask + Matting's SAM + ViTMatte / SeC + MatAnyone2 / remove-background backends |
| [Matting & Refinement](docs/matting-refinement.md) | 4 | Matting Node (7 backends), ViTMatte Refiner (7 methods), Trimap Generator, Mask Tools (luma key) |
| [Video, Temporal & BBox](docs/video-temporal-bbox.md) | 10 | Batch Range (C2C) single-frame modes, Mask Propagate (5 modes), Temporal Anchor (SDF), Motion Mask Tracker (4 methods), 6 BBox nodes |
| [Utility & Interactive](docs/utility-nodes.md) | 8 | Points Mask Editor, Image Comparer, Mask Failure Explainer, Parameter History, Universal Reroute, 3 Folder Incrementer nodes |
| [VAE Tools](docs/vae-merge.md) | 4 | VAE Merge (13 merge modes), VAE Inspect (inspect / compare), Probe (C2C) latent |
| [Color Science](docs/color-science.md) | 3 | sRGB/linear/Rec.709/ACEScg convert, `.cube` LUT apply, exposure/WB/contrast grade |
| [EXR I/O](docs/exr-io.md) | 2 | Load and save OpenEXR with imageio + TIFF fallback chain |
| [Render Passes](docs/render-pass.md) | 2 | Merge beauty + AO/diffuse/spec/emission, depth→CoC mask |
| [Plate Tools](docs/plate-tools.md) | 4 | Grain match, plate stabilizer (ORB/FFT), clean-plate extractor, difference matte |
| [Video Frame Player](docs/video-frame-player.md) | 1 | In-graph scrubber + drag-crop (8 handles, aspect-lock) + trim range + frame-stride + lanczos resize/upscale, all in one node |

---

## Nodes

CustomNodePacks registers **137 nodes** (122 when ComfyUI-OmniScale is installed: its nodes replace the 15 Magnific sign-in nodes, which then stand down). Every node's parameters, defaults and tooltips are in [NODE_REFERENCE.md](NODE_REFERENCE.md), generated from the code, so it cannot drift. This list is generated from the same registration (`tools/c2c_readme_nodes.py` in the C2C workspace).

### 🐺 C2C/🧰 Core/AI Image

| Node | id | What it does |
|---|---|---|
| Nano Banana · Gemini Image (C2C) | [`NanoBananaC2C`](NODE_REFERENCE.md#nanobananac2c) | Generate or edit images with Google's Nano Banana family (gemini-3-pro-image / gemini-2.5-flash-image). |

### 🐺 C2C/🧰 Core/Audio

| Node | id | What it does |
|---|---|---|
| Audio Reverser | [`AudioReverserMEC`](NODE_REFERENCE.md#audioreversermec) | Reverses the audio waveform (torch.flip on the sample dim), preserving sample rate and channels. |

### 🐺 C2C/🧰 Core/Color

| Node | id | What it does |
|---|---|---|
| 3D LUT Pro (Olm/C2C) | [`OlmLUTProC2C`](NODE_REFERENCE.md#olmlutproc2c) | Applies a 1D or 3D .cube LUT to a picture or video on the GPU, with strength and masks. |
| Curve Editor Pro (Olm/C2C) | [`OlmCurveEditorC2C`](NODE_REFERENCE.md#olmcurveeditorc2c) | Changes tone and colour with curves you draw, or with a preset curve. |
| Image Adjust Pro (Olm/C2C) | [`OlmImageAdjustC2C`](NODE_REFERENCE.md#olmimageadjustc2c) | Grades a picture or video in float precision: exposure, tone and colour. |
| Scopes & Histogram Pro (Olm/C2C) | [`OlmHistogramScopeC2C`](NODE_REFERENCE.md#olmhistogramscopec2c) | Draws a histogram and an RGB parade of one frame, and reports its range, clipped whites and crushed blacks. |

### 🐺 C2C/🧰 Core/Color Science

| Node | id | What it does |
|---|---|---|
| VAE Decode (C2C) | [`C2CVAEQualityDecode`](NODE_REFERENCE.md#c2cvaequalitydecode) | VAE decode with optional fp32 (<=0.17 dB measured gain), spatial-only tiling for Wan video, optional unclamped output for HDR chains, optional ACES tone mapping, and an optional clean step that measures and corrects colour cast, oversaturation and decode speckle (also for an already-decoded image). |

### 🐺 C2C/🧰 Core/Compositing

| Node | id | What it does |
|---|---|---|
| Alpha Despill & Edge Extend Pro (C2C) | [`AlphaDespillEdgeProC2C`](NODE_REFERENCE.md#alphadespilledgeproc2c) | Removes green, blue or red screen spill and cleans the colour of the subject's edges. |
| VFX Merge / Blend Pro (Nuke/NKD/C2C) | [`VFXMergeProC2C`](NODE_REFERENCE.md#vfxmergeproc2c) | Combines a foreground and a background with Nuke's Merge operations in float precision. |

### 🐺 C2C/🧰 Core/Control

| Node | id | What it does |
|---|---|---|
| Control AOV — Multi-Control Fusion (C2C) | [`ControlAOVC2C`](NODE_REFERENCE.md#controlaovc2c) | VFX-AOV control fusion: emit depth/canny/pose/normal/motion/ID as separate passes, a channel-packed image (depth=R/canny=G/pose=B), and a convenience blend. |

### 🐺 C2C/🧰 Core/Diagnostics

| Node | id | What it does |
|---|---|---|
| Mask Failure Explainer — Diagnostics | [`MaskFailureExplainerMEC`](NODE_REFERENCE.md#maskfailureexplainermec) | Diagnose why a mask might be failing. |
| Model Metadata Extractor | [`ModelMetadataExtractorMEC`](NODE_REFERENCE.md#modelmetadataextractormec) | Inspect model file metadata WITHOUT unpickling or loading weights. |

### 🐺 C2C/🧰 Core/Distributed

| Node | id | What it does |
|---|---|---|
| C2C GPU Inventory | [`C2CGPUInventory`](NODE_REFERENCE.md#c2cgpuinventory) | Lists the GPUs (architecture Turing to Blackwell, memory, BF16 / FP8 / FP4 support, whether this torch build has kernels for them), how they are linked (P2P, NVLink), Grace / aarch64 hosts, whether NCCL / gloo really work here, and which multi-GPU modes this box can run. |
| C2C Multi-GPU Split | [`C2CSequenceParallel`](NODE_REFERENCE.md#c2csequenceparallel) | Splits every model call over the GPUs of this machine. |
| C2C Parallel VAE Decode | [`C2CParallelVAEDecode`](NODE_REFERENCE.md#c2cparallelvaedecode) | Decodes a latent on several GPUs at once. |
| C2C Wan 2.2 Expert Pipeline | [`C2CExpertPipeline`](NODE_REFERENCE.md#c2cexpertpipeline) | Wan 2.2 two-expert sampling without swapping 14B models: the high-noise expert stays on GPU 0, the low-noise expert on GPU 1, and batch items stream through both at once. |

### 🐺 C2C/🧰 Core/Face

| Node | id | What it does |
|---|---|---|
| Face Guide GNM (C2C) | [`GNMFaceGuideC2C`](NODE_REFERENCE.md#gnmfaceguidec2c) | Draws only the part you choose (mouth, lips, lower face, whole head ...) of a tracked 3D head over your clip; every other pixel stays exactly the clip's. |
| Face Landmarks | [`FacepointsLandmarksC2C`](NODE_REFERENCE.md#facepointslandmarksc2c) | Dense face landmarks for any model: 620 points on Google's GNM Head mesh, each with its own error estimate, plus the standard 68-point (iBUG) and 98-point (WFLW) sets and both pupils, from myned-ai/facepoints. |

### 🐺 C2C/🧰 Core/Frequency

| Node | id | What it does |
|---|---|---|
| Film Grain (MEC) | [`FilmGrainMEC`](NODE_REFERENCE.md#filmgrainmec) | Lightroom-style film grain with per-frame animation for video batches. |
| Frequency Combine (MEC) | [`FrequencyCombineMEC`](NODE_REFERENCE.md#frequencycombinemec) | Merge a high-frequency detail layer onto a low-frequency base. |
| Frequency Separate (MEC) | [`FrequencySeparateMEC`](NODE_REFERENCE.md#frequencyseparatemec) | Split an image into low-frequency base and high-frequency detail. |

### 🐺 C2C/🧰 Core/Helpers

| Node | id | What it does |
|---|---|---|
| Batch Range (C2C) | [`ImageBatchSliceMEC`](NODE_REFERENCE.md#imagebatchslicemec) | Pick frames from an IMAGE batch: a start:end:step range (negative values count from the end, step=2 keeps every second frame), a split at a frame index or a fraction, a single frame (first, middle, last or by index), a list of ranges in frames, seconds or timecodes, or the batch re-sampled to anothe |
| Conditional Switch | [`ConditionalSwitchMEC`](NODE_REFERENCE.md#conditionalswitchmec) | Return value_true when condition is True, else value_false. |
| Execution Timer (C2C) | [`ExecutionTimerMEC`](NODE_REFERENCE.md#executiontimermec) | Stopwatch: returns seconds since the *previous* execution of the same label. |
| Number Lerp (C2C) | [`NumberLerpMEC`](NODE_REFERENCE.md#numberlerpmec) | Linear / smoothstep / cosine interpolation between two values. |
| Probe (C2C) | [`ImageStatsProbeMEC`](NODE_REFERENCE.md#imagestatsprobemec) | Pass-through probe for debugging: wire an image, a mask and/or a latent and read their statistics - black or blown-out frames, how much of each frame a mask covers, NaN / Inf or saturated latents. |
| Seed List Generator (C2C) | [`SeedListMEC`](NODE_REFERENCE.md#seedlistmec) | Generate N deterministic seeds from a base seed. |
| Size (C2C) | [`AspectPresetMEC`](NODE_REFERENCE.md#aspectpresetmec) | Width and height for a render: a common aspect ratio scaled to a long edge (Wan 480p / 720p presets give Wan's native sizes), or your own width x height - snapped to a multiple of N, because Wan, Flux and SDXL need sizes divisible by 8 / 16 / 64. |
| Text Template (C2C) | [`TextTemplateMEC`](NODE_REFERENCE.md#texttemplatemec) | Substitute {a}{b}{c}{d} placeholders in a template string. |

### 🐺 C2C/🧰 Core/Image

| Node | id | What it does |
|---|---|---|
| Color Match (C2C) | [`ColorMatchC2C`](NODE_REFERENCE.md#colormatchc2c) | Gives a picture or video the colours of a reference, with several methods, an optional mask and steadier colour over time. |
| Edit Lock (C2C) | [`EditLockC2C`](NODE_REFERENCE.md#editlockc2c) | Holds everything outside the mask to the original while a model edits the inside. |
| Edit Lock Restore (C2C) | [`EditLockRestoreC2C`](NODE_REFERENCE.md#editlockrestorec2c) | Puts the original pixels back outside the edit mask, and reports how far the edit had changed them. |
| Face Crop Pro (Any Aspect/Res) (C2C) | [`FaceCropProC2C`](NODE_REFERENCE.md#facecropproc2c) | Finds the face in a picture or video and crops around it at a set shape and size. |
| Face Stitch Back Pro (C2C) | [`FaceStitchProC2C`](NODE_REFERENCE.md#facestitchproc2c) | Puts an edited face crop back into the original picture or video with a soft seam. |
| Image Crop + Rotate + Pad (C2C) | [`ImageCropRotatePadC2C`](NODE_REFERENCE.md#imagecroprotatepadc2c) | Crops, rotates and pads pictures or video in float precision. |
| Image Resize (C2C) | [`ImageResizeC2C`](NODE_REFERENCE.md#imageresizec2c) | Resizes pictures or video, and a mask with them, in float precision: to fit, cover, an exact size, a pixel count or a factor. |
| Image Toolbox (C2C) | [`ImageToolboxC2C`](NODE_REFERENCE.md#imagetoolboxc2c) | Basic corrections in one node: exposure, lift, gamma, gain, contrast, saturation, sharpen, denoise, flip, rotate and batch split. |
| Interactive Drag Crop Pro (Olm/C2C) | [`OlmDragCropC2C`](NODE_REFERENCE.md#olmdragcropc2c) | Crops a picture or video with a box you drag on the node. |
| Keep Detail (C2C) | [`KeepDetailC2C`](NODE_REFERENCE.md#keepdetailc2c) | Puts fine detail such as pores, weave, hair and grain from the original back onto an edited picture, without its colours. |
| Load Image (C2C) | [`LoadImageC2C`](NODE_REFERENCE.md#loadimagec2c) | Loads a picture (PNG, WebP, JPEG, JPEG XL, TIFF, EXR) with its full bit depth and its alpha as a mask. |
| Realign to Source (C2C) | [`RealignToSourceC2C`](NODE_REFERENCE.md#realigntosourcec2c) | Moves an edited picture or video back onto its source when the model shifted, zoomed or turned it slightly. |
| Save Image (C2C) | [`SaveImageC2C`](NODE_REFERENCE.md#saveimagec2c) | Saves pictures as PNG, WebP, JPEG, JPEG XL, TIFF or EXR, up to 32-bit float, with optional alpha and workflow data. |

### 🐺 C2C/🧰 Core/Inpaint

| Node | id | What it does |
|---|---|---|
| Inpaint Crop Pro | [`InpaintCropProMEC`](NODE_REFERENCE.md#inpaintcroppromec) | Crop around mask for inpainting (lquesada API + Wan 2.2 Animate aware). |
| Inpaint Stitch Pro | [`InpaintStitchProMEC`](NODE_REFERENCE.md#inpaintstitchpromec) | Stitch the inpainted crop back into the original (lquesada-compatible) with blend overrides + color match; stitch_mode 'paste back', 'smart' (for a smart aspect crop) or 'context blend' (colour correction and lightness rescue over the original, no stitcher). |
| LaMa Inpaint (C2C) | [`LaMaInpaintC2C`](NODE_REFERENCE.md#lamainpaintc2c) | Removes what the mask covers and fills it from the surroundings with the LaMa model. |
| ProPainter — Temporal / Remove / Stitch / Refine / Flow | [`ProPainterMEC`](NODE_REFERENCE.md#propaintermec) | Unified ProPainter node. |

### 🐺 C2C/🧰 Core/Latent

| Node | id | What it does |
|---|---|---|
| Latent Stats Normalizer (C2C) | [`LatentStatsNormalizerC2C`](NODE_REFERENCE.md#latentstatsnormalizerc2c) | EXPERIMENTAL. |

### 🐺 C2C/🧰 Core/Layer Effects

| Node | id | What it does |
|---|---|---|
| Layer Effects (C2C) | [`LayerEffectsMEC`](NODE_REFERENCE.md#layereffectsmec) | Photoshop-style layer effects in one node: drop shadow, outer glow, gradient map, gradient overlay, colour overlay, inner glow, inner shadow and stroke. |

### 🐺 C2C/🧰 Core/Magnific

| Node | id | What it does |
|---|---|---|
| OmniScale Creation Picker | [`MagnificCreationPicker`](NODE_REFERENCE.md#magnificcreationpicker) | Browse a project or folder and reuse one of your earlier creations (image, video or audio, by content_type); the picked one fills the matching output. |
| OmniScale Generate Image | [`MagnificGenerateImage`](NODE_REFERENCE.md#magnificgenerateimage) | Generate an image from a prompt on your signed-in account; resolution choices follow the chosen model. |
| OmniScale Generate Music | [`MagnificGenerateMusic`](NODE_REFERENCE.md#magnificgeneratemusic) | Generate music from a description (genre, mood, instruments, lyrics), with or without vocals. |
| OmniScale Generate Video | [`MagnificGenerateVideo`](NODE_REFERENCE.md#magnificgeneratevideo) | Generate a video from a prompt (and optional start image); duration, resolution and aspect ratio follow the chosen model. |
| OmniScale Library Reference | [`MagnificLibraryReference`](NODE_REFERENCE.md#magnificlibraryreference) | Pick a Library asset (character, style, element or location) from your own or the public catalog to guide a generation; chain several through the chain socket. |
| OmniScale Metadata (unpack) | [`MagnificMetadata`](NODE_REFERENCE.md#magnificmetadata) | Unpack a result's metadata into plain outputs: model, prompt, seed, creation id, tool and url. |
| OmniScale Remove Background | [`MagnificRemoveBackground`](NODE_REFERENCE.md#magnificremovebackground) | Cut the subject out of an image; returns the cutout and its MASK. |
| OmniScale Retouch (inpaint) | [`MagnificRetouch`](NODE_REFERENCE.md#magnificretouch) | Edit only the masked area of an image: replace it with what the prompt says, or erase it. |
| OmniScale Save To (project/folder) | [`MagnificSaveTo`](NODE_REFERENCE.md#magnificsaveto) | Pick the project (and optionally a folder) your new creations are stored in; leave it unconnected and results go to your Personal project. |
| OmniScale Skin Enhancer | [`MagnificSkinEnhancer`](NODE_REFERENCE.md#magnificskinenhancer) | Add natural skin detail to a portrait: faithful keeps the face as it is, creative and flexible change more. |
| OmniScale Stock Picker | [`MagnificStockPicker`](NODE_REFERENCE.md#magnificstockpicker) | Search stock images and pick one from a thumbnail grid; the clicked image becomes the IMAGE output. |
| OmniScale Stock Search | [`MagnificStockSearch`](NODE_REFERENCE.md#magnificstocksearch) | Search stock images and return one result, picked by index or at random; the info output lists what else matched. |
| OmniScale Upscale Image | [`MagnificUpscaleImage`](NODE_REFERENCE.md#magnificupscaleimage) | Upscale an image 2x to 16x: creative invents new detail, precision stays faithful to the input. |
| OmniScale Upscale Video | [`MagnificUpscaleVideo`](NODE_REFERENCE.md#magnificupscalevideo) | Upscale a video clip (creative, precision or topaz mode), optionally raising the frame rate; preview runs only 12 frames. |
| OmniScale Voiceover (TTS) | [`MagnificVoiceover`](NODE_REFERENCE.md#magnificvoiceover) | Speak the given text with a voice from your account (text to speech). |

### 🐺 C2C/🧰 Core/Mask

| Node | id | What it does |
|---|---|---|
| Image Mask Editor (C2C) | [`ImageMaskEditorC2C`](NODE_REFERENCE.md#imagemaskeditorc2c) | Paint a mask over the image that actually reaches this node. |
| Mask by Name (C2C) | [`MaskByNameC2C`](NODE_REFERENCE.md#maskbynamec2c) | Type what to mask, such as person or necklace; SAM 3 finds it and returns a mask and a cut-out. |
| Mask by Touch (C2C) | [`MaskByTouchC2C`](NODE_REFERENCE.md#maskbytouchc2c) | Click or box an object; SAM 3 returns its mask and a cut-out. |
| Mask Combine (C2C) | [`MaskCombineMEC`](NODE_REFERENCE.md#maskcombinemec) | Combine any number of masks into one. |
| Mask Placement — Prompt/Ref → Place → Track | [`MaskPlacementMEC`](NODE_REFERENCE.md#maskplacementmec) | Universal mask placement: source an alpha (wire a mask, or give a text prompt + SAM model and it segments the object for you), place it with a draggable 4-corner perspective quad, and propagate across the video. |
| Mask Tools (C2C) | [`MaskToolsMEC`](NODE_REFERENCE.md#masktoolsmec) | Keyers and matte operations in one node: colour, luma and difference keys; grade (gain, gamma, clamp, invert, black / white point, lift, offset - as Nuke Grade); grow or shrink each side (left / right / up / down) with a feather; combine two mattes; gradient; grain; motion blur; edge spread; channel |
| Sectional Split Mask (Latent / Comp) | [`SectionalSplitMaskMEC`](NODE_REFERENCE.md#sectionalsplitmaskmec) | Body mask + 'don't touch' masks -> a patch-aligned LATENT regen mask (cuts only large regions) and a feathered PIXEL composite mask (cuts beads, threads, dhoti, the other actor at full resolution). |
| Sharpest Frame + Tracking Proxy | [`SharpestFrameProxyMEC`](NODE_REFERENCE.md#sharpestframeproxymec) | Finds the sharpest (least motion-blurred) frame to seed a segmenter on (SeC annotation_frame_idx), and makes a sharpened copy of the clip for TRACKING ONLY - never feed it to the generator. |

### 🐺 C2C/🧰 Core/Masks

| Node | id | What it does |
|---|---|---|
| Latent Mask Ops (C2C) | [`LatentMaskOpsC2C`](NODE_REFERENCE.md#latentmaskopsc2c) | Cleans a mask and converts it to the model's latent grid, so small protected details are not changed by coarse latent cells. |

### 🐺 C2C/🧰 Core/Model Analysis

| Node | id | What it does |
|---|---|---|
| LoRA Inspect | [`LoRAInspectorMEC`](NODE_REFERENCE.md#lorainspectormec) | Model-level LoRA report, weights only: which LoRA keys the connected model / clip would really apply (unmatched keys first), the size and rank of each change, per block, and a verdict. |
| VAE Inspect | [`VAEBlockInspectorMEC`](NODE_REFERENCE.md#vaeblockinspectormec) | Inspect a VAE's per-block weight statistics and outlier tensors, or compare two VAEs block by block (cosine similarity) - for checking merges and broken checkpoints. |

### 🐺 C2C/🧰 Core/Paint

| Node | id | What it does |
|---|---|---|
| Face Fixer | [`MECFaceFixer`](NODE_REFERENCE.md#mecfacefixer) | Auto face detection (YOLO11) + per-face crop + AI pre-upscale + context-aware sampling + smart blend with wildcard per-face prompts. |

### 🐺 C2C/🧰 Core/Pipeline

| Node | id | What it does |
|---|---|---|
| Mask + Matting | [`MaskOpsMEC`](NODE_REFERENCE.md#maskopsmec) | Production-grade segmentation + matting + AUTO-QUALITY + diagnostics in one node. |
| Mask Refiner | [`MaskRefineMEC`](NODE_REFERENCE.md#maskrefinemec) | Unified, training-free mask refinement. |

### 🐺 C2C/🧰 Core/Plate

| Node | id | What it does |
|---|---|---|
| PAR Desqueeze (C2C, anamorphic → square px) | [`PARDesqueezeMEC`](NODE_REFERENCE.md#pardesqueezemec) | Convert an anamorphic plate to SQUARE pixels before AI processing (Nuke: 4448x3840 @ PAR 1.7266 → 7680x3840 at 2:1). |
| PAR Resqueeze (C2C, back to plate) | [`PARResqueezeMEC`](NODE_REFERENCE.md#parresqueezemec) | Return an AI-processed square-pixel frame to the plate's original pixel dimensions (PAR metadata is reapplied in Nuke). |

### 🐺 C2C/🧰 Core/Pose

| Node | id | What it does |
|---|---|---|
| Foot-Anchored Pose & Mask Scale | [`FootAnchoredPoseAndMaskScaleMEC`](NODE_REFERENCE.md#footanchoredposeandmaskscalemec) | Scale ONE person's pose (e.g. |

### 🐺 C2C/🧰 Core/Preview

| Node | id | What it does |
|---|---|---|
| Video Comparer — Player + Wipe/Diff/Scopes | [`VideoComparerC2C`](NODE_REFERENCE.md#videocomparerc2c) | Nuke-grade A/B comparer for image / video / EXR / audio. |
| Video Frame Player | [`VideoFramePlayerMEC`](NODE_REFERENCE.md#videoframeplayermec) | Video scrubber + drag-crop + integrated resize. |

### 🐺 C2C/🧰 Core/Prompt Relay

| Node | id | What it does |
|---|---|---|
| Prompt Relay Advanced Options | [`PromptRelayAdvancedOptionsC2C`](NODE_REFERENCE.md#promptrelayadvancedoptionsc2c) | Optional per-stream tuning for the Prompt Relay encoders. |
| Prompt Relay Encode | [`PromptRelayEncodeC2C`](NODE_REFERENCE.md#promptrelayencodec2c) | Unified Prompt Relay encoder (native / smart / kijai). |
| Prompt Relay Restore (Kijai) | [`PromptRelayRestoreKijaiC2C`](NODE_REFERENCE.md#promptrelayrestorekijaic2c) | Undo a Prompt Relay (Kijai) patch — restores the original cross_attn.forward. |

### 🐺 C2C/🧰 Core/Render Farm

| Node | id | What it does |
|---|---|---|
| C2C Farm Cluster Status | [`C2C_ClusterStatus`](NODE_REFERENCE.md#c2c_clusterstatus) | Live render-farm capacity (queue depth, VRAM, reachability) as JSON. |
| C2C Farm Job History (Audit Log) | [`C2C_JobHistory`](NODE_REFERENCE.md#c2c_jobhistory) | Render-farm audit log: per-user/status stats + recent jobs table. |
| C2C Farm Submit — Remote Render | [`C2C_Submit`](NODE_REFERENCE.md#c2c_submit) | Dispatch a full workflow JSON to a remote ComfyUI render-farm backend. |

### 🐺 C2C/🧰 Core/SAM

| Node | id | What it does |
|---|---|---|
| SAM Mask Generator — Points + BBox + Text | [`SAMMaskGeneratorMEC`](NODE_REFERENCE.md#sammaskgeneratormec) | Generate masks using SAM with point + bounding box prompts, iterative refinement, and VRAM offload support. |
| SAM Model Loader — SAM2.1 / SAM3 | [`SAMModelLoaderMEC`](NODE_REFERENCE.md#sammodelloadermec) | Load SAM 2.1 or SAM 3 model. |
| SAM Multi-Mask Picker — 3 candidates + scores | [`SamMultiMaskPickerMEC`](NODE_REFERENCE.md#sammultimaskpickermec) | Run SAM inference to get 3 candidate masks with confidence scores. |

### 🐺 C2C/🧰 Core/Sampling

| Node | id | What it does |
|---|---|---|
| AsymFlow Sampler Patch (Lakonik signal-shift) | [`AsymFlowSamplerPatch`](NODE_REFERENCE.md#asymflowsamplerpatch) | Replace the model's flow-matching schedule with AsymFlow's shifted-signal-ratio mapping (sigma = shift*t/(1+(shift-1)*t)). |
| C2C Frequency-Energy CFG (experimental) | [`C2C_FreqEnergyCFG`](NODE_REFERENCE.md#c2c_freqenergycfg) | EXPERIMENTAL. |

### 🐺 C2C/🧰 Core/Segmentation

| Node | id | What it does |
|---|---|---|
| LocateAnything Grounding (MEC) | [`LocateAnythingGroundingMEC`](NODE_REFERENCE.md#locateanythinggroundingmec) | Find things in an image by describing them in words - 'the person on the left', 'red car', 'coffee cup' - and get back bounding boxes. |
| LocateAnything → SAM Prompt (MEC) | [`LocateAnythingToSAMMEC`](NODE_REFERENCE.md#locateanythingtosammec) | Turn bounding boxes into filled rectangles a SAM node can take as box prompts. |
| Segment (C2C) | [`SegmentC2C`](NODE_REFERENCE.md#segmentc2c) | Find objects by words, clicks or boxes with ComfyUI's own SAM 3 / 3.1 and get one mask per object plus their union and boxes. |
| Semantic Segment — Face / Clothes Parsing | [`SemanticSegmentMEC`](NODE_REFERENCE.md#semanticsegmentmec) | Semantic face / clothes parsing using SegFormer. |

### 🐺 C2C/🧰 Core/Stabilization

| Node | id | What it does |
|---|---|---|
| Video Stabilizer | [`VideoStabilizerMEC`](NODE_REFERENCE.md#videostabilizermec) | Classic feature tracking, RAFT optical flow or OpenCV dense flow, with presets. |

### 🐺 C2C/🧰 Core/Temporal

| Node | id | What it does |
|---|---|---|
| Fluid Shot Decoder (Restore Timing) | [`FluidShotDecoderMEC`](NODE_REFERENCE.md#fluidshotdecodermec) | Selects exactly the frames that correspond to the ORIGINAL input frames using the encoder's TIMEMAP — restores the original frame count and slow-to-fast pacing. |
| Fluid Shot Encoder (Temporal Normalizer) | [`FluidShotEncoderMEC`](NODE_REFERENCE.md#fluidshotencodermec) | Analyzes optical-flow speed and inserts in-between frames on fast sections so motion per frame is constant — safe for Wan-style AI video. |

### 🐺 C2C/🧰 Core/Text

| Node | id | What it does |
|---|---|---|
| Prompt Library & Batch Each (Pixaroma/C2C) | [`PromptLibraryC2C`](NODE_REFERENCE.md#promptlibraryc2c) | Keeps a list of prompts and sends out one, a random one or all of them, with a style, prefix and suffix. |

### 🐺 C2C/🧰 Core/Tiling

| Node | id | What it does |
|---|---|---|
| Identity Lock — refine without moving | [`IdentityLockMEC`](NODE_REFERENCE.md#identitylockmec) | Refine every pixel without letting anything move. |
| Tile Merge | [`TileMergeMEC`](NODE_REFERENCE.md#tilemergemec) | Blend the tiles back into one clip, in float32, with no seam. |
| Tile Plan | [`TilePlanMEC`](NODE_REFERENCE.md#tileplanmec) | Decide the tiles once for a whole clip. |
| Tile Split | [`TileSplitMEC`](NODE_REFERENCE.md#tilesplitmec) | Split a clip into overlapping tiles, emitted as a batch so any refiner can process them. |

### 🐺 C2C/🧰 Core/Utils

| Node | id | What it does |
|---|---|---|
| Folder Version Control (check / set) | [`FolderVersionControl`](NODE_REFERENCE.md#folderversioncontrol) | Check or set the version counter for a label/date folder. |
| Folder Version Incrementer | [`FolderIncrementer`](NODE_REFERENCE.md#folderincrementer) | Auto-incrementing per-label / per-date version counter. |
| Folder Version Variant (per output) | [`FolderVersionVariant`](NODE_REFERENCE.md#folderversionvariant) | Give one output its own prefix or suffix while keeping the version the Folder Version Incrementer decided. |
| Parameter History | [`ParameterHistoryMEC`](NODE_REFERENCE.md#parameterhistorymec) | Query the parameter history database. |

### 🐺 C2C/🧰 Core/VAE

| Node | id | What it does |
|---|---|---|
| VAE Merge | [`VAEMergeMEC`](NODE_REFERENCE.md#vaemergemec) | Merge 2 or 3 VAEs with 13 strategies (weighted_sum, sigmoid, geometric, slerp, dare_ties, …). |

### 🐺 C2C/🧰 Core/VFX

| Node | id | What it does |
|---|---|---|
| Flow-DiT Pro Guidance & Edit Lock (C2C) | [`FlowDiTProTunerC2C`](NODE_REFERENCE.md#flowditprotunerc2c) | Tunes a flow-matching model for editing: guidance, sigma shift and a per-pixel edit lock, by preset or by hand. |
| Optical Bokeh / Depth Defocus Pro (C2C) | [`OpticalDefocusProC2C`](NODE_REFERENCE.md#opticaldefocusproc2c) | Blurs like a lens out of focus, over the whole picture, by mask or by depth. |
| Optical Flow Re-Vector (MEC) | [`OpticalFlowMEC`](NODE_REFERENCE.md#opticalflowmec) | Dense optical flow re-vector. |
| Optical Lens Distort / Undistort (C2C) | [`OpticalLensDistortC2C`](NODE_REFERENCE.md#opticallensdistortc2c) | Adds or removes lens distortion and colour fringing, for a picture and its mask. |
| VFX 2D Beauty Skin Soften & Surface Blend Pro (Rust 32f / C2C) | [`VFXBeautySkinPrepC2C`](NODE_REFERENCE.md#vfxbeautyskinprepc2c) | Smooths blotches and uneven skin tone while keeping pores and grain. |
| VFX 3D/Look-Dev Creature Finish (C2C) | [`VFXLookDevFinishC2C`](NODE_REFERENCE.md#vfxlookdevfinishc2c) | Final touches for a composited element: matches the plate's sharpness and shadows, and adds skin light scatter, fine surface detail and light wrap. |
| VFX Click Clean-Plate Pro (Rust 32f / C2C) | [`VFXCleanPlateProC2C`](NODE_REFERENCE.md#vfxcleanplateproc2c) | Removes wires, markers, blemishes or objects chosen by mask or click. |
| VFX Element/Face Replace Prep Pro (C2C) | [`VFXElementReplacePrepC2C`](NODE_REFERENCE.md#vfxelementreplaceprepc2c) | Crops the plate and the reference around the part to replace, so the model works on it at a higher resolution. |
| VFX Element/Face Seamless Composite Pro (C2C) | [`VFXElementCompositeProC2C`](NODE_REFERENCE.md#vfxelementcompositeproc2c) | Puts an edited crop back into the full plate: corrects a small shift, matches colour and grain, and blends the seam. |
| VFX Face/Creature Anatomy Guide Pro (C2C) | [`VFXAnatomyAlignGuideC2C`](NODE_REFERENCE.md#vfxanatomyalignguidec2c) | Fits a reference face or element onto the plate's face by its landmarks, matches its colour, and returns a guide picture for the edit model. |

### 🐺 C2C/🧰 Core/Vault

| Node | id | What it does |
|---|---|---|
| C2C Vault (protected subgraph) | [`C2C_SecureSubgraph`](NODE_REFERENCE.md#c2c_securesubgraph) | A C2C Vault: a subgraph whose inside is encrypted. |
| C2C Vault (protected subgraph, saves) | [`C2C_SecureSubgraphOutput`](NODE_REFERENCE.md#c2c_securesubgraphoutput) | A C2C Vault: a subgraph whose inside is encrypted. |
| C2C Vault — Locked (password to run) | [`C2C_VaultLocked`](NODE_REFERENCE.md#c2c_vaultlocked) | Run a password-locked subgraph. |
| C2C Vault — Sealed (runs without password) | [`C2C_VaultSealed`](NODE_REFERENCE.md#c2c_vaultsealed) | Sealed subgraph - RUNS WITHOUT A PASSWORD, so you can hand a workflow to someone and they just use it. |
| Vault input (edit view) | [`C2C_VaultEditInput`](NODE_REFERENCE.md#c2c_vaulteditinput) | A vault input in the vault's edit view. |
| Vault output (edit view) | [`C2C_VaultEditOutput`](NODE_REFERENCE.md#c2c_vaulteditoutput) | A vault output in the vault's edit view. |

### 🐺 C2C/🧰 Core/Video

| Node | id | What it does |
|---|---|---|
| AV Handles — Add / Trim | [`AVHandlesMEC`](NODE_REFERENCE.md#avhandlesmec) | Add repeated frames at the head (or tail) to stabilise a video model, then trim exactly those back off afterwards — without retyping the number. |
| Load Images Path (C2C) | [`LoadImagesPathC2C`](NODE_REFERENCE.md#loadimagespathc2c) | Load a folder of numbered images as frames, in name order, with a cap, a skip and every-Nth selection; pick an EXR layer by name, and read what the folder holds (patterns, frame ranges, missing frames) in sequence_report. |
| Load Video (C2C) | [`LoadVideoC2C`](NODE_REFERENCE.md#loadvideoc2c) | Load a video, an image sequence or an EXR sequence as frames - streamed, not decoded all at once - with VHS-style frame rate, size, cap, skip and every-Nth controls, audio, alpha as a mask, and a frame map back to the source frame numbers. |
| Mask Track — Motion/Propagate/Anchor/Consistency/Stabilize | [`MaskTrackerMEC`](NODE_REFERENCE.md#masktrackermec) | Unified video-mask tracker. |
| Save Video (C2C) | [`SaveVideoC2C`](NODE_REFERENCE.md#savevideoc2c) | Save an IMAGE batch as H.264/H.265/ProRes/DNxHR/FFV1/WebM/GIF/WebP or 16-bit PNG / EXR sequences. |
| Video Info (C2C) | [`VideoInfoC2C`](NODE_REFERENCE.md#videoinfoc2c) | Read a loader's video_info as numbers: the source file's frame rate, frame count, duration (s) and size, and the same for what was actually loaded (after skipping, caps and resizing). |

### 🐺 C2C/🧰 Core/Viewer helpers

| Node | id | What it does |
|---|---|---|
| Viewer helper: Detect | [`C2CViewerDetect`](NODE_REFERENCE.md#c2cviewerdetect) | Viewer helper (hidden): finds objects on one frame (text, points or boxes) for the Mask + Matting viewer and writes one mask per object. |
| Viewer helper: Plate Proxy | [`C2CViewerPlateProxy`](NODE_REFERENCE.md#c2cviewerplateproxy) | Viewer helper (hidden): writes the plate as proxy frames (at most 960 px, at most 240 frames) for the Mask + Matting viewer. |
| Viewer helper: Result | [`C2CViewerResult`](NODE_REFERENCE.md#c2cviewerresult) | Viewer helper (hidden): writes the rendered alpha and the plate as proxy frames and measures QC for the Mask + Matting viewer. |

### 🐺 C2C/🧰 Core/Workflow

| Node | id | What it does |
|---|---|---|
| Group Switch Dashboard (Pixaroma/C2C) | [`GroupSwitchDashboardC2C`](NODE_REFERENCE.md#groupswitchdashboardc2c) | Switches the workflow's groups on, off or solo from one panel, and saves the combinations as scenes. |
| Rich Note & Checklist (Pixaroma/C2C) | [`RichNoteC2C`](NODE_REFERENCE.md#richnotec2c) | A note card for the workflow, written in Markdown. |

## Fix 2026-12-08: no startup hang on Linux keyrings

On Linux, ComfyUI could hang forever at startup when the Python `keyring` package was installed but the system keyring could not answer, for example over SSH or while it was locked. The pack no longer reads the keyring while it loads. Every keyring call now gives up after 2 seconds (change with `C2C_KEYRING_TIMEOUT`) and falls back to the environment variable or the encrypted secrets file. Measured on Ubuntu 24.04 over SSH: before, startup stopped for 39 minutes; after, ComfyUI was up in 23 seconds.

## Fixes 2026-12-09: Mask + Matting ONYX controls, Image Mask Editor frames

- **Mask + Matting**: `bidirectional_merge` and `object_order` can now be reached. With `pipeline` = onyx they show in All settings, under Video. They were folded away in every mode before.
- **Image Mask Editor**: the editor gets the frames from the last run again. Recording them failed on every run ("Inference tensors do not track version counter"), so the editor had no frames to show. Frame and thumbnail URLs now go through ComfyUI's API base, so they also work when ComfyUI is served under a sub-path. A frame request that fails is reported as an error instead of being drawn as an image. A change in image or mask size always re-runs the node.

## Editor window pilot 2026-12-10: Mask Placement

- **Open editor (Mask Placement)**: a new "Open editor" button, and the command "C2C: Open editor window for the selected node" (Alt+Shift+J), open the quad editor in a large window. Save writes the placement once (one undo step); Cancel or Esc puts back exactly what the node had. If the node was deleted while the window was open, nothing is written and the window says so. The button is not saved, so existing workflows load unchanged.
- **Mask Placement in Nodes 2.0**: the on-node editor stays inside its own slot. It used to grow past the node's bottom edge, with the Open editor button and the "More:" row drawn on top of it.
- **Mask + Matting viewer, fullscreen**: works in Nodes 2.0. Before, the button covered the page with an empty screen. On screens shorter than about 950 px the bottom controls now stay visible. The fullscreen background now follows the C2C palette.

## Fixes 2026-12-09: Identity Lock, SAM Model Loader, Vault buttons, Video Frame Player height

- **Identity Lock (IdentityLockMEC)**: runs again on the images ComfyUI passes between nodes. Its blur cache read a version counter those images do not have, so every run stopped with "Inference tensors do not track version counter". Results are unchanged.
- **SAM Model Loader (MEC)**: a SeC checkpoint picked from the list now stops with a plain message (pick a sam2.1 or sam3 file, or use Mask + Matting with the SeC engine) instead of an unrelated "needs the sam2 package" error.
- **C2C Vault, Locked and Sealed**: the buttons on the node are real buttons in the Vault style (they were bare text), a press on them no longer reaches the canvas behind, and Edit is hidden on an empty vault.
- **Video Frame Player**: the frame area is capped at half the node's width (the clip is letterboxed into it), so a new node is about 910 px tall instead of about 1250 px and fits a 1000 px window at 100 % zoom. Widening the node still makes the player bigger. Outputs and saved values are unchanged.

## Fixes 2026-12-10: PyAV 19 and OpenCV 5, settings read fresh

- **Load Video (C2C) info and the video reports**: work with PyAV 19, which dropped an option the pack used to read file tags; stream, tag and packet details failed before. Tag bytes that cannot be decoded are dropped, as before.
- **Load Video, ProRes on PyAV 19**: the file's colour tags (for example bt709) are kept; the new decoder clears them after the first frame.
- **Video Comparer**: the labels on the change report work with OpenCV 5, which draws text on 8-bit images only, and the dark outline lines up with the white text. Output with OpenCV 4 is unchanged.
- **C2C settings**: two quick saves of the settings file that carry the same file time are both picked up, instead of the first one sticking.

## Added 2026-12-10: Mask Track and Face Fixer without model weights

- **Mask Track**: `stabilize_temporal_mode` has a new choice, `dis_flow`. It smooths the mask along OpenCV's classical optical flow, so it needs no weights. It is approximate, unreliable on very fast motion and motion blur, and takes about 2 s per 1080p frame on the CPU. `raft_flow` uses it when the RAFT weights are missing or cannot be downloaded, and says so in `warning`, `metric` and `info_json`.
- **Face Fixer**: new detector choice `classical_haar` (OpenCV Haar cascades, no weights). It is approximate: in local picture tests it missed about one face in ten, mostly sunglasses, closed eyes, hard light and profiles, and it sometimes takes another object for a face.
- **Load Video (C2C)**: a file whose title or other tags are not UTF-8 now loads instead of failing.
- **Faster start on slow or broken DNS**: the pack no longer imports `ultralytics` while ComfyUI starts; that import looked up an internet address. With a simulated 10 s DNS timeout the pack loads in 12-13 s instead of 32 s.
- **C2C settings**: more nodes now pick up two quick saves of the settings file that carry the same file time.

Defaults and saved workflows are unchanged.

## Fixes 2026-12-11: copied mask editors, VAE crash, page load, re-runs

- **VAE Merge (MEC)** and the multi-GPU VAE copy no longer share memory with the original VAE. This could end the whole
  ComfyUI process when memory was freed after a merge.
- **Image Mask Editor**: a copied or pasted node gets its own masks and video keyframes, also when it is pasted into a
  subgraph. Painting in the copy no longer changes the original. An older workflow in which two editors share one set
  of masks gets a separate copy for one of them when it loads.
- **Video Mask Editor**: opens behind a resize node and inside a subgraph whose video loader is outside. When a run is
  needed first, *Run once* does it and says why if it stops. The "Running" message closes by itself.
- **No re-run without a change**: a hidden seed (Image Mask Editor, MaskOps, Mask Tools, Nano Banana, Magnific) stays as it is while
  nothing reads it, so the node and everything after it stay cached and a paid request is not repeated by accident.
  This also works for MaskOps inside a subgraph.
- **Opening the page** no longer makes an older ComfyUI-Manager run an update check in every installed pack (issue #5).
- **Nodes 2.0**: new nodes are saved with the height they are shown with, the points editor stays in its own row in a
  subgraph, and the **?** button sits in the node header.
- The missing-input mark is a ring on the socket, only on required inputs. An empty Video Frame Player shows only its
  empty state. A model download says *done* only when the model is listed. Five example workflows have no overlapping
  nodes any more.
- **Render farm**: your own users go into `renderfarm/config/users.local.json` (not in git). The shipped `users.json`
  holds only the example user `farm_admin`. If you used a name from the shipped file, add it to your local file.

## Color Match (C2C) and Keep Detail (C2C): new methods (2026-12-21, L9.627)

Old workflows give the same pixels: every new option is appended and off by default. Numbers below are from
synthetic tests on CPU (no real footage yet).

- **kept_edit_drift**: undoes an edit's exposure/tint drift, learned from the pixels the edit kept. On SDR it ties
  AusBoss's kept match for a drift in linear RGB (error 0.0170 vs 0.0171) and loses for a drift in AusBoss's own
  CIELAB (0.0159 vs 0.0025). It wins clearly only on HDR: values above 1 survive (error on those pixels 0.016-0.018
  vs AusBoss 0.21, which clips). For a plain per-channel exposure or white-balance drift, mkl or linear_gain_offset
  fit better.
- **reinhard_lab** keeps HDR: a frame with values outside 0..1 now takes its statistics from the unclipped
  picture (HDR -1 EV tests: mean error 0.17-0.40 old, now 2e-5 or less; the largest errors left sit on very dark pixels). Frames inside 0..1 give the old output exactly.
  The change-over is gradual: one pixel at 1.0001 moves the rest of the frame by at most 0.0005.
- **guided_relight** (experimental): moves the reference's soft light onto the target and keeps the target's
  texture (texture strength 0.975-1.008x over 312 mask/radius/strength cases, 0.986-1.006x at default settings, also with the key light on the opposite side, and 1.00x with
  preserve_highlights on). The light change is smoothed over about spatial_radius_px, so it also spreads that far
  across silhouettes. With a mask_region the light is learned there and extended smoothly over the whole frame (no
  seam). A reference that differs only in exposure leaves saturation unchanged (1.00x).
- **uv_correspondence** (experimental) needs a uv_map (ST map). Without one it passes the target through unchanged
  (same batch size as the other methods, clamp honoured) and writes a warning to the console.
- **skin_texture_match** (experimental, Keep Detail): on a video batch the source texture level is smoothed and
  restarts on a shot change (texture level, colour or layout change); the edit's own jitter is removed every frame
  (output jitter 0.0015 vs 0.0244 before this fix). The smoothing lags a slow texture change (on a slow
  ramp the last frame trails the source by about 10-17 % in the direction of the change). For a batch of unrelated stills turn the new `skin_temporal_smooth` off.
- The three old Keep Detail modes give exactly the old output (also with linear_light on long batches). The new
  modes pass NaN/Inf pixels through untouched; the old modes keep their old handling.

## Merged and removed nodes

These ids were folded into the nodes above (or moved to another pack). A saved workflow that uses one loads with the replacement node, its links and values carried over (ComfyUI's node replacement; C2C also migrates API prompts).

| Old id | Now |
|---|---|
| `BackgroundRemoverMEC` | `MaskOpsMEC` |
| `BatchVersionManagerMEC` | `FolderIncrementer` |
| `BBoxSmooth` | `MaskTrackerMEC` |
| `C2CACESTonemap` | `NukeMax_HDRToneMap` |
| `C2CColorSpaceConvert` | `ColorSpaceConvertMEC` |
| `DimensionsSnapMEC` | `AspectPresetMEC` |
| `DrawShapeMEC` | `ImageMaskEditorC2C` |
| `EdgeSpreadMEC` | `MaskToolsMEC` |
| `ImageBatchSplitMEC` | `ImageBatchSliceMEC` |
| `InpaintMaskPrepareMEC` | `InpaintCropProMEC` |
| `InpaintPasteBackMEC` | `InpaintStitchProMEC` |
| `LayerEffectColorOverlayMEC` | `LayerEffectsMEC` |
| `LayerEffectDropShadowMEC` | `LayerEffectsMEC` |
| `LayerEffectGradientMapMEC` | `LayerEffectsMEC` |
| `LayerEffectGradientOverlayMEC` | `LayerEffectsMEC` |
| `LayerEffectInnerGlowMEC` | `LayerEffectsMEC` |
| `LayerEffectInnerShadowMEC` | `LayerEffectsMEC` |
| `LayerEffectOuterGlowMEC` | `LayerEffectsMEC` |
| `LayerEffectStrokeMEC` | `LayerEffectsMEC` |
| `LoadEXRMEC` | `NukeMax_EXRSequenceLoad` |
| `LoadVideoPathC2C` | `LoadVideoC2C` |
| `LuminanceKeyerMEC` | `MaskToolsMEC` |
| `MaskAreaProbeMEC` | `ImageStatsProbeMEC` |
| `BBoxCrop`, `BBoxFromMask`, `BBoxPad`, `BBoxToMask` | `MaskToolsMEC` |
| `MaskBatchCombineMEC` | `MaskToolsMEC` |
| `MaskCompositeAdvanced` | `MaskCombineMEC` |
| `MaskDrawFrame` | `ImageMaskEditorC2C` |
| `MaskEditMEC` | `MaskToolsMEC` |
| `MaskFromColorMEC` | `MaskToolsMEC` |
| `MaskGradientMEC` | `MaskToolsMEC` |
| `MaskGrainMEC` | `MaskToolsMEC` |
| `MaskMattingMEC` | `MaskOpsMEC` |
| `MaskMath` | `MaskToolsMEC` |
| `MaskMotionBlurMEC` | `MaskToolsMEC` |
| `MaskPreviewOverlay` | `MaskToolsMEC` |
| `MaskPropagateVideo` | `MaskTrackerMEC` |
| `MaskTemporalMEC` | `MaskTrackerMEC` |
| `MaskTransformXY` | `MaskToolsMEC` |
| `MECAdvancedPaintCanvas` | `ImageMaskEditorC2C` |
| `MECBuilderSampler` | `KSampler` |
| `MECContextInpainter` | `InpaintStitchProMEC` |
| `MECToneRefiner` | `NukeMax_Grade` |
| `MotionMaskTrackerMEC` | `MaskTrackerMEC` |
| `PointsMaskEditor` | `ImageMaskEditorC2C` |
| `PromptRelayEncodeKijaiC2C` | `PromptRelayEncodeC2C` |
| `PromptRelayEncodeSmartC2C` | `PromptRelayEncodeC2C` |
| `ProPainterTemporalMEC` | `ProPainterMEC` |
| `SAMViTMattePipelineMEC` | `MaskOpsMEC` |
| `SaveEXRMEC` | `NukeMax_EXRSequenceSave` |
| `SeCMatAnyonePipelineMEC` | `MaskOpsMEC` |
| `ShuffleMEC` | `MaskToolsMEC` |
| `SmartImageCropMEC` | `InpaintCropProMEC` |
| `SmartImageStitcherMEC` | `InpaintStitchProMEC` |
| `SplineMaskEditorMEC` | `ImageMaskEditorC2C` |
| `SplineMaskMEC` | `ImageMaskEditorC2C` |
| `SplineMaskTrackerMEC` | `MaskTrackerMEC` |
| `SplinePathFlowMaskMEC` | `ImageMaskEditorC2C` |
| `TclParseMEC` | `NukeMax_NkScriptParse` |
| `TclSerializeMEC` | `NukeMax_NkScriptSerialize` |
| `TemporalAnchorMEC` | `MaskTrackerMEC` |
| `TemporalConsistencyCheckerMEC` | `MaskTrackerMEC` |
| `VAECleanMEC` | `C2CVAEQualityDecode` |
| `VAELatentInspectorMEC` | `ImageStatsProbeMEC` |
| `VAESimilarityAnalyserMEC` | `VAEBlockInspectorMEC` |
| `VectorRotoMEC` | `ImageMaskEditorC2C` |
| `VideoFrameExtractorMEC` | `ImageBatchSliceMEC` |
| `VideoMaskEditorMEC` | `ImageMaskEditorC2C` |
| `VideoStabilizerAutoMEC` | `VideoStabilizerMEC` |
| `VideoStabilizerClassicMEC` | `VideoStabilizerMEC` |
| `VideoStabilizerFlowMEC` | `VideoStabilizerMEC` |
| `InsightStatusMEC` | removed: per-node time and memory show as the Insight badges under each node. |
| `IntegrityStatusMEC` | removed: the integrity report is in the Diagnostics sidebar, Integrity tab. |

## Feature notes

In-depth notes on the larger nodes (hand-written; parameters are in NODE_REFERENCE.md).

- **Node Identity** (2026-11-20, front end only, no new node): hide or show every node title (Alt+Shift+T, or per
  node from the right-click menu) and give nodes short unique names worked out from the graph, such as
  `SDXL · Initial Generation` or `PROMPT · Positive`, with a preview before anything changes. Names and the original
  titles are saved in the workflow; what runs is unchanged. The admin (the ComfyUI page on this machine) sets the
  rules and can lock names. See [docs/node-identity.md](docs/node-identity.md).
- **Lock parameter values** and **vault access keys** (2026-11-21, no new node, saved workflows and vaults
  unchanged). Right-click a node, a selection or a group: **🔒 Lock parameter values…** encrypts the values of its
  widgets in the workflow with a password that never leaves your browser (PBKDF2-SHA256 600 000 + AES-256-GCM). The
  nodes stay where they are, with their wires; a card on each says how many values are locked. A run asks for the
  password once per browser tab; ComfyUI's history, the image metadata and the queue view show `<locked>` instead
  of the values. Works in both renderers, inside subgraphs, and survives save, reload, copy-paste and undo.
  Sealed vaults can now **require an access key**: in **👥 Manage installations & editors…** turn it on, then issue
  keys signed by your installation, each for chosen installations and valid until a date. The recipient enters the
  key once (right-click the vault › **🎫 Enter access key…**, or the dialog that opens when a run is refused).
  Everything works offline; revoking stops old keys from opening new copies, and expiry ends the copies people
  already have. See [docs/vault_howto.md](docs/vault_howto.md) sections 8 and 9.
- **C2C Vault hardening** (2026-11-21): opening a vault for editing or managing its access now counts wrong passwords (5 tries, then a 5-minute wait), the same as running a Locked vault; two-factor setup and reset answer only the ComfyUI page on this machine; a renamed vault keeps its name when you open it.
- **C2C Vault: lock a selection in one step** (2026-11-20, front end only, saved vaults unchanged): select nodes or
  a group and press **Alt+Shift+L**, the lock button in the selection toolbox, or right-click a node and choose
  **Lock as C2C Vault** / **Seal as C2C Vault**. One dialog names the vault, picks who can run it and takes the
  password; the selection becomes a subgraph and is locked in the same undo step (no "Convert to Subgraph" first).
  Every Vault dialog and the vault node's body were redesigned: a status card shows Sealed / Locked / Portable, the
  inner node count and this tab's run state; errors stay in the dialog in plain words. See
  [docs/vault_howto.md](docs/vault_howto.md).

#### SAM Model Loader (MEC)

Loads SAM 2.1 / SAM 3 checkpoints with optional VRAM offload.

| Parameter | Default | Description |
|-----------|---------|-------------|
| `model_name` | — | Checkpoint filename (auto-listed from `models/sams/` and `models/sam2/`) |
| `model_type` | `auto` | Force type: `sam2.1`, `sam3`, or `auto` |
| `device` | `cuda` | `cuda` / `cpu` |
| `offload_to_cpu` | `false` | Keep model on CPU, move to GPU only during inference (saves ~2–4 GB VRAM) |
| `dtype` | `float16` | `float16` / `bfloat16` / `float32` |
| `allow_download` | `false` | Download a missing `[download] ...` checkpoint into `models/sam2/`. Off: an installed copy anywhere ComfyUI knows is used; none gives the labelled model-free stand-in |

**Output:** `SAM_MODEL` — connect to SAM Mask Generator, SAM Multi-Mask Picker, or Mask + Matting (`sam_model`, backend SAM + ViTMatte). It
carries `model_status`.

---

#### SAM Mask Generator (MEC)

Runs SAM 2.1 / SAM 3 inference with point + bbox prompts, iterative refinement, and auto-negative point sampling.

| Parameter | Default | Description |
|-----------|---------|-------------|
| `image` | — | Input image |
| `sam_model_name` | `none` | SAM 2.1 / SAM 3 checkpoint, loaded by this node |
| `sam_model` | (optional) | A SAM model from another node; used instead of `sam_model_name` |
| `points_json` | `""` | `[{"x":int, "y":int, "label":1}, ...]` |
| `bbox_json` | `""` | `[x1, y1, x2, y2]` |
| `multimask` | `true` | Return 3 candidate masks |
| `mask_index` | `0` | Which candidate (0–2) to use |
| `refine_iterations` | `1` | Iterative SAM passes (each tightens boundaries) |
| `auto_negative_points` | `0` | Sample N negative points from outside the mask |
| `allow_download` | `false` | Allow its text-grounding model to download if missing |

**Outputs:** `masks`, `best_score`, `info`

**Editor window (2026-12-07, L9.462 slice 1):** the **⤢ Open editor window** button in the node's points toolbar opens
the points and boxes full size. It writes only `points_json`, `bbox_json` and `bboxes_json` (same formats as the
in-node editor). Keys: **W / P / R** pick / points / boxes (**B / E** brush / erase are not used by this node yet),
**F / 1** fit / 100%, **X** flip the selected prompt between positive and negative, **Del** delete, **Ctrl+Z**
undo, **Space** + drag pan, **Enter** apply, **Esc** cancel. Cancel (or a click outside) leaves the workflow unchanged.

---

#### SAM Multi-Mask Picker (MEC)

Run SAM inference and view **all 3 candidate masks** side-by-side with IoU scores. An interactive JS widget renders thumbnails — click a mask or press **1** / **2** / **3** to select it instantly.

**How it works:** SAM always outputs 3 masks ranked by confidence. Instead of guessing which `mask_index` is best, this node shows all three with quality scores and lets you pick visually. Works with SAM 2.1 and SAM 3 (or the labelled model-free stand-in when no SAM model is installed).

| Parameter | Default | Description |
|-----------|---------|-------------|
| `image` | — | Input image |
| `model_name` | — | SAM model (SAM 2.1 / SAM 3, auto-listed) |
| `points_json` | `[{"x":256,"y":256,"label":1}]` | Point prompts JSON |
| `bbox_json` | `""` | Optional bounding box `[x1,y1,x2,y2]` |
| `precision` | `fp32` | `fp32` / `fp16` / `bf16` |
| `selected_index` | `0` | Which candidate (0–2) — updated by widget click |
| `sam_model` | (optional) | Pre-loaded SAM model from SAM Model Loader |
| `bbox` | (optional) | BBox from BBox pipeline (overrides `bbox_json`) |
| `allow_download` | `false` | Download the SAM checkpoint if it is not installed |

**Outputs:** `selected_mask`, `all_masks` (3×H×W), `selected_index`, `scores` (JSON), `info` (with `model_status`)

> **Who is it for?** When SAM gives you 3 options and you don't know which is best — see them all at once, pick with one click, and pipe the winner downstream.

---

#### SAM + ViTMatte (a backend of Mask + Matting)

End-to-end pipeline: **SAM coarse segmentation → iterative refinement → neural alpha matting**. Since L7.65 P05 this is
Mask + Matting (`MaskOpsMEC`) with `backend` = `SAM + ViTMatte`; saved SAM + ViTMatte Pipeline nodes migrate into it
when a workflow loads, with the same results. Pick the SAM model in `sam_model_name`.

| Parameter | Default | Description |
|-----------|---------|-------------|
| `sam_iterations` | `2` | Iterative SAM passes |
| `sam_refine_method` | `auto` | `auto` / `vitmatte` / `guided_filter` / `multi_scale_guided` / `color_aware` / `laplacian_blend` |
| `sam_edge_radius` | `12` | Pixels around edges to refine |
| `sam_detail_preservation` | `0.85` | Fine detail retention (hair, fur, lace) |
| `sam_edge_contrast` | `1.0` | Edge sharpness boost (>1 = sharper) |
| `fill_holes_enabled` | `true` | Fill holes inside mask |
| `min_region_size` | `64` | Remove noise < N pixels |

**Outputs (Mask + Matting):** `alpha` (was refined_mask), `mask` (coarse_mask), `edge_mask`, `preview`, `bbox`
(detected_bbox, still `[x, y, w, h]` in this backend), `score` (best SAM score), `info`, plus `foreground` and the other
Mask + Matting outputs.

**Pipeline stages:**
1. SAM coarse mask from point/bbox prompts
2. Iterative refinement (re-run SAM with mask-derived prompts)
3. Edge-aware matting (ViTMatte / guided filter / LAB color)
4. Edge contrast boost
5. Post-processing (hole fill, small region removal)

---

#### SeC + MatAnyone2 (a backend of Mask + Matting)

End-to-end pipeline: **segmentation → MatAnyone2 temporal alpha matting**. A SeC model choice currently segments with
SAM 3 + text prompt: the SeC engine ships in the pack (`nodes/sec_engine`, L7.90) but is not wired into this backend
yet (L9.152). Since L7.65 P05 this is Mask +
Matting (`MaskOpsMEC`) with `backend` = `SeC + MatAnyone2`; saved SeC + MatAnyone2 Pipeline nodes migrate into it
when a workflow loads, with the same results.

| Parameter | Default | Description |
|-----------|---------|-------------|
| `sec_model` | — | SeC / SAM2 / SAM3 model selector |
| `sec_text_prompt` | `""` | Text description of target object (e.g. "cat", "person in red"); a wired `text_prompt` wins |
| `sec_matting_backend` | `auto` | `auto` / `matanyone2` / `vitmatte_small` / `vitmatte_base` |
| `sec_edge_radius` | `15` | Edge refinement radius in pixels |
| `sec_n_warmup` | `5` | MatAnyone2 warmup frames (more = better temporal init) |
| `sec_edge_refine_method` | `none` | Optional post-matting refinement: `vitmatte` / `guided_filter` / `multi_scale_guided` |
| `fill_holes_enabled` | `true` | Fill interior holes in alpha |
| `min_region_size` | `64` | Remove isolated regions < N pixels |
| `auto_download` | `false` | Download the segmentation / matting models if they are not installed |

**Outputs (Mask + Matting):** `foreground` (was rgb, premultiplied), `alpha` (alpha_mask), `mask` (coarse_mask),
`preview`, `info` (`model_status` per model), plus the other Mask + Matting outputs.

**Pipeline stages:**
1. SeC/SAM coarse segmentation (text or point/bbox prompts)
2. MatAnyone2 temporal alpha matting with warmup protocol
3. Optional edge refinement (ViTMatte / guided filter)
4. Post-processing (hole fill, small region removal)

**Key advantages over SAM + ViTMatte:**
- SeC uses a Vision-Language Model for semantic understanding (text prompts)
- MatAnyone2 provides temporal consistency across video frames
- Better for long sequences with occlusions and re-appearances

---

#### Semantic Segment (MEC)

Face / body / clothes semantic parsing using SegFormer. Select classes by name to build a combined mask.

| Parameter | Default | Description |
|-----------|---------|-------------|
| `model_name` | — | `segformer_face` (19-class facial) or `segformer_clothes` (18-class apparel) |
| `classes_csv` | `"skin,hair"` | Comma-separated class names to include |
| `threshold` | `0.5` | Confidence threshold |
| `invert` | `false` | Invert output mask |
| `allow_download` | `false` | Download SegFormer if it is not installed; off without the model: `skin` by colour only |

**Face classes:** skin, l_brow, r_brow, l_eye, r_eye, eye_g, l_ear, r_ear, ear_r, nose, mouth, u_lip, l_lip, neck, necklace, cloth, hair, hat

**Clothes classes:** hat, hair, sunglasses, upper_clothes, skirt, pants, dress, belt, left_shoe, right_shoe, face, left_leg, right_leg, left_arm, right_arm, bag, scarf

**Output:** `mask`, `info`

> **Who is it for?** Portrait retouchers who need to isolate specific facial features or clothing items without manual masking.

---

#### Remove background (a backend of Mask + Matting)

One-click background removal using RMBG-2.0 or BiRefNet. Since L7.65 P05 this is Mask + Matting (`MaskOpsMEC`) with
`backend` = `remove background`; saved Background Remover nodes migrate into it when a workflow loads, with the same
results.

| Model | Quality | Best for |
|-------|---------|----------|
| `rmbg_2.0` | ★★★★☆ | General-purpose, fast |
| `birefnet_general` | ★★★★★ | High-detail edges |
| `birefnet_portrait` | ★★★★★ | Human portraits |

| Parameter | Default | Description |
|-----------|---------|-------------|
| `bg_model` | — | Background removal model selector |
| `bg_threshold` | `0.5` | Alpha threshold (0 = soft, 1 = hard) |
| `bg_invert` | `false` | Keep background instead |
| `bg_mask_blur` | `0` | Gaussian blur on mask edges |
| `auto_download` | `false` | Download the model if it is not installed; off without it: a labelled model-free cut-out |

**Outputs (Mask + Matting):** `foreground` (premultiplied), `alpha` (was mask), `info` (with `model_status`), plus the
other Mask + Matting outputs.

> **Who is it for?** E-commerce product photography, quick compositing, batch background removal.

---

#### Luma key — Mask Tools (C2C)

In **Mask Tools (C2C)** with `mode` = `key: luma` (this was the Luminance Keyer node; saved workflows migrate automatically). Its controls carry the prefix `luma_key_`, e.g. `luma_key_mode`, `luma_key_low`.

Professional luminance keyer inspired by Nuke's LumaKeyer. Extracts a matte based on image brightness using ITU-R BT.709 luminance with smooth S-curve falloff and gamma correction.

**How it works:** Converts the image to BT.709 luminance (`0.2126R + 0.7152G + 0.0722B`), then applies a threshold range with Hermite smoothstep falloff. Five modes target different brightness ranges — **auto** mode analyzes the image and picks the best range automatically.

| Parameter | Default | Description |
|-----------|---------|-------------|
| `image` | — | Input image(s) to key |
| `mode` | `auto` | `auto` / `highlights` (0.7–1.0) / `midtones` (0.3–0.7) / `shadows` (0.0–0.3) / `custom` |
| `low` | `0.0` | Low threshold (custom mode only) |
| `high` | `1.0` | High threshold (custom mode only) |
| `gamma` | `1.0` | Gamma correction — >1 shrinks mask, <1 expands |
| `falloff` | `1.0` | Edge smoothness — 0 = hard binary, 1 = smooth, >1 = very gradual |
| `invert` | `false` | Flip the mask |

**Outputs:** `mask`, `info` (mode, thresholds, luminance stats, per-frame coverage)

> **Who is it for?** VFX artists pulling luminance keys (sky replacement, highlight isolation, shadow grading), colorists building luminance-driven masks for selective color grading, anyone who needs brightness-based masking without a model.

---

#### Mask Composite Advanced (MEC)

Combine two masks with compositing operations.

| Operation | Description |
|-----------|-------------|
| `union` | Combine both (max) |
| `intersect` | Overlap only (min) |
| `subtract` | A minus B |
| `xor` | Exclusive — one or the other, not both |
| `blend` | Weighted average |
| `min` / `max` | Per-pixel min / max |
| `difference` | Absolute difference |

Automatically resizes masks to match if spatial dimensions differ.

---

#### Mask Math (MEC)

Mathematical operations on a single mask.

| Operation | Description |
|-----------|-------------|
| `add_scalar` | Add constant value |
| `multiply_scalar` | Multiply by value |
| `power` | Raise to power |
| `invert` | `1 − mask` |
| `clamp` | Clamp to `[value_a, value_b]` range |
| `remap_range` | Remap from `[value_a, value_b]` → `[0, 1]` |
| `quantize` | Snap to N discrete levels |
| `threshold_hysteresis` | Dual-threshold with connected regions |
| `gamma` | Gamma correction |
| `contrast` | Contrast adjustment |
| `abs_diff_from_value` | Absolute difference from value |

All outputs are clamped to `[0, 1]`.

---

### Inpainting

Two nodes: **Inpaint Crop Pro** crops, **Inpaint Stitch Pro** puts the result back. Since L7.65 P08 they also do
what five other nodes did (Smart Image Crop, Inpaint Mask Prepare, Smart Image Stitch, Inpaint Paste Back, Context
Inpainter); saved workflows with those nodes load migrated, links and values kept (docs/MIGRATION.md). API prompts
follow the same rule as the front end: only ids that are no longer registered are rewritten.

#### Inpaint Crop Pro

Crops the image around the mask so the inpaint model works on the region at its own resolution; **Inpaint Stitch
Pro** puts the result back. Same workflow shape as lquesada's Inpaint Crop and Stitch, with Wan 2.2 Animate extras.

**Modes** (`crop_mode`, the node shows only the chosen mode's controls):

| crop_mode | What it does | Use it with |
|-----------|--------------|-------------|
| `pro` (default) | The crop described below (video aware, fixed target size) | Stitch Pro `blend` or `paste back` |
| `smart aspect` | The former Smart Image Crop, for stills: a faint mask still counts, holes are closed, the window takes the output's aspect, and the output size is picked between `smart_min_resolution` and `smart_max_resolution` (or `smart_manual_width` x `smart_manual_height`), snapped to `smart_force_divisibility`. `smart_no_mask_mode` decides what an empty mask does (Bypass / Resize Full Image / Crop Full Image) | Stitch Pro `smart` (with `original_image`) |
| `mask prepare` | The former Inpaint Mask Prepare: no crop. Fills holes, removes small regions, grows, and makes the inpaint mask and a stitch blend mask for the whole frame (`prepare_*` controls; `image` is optional and is the reference for `edge_aware`) | Stitch Pro `blend` (a whole-frame stitcher when an image is wired) |

**What `pro` does, in order:** optional pre-resize of the whole image; mask clean-up (fill holes, expand, invert,
feather, hi-pass); optional outpaint extension; the context box = the mask's bounding box grown by
`context_from_mask_extend_factor` (plus `optional_context_mask`); fit to the target aspect, rounded to
`output_padding` and `wan_align_multiple`; resize to the target size.

**The crop window stays on real pixels.** A window that fits inside the image is moved inside it (the least
distance); only a window larger than the image is padded with edge pixels. (Before 2026-10-13 a mask near the border
got a window padded with smeared edges - 41 % of a 16:9 window - although one fitting the image existed.)

**Preview.** After a run the node shows one picture: the original with the discarded area dimmed, the regenerated
area tinted and the window outlined (an orange side = padded past the image), next to the crop the model gets, with
the window size, position, output size, scale and padding written under it. It is drawn from the window that ran, in
every mode (`smart aspect`: the Smart window per frame; `mask prepare`: the whole frame, next to the two masks).
`preview_frame` picks the frame shown (default 0, the first); it changes nothing else.
After that first run the picture follows the crop settings as you change them - including `crop_mode` and the
smart / prepare controls - without running the graph (the same geometry, from the last run's masks; marked "live";
Settings > C2C > Canvas > Inpaint crop > Live crop preview turns it off). The node's outputs change when it runs.
Inside a subgraph, or for another preview frame, the picture changes on the next run.

**Batches and video.** `wan_stable_crop` on (default): one window for every frame - the union of all frames'
masks - so the crop does not jump. Off: each frame gets its own window, and every frame is cropped and stitched with
its own placement. The preview label says which. (`smart aspect` always gives each frame its own window and one
output size for the batch, from the largest mask.)

**Controls.** Ten are shown in `pro`: `mask_expand_pixels`, `mask_blend_pixels`, `context_from_mask_extend_factor`,
`aspect_preset`, `output_target_width`, `output_target_height`, `wan_stable_crop`, `stitch_blend_mode`,
`preview_frame`, `crop_mode`. The rest sit in sections - Mask, Size, Resize / outpaint, Video, Stitch, Device - opened
from the node's **More** bar (classic canvas) or core's **Show advanced inputs** (Nodes 2.0). A switch shows its own
controls when it is on (pre-resize sizes, outpaint factors, the `video_stable` settings). In `smart aspect` and
`mask prepare` only `crop_mode`, that mode's controls and `preview_frame` are shown.

**Output size.** The stitched image has the size of the image the crop worked on: the input size, or the
pre-resized size with `preresize`, or the extended size with `extend_for_outpainting`.

| Parameter | Default | What it does |
|-----------|---------|--------------|
| `image`, `mask` | — | Image batch and the area to regenerate (white). `optional_context_mask` widens the context box. `image` is optional only for `mask prepare` |
| `context_from_mask_extend_factor` | `1.2` | Context box size relative to the mask box; below 1 crops tighter than the mask box |
| `auto_context_factor` | off | Picks the factor so the mask fills about 70 % of the crop |
| `aspect_preset` | `Custom` | `Custom` = the target width / height as set; `Auto` or a named ratio keeps the shorter side and derives the other |
| `output_resize_to_target_size`, `output_target_width`, `output_target_height` | on, 512, 512 | Size the crop is resized to |
| `output_padding`, `wan_align_multiple` | 32, 16 | The crop size is rounded up to a multiple of the larger |
| `mask_fill_holes`, `mask_expand_pixels`, `mask_invert`, `mask_blend_pixels`, `mask_hipass_filter` | on, 0, off, 32, 0.1 | Mask clean-up before the box is measured (blend and hi-pass shape the soft mask only) |
| `preresize`, `preresize_mode`, `preresize_min/max_width/height` | off | Resize the whole image first (minimum / maximum / both) |
| `extend_for_outpainting`, `extend_up/down/left/right_factor` | off, 1.0 | Grow the canvas for outpainting; the new area is masked |
| `wan_stable_crop` | on | One window for the whole batch (see above) |
| `wan_temporal_smooth_frames` | 0 | Smooth the mask over time (frames) |
| `wan_mask_polarity` | `regenerate_subject` | `preserve_subject` = Wan replacement masks (1 = keep) |
| `inpaint_mask_mode` | `hard_binary` | The mask the model sees: `hard_binary`, `slight_feather`, `soft_blend` |
| `stitch_blend_mode`, `blend_radius` | `gaussian`, 32 | How the result is blended back: `gaussian`, `edge_aware`, `laplacian_pyramid`, `frequency_blend`, `video_stable` |
| `video_stable_temporal_sigma`, `video_stable_dilate_px`, `video_stable_blur_sigma` | 3.0, -1, -1 | `video_stable` only |
| `fill_masked_area` | `none` | Fill the masked area of the crop: `edge_pad`, `neutral_gray`, `original` |
| `roto_quality` | off | Tighter seam for roto / compositing (Laplacian blend, half radius, 1 px erosion) |
| `device_mode`, `downscale_algorithm`, `upscale_algorithm` | gpu, bilinear, bicubic | Where it runs and the resampling filters |
| `preview_frame` | 0 | Frame shown in the preview (display only) |
| `crop_mode` | `pro` | See Modes |
| `smart_resolution_mode`, `smart_min_resolution`, `smart_max_resolution`, `smart_manual_width`, `smart_manual_height` | Automatic, 768, 2048, 1024, 1024 | `smart aspect`: the output size (Automatic = between min and max, aspect kept; Manual = the manual size) |
| `smart_mask_grow_pixels`, `smart_patch_mask_holes`, `smart_no_mask_mode`, `smart_force_divisibility` | 32, on, Bypass, 128 | `smart aspect`: grow (or shrink, negative) the mask, close holes, what an empty mask does, the size multiple |
| `prepare_fill_holes`, `prepare_remove_small_regions`, `prepare_min_region_area`, `prepare_grow_pixels` | on, on, 100, 4 | `mask prepare`: clean-up |
| `prepare_inpaint_edge_mode`, `prepare_stitch_edge_mode`, `prepare_stitch_feather_radius` | hard_binary, gaussian, 16 | `mask prepare`: the two masks' edges |
| `prepare_temporal_smooth`, `prepare_temporal_sigma` | off, 1.5 | `mask prepare`: smooth the blend mask over time |

**Outputs:** `stitcher` (to Stitch Pro), `cropped_image`, `inpaint_mask` (for the model), `stitch_blend_mask`,
`info` (settings and frame 0's window), `preview` (`pro`: the preview picture; `smart aspect`: the image with the mask
tinted and the window drawn; `mask prepare`: R = inpaint mask, G = stitch blend mask). In `smart aspect`
`stitch_blend_mask` is the crop mask (what the Smart stitch's Mask Feather blends along); in `mask prepare` without
an image `stitcher` and `cropped_image` are empty.

---

#### Inpaint Stitch Pro

Puts the inpainted crop back into the image Inpaint Crop Pro worked on, frame by frame, at the window each frame
was cropped from.

**Modes** (`stitch_mode`, the node shows only the chosen mode's controls):

| stitch_mode | What it does | Needs |
|-------------|--------------|-------|
| `blend` (default) | The crop's blend mask and blend modes, colour match, temporal smoothing (as before) | a stitcher from `pro` or `mask prepare` |
| `paste back` | The former Inpaint Paste Back: resize the crop and paste it, optionally with a feathered rectangle edge (`paste_upscale_method`, `paste_feather_edges`, `paste_feather_radius`) | a stitcher from `pro` or `mask prepare` |
| `smart` | The former Smart Image Stitch: Box Feather, Mask Feather (along `mask`) or Hard Paste, optional colour match (`smart_*` controls) | a stitcher from `smart aspect`, and `original_image` |
| `context blend` | The former Context Inpainter: no stitcher; blends a full-frame inpainted image over `original_image` under `mask`, with colour correction (Reinhard mean / std), lightness rescue (CIE LAB L when the inpaint is more than about 5 % darker) and optional differential diffusion (`context_*` controls). It blends every frame of a batch, and `context_color_reference` picks where colour match and lightness rescue look (inside the mask, or around it for object removal), as the node does since L9.39 | `original_image`, `mask`, `inpainted_image` |

A stitcher from the other kind of crop is refused with a message that names the mode to pick.

| Parameter | Default | What it does |
|-----------|---------|--------------|
| `stitcher` | — | From Inpaint Crop Pro (not used by `context blend`) |
| `inpainted_image` | — | The sampler's result (RGB; an RGBA plate keeps its own alpha) |
| `blend_mode_override` | `from_crop` | Use another blend mode than the crop chose (`blend`) |
| `color_match` | off | Mean + std colour transfer before blending (`blend`) |
| `stitch_temporal_sigma`, `stitch_dilate_px` | 0, 0 | Smooth / widen the blend mask over time for jittery video masks (`blend`) |
| `roto_quality_override` | `from_crop` | `force_on` / `force_off` the crop's roto setting (`blend`) |
| `stitch_mode` | `blend` | See Modes |
| `original_image`, `mask` | — | `smart` and `context blend` |
| `paste_upscale_method`, `paste_feather_edges`, `paste_feather_radius` | bicubic, off, 16 | `paste back` |
| `smart_feather_pixels`, `smart_blend_mode`, `smart_resize_full_image_output`, `smart_enable_color_match`, `smart_color_match_amount` | 32, Box Feather, Restore Original Size, off, 0.35 | `smart` |
| `context_crop_padding`, `context_blend_softness`, `context_mask_expansion_blend` | 1.2, 8, 0 | `context blend`: context box, feather radius, grow / shrink of the blend mask |
| `context_enable_color_correction`, `context_enable_lightness_rescue`, `context_enable_differential_diffusion` | on, on, off | `context blend` |
| `context_sampling_mask_blur_size`, `context_sampling_mask_blur_strength` | 21, 1.0 | `context blend`: blur of the `blend_mask_used` output |

**Outputs:** `image`, `blend_mask_used` (`blend`: exactly where the stitch changed pixels - everywhere it is 0 the
original is untouched, bit for bit; `paste back` / `smart`: the alpha that was applied; `context blend`: the
Context Inpainter's debug mask), `info`.

Checked by `tests/test_inpaint_crop_geometry.py`: an empty mask stitches back as an exact identity; nothing outside
the blend mask changes for every blend mode; without resizing the round trip is exact; the result lands where it
was cropped; RGBA, odd sizes, `preserve_subject`, per-frame and stable batches. The four modes that replaced other
nodes give those nodes' results bit for bit (`tests/test_consolidation_inpaint.py`, against the code as shipped at
d97cc13).

---

#### Load Video (C2C): images, EXRs and sequences (2026-10-31)

Load Video (C2C) loads every source a shot starts from, without converting it to a movie first:

- a movie: mp4, mov, mkv, webm, avi, mxf and the other containers PyAV reads;
- one still image: png, jpg, tif / tiff, bmp, tga, hdr, webp, dpx;
- one EXR (half or float, alpha, any layer);
- a numbered image or EXR sequence.

The image formats offered are the ones this ComfyUI can actually read: OpenImageIO for EXR / DPX, otherwise OpenCV.

- **Pick or upload.** The `video` list shows movies, stills and each sequence once, as its pattern
  (`plates/shot.####.exr`), from the input folder and one level of subfolders.
  - *Upload files…* takes several files at once; a set of frames lands in its own subfolder as one sequence.
  - *Upload folder…* keeps the folder's name. You can also drop files on the node.
  - A same-named file with the same bytes is reused. A different one gets a new name. A sequence is never renamed
    frame by frame: it goes to a new folder `shot (2)/`, unless *overwrite* is ticked.
  - Every upload is checked by its first bytes as well as its extension. An `.exr` that is really a PNG is refused.
- **Server path.** `location` = *server path* reads any folder: a clip, an image, a folder, or a pattern (`####`,
  `%04d`, `$F4`, `@@@@`, `[1001-1100]`). This is what **Load Video Path (C2C)** did. That node is merged into this one,
  and saved Load Video Path nodes and API prompts are migrated automatically (same path, same frames).
  - The browser-facing routes (probe, preview, scan) only read inside ComfyUI's input / output / temp folders and the
    folders you list in the `C2C_MEDIA_ROOTS` environment variable or in `c2c_media_roots.txt` in the ComfyUI folder.
  - A queued run reads any path, unless ComfyUI listens on a network address (`--listen`). Then runs keep to those
    folders too.
- **Source mode.** *auto*:
  - a movie is a movie;
  - one frame of a numbered set finds its whole sequence (as a compositor's Read does);
  - a lone image is one frame.

  *single image* / *single EXR* load exactly one file even when it has siblings (`frame_range` picks which frame).
  *image sequence* / *EXR sequence* force a sequence. A still is one frame at `sequence_fps` and is never encoded
  into a movie.
- **Frame numbers.**
  - A sequence keeps its own numbers. 1001-1100 loads as 100 frames and `frame_map` still says 1001..1100.
  - `frame_range` takes Nuke's syntax: `1001-1100`, `1001-1100x2`, or one frame like `1050`.
  - `reverse` plays the selection last to first, audio too.
  - `frame_offset` renumbers `frame_map`'s output frames.
  - A render on twos (1001, 1003, ...) is a step, not missing frames. `1001-1100x1` holds the in-between frames at
    the full rate.
- **Missing frames.** A hole inside a sequence stops the run by default and names the missing numbers. *black*,
  *hold previous* and *nearest* fill it (and say so). *skip (as before)* drops it, which is the old behaviour: every
  later frame then plays one frame early.
  - Frames asked for beyond the first / last follow `edge_policy`: *hold*, *black*, *loop*, *bounce* or *error*.
  - The padding comes from all the files, not from the frame you picked: an unpadded `u.1 … u.100` loads whole from
    `u.10`.
  - Files with other padding or another extension under the same name are listed as other candidates. They are
    never merged.
- **EXR layers.** `exr_layer` picks what IMAGE shows: *auto* (the beauty / rgba), or any layer the info lists, such as
  diffuse, depth, N, P or crypto00. The node shows the layers as chips; click one to load it.
  - Multipart EXRs list each part.
  - Data layers (depth, normals, position, motion, cryptomatte) load as raw values, are never colour-managed, and
    their preview is normalised for the eye only.
  - Floats are never clamped; negatives and alpha are kept.
  - `exr_passes` plugs into NukeMax's **Shuffle Pass**, which gives any layer for every loaded frame.
- **Preview.**
  - A still image or a single EXR shows as a picture, not as a one-frame clip.
  - A sequence has a *contact sheet* chip: 16 frames spread over the selection, each labelled with its frame number.
    Click the sheet to go back to the player.
- **New outputs, appended:**
  - `frame_map`: output frame to source frame and its frame number (contract `h3.frame_ledger` v1.1; -1 = a black
    frame);
  - `exr_passes`: every EXR layer, lazily, as `C2C_EXR_PASSES`;
  - `metadata`: the file's header or the movie's tags, as JSON.

  `info` now also says what the source is, its numbers, missing frames and layers, and how much memory the IMAGE
  takes. The `video` output stays lazy for every source: nothing is decoded until a node reads a window.
- **Saved workflows.** Every new input is appended and defaults to the old behaviour, so a saved movie workflow loads
  the same frames.
  - Kill switches: `C2C_MEDIA_LIST=videos` brings back the movie-only list; `C2C_FRAME_CACHE_MB=0` turns off the
    decoded-frame cache (512 MB by default) that overlapping window reads share.
  - `C2C_UPLOAD_MAX_MB` caps one upload (20000 by default).

#### Load Video (C2C): player, frame selection and crop

The node plays its video in the node body. Pro formats (ProRes, DNxHR, HEVC 10-bit, FFV1) are transcoded for the
preview on the server. The preview has a keyframe every 12 frames, so seeking and scrubbing stay quick.

- **Transport:** play / pause, play backwards, previous / next frame, first / last frame of the selection.
- **Speed:** 0.25x, 0.5x, 1x, 2x, 4x (click the speed button; Shift+click or right-click to slow down).
- **Loop mode:** loop the selection, loop the whole clip, play once, or ping-pong inside the selection.
- **Scrubber and ruler:** the bar shows the whole clip with a ruler in frames or in time (the *frames / time*
  button). Click or drag to seek. Hover to see that frame in a small thumbnail without moving the playhead.
- **Go to a frame:** click the frame number, type a frame or a timecode (`hh:mm:ss:ff`), press Enter.
- **Choosing frames:** drag the two handles on the scrubber, or press I / O at the playhead. They set
  `skip_first_frames` and `frame_load_cap`. The label under the bar says how many frames the run will load and how
  long they last (`select_every_nth` included). Typing in the widgets moves the handles. *all* selects the whole clip.
- **Crop:** click *crop*, then drag the box or its handles on the preview. Pick a shape (Free, Original, 1:1, 4:5,
  5:4, 16:9, 9:16, 4:3, 3:4, 3:2, 2:3, 2:1, 1:2). Keys while cropping (2026-12-01): arrows move the box one frame
  pixel, Alt + arrows move its right / bottom edge, Shift = 10 px, Enter or Esc finishes. Click *crop* again to
  finish; *no crop* removes it. The label shows
  the crop in pixels. The run decodes each frame, cuts the box out, then applies `custom_width` / `custom_height`.
  The preview keeps showing the whole frame with the outside shaded. The crop is stored in four hidden widgets
  (`crop_x`, `crop_y`, `crop_w`, `crop_h`, fractions of the frame), so it is saved with the workflow.
- **Full screen:** the ⛶ button or F.
- **Keys** (click the player first): Space play / pause, Left / Right step (Shift: 10 frames), J / K / L
  backwards / stop / forwards (press J or L again for 2x, 4x), Up / Down speed, Home / End, I / O set in / out,
  F full screen.
- The player works the same in server path mode (crop included) and in Load Images Path (C2C) (no crop), in both
  renderers, and inside subgraphs.
- When ComfyUI is reachable from other machines (`--listen`), Load Images Path (C2C) reads only folders inside the
  C2C media roots, the same rule as Load Video's server path mode (add more folders with `C2C_MEDIA_ROOTS`).

#### Load Video (C2C): outputs are decoded only when something reads them

Load Video / Load Video Path / Load Images Path (C2C) decode IMAGE and MASK only if a node reads them; otherwise
those outputs are empty and the run only probes the clip. Linking IMAGE later, without changing a widget, now runs the
loader again. Until 2026-10-23 ComfyUI reused the empty output it had cached, and the next node failed on `None`
(for example AV Handles Add switched to audio-only and the resize after it crashed).

#### Load Video (C2C): 4K path, presets and readable settings

- **Formats** (`format`) set the frame grid and the size multiple a model needs:
  - AnimateDiff, Mochi, LTXV, Hunyuan, Cosmos and Wan.
  - **MiniMax H3**: 24 fps, 17n+5 frames (5, 22, 39, 56 ...), sizes in multiples of 32.

  Under a grid, the `frame_load_cap` arrows step through the legal counts, and a typed count snaps to the nearest
  legal one. A preset never forces the frame rate. When the clip's rate differs, the node says which `force_rate` to
  set.
- **What loads:** `seconds_cap` caps by time; `frame_load_cap` and `seconds_cap` clear each other. `resolution` sizes
  by the longest side (or `custom` = `custom_width` / `custom_height` as before), rounded to `divisible_by`.
  `audio_when_missing` gives a silent track (or none) when the clip has no audio.
- **Reading the settings:**
  - Beside each widget, a grey value shows what will actually load, with a ↺ arrow that resets the widget. In Nodes
    2.0 these are chips in the panel.
  - *reset all to defaults* keeps the clip.
  - A details line reads, for example, "loads 0.0s to 0.9s (0.9s, 22 frames) at 2048x1088". It is the server's own
    plan, so it always agrees with the player's "N will load" and with the run.
  - Picking a new clip resets the settings; reopening a workflow keeps them.
- **`decoder`:** `exact` is the PyAV reader. `fast` is an ffmpeg pipe that is bit-identical in `rgb48`, or nv12 on
  CUDA (mean 0.47/255 from exact). `auto` uses `exact`: on the test CPU the ffmpeg path was not reliably faster.
  `C2C_VIDEO_AUTO=fast` or `C2C_VIDEO_AUTO=gpu` lets auto take the fast path.
- **`info`** output: a JSON summary of what loaded (frames, seconds, size, fps, decoder).
- **8K:** UHD 7680x4320 and DCI 8192x4320 are tested.
  - The fast path gives the exact reader's pixels.
  - A selection that does not fit in RAM is refused before decoding, with how many frames would fit.
  - Save Video writes 8K as H.265, ProRes 422 HQ, FFV1 and H.264.
  - The tests are opt-in: `C2C_TEST_8K=1 pytest tests/test_c2c_video_8k.py`.

#### Save Video (C2C): ffmpeg encode, NVENC, workflow PNG

- Encodes through an ffmpeg pipe. On CPU, H.264 / H.265 / ProRes / FFV1 are 2-4x faster than before; DNxHR and VP9
  are about 1.2x.
- Formats include H.264, H.265 8 / 10-bit, AV1 (NVENC on NVIDIA GPUs), ProRes 422 / HQ / 4444 / XQ, DNxHR, FFV1,
  VP9, GIF, WebP, and PNG / EXR sequences. A format your ffmpeg cannot write is marked `[unavailable]`.
- NTSC rates are exact (23.976 → 24000/1001).
- `save_metadata` (on by default) writes `<name>.png` next to the saved file: its first written frame, with the
  workflow and prompt inside, as Save Image stores them. Drop the PNG onto ComfyUI to rebuild the graph. For an
  image sequence, the PNG sits beside the frame folder. The video itself never carries the workflow (owner,
  2026-10-25). The encoder drops `workflow` / `prompt` whoever calls it; tests scan the raw MP4 / MOV / MKV bytes.
  Nothing is written when ComfyUI runs with `--disable-metadata`.

Ported in part from [ComfyUI-4K-Video-Save-Load](https://github.com/HallettVisual/ComfyUI-4K-Video-Save-Load) (MIT);
see CREDITS.md.

#### Save Video (C2C): format controls, naming, player, built-in handles (2026-10-23)

- **Format in five controls.** With `format` = *custom* (the default for new nodes) you choose **container ->
  codec -> profile -> bit depth -> chroma**, and each list shows only what the choices before it allow: MOV offers
  ProRes, DNxHR, CineForm, H.264 / H.265, PNG, QuickTime Animation and uncompressed 10-bit; ProRes 4444 offers 10-bit
  4:4:4. The lists come from what this machine can actually write (ffmpeg and PyAV are checked once); a combination
  it cannot write says why. New: AV1 (SVT), CineForm, UT Video, QuickTime Animation, PNG in MOV, uncompressed 10-bit,
  ProRes in MKV, H.264 / H.265 in MOV and MKV, H.264 4:2:2 / 4:4:4, H.265 Main 12 / 4:2:2 / 4:4:4, VP9 profiles 1-3,
  and TIFF / DPX / JPEG sequences next to PNG / EXR (EXR and TIFF with a choice of compression).
- **Colour tags:** `color_primaries` (BT.709, BT.2020, Display P3, BT.601), `color_transfer` (BT.709, sRGB, linear,
  PQ, HLG, gamma 2.2) and `color_range` (limited / full). For YUV codecs the conversion follows the choice (BT.2020
  primaries convert with the BT.2020 matrix, full range converts to full range), so the file says what was done to
  it. *auto* keeps the earlier behaviour.
- **Saved workflows** keep encoding exactly as before. A workflow saved with the old single list (for example
  "MOV ProRes 422 HQ") opens converted to the same five choices, and the node says so.
- **Named formats are presets.** Picking one in `format` (for example "EXR sequence (half)") fills the five controls
  and keeps them on screen. Until 2026-10-25 a named format hid every option. Colour tags show only where the codec
  takes them, so EXR / PNG / DPX sequences hide them.
- **Naming:** *Folder Version Incrementer* (and *default*, unless you change the C2C setting) takes the version
  folder and name from the Folder Version Incrementer node in the graph. No wire is needed, and its settings are
  used. Without one, the incrementer's defaults are used. A wired `subfolder` still wins. The node shows the path the
  next write will use, and a version is used only when a file is written.
- **Player:** Load Video's player on the whole clip (play, backwards, J / K / L, step, loop, timecode, full screen).
  Its In / Out handles set the **export range** (`range_in` / `range_out`): the next run writes only those frames.
  The transport is one row of buttons in every player; the node never gets narrower than that row needs. Before
  the first run the node shows one line instead of an empty player.
- **A/B:** compare the saved file with the frames that came in. Wipe (vertical, horizontal, diagonal), difference
  with gain, onion, flicker, zoom (mouse wheel), pan, 1:1, and a loupe showing pixel values.
- **Preview first:** with `write_mode` = *preview first*, a run shows exactly what would be written and writes
  nothing. *Write file* in the player then writes it. Only the encode runs again; the graph above is cached.
- **Handles:** `handles_trim` = *auto* trims exactly the handles Load Video (C2C) added, read from `video_info`. If
  Load used *fit*, it trims back to fit's target length. *manual* trims `trim_frames` on `trim_side`; *off* trims
  nothing. *auto* never uses a count remembered from another run.
- **No `video_info` wire needed** (2026-10-25). Save follows its `images` (or `latent`) input back through each
  node's first image input, subgraphs included, to the Load Video it came from. It then uses that Load's
  `video_info`: the handles to trim and its frame rate. It uses it only if that Load ran with its current settings.
  Otherwise the node says why nothing was trimmed. A wired `video_info` always wins. Measured: Load (+8 handles) ->
  Save with no wire, in a subgraph, wrote the 48 source frames 0-47 with the audio exactly in place.

#### Save Video (C2C): Format -> Subformat -> options (2026-10-26)

- **Format, then Subformat.** `format` is *Video*, *Image Sequence* or *Custom*. *Video* lists H.264 / MP4,
  H.265 / HEVC / MP4, the six ProRes profiles (422 Proxy, LT, 422, HQ, 4444, 4444 XQ), DNxHR (LB / SQ / HQ / HQX /
  444) and FFV1 / MKV. *Image Sequence* lists OpenEXR, DPX, PNG, TIFF and JPEG. These controls and the options for
  the chosen subformat are the first rows on the node. The less-used options sit under **Advanced**.
- **Only that subformat's options.**
  - OpenEXR: compression (ZIP, PIZ, ZIPS, DWAA, DWAB or none), precision (16 = half, 32 = float) and channels.
  - H.264 / H.265: quality (CRF), encoder preset, profile, bit depth and chroma. Under Advanced: keyframe interval
    (GOP), bitrate and the colour tags.
  - ProRes: the profile. Channels appear only for 4444 / 4444 XQ, the profiles that can carry alpha. Picking another
    profile moves the subformat with it, so "ProRes 422 HQ" never writes 4444.
  - PNG: bit depth, channels and compression level.
  - DPX: bit depth.
- **Channels:** *auto* keeps alpha when the images have it. *RGB* drops it. *RGBA* writes an opaque alpha. On a
  format with no alpha, the file is written as RGB and the node says so.
- **Remembers each subformat:** switch from OpenEXR / DWAB to PNG and back, and OpenEXR is on DWAB again.
- **Custom** is the full container -> codec -> profile -> bit depth -> chroma cascade from 2026-10-23.
- **Saved workflows:** a workflow with the old single list ("MOV ProRes 422 HQ") opens on its subformat and encodes
  the same file. Values are saved in input order and restored by name, so the new layout loads in every frontend.
  Checked live on frontend 1.53.10 in both renderers and inside a subgraph: an OpenEXR / DWAB / float run wrote a
  DWAB float EXR, and a save -> reload round trip kept every value.

#### Save Video (C2C): which Load Video it follows (2026-10-26)

- **Load ▾ picker.** Save Video takes handles, frame rate, colour and (next) the name from one Load Video. *auto*
  follows the Load reached through each node's first image input, never execution order. The node shows which one
  before a run ("Follows Load Video #12 - shot.mov"), live, through subgraphs in both directions.
- **More than one Load upstream** (for example a blend of two plates): the first-input Load is used, and a warning
  names the others until you pick one in the Load ▾ menu. A pick stays until the graph changes. If the picked Load is
  no longer upstream, Save goes back to auto and says so.
- The server applies the same rule at run time and reports it in the result, so API runs behave the same. A wired
  `video_info` still wins. The pick is stored in the new `follow_load` input (appended; saved workflows = auto).
- Checked live on frontend 1.53.10 in both renderers: a single chain, two Loads, the Loads inside a subgraph (ids
  `5:1` / `5:3` - the server followed exactly `5:3`), and Save inside a subgraph.

#### Save Video (C2C): review copy + burn-in (2026-10-26)

- `review_copy` (off by default) also writes `<name>_review.mp4` next to the file, or next to a sequence's folder.
  It is H.264 at half size, in the OCIO display (sRGB - Display; frames in another space go through the config's
  view), for review only.
- **Burn-in, on the review only** (the master stays clean). *standard*: name + version (top left), source frame +
  timecode (top right), colour space (bottom left), date (bottom right). *custom*: `burn_in_template`, four corners
  separated by `|`, with `{shot} {version} {frame} {tc} {date} {artist} {colour}`. *off*: none. The frame and
  timecode are the source's when Save carried them.
- It is written from the same frames chunk by chunk, so there is no second decode and no full-size copy. A streamed
  save (latent + vae) gets no review copy, and says so.
- Checked live on frontend 1.53.10 in both renderers: the burn-in settings show only when needed. A 960x540 plate
  gave a 480x270 review with a readable burn-in: "1001 01:00:00:00" from the source.

#### Save Video (C2C): source frame numbers, timecode, pixel aspect, reel (2026-10-26)

- **A sequence keeps its source frame numbers.** Load `shot.1001-1100.exr` with handles, and Save writes
  `.1001`-`.1100` again: the handles are trimmed and In / Out keeps its offset. With skip or every-Nth, the frames keep
  their own source numbers.
- **Timecode.** The first written frame's source timecode goes into the file: a timecode track in MOV / MP4 / MKV,
  `smpte:TimeCode` per frame in EXR / DPX. Drop-frame (29.97 / 59.94) is counted per SMPTE.
- **Pixel aspect** goes in as the video SAR and the EXR / DPX / TIFF pixel aspect. The **reel name** goes into MOV
  metadata and the EXR `reelName` (DPX has no field for it).
- **Where the mapping is not exact**, Save numbers from 1 with no timecode and says why: a retimed or unevenly skipped
  load, a sequence with gaps, handles not trimmed as Load added them, or more frames than the source selection.
  Camera vendor metadata is not carried yet: it needs real camera files.
- Checked by tests (EXR sequence with skip, handles and In; a ProRes MOV with timecode, 2:1 pixel aspect and reel,
  through both encode paths and MP4), and live on frontend 1.53.10 in both renderers: files `.1003`-`.1010`, timecode
  `01:00:00:02`.
- **Old workflows:** a Load Video saved before its name fields existed now opens with them empty. The generic
  migration had let the upload button's value land on a new text input.

#### Save Video (C2C): the file named after the Load Video (2026-10-26)

- New Save nodes start with `filename_prefix` = *auto (from Load)*. The file is named after the Load Video they
  follow: its `name_prefix` + the source's name + its `name_suffix`. Both fields are new on Load Video and empty by
  default, so nothing is added unless you add it.
  - The source's name loses its folders, extension and sequence frame token: `D:/plates/shot010.####.exr` ->
    `shot010`. A movie keeps its digits: `shot_010.mov` -> `shot_010`.
  - The source path is never written.
- **With the version folder** (the default), the file carries the folder's version. `shot010_comp_v003.mov`
  becomes `.../v004/shot010_comp_v004.mp4`, and a name without a version gets `_v004`. The next write takes the next
  version, in the folder and the name. With *ComfyUI counter* the file is `C2C/<name>_00001`.
- Typing a name on Save wins. A wired `video_info` names the file after the Load it comes from. Without a Load the
  file is `video`, and the node says why.
- The next-path line shows the name before a run and updates when the Load's name fields change. It is right
  inside subgraphs too.
- Saved workflows keep their names (their `filename_prefix` is not *auto*).
- Checked live on frontend 1.53.10 in both renderers: the preview showed `proj_plate_a_comp_v003.mp4`, the run
  wrote exactly that file in `v003`, and the preview then moved to `v004`.

#### Load / Save Video (C2C): colour management, Nuke / OCIO style (2026-10-26)

- **Load Video finds the file's colour space** (`colorspace_in` = *auto (detect)*), from the most reliable source first:
  1. a `<file>.colorspace` or `<file>.c2c.json` sidecar (a sequence also takes `<stem>.colorspace`);
  2. the EXR `acesImageContainer` or `colorInteropID` (the ASWF Color Interop ID);
  3. the EXR chromaticities;
  4. the DPX transfer or the image header;
  5. the movie's colour tags.

  An EXR with no colour metadata is read as the OCIO config's `scene_linear` role (Nuke's working space). An
  untagged movie or image is read as display and not converted. Pick a space to override.
  *Since 2026-11-10 (L9.177):* this works with **any** OCIO config. Before, the spaces were looked up only by their
  ASWF interop IDs, which only OCIO 2.5's v4 built-in configs carry. With the *studio / cg ACES 1.3* built-in choice,
  an older built-in, Nuke's `nuke-default` or an ACES 1.x `$OCIO`, a Rec.709 MOV from Nuke read "Colour: unknown".
  Now the space is also found by the names it has in those configs, or by OpenColorIO's own numeric match.
- **Working space** (`working_space`): *sRGB display* by default. A Rec.709 / sRGB source stays exactly as it is.
  A log, linear or wide-gamut source goes through the config's tone-mapped view (ACES 2.0 SDR in the built-in
  config, what Nuke's viewer shows), so the frames stay in 0-1 for the models. *preserve source* converts nothing.
- **A pixel check warns, never changes anything:** for example, a clip tagged BT.709 that looks like camera log
  (lifted blacks, nothing near white) gets a note naming the log space to pick.
- **Save Video reverses exactly what Load did.** With `colorspace_in` / `colorspace_out` on *auto (from Load)* (the
  default for new nodes), Save follows its images back to the Load Video (no wire needed). It applies the exact
  inverse of the recorded transform and writes the file in the source's own space; an EXR also gets its
  `colorInteropID`.
  - Measured live on frontend 1.53.10 (both renderers, also inside a subgraph): an ACEScg plate went Load -> Save
    and back to ACEScg with p95 error 0.00003.
  - Colours outside Rec.709 and highlights above SDR white do not come back exactly through a tone-mapped view.
- **Saved workflows keep their pixels.** A Load node saved before this opens with colour management *off (as
  before)*, and Save's explicit choices convert exactly as before.
  - The fix that makes this true also repairs the older "new inputs shifted" case on frontend 1.53.10. That
    frontend restores widget values before extensions can correct them, so the corrected values are now applied by
    name.
- **OpenColorIO 2.6** is now in `requirements.txt` (owner: "we need latest OCIO"). Its built-in ACES 1.3 / 2.x studio
  and cg configs mean nothing is downloaded. 2.5 keeps working, and the node says once that 2.6 is the target.
  Checked: every colour space, interop ID and call the nodes use is the same on 2.6.0 (ACES 2.1 studio config
  v5.0.0) as on 2.5.2, and the Load -> Save round trip matches exactly.
- **Settings** (C2C > Video > Colour Management):
  - an OCIO config file, used when `$OCIO` is not set;
  - the built-in config (studio or cg, latest or ACES 1.3);
  - the display view (empty = the config's default, e.g. ACES 2.0 SDR; or 'Un-tone-mapped').
  A change takes effect on the next load; the colour-space lists follow after a page reload.
- **Before a run** Load Video shows what will happen, for example "Colour: ACEScg (EXR colorInteropID, high) ->
  sRGB - Display (view ACES 2.0 - SDR 100 nits) · config built-in (studio-config-v4.0.0)". Save Video shows what
  it will reverse.
- **Config:** `$OCIO` (your own config), else the setting's file, else the built-in config. A broken `$OCIO` falls back to the
  built-in config and the nodes say so. `C2C_VIDEO_CM=off` switches colour management off.
- **Cost (measured):** Rec.709 / sRGB sources cost nothing. The ACES 2.0 view costs about 54-72 ms per megapixel on
  the CPU (OCIO 2.5.2 and 2.6.0 alike, 16 threads). That is several times the decode of a light H.264, so a 24-frame
  1080p LogC3 clip loads in 4.3 s instead of 0.7 s. Every transform is OCIO's exact processor; a faster baked LUT was
  tried and rejected (up to 18 % off on saturated colours).
- **GPU (2026-10-26):** the same OCIO transform can run on the GPU, using OCIO's own GPU shader and tables; nothing is
  approximated. Settings: C2C > Video > Colour Management > Processing.
  - *Auto* (default) uses the GPU for a transform only if all three hold on your machine:
    - it matched the exact CPU within a strict tolerance over about 1.9 million test colours;
    - it also matched on the clip's first frame;
    - it was measured faster on that frame.
  - *Exact CPU* never uses the GPU.
  - *OCIO GPU* skips the speed check.
  - Pixels outside the tested range are computed on the CPU: very bright, saturated colours, display peak white, NaN.
  - Anything that fails falls back to the CPU: no `moderngl`, no OpenGL 4.0, or an error mid-clip. Load Video's
    `info` colour record says which processor ran and why; Save Video's status line says *OCIO GPU* or *exact CPU*.
  - Measured on an RTX 4060 Laptop GPU, LogC3 to the ACES 2.0 sRGB view:
    - 1080p: 30 ms per frame vs 100 ms on 16 CPU threads (3.3x);
    - 4K: 109 vs 366 ms (3.35x);
    - largest difference from the CPU: 8e-6.
  - Results are close to the CPU, not bit-identical.
  - `C2C_VIDEO_CM_GPU=off` switches the GPU off.
- **Previews show true colours (2026-10-26):** Load Video's preview, Save Video's A/B source and the video comparer's
  preview are browser H.264 files.
  - Before, they used PyAV's default BT.601 conversion and were untagged. Players show that as BT.709, so pure green
    was 40/255 off, and the A/B difference view showed colour that was not in the saved file.
  - Now they convert with BT.709 in limited range and the files say so: within 2 steps (measured).
  - Evidence and design: `docs/LOAD_SAVE_VIDEO_CM_DESIGN.md` section 10.

#### Load Video (C2C): extra handles in model steps (2026-10-26)

- `extra handles (model steps)` adds k whole steps of the model's frame grid on top of fit / add: MiniMax H3 = 17,
  Wan = 4, LTX = 8, no grid = 1. One step keeps a clip that is on the grid on the grid, so the count never breaks the
  model. The widget's +/- moves one step.
- They go on `handle side`; *both* splits the steps, with the odd one at the head. The details line says what a run
  will add before it runs, for example "+ 2 x 17 = 34 extra frames -> 56". Save Video (C2C) trims them with the rest.
- It is shown only while handles are fit or add. Default 0, so saved workflows are unchanged.
- Checked live on frontend 1.53.10 in both renderers: 10 frames, fit on MiniMax H3 + 2 steps = 56 frames. Save
  trimmed back exactly to the 10 source frames, numbered 1001-1010.

#### Load Video (C2C): built-in handles (2026-10-23)

`handles` = *fit* or *add* puts handle frames on the clip as it loads (repeated edge frames, never black; the audio
moves with them). This works for IMAGE, mask and the VAE (LATENT) path alike, without decoding the clip first.
*fit* pads the clip up to the model's frame grid; `target frames` 0 means this clip's length. *add* adds
`handle frames`, rounded onto the grid. The details line says what a run will add **before** it runs, for example
"adds 9 head + 0 tail -> 57 frames (8 asked, +1 to land on Wan 2.x (4n+1))". It uses the same planner as the run. `grid` = *from format* uses the format preset above it (MiniMax H3 17n+5,
Wan 4n+1, LTXV 8n+1, ...), so there is one grid, not two. The count travels in `video_info`, and Save Video (C2C)
trims exactly that. The counts come from AV Handles' own planner, and AV Handles stays available as a separate
node.

#### Video Comparer (C2C): player, metrics, A/B/C/D (2026-10-23)

- In `synced_player` mode (the default), Load Video's transport drives A. B follows it frame by frame, shifted by
  `b_offset` frames.
- **Views:** A, B, wipe (vertical / horizontal / diagonal), difference with gain, onion, flicker, side by side, and
  a 2 x 2 grid of A / B / C / D (`image_c` / `image_d`, `file_c` / `file_d`, with labels). Zoom, pan, 1:1 and a
  loupe with pixel values. The wipe divider also works from the keyboard (2026-12-01; also in Save Video's A/B):
  click or Tab to it, then arrows move it 1 % (Shift = 10 %), Home / End go to the edges.
- **Metrics:** after a run, per-frame PSNR, SSIM (on luma) and colour difference (CIEDE2000, checked against Sharma
  et al. 2005) appear as a strip under the scrubber. Hover to read a frame's values, click to go to it; the worst
  frame of each is marked. `metrics` turns it off.
- Previews of image batches keep every frame (the old preview stopped at 600).
- **Mistyped wires are repaired** (2026-10-25). A saved workflow can hold a wire whose type its socket cannot take.
  The owner's had Load Video's IMAGE on `bit_depth`, and the server refused the whole prompt with "Return type
  mismatch ... bit_depth". When a workflow loads, every such wire into a Code2Collapse node moves to the node's first
  free socket that takes it, or is removed when none does. A toast says what moved where. Other packs' nodes are not
  touched. Setting: *C2C › Graph › Repair mistyped wires* (on by default). Checked on frontends 1.53.10 and 1.57.0, in
  both renderers.

#### Batch Range (C2C) — single frame

Extract a single frame from a video batch with **Batch Range (C2C)** (`ImageBatchSliceMEC`, C2C/Helpers).

| Parameter | Default | Description |
|-----------|---------|-------------|
| `mode` | `first frame` | `first frame` / `last frame` / `middle frame` / `frame at index` |
| `frame_index` | `0` | Frame index for `frame at index` mode (clamped to batch size) |

**Outputs:** `images` (IMAGE), `total_frames` (INT), `is_video` (BOOLEAN)

---

### BBox Tools

Six nodes for bounding box manipulation:

| Node | Description |
|------|-------------|
| **BBox Create** | Manual `[x, y, width, height]` entry |
| **BBox From Mask** | Extract tight bbox from non-zero mask pixels with per-axis padding |
| **BBox To Mask** | Convert bbox to a rectangular mask |
| **BBox Pad** | Asymmetric padding (top/bottom/left/right) with canvas clamping |
| **BBox Crop** | Crop image + mask to bbox region |
| **BBox Smooth Temporal** | Smooth bbox sequences across video frames (moving-average / exponential) |

All BBox nodes clamp outputs to valid canvas bounds — no negative dimensions, no out-of-bounds errors.

---

#### Mask Failure Explainer (MEC)

Diagnose why a mask failed and get actionable fix suggestions. Pure tensor analysis — no models, no VRAM.

**How it works:** Runs a 5-metric analysis pipeline on your image + mask pair:

| Metric | What it measures | Failure threshold |
|--------|-----------------|-------------------|
| **Brightness** | BT.709 mean luminance | Dark scene < 0.15 |
| **Blur** | Laplacian variance × 1000 | Blurry image < 50 |
| **Boundary contrast** | Std deviation at mask edge ring | Low contrast < 0.05 |
| **Color confusion** | Mean color distance inside vs. outside mask | High confusion < 0.1 |
| **Background complexity** | Sobel edge density outside mask | Busy background > 0.3 |

Each metric contributes up to 20 points to a severity score (0–100). The node outputs a human-readable explanation, a problem-regions heatmap, the severity score, and a suggested method (e.g. "try ViTMatte for complex edges" or "use BiRefNet for busy backgrounds").

| Parameter | Default | Description |
|-----------|---------|-------------|
| `image` | — | Input image(s) |
| `mask` | — | Mask to diagnose |
| `ring_width` | `5` | Boundary ring width for contrast analysis |
| `blur_threshold` | `50.0` | Laplacian variance threshold |
| `brightness_threshold` | `0.15` | Dark scene threshold |

**Outputs:** `explanation` (text), `problem_regions_mask` (heatmap), `severity_score` (0–100), `suggested_method` (string)

> **Who is it for?** Anyone whose mask looks wrong and doesn't know why. Plug in your image + bad mask, read the diagnosis, follow the suggestion. Especially useful for beginners learning which segmentation method works for which scenario.

---

#### Image Mask Editor (C2C)

Paints a mask over the image that actually reaches the node, at native resolution (`C2C/Masking`).
Click **✏️ Edit mask** to open the full-window editor.

**Modes** (L7.65 P01; each shows only its own controls and drawing UI, and runs the code of the node it took over):
`paint` (this editor, plus a colour layer: the former Paint Canvas, output `painted_image`), `points + box` (clicks
and boxes for SAM / SeC, the former Mask Edit points editor), `shape` (12 parametric shapes or JSON), `spline` (a
spline shape, or a procedural flow pattern along it), `roto` (Bezier shapes keyed over frames, the former Vector
Roto) and `video` (painted keyframes, tweened: the former Video Mask Editor). Details:
[docs/image-mask-editor.md](docs/image-mask-editor.md#modes). The extra outputs (points, boxes, spline, painted
image) come after `mask` / `preview` / `info`, so saved links keep their slots.

**Correct one frame, fix the shot (2026-12-01, video mode):** wire a tracked mask into `input_mask`, set
`video_propagate` to `flow` and paint the fix on one frame. What you added or erased on top of the tracked mask
follows the plate's motion (optical flow) to the frames around it, fading out over `video_propagate_frames`
(default 8). Painted and tweened frames are never touched; the nearest painted frame wins. Off by default; the two
controls show only while `input_mask` is wired. Checked on synthetic motion only - real footage (blur, occlusion)
is not verified yet.

**Layer order lane (2026-12-07, L9.463 P3, video mode):** under the timeline, set per object number at a frame
whether the placement or the object is in front (or `auto`); a key holds until that object's next key. Stored in
the hidden widget `video_z_keys`; sent out on the new 13th output `z_keys_json` - wire it to Mask Placement's
`z_keys_json`. Empty in other modes or without keys; the mask is never changed.

- **What you edit:**
  - a directly wired LoadImage or C2C/VHS loader shows its frames without a run;
  - any other source (a crop, an upscale, a generated image) shows the exact frames the node received in its last run;
  - before that first run you get the nearest upstream preview, with a banner saying so.
- **Tools:** brush and eraser (size, hardness, opacity), rectangle, ellipse, polygon, lasso and bucket fill (tolerance). Alt + stroke subtracts. Overlay / matte / image views.
- **Batches:** a frame strip, one mask per frame (or one shared mask with `frame_mode = shared`), and "Copy previous frame".
- **Non-destructive result stage:** `grow`, `feather`, `threshold`, `invert` and `combine` (with an optional `input_mask`) are node parameters, so changing a feather never means repainting.
- **Storage:** masks are PNGs in `input/c2c_masks/<editor_id>/` and survive a server restart. The workflow keeps only the editor id. The masks' content hash is part of the cache key, so an edit re-runs the graph and an unchanged graph stays cached.

| Key | Action | Key | Action |
|-----|--------|-----|--------|
| **B / E** | Brush / eraser | **[ / ]** | Brush size |
| **R / O** | Rectangle / ellipse | **F / 1** | Fit / 100% |
| **P / L** | Polygon / lasso | **V** | Cycle view |
| **G** | Bucket fill | **, / .** | Previous / next frame |
| **Ctrl+Z / Ctrl+Y** | Undo / redo | **Enter / Esc** | Save / cancel |
| **Space or middle drag** | Pan | **?** | Shortcut list |

**Outputs:** `mask` (MASK), `preview` (IMAGE, mask tinted over the input) and `info` (STRING: frames, stored masks, notes).

#### Mask Track: spline keyframes and box smoothing

**Mask Track** has two more modes (L7.65 P01; the controls of each mode are prefixed and shown only in that mode):

| Mode | What it does | Controls | Outputs it fills |
|---|---|---|---|
| `spline_track` | Follows spline keyframes (`[{frame, points}]`) through the `video` with Lucas-Kanade, the same tracker as Spline Mask's `track` mode | `spline_data`, `spline_closed`, `spline_samples_per_segment`, `spline_tracking_weight`, `spline_klt_window`, `spline_feather_radius`, `spline_stroke_width` | `masks`, `info_json`, `spline_data_out` |
| `bbox_smooth` | Smooths a list of boxes over time (median, moving average, exponential or median then exponential), the same code as Mask Edit's `bbox_smooth` mode | `bbox_json`, `bbox_radius`, `bbox_method`, `bbox_alpha` | `bboxes`, `primary_bbox`, `info_json` (the smoothed boxes as JSON) |

The three new outputs (`bboxes`, `primary_bbox`, `spline_data_out`) come after the old ones, so saved links keep their
slots. Mask Tools gained `transform` the same way: grow, blur and offset per axis, feather, threshold and invert (Mask
Edit's `transform`, the same Mask Transform XY code).

#### Video Frame Player (MEC)

In-graph video scrubber with drag-crop overlay, trim range, frame stride,
lanczos resize, and upscale — all in one node so you don't have to chain
`Load → Trim → Crop → Resize → Preview`. Plays inside the node, supports
play/pause + ping-pong loop + I/O hotkeys (mark IN/OUT), and emits the
trimmed/cropped/resized batch ready to feed a sampler.

| Group | Highlights |
|-------|------------|
| **Source** | `frames`, `frame_index`, `output_mode` (current_frame / all_frames) |
| **Trim & playback** | `frame_start`/`frame_end` (drag green/red markers on the timeline), `frame_stride` (orange ticks), `playback_fps`, `loop_mode` (once/loop/ping-pong) |
| **Crop** | `crop_enabled`, `crop_locked`, `aspect_ratio` (free / 1:1 / 4:3 / 3:4 / 16:9 / 9:16 / 2:1 / 21:9 / original / custom), `crop_x/y/w/h` set by drag overlay (8 handles + interior move, dim outside, rule-of-thirds guides, live W×H readout) |
| **Resize** | `resize_method` (none / lanczos / bicubic / bilinear / area / nearest-exact), `target_width`, `target_height`, `upscale_factor` |
| **Outputs** | `frame`, `frame_index`, `frame_count`, `processed`, `out_width`, `out_height`, `crop_x_px`, `crop_y_px`, `crop_w_px`, `crop_h_px`, `trimmed_count`, `playback_fps` |

**Hotkeys** (canvas focused): `Space` play/pause, `←/→` step ±1 (Shift = ±10), `Home/End` jump to trim bounds, `I/O` mark IN/OUT at current frame, `R` reset crop to full frame.

Full parameter table, pipeline order, and recipes (TikTok 9:16, half-rate stride, 2× lanczos upscale, hero-frame img2img): see [docs/video-frame-player.md](docs/video-frame-player.md).

---

#### Mask Preview Overlay (MEC)

Visualize masks with 5 display modes:

| Mode | Description |
|------|-------------|
| `overlay` | Red-tinted mask overlaid on the image |
| `binary_mask` | Black & white mask only |
| `edge_only` | Show mask edges / contours |
| `side_by_side` | Original image next to masked version |
| `alpha_channel` | RGBA with alpha from mask |

Handles batch size mismatches automatically (expands or repeats to match).

---

#### Parameter History (MEC)

Tracks every parameter change across ComfyUI runs in a local SQLite database. Query with:

| Mode | Description |
|------|-------------|
| `all_history` | Full parameter history for last N runs |
| `last_run_diff` | What changed between the last two runs |
| `node_class_filter` | Filter history by node class name |

The in-editor side (right-click a node > Parameter History; Alt + hover a widget) records every change in both
renderers without taking over the widget's value, so a saved workflow shows its own values in Nodes 2.0.

Secrets are never recorded: widgets named like a key, password, passphrase, credential or token, and any value that
looks like a provider key (sk-, hf_, gh*_, xox*-, AIza...), are left out by the editor and again by the server. A
database written by an older version is cleaned once on the next start.

#### Nano Banana (C2C): where the Gemini key lives

The node reads `GEMINI_API_KEY` from the C2C key store (Settings > C2C AI, kept in the operating system's credential
store) or from the `GEMINI_API_KEY` / `GOOGLE_API_KEY` environment variables. Leave the `api_key` box empty. A key
pasted into it, or found in a workflow saved by an older version, is moved into the key store and the box is
cleared, so the key is not saved in the workflow or in the image metadata (save the workflow again to remove it from
an old file). If the key store is unavailable the key stays in the box and a warning says it will be saved.

Every run is billed by Google. When ComfyUI runs the node again with exactly the same request (same model, prompt,
settings, reference images, seed and batch count), the images from the earlier run this session are returned and
`info` says `reused` - nothing is paid twice. `C2C_NANO_BANANA_DEDUPE=0` turns this off (2026-11-16).

#### Fixed 2026-11-05

- **Nano Banana (C2C)**: when one call of a batch fails, the images already generated (and billed) are returned,
  and `info` says which call failed (`partial`). It used to return nothing. A failure on the first call still stops.
- **Folder Version Control / Folder Incrementer Set**: `set` with a value above 999 creates only that version's
  folder (a typo could create up to 999,999 folders). Smaller values create every folder, as before.
- **C2C Vault**: a damaged or truncated vault shows "the vault payload is damaged or incomplete" instead of a raw
  decoding error.
- **C2C Farm Submit**: the same workflow on the same backend, profile and project reuses the job that is already
  running or finished, instead of uploading and paying for it again (ComfyUI can drop the node's cache between
  runs). The new `force_resubmit` input (off by default) always sends a new job.
- **Prompt Relay (kijai backend)**: the masks are patched into the loaded Kijai model, because his sampler offers no
  per-run hook (checked against WanVideoWrapper nodes_sampler.py). Deleting the node therefore does not remove
  them; run **Prompt Relay Restore (Kijai)** on the model or reload it. The node now says so.
- **Folder Incrementer**: in an API run with no source widget filled, re-queuing now moves to the next version
  when the shot's folder (found from the workflow) got a new one; it could keep returning the old version.

#### AI keys can be managed only from this machine (2026-11-05)

Setting, deleting, importing or listing the C2C AI keys (`/c2c/ai/keys/...`) now answers only the ComfyUI page
opened on this machine (127.0.0.1 or localhost), the same rule as the Magnific account routes. Before, on a server
started with `--listen`, any machine on the network could overwrite or delete your keys, and the import route
read any file path. Through an SSH tunnel the page still counts as local.

#### Plain errors instead of silent fallbacks (2026-11-04)

- **VAE Merge (MEC)** stops with the reason when a merge cannot be built (unreadable input, weights that do not fit,
  not enough memory to copy the VAE). It used to return the unmerged first VAE as if it had worked, and in the
  out-of-memory case it changed that input VAE in place.
- **Control AOV (C2C)** stops when a pass you selected (depth, pose, normal, SAM matte) produces nothing, and names
  the backend's error. It used to hand ControlNet an all-black map. Passes left on `off` still output black.
- **Mask + Matting `auto` / `auto_best` pick only backends that can run here** (2026-11-07). On a clip they used to pick
  SeC, which is never installed, and then silently fell back to the approximate GrabCut path even with SAM 3 available.
- **Node explanations never call a paid service on hover** (2026-11-07). The explainer's `auto` setting uses a local
  GGUF model if one is installed, else the built-in text; your cloud key is used only when you pick `api`.
- **Image Mask Editor**: pressing Enter on a focused button (for example Cancel) no longer saves and overwrites the mask;
  Ctrl+Shift+Z redo and Caps Lock undo work in every C2C editor (2026-11-07).
- **Old nodes keep their settings and links when a saved workflow updates them** (2026-12-08). A migrated node no
  longer gets its old widget values put back after load (a renamed choice such as `union` -> `union (max)` stayed
  on the old name and failed to queue), and links now land on inputs that grow as you connect them (for example
  `masks.mask_0`, `masks.mask_1`).
- **Workflow Doctor finds missing pieces** (2026-12-08): node types this server lacks (with the saved pack name), model
  files missing from their folder (if the same file sits elsewhere in that folder, a reversible fix points to it), and
  missing ffmpeg. Checked at every subgraph level; bypassed and muted nodes are skipped.
- **Workflow Doctor fixes show a preview first** (2026-12-08). Both Doctor panels now show each change before and after
  (with the full subgraph path, e.g. `#7:8:5`), dry-run it on a copy and report "fixes N, introduces M", then apply it
  as one undo step (Ctrl+Z restores it). Fixes inside subgraphs now hit the right node; Vault subgraphs are never changed.
- **Workflow Doctor (panel)** shows its findings again - it showed "All clear" for every graph - with working Apply-fix
  buttons that can be undone; the workflow wizard no longer keeps the canvas repainting after you close it (2026-11-07).
- **Control AOV (C2C)** has a new last input, `allow_download` (off by default; saved workflows keep their values).
  Without it no backend downloads anything: an installed copy (a models folder or the Hugging Face cache) is used, or
  the info output says what is missing. Before, Depth Anything / DepthCrafter / NormalCrafter / DVD fetched weights
  (several GB, DVD's are non-commercial) on first use without asking. Depth-Pro now runs through transformers' own
  model when Apple's package is not installed, and is returned as inverse depth (near = bright) like the other depth
  backends; Depth Anything 3 and DVD say how to install them instead of pointing at a `third_party` folder that a
  normal install never has.
- **Tile Plan / Tile Split / Tile Merge / Identity Lock** cache again: an unchanged re-queue no longer re-runs them
  (and the model between them) or logs an IS_CHANGED warning every time.
- **SAM Model Loader (MEC)** refuses a checkpoint that does not fit the SAM 2.1 architecture (a SAM 3 file used to
  load into it with random weights and give garbage masks), and says when the `sam2` package is missing. The
  model-free fallback (labelled approximate) still applies unless `C2C_MODEL_FALLBACK=off`.
- **SAM Mask Generator (MEC)** stops with the reason when SAM cannot run (no fitting predictor, a prediction error)
  or when GroundingDINO fails on a text prompt; it used to return an empty mask or drop the text silently. With
  the model-free stand-in the text is still only noted (that stand-in cannot read text).
- **Face Fixer (MEC)** with denoise 0 leaves the faces as they are (it used to regenerate them completely).
- **ProPainter (MEC)**: colour match "off" really is off in temporal, remove and stitch modes (they ran Reinhard
  on the fill; remove / stitch fixed 2026-11-16).
- **Mask Refiner (MEC)**: `preset` and `advanced_overrides_json` take effect with auto edge lock on (the subject
  profile used to overwrite them); `balanced` gives exactly the same result as before (2026-11-16).
- **SAM Mask Generator (MEC)**: the two GroundingDINO threshold tooltips were swapped; `mask_index` is the model's
  own candidate order, not "best score" (2026-11-16).
- **Mask + Matting (MEC)**: a `holdout_mask` / `core_mask` of another size is resized to the matte and named in
  `info` (it was ignored silently) (2026-11-16).
- **VAE Decode (C2C)**: a workflow saved before `tile_mode` existed keeps its `tile_size` (the new `auto` replaced
  it); under `auto` a `tile_size` above 0 is used as given (2026-11-16).
- **AsymFlow Sampler Patch**: refuses a model that is not a flow model (it gave wrong output silently on EPS /
  v-prediction models) (2026-11-16).
- **Fluid Shot Encoder**: stops with a message when OpenCV is missing (it returned the clip unchanged) and when a
  clip would grow past 4x its frames (+16) (2026-11-16).
- **Folder Version Control**: `set` reports the version the next run will really make when higher versions already
  exist (2026-11-16).
- **Face Fixer (MEC)**: when no face was fixed (no detector and no mask, or nothing found), `info` says why
  (2026-11-16).
- **VAE Merge (MEC)**: `brightness` is a real offset (added to the decoder output layer's bias; it was also added to
  its weights, which made it depend on the picture). Results with brightness 0 are unchanged (2026-11-16).
- **Control AOV (C2C)**: a requested edge or motion pass that produced nothing (e.g. OpenCV missing) stops the run
  with the reason, like the other passes (2026-11-16).
- **Mask Tools (C2C)** `key: difference`: a clean plate with fewer frames than the clip holds its last frame (it
  crashed); the report says so (2026-11-16).
- **SAM Mask Generator (MEC)**: a text prompt that GroundingDINO finds nothing for, with no point / box / mask, stops
  with the words and thresholds to change (it ran on with no prompt) (2026-11-16).
- **Video Comparer (C2C)**: the audio spectrogram / loudness modes name the missing package (librosa / pyloudnorm)
  instead of showing a black picture (2026-11-16).
- **LocateAnything Grounding**: can be stopped between frames and shows progress (2026-11-16).
- **Mask + Matting, SAM Model Loader (auto), SAM Multi-Mask Picker, Semantic Segment**: run on ComfyUI's device
  (`--cpu`, the chosen GPU) instead of any GPU torch can see (2026-11-16).
- **Mask Track (MEC)**: new `allow_download` switch (last input, off by default, shown only for stabilize +
  raft_flow). Without it, raft_flow no longer downloads torchvision's RAFT-small weights; when they are missing the
  mask passes through and the `warning` output says why (2026-11-17).
- **SAM Mask Generator (MEC)**: with several boxes in `bboxes_json`, `info` is JSON and names the points / box / crop
  settings that are not used (each box is segmented on its own) (2026-11-17).
- **Image Mask Editor (C2C)**: recording the input frames for the editor is faster: an unchanged re-run skips the
  full content hash (measured 2.0 s -> 0.007 s for 120 frames of 1344x768) and frames are encoded in parallel (13.8 s
  -> 5.3 s first time) (2026-11-17).
- **Face Landmarks (C2C)**: only the controls that matter are shown, in collapsible sections (Tracking, Confidence,
  Output, Model setup and the appearance groups), and the node resizes to fit in both renderers and inside subgraphs
  (default node 1434 px / 55 controls -> 272 px / 3). Saved workflows keep every value (2026-11-17).
- **PAR Desqueeze / Resqueeze** keep scene-linear EXR values above 1.0 and below 0 (they were clamped to 0-1).
- **Video Stabilizer (MEC)**: the padding mask has the size of the stabilised frames when the framing changes it.
- **LocateAnything to SAM (MEC)**: on a batch, each box marks only the frame it was found in (each frame used to get
  the union of every frame's boxes).
- **Save Video (C2C)** Folder Version naming: on a server reachable from other machines (`--listen`) the subfolder
  must stay inside the C2C media roots (a `../` or absolute subfolder used to write anywhere). Local servers are
  unchanged.
- **ProPainter (MEC)** stitch and stitch_refine now take the stitcher output of **Inpaint Crop Pro**. That input
  was typed `STITCH_DATA`, which no node produces, so these modes could never be wired. Per-frame crop positions
  are kept. A clip whose crop size changes from frame to frame is refused with a message.
- **Face Fixer (MEC)**: when face detection cannot run (ultralytics missing, model not found, a model error), it
  still falls back to the mask's box, and `info_json` now says why (`detection`). Each frame also records where its
  faces came from (`source`: detector / mask / none). Before, the image could come back untouched with no word.
- **Locate Anything Grounding (MEC)**: switching `device` loads the model on that device (the cached copy stayed
  on the old one), only one copy is kept, and ComfyUI's memory release frees it. `confidence_threshold` has no
  effect (the model returns no scores); its tooltip now says so.
- **Mask Refine (MEC)**: broken `advanced_overrides_json` stops with a message (it was ignored silently); unknown
  keys still run and are listed in `info` (`overrides_ignored`).
- **SAM Multi-Mask Picker (MEC)** stops with the reason when SAM cannot run (no predictor, a prediction error,
  out of memory on the CPU retry too); it returned an empty mask. Its mask thumbnails now refresh whenever the
  masks change.
- **SAM Mask Generator (MEC)**: `existing_mask` is used from the first pass (at the default one refinement pass it
  did nothing), and `score_threshold` really discards: when no mask reaches it the mask is empty and the info says
  the best score.
- SAM nodes and Semantic Segment no longer wrap HDR values above 1.0 when they convert the frame for the model.
- **Mask Placement (MEC)**: `feather_px` applies when the placement has no feather of its own (a fixed 6 px was
  used), and a missing opencv is reported in words.
- **Mask Placement (MEC)** fix (2026-11-19): a new node no longer writes a placeholder quad sized for a 512 x 512
  frame before its first run (on any other frame size the matte landed off-frame); an untouched node now gets the
  centred quad of the real frame, and the first drag stores real frame pixels. A placement already saved is kept.
- **Mask Placement (MEC)** `track_mode = object_track` (2026-11-18) follows the picture inside the quad from frame
  to frame (feature tracking + a perspective transform per frame, no model); frames with too little detail keep the
  last placement and `info` says which. How-to: [docs/mask-placement.md](docs/mask-placement.md).
- **Video Stabilizer** (2026-11-18): the three old nodes (Classic / Dense Flow / Auto) are removed; saved workflows
  turn into Video Stabilizer on load with the method the old node ran (`C2C_LEGACY_STABILIZERS=1` keeps them).
- **Save Video (C2C)** (2026-11-19): H.264 (NVENC) encodes at most 4096 px a side; a larger clip is now refused
  before ffmpeg starts, naming H.265 / AV1 (NVENC) or the CPU encoder (it used to fail with "NVENC could not start").
- **Mask Refiner: protect thin structures** (2026-12-01): `protect_thin` (section Thin) puts back the input mask's
  threads, bead strings and strands under ~4 px wide after every other stage, so an opening, guided filter, feather
  or threshold can no longer erase them; the wide parts are refined as usual. Off by default.
- **Mask Refiner: foreground colour** (2026-12-01): turn on `estimate_foreground` (section Foreground) and the new
  last output `foreground` gives the subject's true colour in the edge - hair, beads, threads, motion blur - with the
  old background taken out (blur fusion, Forte & Pitie 2021, written from the paper). Comp it with `alpha` over a new
  background and the old-background fringe is gone. Off: the output is the input image. Synthetic test: edge colour
  error 0.222 -> 0.028; not yet measured on real footage.
- **Mask Refiner / Mask Track viewer** (2026-11-19): after a run both show the plate with their matte (scrub, Comp /
  Alpha / Checker / Overlay, coverage / edge detail / flicker). **Mask + Matting** shows the matte of the newest
  finished frame while it runs (setting "Live matte while running").
  Since 2026-12-01 their frame bar is the shared C2C timeline (the same in every Code2Collapse pack): click or drag
  the ruler to scrub, type a frame or a timecode (hh:mm:ss:ff), arrow keys step (Shift = 10), Home / End jump to the
  ends, and [ / ] jump between markers.
  Since 2026-12-01 the QC row starts with one overall verdict (for example "QC amber · 1 to check": the worst of
  coverage, edge detail and flicker, and at most amber when a single frame pops even if the average is fine). Every
  frame whose matte pops is marked on the ruler (red / amber); [ / ] jump between them and clicking the chip goes to
  the worst one. The flicker tooltip's "worst frame" now names the real clip frame (it named a measured index).
  The **Diff** view shows this frame's matte against the frame before it: green where it gained, red where it lost,
  grey where it stayed; the tag gives the share of the frame (for example "vs frame 14: +4.6% gained, -0.42% lost"),
  so a pop or flicker shows as a shape you can see.
- **Load Video (C2C) + a Wan 2.1 / 2.2 VAE** (2026-11-19) now encodes the clip as an exact stream (the latent equals
  core's VAE Encode), with spatial tiles when a step would not fit the GPU - no more Load -> IMAGE -> VAE Encode detour.
- **SeedVR2 preview** (2026-11-19): tiles of its tiled VAE decode appear as they finish.
- **Video Inpaint (ProPainter)** (2026-11-19): new `backend` - `auto` uses ProPainter only if you installed it, else a
  model-free OpenCV fill (approximate). Saved workflows keep ProPainter. Audit in the C2C workspace (L7.92).
- **New features (A25)** (2026-11-19): Size, Conditional Switch, Execution Timer, Batch Range, Probe, Number Lerp,
  Seed List, Text Template; Video Stabilizer (horizon lock, path correction, rolling shutter), Video Comparer (change
  report), Frame Player (rotate + pad, source map), PAR (lens metadata, overscan, round-trip check), Audio Reverser
  (range, grain), Fluid Shots (scene cuts, local motion, audio retime, integrity), AV Handles (grid-aligned, exact
  audio), Save Video (pingpong, verified delivery manifest). Every new input is appended with a default that keeps
  saved workflows exactly as they were; see each node's tooltips.
- **Video Frame Player** (2026-11-19): a clip longer than 120 frames reaches the player as ONE small proxy video
  instead of a picture per frame (300 frames: 54.8 MB of PNGs -> one 10.8 MB file; the browser holds one video, not
  300 images). Every frame of the proxy is a keyframe, so scrubbing lands on the exact frame. Setting: "Frame Player:
  one proxy video above (frames)"; 0 keeps a picture per frame.
- **Previews use less memory** (2026-11-19): Video Comparer's browser preview is encoded a few frames at a time (60 x
  720p: 7.6 s -> 2.4 s), Frequency Separate's preview no longer copies the whole batch (+647 MB -> +29 MB).
- **Save Video stream save** (2026-11-19): Wan 2.2 latents are now decoded in spatial tiles too (as Wan 2.1 already
  was) when tile_mode asks for them; a VAE that cannot be tiled says so instead of ignoring the request.
- **Deprecated nodes** (2026-11-19): each one says, once per run, what replaces it; a page per node in
  [docs/migration/](docs/migration/README.md) shows the replacement and the measured parity.
- **Tooltips on every input and output** (2026-11-19): all 88 current nodes now explain each of their inputs and
  outputs when you hover them (before: 59% of them). Every text was checked against what the code does; no input
  name, order or default changed. They are also listed in [NODE_REFERENCE.md](NODE_REFERENCE.md).
- **Mask + Matting** (2026-11-19): `attention` and `offload` had no effect (no backend reads them). They are now
  folded away on every backend and their tooltips say so; saved workflows keep their values.
- **Segment (C2C)** (new, 2026-11-19, owner card P04): the start of the one segmentation node. This first version
  finds objects by words ("person", "person:3, dog"), clicks or boxes on ComfyUI's own SAM 3 / 3.1 (the same model the
  Mask + Matting viewer loads, shared), with one mask per object, their union and boxes. A clip is tracked: the
  objects found on `seed_frame` are followed forward and backward with one tracking state (`video = per frame` does
  each frame on its own). `refine` (EXPERIMENTAL, off by default) re-decodes each mask with prompts mined from it
  (SAMRefiner, ICLR 2025). Measured on three synthetic shapes with exact truth (SAM 3.1, CPU): boundary F 0.983 ->
  0.995 but IoU 0.995 -> 0.991, at 1.7-2x the time - not better overall on easy cases, so it stays off. Targets
  `face parts` and `clothes` give one mask per class named in the prompt ("skin, hair, mouth"; "upper_clothes,
  pants") from the face / clothes parser (a separate download: tick `allow_download`). Automatic masks follow. Design:
  docs in the C2C workspace (L7.123).
- **Mask Tools (C2C)** `grade` (2026-11-19) works like Nuke's Grade on a matte: black point, white point, lift and
  offset join gain / gamma / clamp / invert (new controls at their defaults change nothing). The report's coverage now
  reads in percent for grade, difference key, transform and grow / shrink (it showed a 0..1 value with a % sign).
- **Mask Track** `consistency_check` (2026-11-19) has a new metric, `edge_stability`: how much the matte's EDGE moves
  from frame to frame, following the picture's motion when the video is wired, so only flicker counts. A chart on the
  node shows the score per frame pair and marks the worst ones.
- **Mask Tools (C2C)** edge_spread with no mask wired outputs an empty mask instead of nothing.
- **Mask Tools (C2C)** `grow / shrink` extends a matte in any direction: `grow_angle` turns the up / down / left /
  right axes, `grow_units` takes pixels or % of the matte's own size, `grow_falloff` gives the grown band a soft edge,
  and with Face Landmarks' `pose_keypoint` wired into `face_pose` the axes follow each frame's head tilt
  (`grow_follow_face`). At the defaults the result is exactly the old grow (2026-11-17).
- **Image Mask Editor (C2C)** previews round to the nearest code value instead of truncating (they were half a level
  too dark) (2026-11-17).
- **Multi-GPU on/off and preview decoders:** Settings > C2C > Multi-GPU > **C2C Distributed (multi-GPU)** switches
  multi-GPU splitting on or off (after a restart). With **Never download models** on, C2C also no longer downloads the
  small preview decoders (TAESD) for sampler previews (2026-11-18).
- **Two more settings:** Multi-GPU > **Unload idle GPU workers after (s)** (0 keeps the extra GPUs' model loaded) and
  Video > Load > **Automatic decoder may use** (exact / fast / gpu, for Load Video's decoder "auto"). The environment
  variables still work and take priority (2026-11-18).
- **Tensor Inspector / SeedVR2 preview switches now do the whole job:** turning off "Tensor Inspector: enabled"
  also stops it measuring every node's outputs (from the next start), and turning off "SeedVR2 preview" also stops
  C2C hooking into the SeedVR2 upscaler for new runs (2026-11-18).
- **More switches in Settings > C2C:** Diagnostics > Per-node time and memory, Masks > Matte viewer, Models &
  Downloads > Model-free fallbacks, Video > Save > Encode with FFmpeg, Vault > Unlock lasts (minutes), Masks > SAM 3.1 refine pass, Video > Save > Write a
  source proxy and Previews > Do not force sampler previews on. Each was
  only an environment variable before; the variables still work and take priority (2026-11-18).
- **C2C Control Center:** open it from the C2C OmniPill (Tools) or the command palette ("C2C: Open Control
  Center"). It shows the ComfyUI, frontend, PyTorch and CUDA versions, free RAM and VRAM, every installed C2C pack
  with its version and node count (and any node ids another pack took over), problems found at start-up, and
  settings fixed by environment variables. "Copy diagnostics report" copies all of it for a bug report, with no
  keys or tokens in it. It answers only on the ComfyUI machine itself (2026-11-18).
- **New settings:** Settings > C2C > Models & Downloads > **Never download models** (no CustomNodePacks, WanNodeExperiments, WanAnimatePreprocessV2 or GLM-Image node downloads weights,
  even with its own Allow Download ticked) and Video > Upload > **Largest upload (MB)**. The environment variables
  `C2C_NO_DOWNLOADS` / `C2C_UPLOAD_MAX_MB` still work and take priority (2026-11-18).
- **Folder Version Incrementer (old Set node):** asking it to reserve more than 999 versions makes only the highest
  folder (since L9.135); its status now says so instead of claiming the whole range (2026-11-18).
- **Sharper previews:** Video Comparer (wipe / onion / side by side / difference views) and Video Frame Player now
  draw at your screen's pixel density and at the canvas zoom, so they stay sharp on high-DPI screens and when you
  zoom in; nothing else about them changes (2026-11-18).
- **Security:** the model browser sent your Civitai / Hugging Face token to any address that merely *contained*
  "civitai" or "huggingface" (for example `civitai.example.net`); now only to civitai.com, huggingface.co and their
  own subdomains (or the base you configured). Keys are also removed from C2C log lines, error records and AI
  payloads, including the newer key shapes (Groq, xAI, Perplexity, Fireworks, Replicate, OpenAI project keys)
  (2026-11-18).
- **Saved workflows are leaner:** display-only panels (previews, status strips, editors) no longer write empty values
  into the workflow file. Old files still load with every setting intact (2026-11-18).
- **Face Landmarks:** with tracking on, "largest face" stays on the same person while they are in view instead of
  jumping to whoever is momentarily bigger; it chooses again after a scene cut (2026-11-18).
- **Fluid Shot Decoder:** a new `info` output says when the processed clip had a different frame count and the
  timing is only approximate; turn off `allow_approximate` to stop with an error instead (2026-11-18).
- **Magnific (sign-in nodes):** a slow or offline service no longer delays ComfyUI loading its node list: the last
  lists are shown while they refresh in the background (2026-11-18).
- **C2C Bypass Manager** (new tool, not a node): right-click a node -> "Every <type>" -> bypass / mute / set to normal
  every node of that type, including inside subgraphs; the canvas menu does it by name pattern and restores
  everything; Ctrl+Alt+Shift+B / M / N do it for the selected node's type; the "Bypass" chip in the C2C bar opens a
  list of every node type with a one-click normal / bypassed / muted button and named sets saved with the workflow.
  One undo step per action; pinned nodes are never changed. Setting: C2C > Canvas > Bypass Manager (2026-11-18).
- **Security:** the C2C AI configuration, policy, spend cap and backend test, the stored secrets (`/c2c/secrets/*`,
  incl. the Vault's keys) and the Diagnostics API-key routes answer only the ComfyUI page on this machine (an SSH
  tunnel counts as local). On a `--listen` server a network client could otherwise point an AI backend at its own
  host and receive your stored key (2026-11-18).
- **Previews come back after a workflow-tab switch** (Video Frame Player, Video Comparer, Save Video, Frequency,
  Image Mask Editor): they used to come back empty; now the last result shows again without re-running, and core's
  duplicate image under these nodes is hidden. Save Video's change check no longer copies the whole clip on every
  queue (measured 120 x 1080p: +2.8 GB / 4 s before, +63 MB / 0.4 s now) (2026-11-18).
- **All CNP nodes** show only the controls that matter for the current settings, in collapsible sections, and resize
  to fit in both renderers and inside subgraphs; saved workflows keep every value (2026-11-18).
- **Inpaint Crop Pro** `mask prepare` without an image stops with a message when `stitcher` or `cropped_image` is
  wired (the next node crashed); the mask-only use is unchanged.
- **Mask Failure Explainer (MEC)**: `ring_width`, `blur_threshold` and `brightness_threshold` now change the
  analysis (they were ignored).
- **Nightcall Crimson look** (2026-12-03): new default node theme - midnight indigo bodies, flat header with a faint static scanline, 1 px rim in each pack's colour (CNP violet, MiniMax magenta, WNE icy cyan, NukeMax amber, LTX mint, H2Vault crimson, MAGI orchid). Settings › C2C › Appearance: **Accent chrome** adds a 2 px pack bar and a soft glow on the selected node; **Reduced texture** removes the scanline and star specks. Earlier themes stay selectable.
- **C2C Parallel VAE Decode / C2C Wan 2.2 Expert Pipeline** (2026-12-03, multi-GPU): split a video decode into time chunks across GPUs (causal-VAE warm-up handled; one GPU = identical to VAE Decode), and keep Wan 2.2's high- and low-noise experts on separate GPUs so consecutive samples overlap. Speed-ups not yet measured on real multi-GPU hardware.
- **Run this node (C2C)** (2026-12-03): right-click any node with an IMAGE or MASK output and choose "Run this node (C2C)" to run only that node and what feeds it, with a temporary preview - the rest of the workflow does not run and the graph is not changed. Works inside subgraphs (all instances of a subgraph run).
- **Alpha in the Video Frame Player** (2026-12-03): RGBA clips show over a checkerboard, and a RGBA / RGB / A chip switches the channel view without a re-run (PNG previews keep alpha). The preview now also shrinks when the node is made smaller.
- **Video Comparer fixes** (2026-12-03): live luminance difference uses Rec.709 like the server, per_channel shows the server's R / G / B / luma grid live, bit_depth_crush renders on the server (an 8-bit canvas cannot show it), the wipe handle uses the theme accent, and the float readout stays alive after the run (recent frames up to C2C_PIXEL_KEEP_MB, default 256 MB, are kept).
- **Empty C2C Vault in Nodes 2.0** (2026-12-03): no more core "Image failed to load" panel on an empty vault.
- **Timeline: trim readout and snapping** (2026-12-02): the Load Video, Save Video and compare players show "in · out · frames · seconds" under the track, and while dragging, the playhead and the in / out handles snap to each other, to the clip edges and to markers (within 6 px). Hold Shift to drag without snapping.
- **Video Frame Player keeps memory bounded** (2026-12-02): decoded preview frames now live in a 1 GiB cache around the playhead (a full-HD 120-frame clip still fits whole), a thin cyan bar under the timeline shows which frames are cached, and muting / bypassing / removing the node or a new run frees them.
- **Saved values stay on the right widget** (2026-12-02): every C2C node now also saves its widget values by name. If a workflow's values come back shifted (for example after a node gained or hid a widget), they are put back on the right widgets by name when it loads. Old saves load exactly as before; core and other packs' nodes are untouched. Idea from NKD-Basic-Tools' schema guard (MIT).
- **Video Comparer: A / B float readout** (2026-12-02): click the picture (Alt+click in wipe and onion, where a drag moves the divider) to see the real float value of the same source pixel in A and in B, and A−B. A and B may be different sizes; each side maps the click to its own pixel. Works in wipe, onion, side by side and the difference views, in both renderers and inside subgraphs.
- **Video Frame Player: exact float value on click** (2026-12-02): click the picture (Alt+click inside an active crop box) to see the real float RGB(A) of that source pixel, e.g. `R 1.25000` on HDR frames, under the 8-bit hover readout. It is read from the frames the node ran on; after other prompts push them out of ComfyUI's cache, the readout asks you to run the node again. Works in both renderers and inside subgraphs.
- **Video Frame Player (C2C)** shows the right frames when two clips of the same size share black borders (it
  could show the previous clip).

---

### FolderIncrementer

Filesystem-aware auto-versioning for output files.

Fixed 2026-11-04: a shot whose name ends in a number lost that number when it came from an image sequence.
`SC_67_SH_2130 (2)/SC_67_SH_2130.####.png` was saved as `SC_67_SH/<date>/v003/SC_67_SH.mov`, because the frame token
was removed twice (`.####`, then `_2130` as if it were a frame number). Exactly one frame token is removed now:
`SC_67_SH_2130/<date>/v001/SC_67_SH_2130.mov`. A numbered frame file (`SC_67_SH_2130.1001.png`) still loses only its
frame number. This applies to Save Video (C2C)'s built-in incrementer, the Folder Version Incrementer and its
on-node preview.

| Node | Description |
|------|-------------|
| **Folder Version Incrementer** | Scans output directory for `v001`, `v002`, … and returns the next available version |
| **Folder Version Check** | Reports how many versions exist |
| **Folder Version Set** | Reserves version slots by creating placeholder directories |

**Key features:**
- **Filesystem-based** — no global counter file; scans the actual directory
- **Cancel-safe** — if you cancel mid-execution, no version is wasted
- **Extension-preserving** — `photo.png` → `photo/v001/photo.png`
- **Optional suffix** — set the new `suffix` widget (e.g. `_Inpaint`) and the
  basename of `filename_prefix` / `output_filename` becomes `photo_Inpaint`
  (folder + `version_string` are unchanged). No more downstream `Concatenate`
  nodes just to tag a pass.
- **Names from the nearest loader upstream** — core, VHS, Pixaroma, OCIO and the NukeMax readers (Read, EXR Pass
  Reader, EXR sequence loaders) all count, so the folder is named after the file that loader reads.

**Outputs:**

| Output | Example | Purpose |
|--------|---------|---------|
| `version_string` | `v001` | Version tag |
| `version_number` | `1` | Integer version |
| `folder_name` | `photo` | Derived from source filename |
| `subfolder_path` | `photo/v001` | For Save Image subfolder |
| `filename_prefix` | `photo/v001/photo` | Without extension |
| `output_filename` | `photo/v001/photo.png` | Full output path |

---

## Workflows

### Best Quality Masking (Single Image)

```
[SAM Model Loader]          [Load Image]
  offload_to_cpu: true         ↓
  dtype: float16          [Points Mask Editor]
        ↓                    ↓ points_json, bbox_json
[Mask + Matting] ←──────────┘  (sam_model ← SAM Model Loader)
  backend: SAM + ViTMatte
  sam_iterations: 2–3
  sam_refine_method: auto
  sam_detail_preservation: 0.85
  sam_edge_contrast: 1.2
        ↓
  alpha → compositing
```

### Fast Iteration

```
[SAM Mask Generator]  →  [ViTMatte Edge Refiner]
  refine_iterations: 2       method: multi_scale_guided
```

### Pick the Best SAM Mask

```
[Load Image]  →  [Points Mask Editor]  →  [SAM Multi-Mask Picker]
                                              ↓ click thumbnail
                                         selected_mask → downstream
```

### Inpaint Pipeline

```
[Load Image] + [Mask]  →  [Inpaint Crop Pro]     →  [Any Inpaint Model]
                              context_expand: 1.5        ↓
                              stitch_blend: edge_aware   [Inpaint Stitch Pro]
                                    ↓ stitch_data ──────→     ↓
                                                         seamless result
```

### Video Masking

```
[Load Video]  →  [Batch Range (C2C)]  →  [Points Mask Editor]
                   mode: first frame              ↓
                                            [SAM Mask Generator]
                                                    ↓
                                            [Mask Propagate Video]
                                              mode: sam2_video
                                                    ↓
                                              per-frame masks
```

### Temporal Mask Morphing

```
[Define masks on frames 0, 15, 30]  →  [Temporal Anchor System]
                                          anchor_frames: "0,15,30"
                                          total_frames: 60
                                          easing: smooth_step
                                                ↓
                                          60 interpolated masks
```

### Alpha Matting (From Any Coarse Mask)

```
[Any Segmentation Node]  →  [Matting Node]
                               backend: auto
                               edge_radius: 15
                                    ↓
                              alpha_mask → compositing
```

### Diagnose a Bad Mask

```
[Load Image] + [Bad Mask]  →  [Mask Failure Explainer]
                                    ↓
                              explanation: "Dark scene (mean=0.12), low boundary contrast"
                              suggested_method: "Try ViTMatte with edge_radius=20"
                              severity: 65/100
```

### Luminance Keying

```
[Load Image]  →  [Mask Tools: key: luma]
                    luma_key_mode: auto
                    luma_key_falloff: 1.0
                    luma_key_gamma: 1.0
                       ↓
                  luminance mask (highlights / shadows / midtones)
```

### SeC + MEC (Video Object Segmentation)

[SeC](https://github.com/9nate-drake/Comfyui-SecNodes) handles tracking, MEC handles edge quality:

```
[SeC Video Segmentation]  →  [ViTMatte Edge Refiner (MEC)]  →  refined masks
```

Install SeC: `cd ComfyUI/custom_nodes && git clone https://github.com/9nate-drake/Comfyui-SecNodes`

### Spline Mask Drawing

```
[Load Image]  →  [Image Mask Editor, mode: spline]
                    spline_type: catmull_rom
                    spline_closed: true
                    spline_feather_radius: 2.0
                       ↓
                  mask → any mask input
                  coords_json → SAM Mask Generator
                  spline_data → Motion Mask Tracker
```

### Motion Detection (Video)

```
[Load Video Frames]  →  [Motion Mask Tracker]
                           camera_compensation: true
                           detection_mode: combined
                           grow_pixels: 4
                                ↓
                          motion_mask → compositing / routing
                          motion_intensity → Switch node
```

### Draw Shape (Quick Masking)

```
[Draw Shape (MEC)]
   shape: star
   cx: 256, cy: 256
   outer_r: 100, inner_r: 40
   num_points: 5
   feather: 4.0
        ↓
   mask → downstream
```

---

## Face Landmarks: look, strength, size, screening, mask and smoothing

**Face Landmarks** shows three controls: **Mask padding** (`mask_grow`), **Stabilise** (`temporal_smoothing`) and **Mask
region** (`mask_part`). Everything else is behind one button, **Advanced (n)**, which also says how many values you
changed. Inputs, order and defaults are the old ones, so saved graphs keep their values; at the defaults the images are
exactly what they were before (tested bit for bit).

**The card on the node** answers three questions after a run: was the face found (and in how many frames), how good are
the points (Good / Usable / Weak), and how does the mouth move. It shows the face with the lines another node would
draw. While it runs it counts the frames. With no face, or a face missing in some frames, it offers one-click fixes.
Hover an output to read where it goes.

**For MiniMax H3:** connect `pose_keypoint` to **H3 Swap Control** (MiniMax H3 Suite). H3 cannot read landmarks itself;
that node draws them as lines for the H3 ControlNet. Press **Use detector style** on the card, or it skips every point. Lines carry **shape only** (head turn, chin, mouth opening). They do
**not** carry skin folds or the small textures that move when a person talks: those must come from the filmed picture.
`landmark_image` is dots for viewing, not an H3 control picture. Details: [docs/face-landmarks.md](docs/face-landmarks.md).

The name prefix gives the group:

- **appearance_**: landmark-image dot and background colours; overlay colours per 620-point kind (`lmk`, `skin`, `lid`,
  `teeth_u`, `teeth_l`, `iris`) and for the 68 and 98 sets; one colour for the whole overlay. Colours are `#RRGGBB`
  and take effect with `appearance_scheme = custom`. They never change the pose numbers.
- **strength_**: overlay opacity (real alpha), landmark-image dot intensity, how strongly unsure points are drawn,
  the confidence below which a point counts as unsure, and a multiplier for the confidence values in pose_keypoint.
  `strength_pose_confidence_mode` = `detector style` gives good faces about 0.8 instead of about 0.2, for nodes that
  skip points under 0.3 (default: as before).
  The coordinates are never touched. `strength_connection_lines` (0 = off) draws the face contours (jaw, brows,
  nose, eyes, lips) as lines between the points, on the landmark image and the overlay; `appearance_line_width`
  sets their width. Lines follow the published 68 and 98 point orders; the 620 dense points have none, so no lines
  are drawn for that set and the JSON says so.
- **resolution_**:
  - processing size: find and crop the face on a smaller frame; points are still reported in source pixels;
  - output size: presets or custom, aspect kept or stretched. Images, mask, pose, JSON and boxes all follow, so
    everything stays aligned.
- **screening_**: minimum face confidence (separate from the face finder's own `finder_confidence`), minimum point
  confidence (pose c = 0, x / y kept), how unsure points are drawn (dim, fade, hide or keep), and rejected faces in
  the JSON for diagnosis. The JSON always keeps every point.
- **mask_**: which faces fill the mask (`mask_faces`: all faces, the largest face, or one face by its position in
  pose_keypoint with `mask_face_index`), grow, shrink, feather, edge softness, threshold, hull smoothing, and a
  preview on the overlay. The MASK stays 0..1.
- **temporal_**: landmark smoothing for video. It adapts: still points stay steady, real motion is followed at once,
  and points the model is unsure of move less. It also offers a lag limit, a scene-cut restart, a restart after a
  lost face, and a stable face order by identity. Raw points stay in the JSON. This is separate from `track_video`.
  With smoothing or stable order on, a scene cut also drops the previous shot's tracking box, so the new shot's
  faces are searched for afresh. A `mask_face_index` past the number of faces leaves the mask empty and says so in
  the JSON.

Measured with the real model on CPU: mean landmark jitter 1.47 → 0.29 px on a shaky clip (strength 0.8); output
resize aligned within 0.07 px. Evidence: `docs/evidence/A27/face/` (workspace).

**620-point colours (GNM classes).** The model's 620 points come in six classes, read by name from the model's
`config.json`. Default overlay colours (visualisation only; editable with `appearance_scheme = custom`):

| class | colour | points |
|---|---|---|
| lmk | `#1E88E5` blue | 416 |
| skin | `#FF8C00` orange | 150 |
| lid | `#00C850` green | 36 |
| teeth_u | `#E63296` magenta | 7 |
| teeth_l | `#FF4DA6` pink | 9 |
| iris | `#FFD700` yellow | 2 |

Colours are written as RGB `#RRGGBB`; the node converts to OpenCV's BGR once for drawing and back to RGB once for
the IMAGE outputs. A class the node does not know is drawn grey and named in the JSON notes.

**When an output is black.** `landmark_image` is black wherever no face was accepted. `landmarks_json` now says why:
each frame has `diagnostics` (face boxes found, faces inferred / accepted / rejected with the reason, points drawn
per class), the summary has each output's size, value range and lit pixels, and a note names the frames without a
face ("the face finder found no face" - try `face_finder = whole image` for a face crop or a lower
`finder_confidence` - or "every face was rejected: ..."). On a large frame with a small face the landmark image is
mostly black even when correct; `lit_fraction` shows it. Evidence: `docs/evidence/FACE_GNM/` (workspace).

**Which part of the head the mask covers (`mask_part`, Mask section).** `whole face (default)` is the mask as
before. Features: eyes, one eye (image left / right), eyelids, brows, nose, lips, inner mouth / teeth. Areas: around
the mouth, cheeks, chin + jaw. Estimated (no landmark covers them; they follow the head's tilt and, with
`mask_head_refine = image edges`, are fitted to the picture): forehead, ears, hair, head + hair. `custom list` joins
several, e.g. `eyes, lips` in `mask_parts_custom`. `mask_invert` gives everything except the chosen parts.
`mask_extend_up / down / left / right` (% of the face height, negative shrinks) extend the mask along the head's own
axes (`mask_extend_follow_tilt`), with an optional soft fall-off. All defaults give the old mask exactly.

**Low light, colour casts, motion blur (`screening_robust_detection`).** `auto` (default): a frame where no face is
found is analysed (brightness, colour cast, sharpness) and retried on enhanced copies (light lift with CLAHE, light
lift after denoise, colour balance, luma only, deblur, a 1.5x look), then with the face box of a nearby frame. The
copies are only shown to the detector; every output keeps the original footage. Frames that already work are not
touched. Measured on the real model: a very dark frame (x0.06), a dark noisy frame, a heavily blurred frame and a
dark motion-blurred frame went from no face to a face; nothing that was found was lost. `always` detects every frame
on the enhanced copy; `off` is the old behaviour. Each frame's `diagnostics.robust` says what was tried and what
worked.

## C2C Vault: lock or seal part of a workflow

A vault is a **protected subgraph**. Outside it is one node with the subgraph's inputs, outputs and promoted
controls. Its inside travels in the workflow as AES-256-GCM ciphertext (format v2; the password is stretched with
Argon2id). ComfyUI's own scheduler runs the inside, exactly like an ordinary subgraph: lazy inputs (LazySwitchKJ),
hidden inputs (NKD's V3 nodes), lists, caching, interrupts and progress all work. The rest of the workflow stays
ordinary JSON.

**Make one:** select the nodes (or a group) and press **Alt+Shift+L**, click the lock button in the selection
toolbox, or right-click one of the selected nodes (or the canvas) and choose **🔒 Seal as C2C Vault** or **🔒 Lock as
C2C Vault**. The selection is turned into a subgraph and locked in one step. You can also right-click a subgraph node
and choose **Protect this subgraph as C2C Vault**. One dialog names the vault, shows what each choice means (who can
run it, who can open it, where it runs, where the key lives) and asks for the vault password; it shows each stage
while it works, and if something fails it says why inside the dialog and leaves your nodes exactly as they were.
This works on the root graph and inside subgraphs.
Protect is one step in the undo history (Ctrl+Z gives back the original nodes); if any stage fails, the graph and
the undo history are exactly as before. Link reroutes on the vault's wires are kept. A second Protect while one is
running is refused.
A Locked vault runs only with a key unlocked in the same browser tab (this applies to old vault nodes too); five
wrong passwords lock that vault for five minutes.

| Profile | Runs | Opens for editing |
|---|---|---|
| **Sealed, authorized installations** (default) | without a password, on your install and the installs whose codes you add | vault password + your authenticator code |
| **Locked** | with the vault password, asked once per browser tab | vault password + your authenticator code |
| **Legacy portable** | anywhere, without a password. **Obfuscation only**: a knowledgeable recipient can extract the graph | vault password + your authenticator code |

- **Open it:** double-click the vault (or right-click → **Open / edit vault…**). After the password and a code from
  your authenticator app, the real nodes open as a native subgraph, and you edit them like any subgraph. Subgraphs
  nested inside work too.
- **Leaving it locks it.** The moment you leave the subgraph, the inside is encrypted again and the vault node is
  back.
- **While it is open,** saving, autosave, exporting and queueing all write the vault locked. A run sends the server
  the vault, never its inner nodes, and copying the open vault is refused.
- **What others see:** the inputs, outputs and promoted controls, previews the inside makes, progress, and the node
  count. Messages, history and saved images name only the vault. An error inside says the inner node's type and the
  message, never its values or traceback.
- **Authenticator:** you set it up once per install (QR code or setup key, plus 8 recovery codes). A code works
  once, so the next sign-in needs the next code, and the dialog says so. A wrong device clock is diagnosed, never
  accepted. **Re-enrol** if a setup key was ever pasted anywhere outside your authenticator app.
- **Authorized installations:** a recipient sends you **My installation code** (right-click a vault), as text or as
  a key file (**Save key file**, a `.c2ckey` holding only the public key). Paste the code, or **Import key file…**,
  when sealing. Your own install is always included.
- **Manage installations & editors / Change password** (right-click a vault, 2026-10-26):
  - After the vault password and a code from your authenticator, add or remove the installations that may run it.
  - Add or remove the installations that may open it for editing. Each editor needs the password and its own
    authenticator; your install stays an editor.
  - Name the entries; the names are stored inside the encryption only.
  - Set a new password.
  - **Apply** re-encrypts the vault with fresh keys and swaps it in only when that worked.
  - Save the workflow afterwards.
  - Honest limit: removing an installation protects new copies only. A copy that installation already has still
    runs there, and a copy saved before a password change still opens with the old password.
- **Missing custom nodes** (2026-10-26):
  - A vault records, inside its encryption, which packs its nodes come from (git URL + exact commit).
  - On a machine without them, every run attempt stops and offers **Install missing custom nodes**. The offer says
    how many packs are needed and from where, never their names. It is also on the vault's right-click menu.
  - One click clones exactly those commits; restart ComfyUI, then run again.
  - Only https on github.com / gitlab.com / codeberg.org / bitbucket.org, and an existing folder is never touched.
    Installing runs the packs' code at the next start, so install only workflows you trust.
  - `C2C_VAULT_INSTALL=off` switches the install off.
- **Old vaults** (C2C Vault - Locked / Sealed nodes) upgrade automatically when a workflow opens. They keep the same
  payload and run on the native scheduler.
- **Where the install key and the authenticator live.** They go in the OS credential store (Windows Credential
  Manager, macOS Keychain, libsecret), or in an encrypted file in ComfyUI's `user/c2c/` when there is none. The OS
  store is shared by every ComfyUI install of the same OS user. Set `C2C_SECRETS_BACKEND=file` to give one install
  (a test copy, a second ComfyUI) its own key and its own authenticator. The C2C testbed sets it.
- Off switch: `C2C_VAULT_NATIVE=off` refuses native vault runs. Old vault nodes keep working.

Scope, honestly: a vault keeps your nodes out of the workflow file, browser storage, history, messages and saved
images. A vault has to be decrypted to run, so anyone who can run it can in principle extract it, and so can anyone
who runs Python inside that ComfyUI process. That means the holder of the password for a Locked vault, or the owner
of an authorized install for a Sealed one. The authenticator guards editing through the UI; it is not extra
encryption. Design: [docs/VAULT_DESIGN_A18.md](docs/VAULT_DESIGN_A18.md).

**Copy / paste with metadata** (Ctrl+C / Ctrl+V, or Ctrl+Alt+C / Ctrl+Alt+V) copies and pastes into the graph you
are looking at, inside subgraphs too. Wires between the copied nodes are kept.

The other C2C canvas tools work inside subgraphs too: sticky notes and wire labels belong to the graph they were made on, and align, find, Doctor, bookmarks, graph health and the undo history act on, or open, the graph that holds the node.

**Workflow issues.** While the graph has a model name that no longer exists or a required input that is not
connected (subgraphs included), a **⚠ N workflow issues** button shows. Click it for the list with one-click fixes.
An input set by a widget (a dropdown, a number, a toggle) never counts as unconnected, on old- and new-style nodes.
- Drag the button anywhere; Alt + arrow keys move it too.
- It never covers the console (Logs / Terminal), the canvas info or an open sidebar: it steps aside and comes back
  to your spot when they close.
- Its position, and the list's position and size, are kept in your ComfyUI settings, not in the workflow.
- Right-click: Reset position, Hide the button. Bring it back from Settings › C2C › Workflow issues or the command
  palette (**C2C: Show the Workflow Issues button**).

Design: [docs/design/workflow_issues_button.md](docs/design/workflow_issues_button.md).

## C2C App Gateway (preview): let others run a workflow without seeing it

A vault protects a workflow on your own machine. To let **other people** run a workflow while only you can open it,
run it on a server you control and put the **C2C App Gateway** in front of it. People sign in to the gateway, see a
simple app page (the inputs and outputs you chose), upload files, change the settings you allowed, follow the
progress, cancel, and download the results. They never reach ComfyUI itself: no editor, no workflow file, no node
graph, no queue or history.

- It is a separate service: `python -m c2c_app_gateway serve --config gateway.json`. ComfyUI listens only on a private
  address (for example `--listen 127.0.0.1`), and only the gateway is reachable from outside, behind your HTTPS proxy.
- Roles: **owner** (everything, including the editor at `/studio/`), **publisher** (publishes their own apps),
  **runner** (runs the apps shared with them). Add the first owner with
  `python -m c2c_app_gateway add-user --config gateway.json --name you --role owner` (it asks for the password).
- Publishing by non-owners is **off by default** (`publishers_enabled`). When you turn it on, every node type in a
  publisher's release must be on your `publisher_allowed_class_types` list; owner releases are not limited. Failed
  sign-ins are logged with a hash of the typed name, never the name itself.
- Each published version is kept unchanged, and you can roll back to an older one. The workflow is stored encrypted
  on the gateway; the app page is built from a separate list of public inputs and outputs.
- What it does not do: it does not hide the workflow from someone with administrator access to the server. Hiding
  ComfyUI's panels (App Mode) is not protection; the gateway does not rely on it.

**Publish an app:** open ComfyUI through the gateway at `/studio/` (signed in as owner or publisher), build the
workflow, then right-click the canvas and choose **📤 Publish as C2C App…** (also in the command palette). Tick the
widgets runners may set (with their limits) and the outputs they get, pick who can run it, and publish. Widgets inside
subgraphs can be published too. Ids and labels you give are public; the nodes behind them are not.

Status: preview. Tested against a real (CPU) ComfyUI with a browser: publishing from the Studio, running, progress,
cancelling and downloading, and the runner being refused everywhere else. Setting it up on a server (HTTPS proxy,
firewall, service, backups): [docs/APP_GATEWAY_DEPLOY.md](docs/APP_GATEWAY_DEPLOY.md). Finished runs and their
outputs are deleted after 72 hours by default. The Vault's `owner_hosted` option is not switched on yet.

## Automation: schedules, watch folders, webhooks

Two panels run workflows without you pressing Run. Open them from the OmniBar (**⏰ Schedule**, **👁 Watch**) or from
the command palette: **C2C: Scheduled Queue & Webhooks** and **C2C: Watch Folder**. The palette commands also work in
Lite mode, which has no OmniBar.

Every panel takes either **Current workflow** (the graph on screen, including its subgraphs) or an **API workflow
file** (Workflow › Export (API)). A normal saved workflow (nodes and links) cannot be queued without the browser, so
it is refused with that explanation. Runs are queued on this ComfyUI's own address and port, through its normal
`/prompt` check, so a broken workflow shows the same error you would get from Run. A prompt saved from ComfyUI's
History carries values ComfyUI stored during that run (`is_changed`). They are removed before queueing; otherwise
ComfyUI would serve the whole run from its cache and do nothing.

- **Schedules** take a 5-field cron (`minute hour day month weekday`, with lists, ranges, steps, `mon`/`jan` names
  and `@daily` / `@hourly`). The panel shows the next three runs as you type. Weekday 0 and 7 are Sunday. If both
  day fields are set, either one matches, as in standard cron. **New seed each run** is on by default: ComfyUI skips
  a prompt it has already run, so without new seeds every run after the first does nothing. A run missed because
  the server was busy is caught up for up to 10 minutes. The scheduler runs only while an enabled job exists.
- **Watch Folder** reacts to new image and video files. A file counts only once it has stopped growing (same size
  on two checks 2 s apart), so half-written renders are not picked up. Files already in the folder are not events.
  **Log it** records the file. **Copy to input + offer a Load node** copies it into `input/c2c_watch/` and shows a
  notice with **Add Load Image** (or **Add Load Video**), which adds the node to the graph you are looking at, inside
  a subgraph too. **Run a workflow on it** puts the file into the workflow's first Load Image (images) or Load Video
  (videos) and queues it. Scans run off the server thread and look at the top folder unless you tick **Include
  subfolders**. Watching ComfyUI's own output or temp folder with *Run a workflow* is refused, because every file
  the workflow writes would start it again.
- **Webhooks** (second tab of the Schedule panel). *Inbound*: register a workflow and get a URL. A `POST` to that
  URL queues the workflow. A JSON body `{"inputs": {"<node id>": {"<input>": value}}}` changes literal inputs for
  that run (wires are never changed). With a secret, sign the raw body: `X-Hub-Signature-256: sha256=<HMAC-SHA256>`.
  *Outbound*: a URL gets a `POST` with `{"event", "data", "ts", "history_url"}` when a run finishes, fails or is
  interrupted (other events are optional). With a secret it carries `X-C2C-Signature`. **Send test** checks the URL.

Schedules, watchers and webhooks are kept across restarts in `user/default/c2c/automation.json`. Secrets are never
written there: they go to the C2C secrets store, or stay in memory if no secrets backend is installed (the panel
says so).

## Multi-GPU: C2C Distributed

Two nodes under **🐺 C2C › 🧰 Core › Distributed** (design and measurements: `docs/c2c-distributed.md`):

- **C2C GPU Inventory** lists every GPU with its architecture (Turing, Ampere, Ada, Hopper, Blackwell incl. B200 /
  GB200 / B300 / RTX 50 / GB10), memory, BF16 / FP8 / FP4 support, and whether this torch build has kernels for it.
  It shows the P2P and NVLink links between the GPUs and spots Grace / aarch64 hosts. It also checks whether NCCL and
  gloo really work here: it creates a process group in a subprocess rather than trusting the OS name. Last, it lists
  which multi-GPU modes this machine can run.
  - **qualify** (off by default) runs the real test: one process per physical GPU, checked all-reduce /
    all-gather / reduce-scatter, latency and bandwidth, a hung GPU detected within the timeout, and the split's
    workers on every GPU.
  - It answers **MULTI_GPU_VERIFIED** only for two or more distinct GPUs that passed; otherwise SINGLE_GPU_ONLY,
    NO_GPU or FAILED.
  - On Windows, torch has no NCCL and its gloo cannot connect processes, so the multi-process part runs on Linux
    (or WSL).
- **LoRA Inspect** (2026-12-07, `LoRAInspectorMEC`, 🐺 C2C/🧰 Core/Model Analysis): model-level report on whether a
  LoRA reaches the model and how large its change is. Inputs `lora_name`, optional `model`, `clip`, `base_weights`.
  It does not judge image quality. A separate with/without A/B scorecard (`nodes/_lora_ab.py`, no node; workspace
  CLI `tools/c2c_lora_ab.py --with <dir> --without <dir> [--refs] [--prompts] [--embedders dino,clip,lpips,arcface]`)
  scores saved paired outputs of the same graph (same prompt, seed, sampler) and returns EFFECTIVE /
  EFFECTIVE_WITH_COSTS / NO_MEASURABLE_EFFECT / INSUFFICIENT_SAMPLES with prompt-level bootstrap CIs and
  Holm-adjusted guards. A missing embedder is reported NOT RUN, never 0. The ArcFace identity metric is NOT RUN
  here until the onnx/protobuf install is fixed. No quality claim is made from it yet.
- **Control AOV weight-free modes** (2026-12-07): `id_matte_model = classical_regions` (k-means colour regions; IDs
  follow colour, not objects) and `normal_model = classical_from_image` (Sobel normals of the classical depth
  heuristic), plus `depth_model = classical_approx` (vertical position + sharpness + haze). All three need no
  weights, are APPROXIMATE, not model inference, and say so in `info`.
- **C2C Multi-GPU Split** splits each model call over the GPUs of one machine, on Windows and Linux (no NCCL
  needed). Each GPU holds a full copy of the model, made by ComfyUI's own multi-GPU loader. Put it last in the model
  chain. With one GPU the model passes through unchanged.
  - **Any model:** the call's batch items go to different GPUs: cond and uncond with CFG, an image batch, the tiles
    from Tile Split. Measured with Flux: same result as one GPU (float32 rounding).
  - **Wan 2.1 / 2.2 and MiniMax H3 (text-to-video verified):** the tokens of one item are split too, and attention is
    exchanged between the GPUs (Ulysses all-to-all, Ring, or both). The result is the same as on one GPU:
    bit-identical for Ulysses at 2 and 4 GPUs, and within the precision's own rounding otherwise.
  - **Wan 2.2 S2V** (2026-12-07): token-split adapter for video + reference + motion tokens and the audio injector. CPU exactness vs one device: max error <= 4.8e-07. Not verified on GPUs.
  - **Flux / Flux.2 / Kontext** (2026-12-07): token-split adapter (image tokens split, text stream kept whole; Ulysses and Ring). CPU exactness vs one device: max error <= 3.8e-05. Flux ControlNet and `index_timestep_zero` references fall back to one GPU with a warning. Not verified on GPUs.
  - **LTX / LTX-2 and LTX audio-video** (2026-12-07): token-split adapter (video tokens incl. keyframe/guide tokens split; text and audio kept whole). CPU exactness vs one device: max error <= 1.2e-05. A guide strength other than 1 (attention bias mask) falls back to full compute on every GPU with a warning. Not verified on GPUs.
  - **Flux ControlNet under the token split** (2026-12-07): each GPU adds the ControlNet residual rows of its own token shard. CPU exactness vs one device: max error <= 1.9e-05. Other model families run a ControlNet call on one GPU with a warning (they take control through their inputs instead). Not verified on GPUs.
  - **Speed-up has not been measured yet** (that needs a machine with two or more GPUs).
  - **Limits:**
    - every GPU holds the whole model, so this does not pool memory: a model too big for one GPU does not fit here
      either (that is model sharding, a separate project);
    - ControlNet and self-attention masks are refused on the token-split path;
    - other models are batch-split only.

    The node's **plan** output lists the mode, devices, memory per GPU and how data moves between GPUs before
    sampling starts.

With Wan or MiniMax H3, the batch items go to GPU groups first (no exchange needed) and each group splits the
tokens: on 8 GPUs with CFG that is cond and uncond on 4 GPUs each. You do not need ComfyUI's own **MultiGPU CFG
Split** with this node: it splits the batch itself, over all GPUs instead of one GPU per cond.
`C2C_DISTRIBUTED=off` switches the nodes off. `C2C_DISTRIBUTED_SIMULATE=2` runs two ranks on the one GPU (or
CPU) you have, to check a setup before renting GPUs. It is slower, never faster.

**2026-11-15.** A GPU whose architecture this PyTorch build has no kernels for is refused before the run, with the
wheel to install (cu126 / cu128), instead of failing mid-run. The worker processes' model copies are released by
ComfyUI's **Unload models** (and its out-of-memory path); `C2C_DISTRIBUTED_IDLE_UNLOAD_S=<seconds>` also releases them
when idle. The inventory now records which attention backends really ran and, on cc 8.9+, an FP8 check. Multi-GPU
behaviour and speed are still not measured on real hardware.

**2026-11-13 repairs (A27).**
- The split now refuses a model that already carries block patches from other nodes, such as core's MiniMax H3 Fun
  ControlNet or a block cache. Before, it silently replaced them, so the ControlNet stopped working.
- A stuck GPU thread can no longer hang the sampler.
- With `C2C_DISTRIBUTED=off`, core's own CFG split stays intact.
- A call that falls back to one GPU is logged as a warning.
- **C2C GPU Inventory** additionally reports:
  - PTX, read from the real build flags;
  - build coverage for V100 / T4 / A100 / L40S / H100 / B200 / B300;
  - driver, CUDA, cuDNN and NCCL versions;
  - GPU UUIDs and optional extensions;
  - the four multi-GPU modes, listed separately (jobs, pieces of one job, sequence parallel, weight sharding: only
    the last one lowers memory per GPU, and no node does it yet).
- **qualify** also runs fp16 / bf16 kernels on every GPU.
- `c2c_distributed/jobgraph.py` (2026-12-08, groundwork, no node yet): a job graph where a step runs only after every
  step it depends on is **accepted** (by an automatic check or a manual approve / reject), with retries on a new seed
  and a JSON report. Verified on CPU with unit tests only; which nodes use it is still open.
- `c2c_distributed/workers.py`, `raylight.py`, `bench.py` (2026-12-08, groundwork, no node yet): job-graph steps run
  on one worker per GPU (results identical to a single worker; a lost worker's step reruns elsewhere); Raylight is
  detected without importing it; benchmark reports write "null + reason" for anything not measured. CPU-simulated only.
- `GET /c2c/distributed/health` (2026-12-08): read-only worker health (GPU memory / use / queue, each live worker,
  which multi-process ranks are alive). Answers only the ComfyUI page on this machine; paths and secrets are redacted.
- The multi-process (Linux / NCCL) rank runtime has a self-test: `python -m c2c_distributed.procrun --world 2`. It
  is verified on CPU ranks only; GPUs are not verified yet.
- **C2C Multi-GPU Split** has a new optional input, **rank_backend**, at the end. The default, `threads`, matches every
  saved workflow. `processes (Linux, NCCL)` runs one worker process per GPU, each loading its own copy of Wan or
  MiniMax H3 from the same files with the same LoRA patches. Results match one process (checked on CPU test ranks),
  but this is not yet verified on real GPUs.

## VRAM Management

All nodes are designed to work on **low-end GPUs** (4–6 GB VRAM):

- **VRAM monitoring** — model loading logs a warning when free VRAM drops below 2 GB
- **OOM recovery** — if GPU runs out of memory, nodes fall back to CPU instead of crashing
- **Offload to CPU** — SAM Model Loader has `offload_to_cpu` to keep models in system RAM
- **Auto memory cleanup** — all nodes run `gc.collect()` + `torch.cuda.empty_cache()` in `finally` blocks
- **dtype control** — use `float16` or `bfloat16` to halve VRAM usage
- **Torch-only fallbacks** — if `opencv-python` is not installed, all nodes fall back to pure PyTorch implementations (slightly slower but functional)
- **VRAM tiers** — each node declares its tier (1 = no model, 2 = one model, 3 = multiple models) so you can plan your workflow

---

## Running Tests

The test suite stays on the developer's machine and is not in this repository (owner rule 2026-10-23). CI boots
ComfyUI with this pack and fails on an import failure, no registered node, or a traceback from the pack
(`.github/c2c_boot_check.py`). Where the suite exists locally, it covers all pure-tensor nodes (no GPU models
required):

```bash
# Run all tests:
python -m pytest tests/ -v --tb=short

# Run a specific node's tests:
python -m pytest tests/test_luminance_keyer.py -v
python -m pytest tests/test_inpaint_suite.py -v
python -m pytest tests/test_mask_failure_explainer.py -v
python -m pytest tests/test_temporal_anchor.py -v
python -m pytest tests/test_sam_multi_mask_picker.py -v
```

---

## Troubleshooting

| Problem | Solution |
|---------|----------|
| `ModuleNotFoundError: cv2` | `pip install opencv-python>=4.7.0` — nodes will use torch fallbacks but cv2 gives better quality |
| `ModuleNotFoundError: transformers` | `pip install transformers pillow` — only needed for ViTMatte matting |
| Torch version mismatch after `pip install -r requirements.txt` | Reinstall your ComfyUI torch: check [PyTorch install page](https://pytorch.org/get-started/locally/) for your CUDA version |
| SAM model not found | Place `.pth` / `.pt` / `.safetensors` in `ComfyUI/models/sams/` or `ComfyUI/models/sam2/` |
| `Model '...' is not installed and downloading is off` | Put the named file in the folder the message gives, or tick the node's `allow_download` (MaskOps: `auto_download`) |
| Result says `approximate` / `model-free` | The model is missing; the node used its model-free method. Its `model_status` says why |
| CUDA out of memory | Enable `offload_to_cpu` in SAM Model Loader, use `float16` dtype, reduce image resolution |
| Nodes not showing in menu | Check the console for the `[C2C] CustomNodePacks: ... nodes loaded` line. If it is missing, check for import errors in the console output |
| The browser hangs on the loading screen or the canvas stops responding | Start ComfyUI with `C2C_NO_FRONTEND=1`. This pack then serves no browser code, and its nodes still run. If the problem goes away, it comes from this pack's front end: please send the browser console (F12) output. |
| Runs feel slow on big image batches | Image batching (Settings > C2C > Image batching) only splits a batch when it would not fit in memory. The tensor inspector computes nothing during a run. `C2C_TENSOR_INSPECTOR=0` turns it off completely. The Insight node timer no longer waits for the GPU after each node; `C2C_INSIGHT=0` turns that hook off, `C2C_INSIGHT_SYNC=1` brings back exact per-node GPU times for profiling. |
| A core mask / image node is slow on long batches | Set Image batching to **Universal**. For operations C2C has a proven faster version of (today: core **Grow Mask**, **Feather Mask** and **Quantize Image**), Universal runs that version instead: it is checked against the original node on this machine before first use (results must be identical to the bit) and timed once per frame size, and the original runs wherever it is faster (e.g. tiny masks). Measured on the CPU testbed, on 97 frames of 720p, for the whole graph: Grow Mask 1.6-2.9x faster; Feather Mask 1.3x faster at a 64 px feather and 2.6x at 256 px (no measurable change at 16 px). Quantize Image runs core's own per-frame code on several frames at once (8 threads): 3.0-4.4x faster on 24 frames of 2048x1080. `C2C_AUTOBATCH_ADAPTERS=0` turns these replacements off; the timings are kept in `user/default/c2c/autobatch_profiles.json`. |
| AV Handles adds nothing with a model preset | In add mode set `padding_mode` to **model preset** (the default for new nodes): the total is then rounded onto the `model` grid or your custom step / plus. `disabled` adds exactly `handle_frames`. The report under the node says which grid was used and where the trim count came from. |
| Which nodes did Image batching change? | After a run, a node that used a faster version gets a green badge (e.g. `⚡ 1.7×`) and a node whose batch was split gets an amber one (e.g. `▦ 4×24`), in the classic canvas and in Nodes 2.0. The **Batching** tab of the C2C Diagnostics sidebar lists the same nodes for the last run; click a row to select the node. Badges clear when the next run starts. |
| ViTMatte download fails | Download manually from [HuggingFace](https://huggingface.co/hustvl/vitmatte-small-composition-1k) → place in `ComfyUI/models/vitmatte/vitmatte-small-composition-1k/` |
| My mask looks bad | Connect your image + mask to **Mask Failure Explainer** — it will diagnose the issue and suggest the right method |
| After **Convert to Subgraph** a node's inputs are swapped (for example a reference video arrives on an audio input) | A ComfyUI front-end bug with growing input lists (core MiniMax H3 Reference to Video and others). This pack puts every link back on the input it was on (Settings > C2C > Canvas > Subgraphs; on by default). A subgraph converted before this fix keeps its wrong links: undo the conversion and convert again, or re-wire the swapped inputs inside the subgraph. |

---

## Project Structure

```
ComfyUI-CustomNodePacks/
├── __init__.py              # registers every node family (guarded: one failing family never hides the rest)
├── _c2c_menu.py             # one Add Node menu root: 🐺 C2C / 🧰 Core / <family>
├── folder_incrementer.py    # Folder Version Incrementer / Control / Variant
├── nodes/                   # node implementations
│   ├── mask_matting/        # Mask + Matting (MaskOpsMEC): segmenters, matters, temporal
│   ├── c2c_video/           # Load / Save Video (C2C), Video Info, Load Images Path, handles
│   ├── magnific/            # OmniScale (Magnific API) nodes
│   ├── video_stabilizer/    # Video Stabilizer engine (classic, RAFT, dense flow)
│   ├── tiling/              # Tile Plan / Split / Merge, Identity Lock
│   ├── image_mask_editor/   # Image Mask Editor (C2C)
│   ├── prompt_relay/        # Prompt Relay
│   ├── frequency_grain/     # Frequency Separate / Combine, Film Grain
│   ├── layer_effects/, mask_toolkit/, helpers/, depthcrafter/, normalcrafter/
│   ├── legacy_compat.py, _legacy_replacements.json   # old saved workflows -> current nodes
│   └── *.py                 # the other nodes (inpaint suite, SAM, ProPainter, comparer, ...)
├── c2c_core/                # shared engine (video handle, probe, window reader...): no nodes, no pack imports;
│                            #   other packs ship a byte-identical copy (the MiniMax H3 Suite: mmx_vendor/c2c_core)
├── c2c_distributed/         # multi-GPU: GPU Inventory, Multi-GPU Split (docs/c2c-distributed.md)
├── c2c_ai/                  # C2C AI spine: model router, backends, keychain, prompt library
├── renderfarm/              # C2C Farm: spooler, backends, courier
├── js/                      # front-end extensions (classic canvas and Nodes 2.0)
├── docs/                    # per-feature documentation
├── example_workflows/       # example graphs (.json + preview)
├── NODE_REFERENCE.md        # every registered node: inputs, outputs, menu name
└── THIRD_PARTY_LICENSES/, NOTICE, CREDITS.md
```

Tests are kept out of the published repository; the maintainers run them locally.

---

## Acknowledgements

This project builds on or references the following open-source work:

| Project | Author | License | Description |
|---------|--------|---------|-------------|
| [Segment Anything](https://github.com/facebookresearch/segment-anything) | Meta AI | Apache-2.0 | SAM foundation model |
| [Segment Anything 2](https://github.com/facebookresearch/sam2) | Meta AI | Apache-2.0 | SAM2 / SAM2.1 video segmentation |
| [SAM-HQ](https://github.com/SysCV/sam-hq) | SysCV (ETH Zurich) | Apache-2.0 | High-quality SAM variant (NeurIPS 2023) |
| [ViTMatte](https://github.com/hustvl/ViTMatte) | HUST VL | MIT | Vision Transformer alpha matting |
| [Matte-Anything](https://github.com/hustvl/Matte-Anything) | HUST VL | MIT | Interactive SAM + matting pipeline |
| [MatAnyone2](https://github.com/pq-yang/MatAnyone2) | NTU S-Lab | S-Lab-1.0 | Video matting with learned quality evaluator |
| [RobustVideoMatting](https://github.com/PeterL1n/RobustVideoMatting) | PeterL1n / ByteDance | GPL-3.0 | Real-time human video matting |
| [Cutie](https://github.com/hkchengrex/Cutie) | hkchengrex | MIT | Video object segmentation (CVPR 2024) |
| [ComfyUI-segment-anything-2](https://github.com/kijai/ComfyUI-segment-anything-2) | kijai | Apache-2.0 | SAM2 ComfyUI nodes with points editor |
| [ComfyUI-SecNodes](https://github.com/9nate-drake/Comfyui-SecNodes) | 9nate-drake | Apache-2.0 | SeC 4B video segmentation nodes |
| [ComfyUI-MatAnyone](https://github.com/FuouM/ComfyUI-MatAnyone) | FuouM | MIT | MatAnyone ComfyUI wrapper |
| [ComfyUI-RMBG](https://github.com/1038lab/ComfyUI-RMBG) | 1038lab | GPL-3.0 | RMBG-2.0 / BiRefNet background removal |
| [ComfyUI-KJNodes](https://github.com/kijai/ComfyUI-KJNodes) | kijai | GPL-3.0 | Utility node collection |
| [ComfyUI-Inpaint-CropAndStitch](https://github.com/lquesada/ComfyUI-Inpaint-CropAndStitch) | lquesada | GPL-3.0 | Crop-and-stitch inpainting reference |
| [ComfyUI-VideoMaMa](https://github.com/okdalto/ComfyUI-VideoMaMa) | okdalto | — | VideoMaMa mask-guided video matting |
| [ComfyUI LayerStyle](https://github.com/chflame163/ComfyUI_LayerStyle) | chflame163 | MIT | Layer compositing node suite |
| [ComfyUI LayerStyle Advance](https://github.com/chflame163/ComfyUI_LayerStyle_Advance) | chflame163 | MIT | Advanced nodes (BiRefNet, Florence2, etc.) |

---

## License

Apache-2.0 (see [LICENSE](LICENSE) and [NOTICE](NOTICE)). Third-party code keeps its own licence: see [CREDITS.md](CREDITS.md) and [THIRD_PARTY_LICENSES/](THIRD_PARTY_LICENSES/).

---

## Use in image/video generation pipelines (Flux / Qwen-Image / Wan / Z-Image / ERNIE-VL)

This umbrella pack aggregates nodes across four sub-namespaces — Folder Incrementer (`_FOLDER_MAPPINGS`), MEC tools (`_MEC_MAPPINGS` covering masking, SAM/ViT-Matte segmentation, inpaint crop/stitch, spline editors, motion mask trackers, draw shapes, VAE merge/inspect, batch version manager, temporal consistency, model metadata, image comparer, parameter history, semantic segment, luminance keyer, mask failure explainer, temporal anchor, SAM multi-mask picker), Paint nodes (`_PAINT_MAPPINGS`), and MA nodes (`_MA_MAPPINGS`). The nodes are model-agnostic — they speak ComfyUI's native `IMAGE`, `MASK`, `LATENT`, `VAE`, and `MODEL` types — so they slot into any sampler graph regardless of which diffusion family produces the pixels.

| Model family | Recommended bridges |
|---|---|
| **Flux** | Use `InpaintCropProMEC` + `InpaintStitchProMEC` (`stitch_mode` blend or paste back) to confine high-resolution Flux refinement to a tracked region. `MaskOpsMEC` (Mask + Matting, backend SAM + ViTMatte, with its own trimap settings) produces the high-quality alpha that Flux-driven matte refinement needs. `FolderIncrementer` keeps versioned outputs across sweeps. `VAEMergeMEC` and **Probe (C2C)** with the latent wired (or **VAE Inspect** in compare mode) are useful when comparing Flux VAE variants. |
| **Qwen-Image** | Identical inpaint and matte pattern as Flux. `MaskToolsMEC` in `transform` mode (shift / grow / feather) and `MaskTrackerMEC` (propagate one mask over a sequence) are useful when reusing a single Qwen-Image generated mask across a small sequence. `VideoComparerC2C` for A/B sweeps over guidance / sampler choices (images too). |
| **Wan 2.x (video)** | `MaskTrackerMEC` (motion tracking, propagation, key-frame anchors and a temporal-consistency check in one node) and `MaskOpsMEC` (backend SeC + MatAnyone2) are designed for the video domain — keep masks coherent across Wan-Animate frames, anchor a key-frame mask, and audit temporal jitter. `MaskFailureExplainerMEC` flags problem frames before re-rendering. Pair with `ComfyUI-WanAnimatePreprocessV2` (human) or `ComfyUI-WanAnimalPreprocess` (animal) for the pose / face conditioning. |
| **Z-Image** | Same inpaint and refine bridges as Flux/Qwen. The spline-mask, draw-shape, and points-mask editors are useful when authoring a custom region for Z-Image's refinement passes. |
| **GLM-Image** | The IMAGE outputs feed cleanly into the GLM-Image I2I path (via the sampler's optional `image` input + `denoise_strength`). `MaskOpsMEC` (backend remove background) + `SAMMaskGeneratorMEC` provide the alpha pre-stage. |
| **ERNIE-VL** | Not applicable for sampling (ERNIE-VL is a multimodal LLM). The `ModelMetadataExtractorMEC` and `ParameterHistoryMEC` nodes can still be useful for cataloguing assets that ERNIE-VL has captioned. |

Two general patterns recur across all sampler families:

1. **Inpaint pair** — `InpaintCropProMEC` → diffusion sampler (any family) → `InpaintStitchProMEC` (`stitch_mode` paste back for a plain paste, blend for soft seams). Allows full-resolution refinement at a fraction of the VRAM, regardless of which model is loaded.
2. **Versioned saves** — wire the Folder Version Incrementer's `version_string` (layout show / shot / task / version for a pipeline tree) into the sampler's `Save Image.filename_prefix` so every queued prompt produces a clean, ordered file series.

ComfyUI's own reroutes (and the SAM / ViT-Matte loaders) keep the graph readable as it scales from a single Flux T2I bench into a multi-model Wan + Qwen-refine + Flux-detail composite.

---

<p align="center">
  Made with ❤️ for the ComfyUI community
</p>


---

## Full Node & Parameter Reference

A complete, auto-generated reference covering every node, return type and widget exposed by this pack lives in [NODE_REFERENCE.md](./NODE_REFERENCE.md). It is regenerated whenever `INPUT_TYPES` change.


## Load Video (C2C): IMAGE and LATENT on separate outputs (2026-11-23)

Output 0 is always the frames (IMAGE). The latent has its own output, `latent` (the last one); connect a VAE to fill
it. Saved workflows that took a latent from output 0 are re-wired to the new output when they load, inside subgraphs
too, and API prompts are migrated on the server.

## Diagnostics: Masks tab (2026-11-23)

The C2C Diagnostics sidebar has a Masks tab: the latest Mask Temporal / Mask Refine runs with the frames they flagged
and why, an overlap curve, and Show node. It updates when a run finishes; it never polls.

## Drop-downs fit the panel (2026-11-23)

A drop-down with a long option no longer runs past the node edge.

## Readable in light and dark themes (2026-11-23)

Node panels from this pack were checked in both renderers, light and dark themes, two display scales and three zoom
levels. Dim text, badges and chips now reach the WCAG contrast of 4.5:1, and the C2C colours apply wherever a panel is
shown. Saved workflows are unchanged.

## Stable object numbers, Segment (C2C) outputs, Multi-GPU for MiniMax H3 (2026-12-07)

- **Object numbers stay put.** SAM Mask Generator and Mask + Matting (ONYX) have a new last input, `object_order`.
  The default keeps the old order. `by name` (SAM) or `by object id` (ONYX) keeps each object on the same number
  after you reorder, rename or disable objects, so Mask Placement `z_keys_json` keeps pointing at the right object.
  With ONYX, a disabled or missing id gives empty frames.
- **Segment (C2C)** has new outputs: `preview`, `scores`, `score`, `selected_index` and `bboxes_list`. It also has new
  optional inputs: `bboxes_list`, `expand_ratio`, `score_threshold`, `existing_mask` and `invert`. The old inputs and
  outputs keep their places, and at the defaults the old four outputs are identical to before.
- **C2C Multi-GPU Split with MiniMax H3** now runs the positive and negative prompt (cond / uncond) on separate GPU
  groups at the same time, each group splitting its own call. With one prompt (turbo / CFG 1), an odd GPU count or
  ControlNet, it falls back to the old path. Results match a single GPU (checked on CPU). The speed-up has not been
  measured on real GPUs yet.

## Face Guide GNM (C2C) (L9.688)

A driving video for the lips: your clip with only the chosen part of a 3D head drawn over it.

**Wire it:** clip -> `image`; `guide` -> `ref_video_0` of a MiniMax H3 reference node. Pick `part` (start with *mouth*, then
*lower face*). Change part and look freely: the tracking is remembered.

| Output | What it is |
|---|---|
| `guide` | the clip with the part drawn over it; same size, same frame count |
| `mesh_only` | the part alone on `mesh_background` |
| `part_mask` | how strongly each pixel was changed; where it is 0 the guide equals the clip bit for bit |
| `fit` | the tracked head; wire it into a second Face Guide GNM to draw another part without tracking again |
| `report` | lip opening of the clip and of the mesh per frame, lip error, lost frames |

- **Parts:** mouth, lips, lower face, jaw + chin, nose, eyes, brows, upper face, whole face, full head, head + neck, or your own list of GNM vertex groups.
- **Looks:** studio, clay, grey, normals, depth, region colours, wireframe. `opacity`, `edge_softness` and `grow` shape the overlay; `under_part` can remove the filmed mouth first.
- **Lips:** no smoothing unless you ask for it, so no lag. `lip_opening_correction` gives the mesh the opening measured on the clip. `lip_measure` = *picture + face points* also reads the border between lips and teeth / dark mouth from the picture, because the face points alone read an open bearded or teeth-showing mouth 20 to 25 % too small; with *face points only*, `mouth_open_scale` of about 1.25 makes up for it. `lip_seal` closes the small opening the face points show on closed lips, unless the picture shows the inside of the mouth; the report lists every frame it changed.
- **Teeth:** teeth and tongue are guessed, not tracked. `teeth` = *closed teeth* keeps the rows together while the lips part (a snarl), *none* draws a dark mouth; `part` = *lips only* keeps the filmed teeth. In the studio look the teeth get darker as the lips close, so a narrow gap does not read as a wide open mouth.
- **Lost face:** those frames show the clip unless you choose *hold* or *interpolate*, and the report names them, with the scene cuts. Every frame is compared with how the chosen face looks (its upper half), so another person at the same place or after a cut counts as lost; a very different light or a mask over the eyes can make the right face count as lost too. Choose a face with `face_index` or `face_mask` (one mask per frame decides on its own, also after a cut); it must be about 100 px tall or more. Wire the wide clip and crop after the node: on a tight crop without brows and hair, 4 of 141 frames were lost and the face points were typically 3 % of the face size off; the report warns about it.
- **Setup:** tick `allow_download` once (GNM v4 head 54 MB + GLR v4 landmarks 33 MB, Apache-2.0, checked by SHA-256, into `models/gnm`) and install the landmark runtime into ComfyUI's Python: `python -m pip install ai-edge-litert`. Without it the node says so; the rest of the pack is not affected.
- **Limit:** it is a *human* head model. It carries the motion of the mouth, not the anatomy of a creature. With `creature` you can draw one of the 67 creatures of the pack or your own file over it (experimental).

Measured on one 141-frame clip (1536 x 1318, a bearded face about 520 px, laptop GPU): lip opening of
the mesh against openings read by eye with a pixel ruler, 35 frames in two sets: with the picture 90 % and 98 % of the filmed
opening (mean error 2.3 and 1.1 px), with the face points only 76 % (5 px). The largest miss was 5 px. About 45 s for the first run, 390 MB of
GPU memory. ComfyUI-MFM's own fitter, run on the same face points, came within 5 % of their opening without visible lag; it
has no picture step and no lost-frame rule for another face. Whether a video model follows this guide better than another
one has not been measured yet.

The head model and the landmark engine come from Google's GNM / GLR; the fitting start, the triangle drawing and the landmark
code are ported from [ComfyUI-MFM](https://github.com/alisson-anjos/ComfyUI-MFM) by Alisson Anjos (Apache-2.0, see NOTICE).

## Node alignment: on/off switch and options (2026-12-10)

C2C Align has one on/off switch, plus separate switches for the guide lines, the snapping and the shortcuts. You can also
set the snap distance, equal-spacing guides, grid snapping, a key that pauses the guides, groups, and the colour and
thickness of the lines. Open it from the C2C button in the top bar > Align, right-click the canvas > C2C Align, or go to
Settings > C2C > Align & guides. Guide lines are still off until you turn them on (Alt+Shift+G). With lines and snapping
off, the feature does no work while you drag. Saved settings keep working. Details: [docs/align-and-guides.md](docs/align-and-guides.md).
