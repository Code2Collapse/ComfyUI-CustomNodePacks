# Precision Guard (C2C)

Precision Guard checks, node by node, where your images lose bit depth or HDR range. It does not change any image
in `detect` mode. Turn it on in Settings > C2C > Colour management > "Precision guard" (`off` / `detect` / `repair`).
Environment: `C2C_PRECISION=0` (or `off`) switches the guard off completely; `C2C_PRECISION=detect` forces detect.

**Why it exists.** ComfyUI passes images between nodes as 32-bit float, so a 10/12/16-bit or HDR source keeps its
precision between nodes. Precision is lost in three places: when a node converts the image to 8-bit inside (PIL,
OpenCV, `uint8`), when a node clips values to 0..1 (HDR highlights above 1 are lost), and when a file is loaded or
saved as 8-bit. The guard measures each node's input and output and tells you which node did it.

Badges appear only where it matters: when the source is deeper than 8 bits or holds HDR values. An 8-bit or
generated image that goes through an 8-bit node loses almost nothing, so it is recorded as info only.

## switches

All in Settings > C2C > Colour management. Defaults in brackets.

| Setting | Environment | What it does |
|---|---|---|
| Precision guard [`off`] | `C2C_PRECISION` (`0` / `off` = not installed at all) | `off`: no checks. `detect`: check and badge, never changes a pixel. `repair` (experimental): also re-runs listed nodes to recover lost bits |
| repair quality [`balanced`] | `C2C_PRECISION_LEVEL` | `fast` = 1 run, `balanced` = 4 runs, `max` = 16 runs (recipes that average runs) |
| keep HDR [on] | | lets repair keep values above 1 on nodes that clip HDR |
| max run-time multiplier [6] | | repair is skipped when it would make the node this many times slower than with the guard off: node time with repair on (detection + plain run + repair runs + check) / plain run (section "repair", **Cost**) |
| float lanczos resize [on] | `C2C_PRECISION_LANCZOS` | replaces core's 8-bit lanczos resize with a float one (below); `C2C_PRECISION_LANCZOS=0` or switching it off keeps core's |
| check loaders and savers [on] | | the reader / writer badges (`io_*`, `fake_highbit`) |
| badges [`warnings`] | | which badges the canvas shows; the check always records |

Per node: right-click > Precision > Off / Detect / Repair. The choice is saved in the workflow.

## float lanczos

Core's `lanczos` resize (Upscale Image, Flux Kontext Image Scale, Image Stitch and other callers of
`comfy.utils.lanczos`) converts the image to 8 bits, resizes it with PIL and converts back: every lanczos resize
snaps to 256 levels and clips HDR. With "float lanczos resize" on, the same Lanczos-3 filter runs in float (on the
image's own device, GPU included). Images in 0..1 stay in 0..1 (the small overshoot at hard edges is clipped, as core
does); HDR values are kept. It works in every mode except the kill switch. Since L9.635 (owner decision,
2026-12-22) it is **on by default**: existing workflows that resize with lanczos give different (finer) pixels than
before. To get core's 8-bit result back, switch "float lanczos resize" off (that choice is saved and stays off) or set
`C2C_PRECISION_LANCZOS=0`; `C2C_PRECISION=0` removes the guard and the float lanczos with it. Measured results are in
the next section.

## quantised

The node's output sits on the 8-bit grid (256 levels per channel) although its input had finer levels. Smooth
gradients can band after this node, and later grading has less room.

What to do: use a high-bit alternative of the node if there is one (for resizing, `bicubic`, `bilinear` or `area`
stay float in core; core `lanczos` is 8-bit), move the node before the step that needs precision, or accept it when
the node is meant to be 8-bit (posterize, palette, detectors that only output masks or coordinates).

## clamped

HDR values (above 1.0 or below 0.0) from an HDR source were clipped by this node. Highlights above diffuse white are
gone after it.

What to do: keep HDR material out of nodes that clip (core `ImageSharpen` and `ImageBlend` clip, for example), or
tone-map on purpose before them. Save HDR as EXR (32-bit or 16-bit float).

## quantised-clamped

Both of the above in one node: the output is 8-bit and the HDR range was clipped.

## overshoot_clipped

A small overshoot just outside 0..1 was clipped. Resizing with bicubic or lanczos makes a little ringing at hard
edges of a normal (SDR) image; clipping it is harmless. This is information only.

## carrier

The image is stored as bfloat16, which only holds about 8 bits of precision whatever the source was. The guard
cannot tell whether a node lost precision on top of that.

What to do: if precision matters, keep images in float32 (avoid options that store intermediates as bf16).

## undetermined

The image has too few distinct values to measure (a flat colour, a binary mask, a tiny image). Nothing is wrong.

## source_unknown

The guard could not read the source bit depth (the loader is not one it knows, or the result came from a cache
after a restart). An 8-bit output may or may not be a real loss.

## io_8bit_reader

This loader reads only 8 bits per channel, but the file holds more (10/12/16-bit video, 16-bit PNG/TIFF frames) or
HDR float values. The detail is gone from the first frame on; later nodes cannot get it back. The VHS "Load Video
(Upload/Path)" nodes read through OpenCV (8-bit); VHS "Load Images" reads frames as 8-bit RGB. For a folder, the guard
checks the first file the loader would read.

What to do: use the "Replace with" button. Load Video (C2C) and VHS "Load Video FFmpeg" keep 16-bit; Load Images Path
(C2C) keeps float (EXR).

## io_8bit_writer

This node writes or encodes 8 bits per channel while its input is deeper. The saved file has 256 levels per channel.
The record's "after" side (`out_grid` / `out_range`) describes the written file, not the image the node passes on.

What to do: Save Image (Advanced) with `bit_depth` 16-bit (PNG) or EXR, an EXR writer, Save Video (C2C) with a
10/16-bit format, or Create Video with `bit_depth` 10. The EXR writer offered is the first one installed of: EXR Sequence
Write (Nuke) (`NukeMax_EXRSequenceSave`, ComfyUI-NukeMaxNodes), NukeMax Write EXR Pro, Save EXR (MEC) (only with
`C2C_LEGACY_EXR=1`). With none installed, no "Add EXR writer" button is shown.

## io_hdr_clamp

The input holds HDR values (above 1.0 or below 0.0) and this saver writes an integer format, which clips them.

What to do: save EXR (an EXR writer as above, Save Image (Advanced) format `exr`, Save Video (C2C) "EXR sequence
(float)"). The record's `out_range` shows the range the file keeps (clipped to 0..1).

## fake_highbit

The file is 10-bit (or more) but the encoder was fed 8-bit data, so it holds only 256 real levels padded into a
10-bit stream. VHS Video Combine sends 16-bit data only when the format's `input_color_depth` is `16bit` (in VHS
1.7.9 only `av1-webm` has this choice; `ffv1-mkv` and `16bit-png` always send 16-bit). Core Save WEBM with `av1` writes
10-bit from 8-bit data.

What to do: set `input_color_depth` to `16bit` where the format offers it, switch to `ffv1-mkv`, or use Save Video
(C2C).

The guard reads the file header only (one container open, no decoding); if that takes longer than 20 ms the badge
appears a moment later.

## limits

- Detection samples about 4096 pixels per image plus a strided min/max; it costs about 1-2.5 ms per node output at
  1080p (measured on CPU).
- Only outputs declared as `IMAGE` are checked (also "image or mask" inputs and outputs, as core 0.47 Sharpen and
  Blur declare them; a mask passing through is not checked), plus the loaders and savers the guard knows ("Precision guard: check
  loaders and savers" turns that part off).
- Repair (below) is opt-in and **experimental**. Measured on CPU (S4-S7) and on one GPU machine (section "measured
  on GPU"); only the affine recipe (core Sharpen Image, HDR) has run in a real GPU workflow A/B so far.
- On GPU the repair's real run time is higher than its fixed CPU estimate (measured 5.3x to 9.3x where the CPU
  estimate says 4.1x to 4.2x, see below). Since L9.634 the limit uses a CUDA estimate taken from these measurements and
  learns the real cost of each repair (section "repair", **Cost**). The first repair of a node type on a device can
  still take longer than the limit; its record says so, and a later one is refused (on a GPU from the third repair
  on, because the first measurement there is a warm-up).
- Not measured: repair inside a subgraph on GPU, video batches on GPU, any GPU other than the one below, the curve
  recipe with the real LayerStyle nodes on GPU, Batch Uncrop and Constrain Image for Video on GPU.

## measured on GPU

Machine: NVIDIA RTX PRO 6000 Blackwell Max-Q (96 GB), Linux, torch 2.14.1+cu130, ComfyUI core 0.47.0, this pack at
1eb56c1 (the Precision Guard code is unchanged since then apart from the device fix of this release). Every node ran
through the real core executor with the guard's hooks; timings are warm medians of 20 runs (detect: 50), with CUDA
synchronised around each node. Raw data: `docs/evidence/L9.605/S8/` in the workspace (`s8_gpu_cuda.json`,
`ab/ab_metrics.json`, `s6_levels_gpu96.json`, harness scripts in `harness/`).

**Detection cost** (design budget: at most 2.5 ms per image output at 1080p):

| Image | One image check, CUDA tensor | Same, CPU tensor | Whole node (input + output + record), CUDA |
|---|---|---|---|
| 1080p, float32 | 0.16 ms | 0.12 ms | +0.82 ms |
| 4K, float32 | 0.16 ms | 0.15 ms | +0.47 ms |
| 1080p / 4K, float16 | 0.16 / 0.17 ms | 0.12 / 0.15 ms | |
| 97 frames 720p (expanded, no copy) | 0.38 ms | | |

**Repair and float lanczos cost on GPU** (node time with the feature on / off):

| Node, input | Recipe | 1080p (noisy) | 4K | Estimate before L9.634 | Prior since L9.634 |
|---|---|---|---|---|---|
| Sharpen Image, HDR (max 3.6), CUDA input | affine range (3 runs: the retry ran) | 6.3x / 7.1x | 5.3x / 5.6x | 4.2x | 5.8x (CUDA) |
| Sharpen Image, HDR, CPU input (the node computes on the GPU) | affine range | 3.1x / 5.4x | 5.7x / 5.7x | 4.2x | 4.2x (CPU input), then learned |
| Image Blend `normal`, HDR, CUDA input | affine range | 9.3x / 12.5x (0.16-0.25 -> 2.0-2.4 ms) | 5.9x / 5.9x | 4.1x | 6.0x (CUDA) |
| Upscale Image lanczos 1080p -> 4K / 4K -> 1080p, CUDA input | float lanczos | 0.01x (117 -> 1.2 ms) | 0.01x (132 -> 1.3 ms) | | |
| same, CPU input | float lanczos | 0.23x (112 -> 25 ms) | 0.30x (101 -> 31 ms) | | |

Two values = the first run and an independent re-run (`verify_independent/`). The **1080p repair multipliers are
noisy**: the plain node takes 0.2-9 ms there, so a few milliseconds of fixed work change the ratio a lot (Image Blend
9.3x against 12.5x). The 4K values agree within 0.3x; the CUDA priors are taken from them. The device of the IMAGE
input decides which prior is used (a CPU tensor uses the CPU prior even if the node moves it to the GPU; the learned
cost catches that from the second repair on).

Core's lanczos always goes through PIL on the CPU, so the float one is faster, most of all on GPU tensors.

**Run-to-run repeatability.** A GPU node whose float sums run in a different order every time (atomic adds) and then
truncate to 8 bits gave a different 8-bit result on every run (up to 1 LSB, ~660 values per 1080p frame). Averaging
runs did not make this worse: over 10 runs the largest difference was 0.25 LSB with `balanced` and 0.0625 LSB with `max`
(more values differ, by smaller amounts), every run passed the check. This was a test-only node, not a shipped recipe.

**Memory refusal.** With the memory limit forced down (the code's `MEM_HEADROOM` constant; there is no setting for
it), a 4K HDR Sharpen Image gave `rescue_skipped` `vram` ("Not repaired: not enough free GPU memory for the repair
passes."), returned the plain result unchanged, and no out-of-memory error happened; a CPU input gives `ram`.

**12/16-bit clips on the GPU.** Clips decoded by Load Video (C2C) keep their levels after moving to the GPU and after a
float grade there (distinct levels of one channel, 1024 x 128 ramp): FFV1 16-bit RGB 65536, PNG-in-MOV 16-bit 65536,
FFV1 16-bit 4:4:4 56280, FFV1 / CineForm 12-bit RGB 4096, HEVC 12-bit lossless 3519, VP9 12-bit 3519, ProRes 4444 XQ
2327, DNxHR 444 880 (it is a 10-bit format; the 12-bit request is written as 10-bit). The detector reads all of them as
deeper than 8 bits on the GPU.

**A/B on real workflows** (core and C2C nodes only, guard off = `C2C_PRECISION=0`, guard on = `repair` + float
lanczos; error against a float reference of the same chain; "levels" = distinct values of one channel in the saved
file):

| Workflow | Guard | Saved file vs reference | Levels in file | Wall time | Peak VRAM |
|---|---|---|---|---|---|
| 1. ProRes 422 HQ 10-bit (4 frames 1080p) > Load Video (C2C) > Upscale Image lanczos to 4K > Sharpen Image > Save Image (Advanced) 16-bit PNG | off | 5.2 bits, 41.9 dB | 49574 | 8.40 s | 1521 MB |
| | on | 15.0 bits, 101.2 dB | 60986 | 5.24 s | 1521 MB |
| 2. 16-bit PNG 1080p > Load Image > Upscale Image lanczos to 960x540 > RealESRGAN x2 > Save Image (Advanced) 16-bit PNG | off | 5.5 bits, 44.1 dB, max 50 LSB (8-bit) | 50783 | 0.75 s | 1225 MB |
| | on | 10.3 bits, 72.6 dB, max 1.7 LSB | 50748 | 0.75 s | 1225 MB |
| 3. HDR EXR (max 3.6) > Load Image > Sharpen Image > Save Image (Advanced) EXR 32-bit | off | clipped at 1.0 (-1.9 bits) | 230680 | 0.43 s | 159 MB |
| | on (`rescued`, affine range) | 17.0 bits, HDR kept | 1631353 | 0.59 s | 159 MB |

In workflow 2 the resized image before the model had 247 levels per channel with the guard off and kept the source's
detail with it on; the model smooths most of that, so the file's level count barely changes while the error drops
from 1.6 to 0.06 LSB (8-bit) RMS. The reference there is a float resize fed to the same model (the model gave
bit-identical output on repeat). In workflow 3 the repaired image keeps the sharpening overshoot outside 0..1 (here
-2.1 to 5.4), as a float Sharpen would; values below 0 reach the EXR.

What this shows: the float lanczos gives a large, measured gain on both resize workflows and costs less time than core.
The repair's affine recipe works in a real HDR workflow on the GPU. The other recipes need nodes that were not
installed on the test machine (KJNodes, custom-scripts, LayerStyle), so they have no GPU workflow A/B, and the repair's
cost estimate is low on GPU. Both features stay opt-in and experimental in this version.

**Fixed by this measurement.** The curve recipe interpolates on the input's device. A node that takes a GPU image and
returns a CPU image (LayerStyle nodes do this, e.g. when ComfyUI runs with `--gpu-only`) made the check fail with a
device error, and the repair was dropped without a record. The repaired image is now moved to the device of the
plain result first (measured with a test-only per-channel node: 6.7 -> 8.1 bits, as with a CPU input).

## repair

`repair` mode (experimental, off by default) re-runs a node on transformed copies of its input and combines the
results, to recover what the node's 8-bit step or 0..1 clip removed. It only acts when all of these hold:

- the mode is `repair` globally or on the node (right-click > Precision > Repair);
- the node is on the repair list and its settings match the recipe: core Sharpen Image and Image Blend (`normal`
  mode) for HDR inputs; Constrain Image for Video (custom-scripts); KJ Batch Uncrop (HDR inputs only with
  `border_blending` 0 and `crop_rescale` 1); for SDR inputs the LayerStyle colour nodes LayerColor: Gamma, Levels,
  Exposure, RGB, Brightness & Contrast and Brightness Contrast V2 (brightness only: `contrast` 1 and `saturation`
  1), ColorTemperature (the "curve" recipe below);
- something was really lost in the plain run, and (for the global mode) the source is deeper than 8 bits or HDR;
- the predicted run time is within "Precision guard: max run-time multiplier" (default 6x) and memory is enough.

Every repair is checked against the plain result on 4096 sampled pixels, in three tiers. **Passed**: no sample is
more than 3 LSB away from the plain result (plus the expected correction) and at most 16 samples are more than 1.5 LSB
away; the repaired result is used. A correct repair after a Lanczos upscale can sit up to about 2.3 LSB away on a few
pixels (the filter's overshoot on the 8-bit rounding), measured at most 3 of 4096 samples over the test images below.
So the passed tier **accepts up to 16 of 4096 samples (about 0.4 % of pixels) between 1.5 and 3 LSB**: a wrong repair
that stays inside this tier can make at most about 0.4 % of pixels worse, by less than 3 LSB each; every other pixel is
within 1.5 LSB of the plain result.
**Clear failure**: any sample more than 3 LSB away, a value at 0 or 1 that moved, or more than 64 samples beyond 1.5
LSB; the plain result is kept and that recipe is not used on that node type again until the server restarts. **Marginal
failure** (17 to 64 samples beyond 1.5 LSB, none beyond 3 LSB): the plain result is kept; the recipe is switched off
only when this happens a second time. Eight passed repairs in a row with that recipe on that node type clear the count,
so two rare marginal results far apart do not switch it off. The node type's other recipes (for example its SDR recipe after a failed HDR
one) still run. With `off` or `detect` no image is ever changed.

The bits shown on the badge are a **statistic over a set of test images, not a guarantee**: the lowest value
measured, minus a 0.1-bit safety margin, rounded down to 0.1 bit. Other pictures can measure lower. The test set
(about 400 measured results): natural-looking 16-bit images (1/f noise, soft-edged objects, sensor grain; normal,
dark, bright, low-contrast and grainy versions) at odd sizes, with at least 20 cases for each kind of resize
(upscales 1.15x to 3.2x, mild downscales 0.6x to 0.97x, strong downscales 0.2x to 0.6x), the same as 8-bit WebP files,
the earlier synthetic images (ramp, noise, gradients, soft checks), at least 20 Batch Uncrop cases without and with
blending (some with a resized crop) and 20 HDR Batch Uncrop cases. Upscales are the worst case. Measured on CPU, error
against a float reference:

| Node | Recipe | Plain (lowest) | Repaired: lowest measured | Badge |
|---|---|---|---|---|
| Constrain Image for Video | `fast` / `balanced` / `max` | 6.73 bits | 7.25 / 7.84 / 7.91 bits | 7.1 / 7.7 / 7.8 |
| Constrain Image for Video, 8-bit WebP source (forced) | `fast` / `balanced` / `max` | 6.74 bits | 7.27 / 7.88 / 7.95 bits | 7.1 / 7.7 / 7.8 |
| KJ Batch Uncrop, `border_blending` 0 | bit-plane split | 6.91 bits | 14.99 bits | 14.8 |
| KJ Batch Uncrop, any blending | `fast` / `balanced` / `max` | 6.91 bits | 7.70 / 8.45 / 8.54 bits | 7.5 / 8.3 / 8.4 |
| KJ Batch Uncrop, HDR input, `border_blending` 0 | HDR slices | clipped | 6.995 bits, HDR kept | 6.8 |
| Sharpen Image, HDR input (max 3.6) | affine range | 244 LSB RMSE (clipped) | 0.0004 LSB, HDR kept | 17.4 |
| Image Blend `normal`, HDR input | affine range | 163 LSB RMSE (clipped) | 0.0 LSB, HDR kept | 20.9 |
| LayerColor: Gamma (gamma 0.8 to 2.0) | curve | 6.64 bits | 8.05 bits | 7.9 |
| LayerColor: Levels | curve | 5.92 bits | 7.42 bits (one channel), 8.18 (RGB) | 7.3 |
| LayerColor: Exposure | curve | 7.05 bits | 8.41 bits | 8.3 |
| LayerColor: RGB | curve | 7.01 bits | 11.0 bits | 10.9 |
| LayerColor: Brightness & Contrast / V2, brightness only | curve | 6.08 bits | 7.67 bits | 7.5 |
| LayerColor: ColorTemperature | curve | 6.26 bits | 7.57 bits | 7.4 |

Typical results are higher (median for Constrain Image for Video `max`: 8.1 bits on upscales, 8.3 on mild and 8.8 on
strong downscales). Full table and generator: `docs/evidence/L9.605/S4_r3_ceilings.json` in the workspace
(`tests/_l9605_s4_r3_corpus.py`, local).

**Curve recipe** (LayerStyle colour nodes; SDR only). These nodes change each colour channel through its own curve in
8 bits. The guard runs the node twice more on a test pattern of the same size (each level of one channel, the other
channels held at two different values), reads the curve, and applies it to the full-precision input. If the two
test runs disagree by more than 1 LSB (the node mixes channels or depends on the picture), the plain result is kept
and the recipe is switched off for that node type until the server restarts; that is why saturation, contrast, hue,
HSV / LAB / YUV and colour-balance settings are not on the list (measured 2 to 57 LSB apart). The curve is remembered
for the same node type, settings and image size, so later runs need no extra run. A curve steeper than 2 LSB per
level (for example gamma below 0.8 or above 2.0, exposure +40 or more) is refused after the test runs and before the
image is changed (`condition`, the recipe stays on). Where the plain result is clipped to 0 or 1 it is kept. HDR
inputs are not repaired by this recipe. The table above is the lowest result over a 16-bit ramp, a 16-bit natural-looking image and the same
at 1080p (measured on CPU); full numbers: `docs/evidence/L9.605/S7/` in the workspace. LayerStyle (MIT) is only called,
never copied.

KJ Batch Uncrop with blending is not repaired for HDR inputs: inside the blend band the plain node blends values that
were already clipped to 1, so a correct HDR result differs from the plain one by up to about 230 LSB there and the
check cannot tell it from a wrong one.

**Cost.** The limit is checked against an estimate per recipe: 1 + (extra runs x the cost of one extra run). The cost
of one extra run is the larger of two numbers:

- the **prior**: on the CPU the per-node cost measured once (table below), unchanged since S4; on CUDA the cost
  measured on the GPU machine above (Sharpen Image 2.4, Image Blend 5.0 per extra run, the largest 4K values of two
  runs, rounded up). Nodes without a CUDA number use the CPU one;
- the **learned** cost: after each repair the guard measures the real time the node took with the guard on (its
  detection on the inputs and outputs + plain run + repair runs + check) against the plain run, so the learned number
  is the node's on/off time ratio (L9.638), and keeps it per node type, recipe and device type (cpu / cuda). A higher measurement replaces the stored
  one; a lower one moves it a quarter of the way down. The table lives in memory only (at most 256 entries, never
  written to disk, cleared on restart). A measurement above 64x (a paused process, a debugger) is ignored. On a GPU
  the first repair of a node type at a new image size pays a one-off warm-up (measured: Image Blend 4K 17.7x on its
  first repair, about 6x after), so there the first measurement of each node type and recipe is only counted and
  learning starts with the second. Since L9.638 the measured cost also counts the guard's detection (the input check,
  the output check of the plain run, and the output check of the returned image, which is counted as the same
  measured time because it is the same check on an output of the same size), so `maxCostX` compares against "node
  time with repair on / off". Before L9.638 it counted only the repair, and fast 1080p GPU nodes learned 2.6-7x where
  their on/off ratio was 8-15x. On a GPU the plain run is timed with its GPU work (the guard waits for it only when a
  repair is planned). Measured on the GPU machine at 1080p after L9.638: Image Blend learned 15-19x where node time
  on / off was 13-15x (refused from the third run at a limit of 7x or 8x; before: learned 5.5-8.6x and repaired at
  12-13x); Sharpen Image learned 5.3-6.0x where on / off was 6.2-7.4x, so it still reads up to 20 % low and was
  repaired above a 6x limit.

So the first repair of a node type on a device decides on the prior alone, exactly as before on the CPU. If it then
took longer than the limit, the record says so (`rescue.cost_note`), and the next repair of that node type (on a GPU:
the one after the warm-up) is refused
with `rescue_skipped` `cost` ("this repair took ~Nx this node's time on an earlier run"); the action offers the limit it
needs. Very small or very fast nodes measure high (the repair's fixed work is large next to a run of a millisecond),
so they are often refused after their first repair. The record also carries `cost_x_gate` (the estimate the limit was
checked against), `cost_basis` (`static`, `device_prior` or `learned`), `device`, `cost_x_measured` (the on/off
ratio of this run) and `cost_detect_ms` (the detection time inside it, L9.638).

The CPU estimates:

| Node | `fast` | `balanced` | `max` | other |
|---|---|---|---|---|
| Constrain Image for Video | 1x (no extra run) | 4.45x | 18.25x (refused at 6x) | |
| KJ Batch Uncrop | 1x (no extra run) | 5.8x | 25x (refused at 6x) | bit-plane split 2.6x; HDR slices 1 + 1.6x per extra unit of range (5.8x for max 3.6) |
| Sharpen Image | | | | affine range 2.6x, 4.2x with its retry |
| Image Blend | | | | affine range 4.1x, 7.2x with its retry |
| LayerColor colour nodes | | | | curve 4.2x to 5.6x (pass + 2 test runs; the limit always uses this); a remembered curve skips the test runs (record `cost_x` 1x, measured 1.2x to 2.1x at 1080p) |

The affine recipe retries once with half the scale when the first try still touches 0 or 1. The retry runs only if
its estimate fits the limit (Image Blend needs a limit of 8 or more for it); otherwise the result is `rescue_skipped`
`cost` (the recipe stays available; the tooltip offers the limit the retry needs). The record's `cost_x` counts the
runs that really happened (always with the CPU prior, for compatibility); `cost_x_gate` is the estimate the limit used.

**8-bit sources.** An image whose values sit exactly on the 8-bit steps (for example a lossless 8-bit PNG) is never
repaired, even when repair is forced on the node: there is nothing below one step to recover. Measured on Constrain
Image for Video, `fast` doubled the error (0.47 against 0.23 LSB RMSE) and `balanced` changed it by 0.01 LSB. An
8-bit WebP is different: the loader converts it from YUV, so its values fall between the steps; forced repair helps
there (badge row above).

**Correction.** `fast` and `balanced` add +0.5 LSB, the average error of the node's truncating 8-bit cast. It does not
depend on the picture (the earlier +0.58 matched one ramp only). In a perfectly flat area the error depends on where
the true value falls between two 8-bit steps, so the correction can overshoot there. Measured on flat 16-bit areas the
mean error after repair was -0.45..+0.45 LSB for `fast` (plain: -0.05..-0.95), -0.08..+0.13 LSB for `balanced` and
-0.03..+0.03 LSB for `max`.

**Half-precision outputs.** When a node returns float16, the repaired result is converted to float16 before the check,
and the badge shows at most what float16 can hold (11 bits on 0..1, one bit less per doubling above 1). A bfloat16
output is reported as `carrier` and is not repaired.

## rescued

The node was repaired; the badge shows about how many bits of precision the result keeps (none when that was never
measured for this kind of source). Experimental.

## rescue_skipped

The node lost precision but was not repaired; the badge tooltip says why (the cost limit, memory, an 8-bit source,
settings the recipe does not cover, or a node type that cannot be re-run safely) and offers the fix where there is
one (raise the cost limit, switch HDR repair on, force repair on this node).
`plain_verdict` is `quantised`, `clamped` or `quantised+clamped` (a plain result without a loss is never repaired).

Reasons: `cost`, `ram`, `vram`, `input_8bit` (the source is 8-bit), `input_generated` (the image is made inside the
graph, its bit depth is unknown), `source_unknown`, `condition` (the settings or the input do not fit the recipe, for
example a flat image for the affine recipe, or blending on an HDR Batch Uncrop), `hdr_rescue_off` ("keep HDR" is
switched off), `hdr_not_supported`, `ui_output` (the node also shows a preview, so it is not run again), `carrier`
(bfloat16 output), `async`, `list`, `impure`, `vetoed` (the recipe these settings select failed its check earlier
this session; another recipe of the node type that failed does not count),
`not_allowlisted`, `error`.

## rescue_failed

A repair was tried and its result did not match the plain result closely enough, so the plain result was kept and
this recipe is not used on this node type again until the server restarts (a marginal `envelope` failure: only after
it happens twice). Strong sharpening of noisy HDR content can
cause this (the affine recipe needs headroom it cannot find). Use `detect` on that node, or save the HDR before it as
EXR.

Reasons: `envelope` (the result differed from the plain result too much, see the three tiers above; the record's
`envelope_check` says `clear` or `marginal`), `headroom` (the affine recipe found no room below 0 and above 1 even
after its retry), `shape` (a repair run returned another
image size), `pending` (a repair run returned a pending task or a subgraph), `error`.
