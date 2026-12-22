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
- Repair (below) is opt-in and **experimental**: it is measured on CPU only, not yet A/B-tested on real GPU
  workflows. A float lanczos resize is planned and not in this version.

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

**Cost.** The limit is checked against a fixed estimate per recipe: 1 + (extra runs x a per-node cost measured once),
never against a clock, so the same settings always give the same answer. The measured time is shown in the record as
information only. The estimates:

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
runs that really happened.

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
