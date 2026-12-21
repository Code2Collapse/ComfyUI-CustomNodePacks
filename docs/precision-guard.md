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

What to do: Save Image (Advanced) with `bit_depth` 16-bit (PNG) or EXR, Save EXR, Save Video (C2C) with a 10/16-bit
format, or Create Video with `bit_depth` 10.

## io_hdr_clamp

The input holds HDR values (above 1.0 or below 0.0) and this saver writes an integer format, which clips them.

What to do: save EXR (Save EXR, Save Image (Advanced) format `exr`, Save Video (C2C) "EXR sequence (float)").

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
- Only outputs declared as `IMAGE` are checked, plus the loaders and savers the guard knows ("Precision guard: check
  loaders and savers" turns that part off).
- Repair (below) is opt-in and **experimental**: it is measured on CPU only, not yet A/B-tested on real GPU
  workflows. A float lanczos resize is planned and not in this version.

## repair

`repair` mode (experimental, off by default) re-runs a node on transformed copies of its input and combines the
results, to recover what the node's 8-bit step or 0..1 clip removed. It only acts when all of these hold:

- the mode is `repair` globally or on the node (right-click > Precision > Repair);
- the node is on the repair list and its settings match the recipe: core Sharpen Image and Image Blend (`normal`
  mode) for HDR inputs; Constrain Image for Video (custom-scripts); KJ Batch Uncrop;
- something was really lost in the plain run, and (for the global mode) the source is deeper than 8 bits or HDR;
- the predicted run time is within "Precision guard: max run-time multiplier" (default 6x) and memory is enough.

Every repair is checked against the plain result on 4096 sampled pixels. If the check fails, the plain result is
kept and that node type is not repaired again until the server restarts. With `off` or `detect` no image is ever
changed. Measured (CPU, 1x64x1024 16-bit ramp, error against a float reference):

| Node | Recipe | Plain | Repaired |
|---|---|---|---|
| Constrain Image for Video | `fast` / `balanced` / `max` | 6.8 bits | 8.0 / 9.9 / 11.1 bits |
| KJ Batch Uncrop, `border_blending` 0 | bit-plane split | 7.0 bits | 15.0 bits |
| KJ Batch Uncrop, `border_blending` 0.25 | `fast` / `balanced` / `max` | 7.0 bits | 8.0 / 10.0 / 12.0 bits |
| Sharpen Image, HDR input (max 3.6) | affine range | 244 LSB RMSE (clipped) | 0.0004 LSB, HDR kept |
| Image Blend `normal`, HDR input | affine range | 163 LSB RMSE (clipped) | 0.0 LSB, HDR kept |
| KJ Batch Uncrop, HDR input | HDR slices | 244 LSB RMSE (clipped) | 0.58 LSB (8-bit precision), HDR kept |

Cost on the same images: 1.4x (`fast`), about 4.5x (`balanced`), about 18x (`max`, so it is refused at the default
6x limit), 2.6x (bit-plane split), 2.6-4x (affine range), 4.5x (HDR slices).

The cost limit is checked against a fixed estimate per recipe (number of extra runs times a per-node cost measured
once), never against a clock, so the same settings always give the same answer. The measured time is shown in the
record only as information.

**8-bit sources.** An image whose values sit exactly on the 8-bit steps (for example a lossless 8-bit PNG) is never
repaired, even when repair is forced on the node: there is nothing below one step to recover, and measured on Constrain
Image for Video the `fast` and `balanced` recipes made the error larger (0.54 and 0.25 LSB RMSE against a float
reference, plain 0.23). An 8-bit WebP is different: the loader converts it from YUV, so its values fall between the
steps. Forced repair on it lowered the error from 0.61 to 0.21 LSB (`balanced`); the badge then shows the bits measured
on such a source (about 8.3), not the 16-bit number.

**Flat areas.** `fast` and `balanced` add a fixed correction (+0.58 LSB on Constrain Image for Video) that was measured
as the average error on smooth gradients. In a perfectly flat area the error depends on where the true value falls
between two 8-bit steps, so the correction can overshoot there. Measured on flat 16-bit areas the mean error after
repair was -0.37..+0.53 LSB for `fast` (plain: -0.05..-0.95), +0.005..+0.21 LSB for `balanced` and +0.05..+0.11 LSB
for `max`. Every change stays within the 1.5 LSB check.

**Half-precision outputs.** When a node returns float16, the repaired result is converted to float16 before the check,
and the badge shows at most what float16 can hold (11 bits on 0..1, one bit less per doubling above 1). A bfloat16
output is reported as `carrier` and is not repaired.

## rescued

The node was repaired; the badge shows about how many bits of precision the result keeps. Experimental.

## rescue_skipped

The node lost precision but was not repaired; the badge tooltip says why (the cost limit, memory, an 8-bit source,
settings the recipe does not cover, or a node type that cannot be re-run safely) and offers the fix where there is
one (raise the cost limit, switch HDR repair on, force repair on this node).

Reasons: `cost`, `ram`, `vram`, `input_8bit`, `source_unknown`, `condition` (the settings or the input do not fit the
recipe, for example a flat image for the affine recipe), `hdr_rescue_off` ("keep HDR" is switched off),
`hdr_not_supported`, `ui_output` (the node also shows a preview, so it is not run again), `carrier` (bfloat16 output),
`async`, `list`, `impure`, `vetoed`, `not_allowlisted`, `error`.

## rescue_failed

A repair was tried and its result did not match the plain result closely enough, so the plain result was kept and
this node type is not repaired again until the server restarts. Strong sharpening of noisy HDR content can cause this
(the affine recipe needs headroom it cannot find). Use `detect` on that node, or save the HDR before it as EXR.

Reasons: `envelope` (the result differed from the plain result by more than 1.5 LSB), `headroom` (the affine recipe
found no room below 0 and above 1), `shape` (a repair run returned another image size), `pending` (a repair run
returned a pending task or a subgraph).
