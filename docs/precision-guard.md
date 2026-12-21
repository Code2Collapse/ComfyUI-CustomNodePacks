# Precision Guard (C2C)

Precision Guard checks, node by node, where your images lose bit depth or HDR range. It does not change any image
in `detect` mode. Turn it on in Settings > C2C > Colour management > "Precision guard" (`off` / `detect`).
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
- Repair (re-running a node to recover bits) and a float lanczos resize are planned, opt-in and experimental; they
  are not in this version.
