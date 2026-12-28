# BBoxToMask: now Mask Tools (C2C), mode `box: to mask`

**Status:** removed as a separate node on 2026-12-28 (L7.66, owner decision D0.48). Saved workflows, subgraphs and API
prompts that name `BBoxToMask` are changed to Mask Tools when they load; values and links are kept.

| Old input | Mask Tools input |
|---|---|
| bbox | bbox |
| image_width, image_height | rect_image_width, rect_image_height |
| reference_image | size_as |

**Outputs:** the mask is the `mask` output.

**Parity:** identical results. The mode runs the old node's code (tests/test_l766_box_modes.py).
