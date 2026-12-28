# BBoxCrop: now Mask Tools (C2C), mode `box: crop`

**Status:** removed as a separate node on 2026-12-28 (L7.66, owner decision D0.48). Saved workflows, subgraphs and API
prompts that name `BBoxCrop` are changed to Mask Tools when they load; values and links are kept.

| Old input | Mask Tools input |
|---|---|
| image, bbox, mask | image, bbox, mask |

**Outputs:** cropped_image = `image`, cropped_mask = `mask`, `bbox` keeps its name.

**Parity:** identical results. The mode runs the old node's code (tests/test_l766_box_modes.py).
