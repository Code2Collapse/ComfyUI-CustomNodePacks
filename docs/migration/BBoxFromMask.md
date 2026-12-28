# BBoxFromMask: now Mask Tools (C2C), mode `box: from mask`

**Status:** removed as a separate node on 2026-12-28 (L7.66, owner decision D0.48). Saved workflows, subgraphs and API
prompts that name `BBoxFromMask` are changed to Mask Tools when they load; values and links are kept.

| Old input | Mask Tools input |
|---|---|
| mask | mask |
| padding, padding_x, padding_y, threshold | box_padding, box_padding_x, box_padding_y, box_threshold |

**Outputs:** bbox, x, y, width, height keep their names; `bbox_str` is the `report` output.

**Parity:** identical results. The mode runs the old node's code (tests/test_l766_box_modes.py).
