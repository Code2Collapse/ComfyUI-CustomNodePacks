# BBoxPad: now Mask Tools (C2C), mode `box: pad`

**Status:** removed as a separate node on 2026-12-28 (L7.66, owner decision D0.48). Saved workflows, subgraphs and API
prompts that name `BBoxPad` are changed to Mask Tools when they load; values and links are kept.

| Old input | Mask Tools input |
|---|---|
| bbox | bbox |
| pad_left, pad_right, pad_top, pad_bottom | pad_left, pad_right, pad_top, pad_bottom |
| image_width, image_height | pad_image_width, pad_image_height (or a picture on size_as) |

**Outputs:** `bbox` keeps its name; `bbox_str` is the `report` output.

**Parity:** identical results. The mode runs the old node's code (tests/test_l766_box_modes.py).
