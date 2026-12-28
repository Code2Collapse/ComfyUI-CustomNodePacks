# MaskPreviewOverlay: now Mask Tools (C2C), mode `preview overlay`

**Status:** removed as a separate node on 2026-12-28 (L7.66, owner decision D0.48). Saved workflows, subgraphs and API
prompts that name `MaskPreviewOverlay` are changed to Mask Tools when they load; values and links are kept.

| Old input | Mask Tools input |
|---|---|
| image, mask, bbox | image, mask, bbox |
| every other input | the same name with `preview_` in front, for example preview_opacity |

**Output:** the old `preview` output is Mask Tools output 2, `image`.

**Parity:** bit-exact. The mode runs the old node's code (tests/test_l766_mask_modes.py).
