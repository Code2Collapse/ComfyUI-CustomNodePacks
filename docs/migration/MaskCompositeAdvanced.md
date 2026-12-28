# MaskCompositeAdvanced: now Mask Combine (C2C)

**Status:** removed as a separate node on 2026-12-28 (L7.66, owner decision D0.48). Saved workflows, subgraphs and API
prompts that name `MaskCompositeAdvanced` are changed to Mask Combine (`MaskCombineMEC`) when they load; values and
links are kept.

| Old operation | Mask Combine operation |
|---|---|
| union, max | union (max) |
| intersect, min | intersect (min) |
| subtract | subtract (plain a - b) |
| xor | xor (hard) |
| blend | blend |
| difference | difference |

| Old input | Mask Combine input |
|---|---|
| mask_a, mask_b | the first and second mask socket |
| blend_factor, threshold | blend_factor, threshold |
| invert_a, invert_b | invert_first, invert_others |

**Parity:** bit-exact for every operation, with inverts, threshold, one frame against a clip, and different sizes
(tests/test_l766_mask_combine.py).
