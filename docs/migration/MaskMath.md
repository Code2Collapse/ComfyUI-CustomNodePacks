# MaskMath: now Mask Tools (C2C), mode `math`

**Status:** removed as a separate node on 2026-12-28 (L7.66, owner decision D0.48). Saved workflows, subgraphs and API
prompts that name `MaskMath` are changed to Mask Tools when they load; values and links are kept.

| Old input | Mask Tools input |
|---|---|
| mask | mask |
| operation, value_a, value_b | math_operation, math_value_a, math_value_b |

**Output:** the old `mask` output is Mask Tools output 1, `mask`.

**Parity:** bit-exact. The mode runs the old node's code (tests/test_l766_mask_modes.py).
