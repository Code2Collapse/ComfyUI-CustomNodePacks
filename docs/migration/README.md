# Deprecated compatibility nodes: migration and parity (L9.176, A25)

One page per deprecated node: what replaces it, how each input and output maps, and the parity test result.
Every number on these pages comes from `tests/test_l9176_deprecated_parity.py` (run 2026-11-19, CPU, torch from
`comfy_env`, core 0.39.0 at a local test copy for the core comparisons). The full generated
replacement table for every merged node is in [../MIGRATION.md](../MIGRATION.md).

How migration works (decision D0.14): a node id that is **really gone** is migrated when a saved workflow loads
(`js/_c2c_migrate_core.js`) and when an API prompt names it (`nodes/_legacy_replacements.py`, on_prompt hook).
An id that is **still registered** is never migrated by either path. It runs as itself and, from L9.176, logs one
warning per server run that names its replacement.

| Node id | Status | Replaced by | Parity | Page |
|---|---|---|---|---|
| VideoStabilizerClassicMEC | removed; `C2C_LEGACY_STABILIZERS=1` restores it | VideoStabilizerMEC, method=classic | bit-exact | [VideoStabilizerClassicMEC](VideoStabilizerClassicMEC.md) |
| VideoStabilizerFlowMEC | removed; same switch | VideoStabilizerMEC, method=dense_flow | bit-exact | [VideoStabilizerFlowMEC](VideoStabilizerFlowMEC.md) |
| VideoStabilizerAutoMEC | removed; same switch | VideoStabilizerMEC, method from force_backend | bit-exact | [VideoStabilizerAutoMEC](VideoStabilizerAutoMEC.md) |
| MaskCompositeAdvanced | removed 2026-12-28, migrated on load | Mask Combine (C2C), same operation | bit-exact | [MaskCompositeAdvanced](MaskCompositeAdvanced.md) |
| MaskMath | removed 2026-12-28, migrated on load | Mask Tools (C2C), mode `math` | bit-exact | [MaskMath](MaskMath.md) |
| MaskPreviewOverlay | removed 2026-12-28, migrated on load | Mask Tools (C2C), mode `preview overlay` | bit-exact | [MaskPreviewOverlay](MaskPreviewOverlay.md) |
| BBoxFromMask | removed 2026-12-28, migrated on load | Mask Tools (C2C), mode `box: from mask` | identical | [BBoxFromMask](BBoxFromMask.md) |
| BBoxToMask | removed 2026-12-28, migrated on load | Mask Tools (C2C), mode `box: to mask` | identical | [BBoxToMask](BBoxToMask.md) |
| BBoxPad | removed 2026-12-28, migrated on load | Mask Tools (C2C), mode `box: pad` | identical | [BBoxPad](BBoxPad.md) |
| BBoxCrop | removed 2026-12-28, migrated on load | Mask Tools (C2C), mode `box: crop` | identical | [BBoxCrop](BBoxCrop.md) |
| SimpleWatermarkRemover | not a C2C node (ComfyUI-AusBoss id) | n/a | n/a | [SimpleWatermarkRemover](SimpleWatermarkRemover.md) |

The five registered nodes stay registered because none has a full replacement. Removing any of them with automatic
migration would drop operations that no current node has. That is an owner decision, listed on each page.
