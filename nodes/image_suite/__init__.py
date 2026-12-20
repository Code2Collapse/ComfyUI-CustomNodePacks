"""C2C Image & Fast-Mask Suite (L9.589) — Waves 1-4 (all 12 specs + EditLockRestoreC2C)."""

from .wave1_io_transform import (
    NODE_CLASS_MAPPINGS as _W1_CLASS,
    NODE_DISPLAY_NAME_MAPPINGS as _W1_DISPLAY,
)
from .wave2_precision_vfx import (
    NODE_CLASS_MAPPINGS as _W2_CLASS,
    NODE_DISPLAY_NAME_MAPPINGS as _W2_DISPLAY,
)
from .wave3_editlock_lama import (
    NODE_CLASS_MAPPINGS as _W3_CLASS,
    NODE_DISPLAY_NAME_MAPPINGS as _W3_DISPLAY,
)
from .wave4_fast_mask import (
    NODE_CLASS_MAPPINGS as _W4_CLASS,
    NODE_DISPLAY_NAME_MAPPINGS as _W4_DISPLAY,
)

NODE_CLASS_MAPPINGS = {
    **_W1_CLASS,
    **_W2_CLASS,
    **_W3_CLASS,
    **_W4_CLASS,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    **_W1_DISPLAY,
    **_W2_DISPLAY,
    **_W3_DISPLAY,
    **_W4_DISPLAY,
}
