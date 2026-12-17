"""C2C Image & Fast-Mask Suite (L9.589)."""

from .wave1_io_transform import (
    NODE_CLASS_MAPPINGS as _W1_CLASS,
    NODE_DISPLAY_NAME_MAPPINGS as _W1_DISPLAY,
)
from .wave2_precision_vfx import (
    NODE_CLASS_MAPPINGS as _W2_CLASS,
    NODE_DISPLAY_NAME_MAPPINGS as _W2_DISPLAY,
)

NODE_CLASS_MAPPINGS = {
    **_W1_CLASS,
    **_W2_CLASS,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    **_W1_DISPLAY,
    **_W2_DISPLAY,
}
