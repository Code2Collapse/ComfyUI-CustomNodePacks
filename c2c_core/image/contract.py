"""c2c_image_core contract: one explicit, versioned description of an image batch (L9.158, A24 P4).

Nothing here changes pixels silently: alpha mode, scene-linear (HDR) flag, channel layout, dtype and colourspace tag
travel with the data, and every conversion says what it does.

ComfyUI conventions (verified against the installed core, nodes.py LoadImage):
- IMAGE is a float tensor [B, H, W, C], C = 3 (RGB) or 4 (RGBA), values not clamped (HDR > 1.0 is legal);
- MASK is a float tensor [B, H, W]; LoadImage builds it as 1 - alpha ("comfy" mask semantics).

Exactness:
- from_comfy / to_comfy with mask_semantics="alpha" (or no mask) are bit-exact: tensors are split/joined, never
  re-computed. mask_semantics="comfy" computes 1 - x both ways, which is exact for x in [0.5, 1] and for values
  that are multiples of 2**-24, but may differ by 1 ulp for other small values (float rounding, documented).
- premultiply(..., exact=True) (default) stores the premultiplied colour in float64: a float32 product needs at most
  48 significant bits, so c * a is exact and unpremultiply returns the original float32 colour bit for bit wherever
  alpha > 0. exact=False keeps the input dtype (rounded, ~1 ulp).
- Where alpha == 0 colour is unrecoverable after premultiplication; unpremultiply writes 0 there.

Objects are recognised across vendored copies by c2c_contract / c2c_contract_version (see c2c_core.is_contract);
adopt() accepts an ImageData from another copy and rejects an incompatible major version with a clear message.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Optional

import torch

CONTRACT_NAME = "c2c.image"
CONTRACT_VERSION = "1.0"
ALPHA_MODES = ("none", "straight", "premultiplied")
MASK_SEMANTICS = ("comfy", "alpha")
_LAYOUTS = {1: "L", 3: "RGB"}


class ImageContractError(ValueError):
    """An input does not satisfy the image contract; the message says what was expected and what arrived."""


class ContractVersionError(ImageContractError):
    """An ImageData was made by an incompatible (different major) version of the contract."""


def _describe(t) -> str:
    if not isinstance(t, torch.Tensor):
        return f"a {type(t).__name__}"
    return f"a {t.dtype} tensor of shape {list(t.shape)}"


def validate_comfy_image(image, name: str = "image") -> torch.Tensor:
    """Check a ComfyUI IMAGE: float tensor [B, H, W, C] with C in 1, 3, 4. Returns it unchanged."""
    if not isinstance(image, torch.Tensor):
        raise ImageContractError(f"{name} must be a ComfyUI IMAGE tensor [batch, height, width, channels]; got "
                                 f"{_describe(image)}.")
    if image.ndim != 4:
        hint = " (it looks like a MASK or a single image - add a batch dimension)" if image.ndim == 3 else ""
        raise ImageContractError(f"{name} must have 4 dimensions [batch, height, width, channels]; got "
                                 f"{_describe(image)}{hint}.")
    if image.shape[-1] not in (1, 3, 4):
        raise ImageContractError(f"{name} must have 1, 3 or 4 channels in the LAST dimension; got "
                                 f"{image.shape[-1]} ({_describe(image)}). Channels-first [B, C, H, W] tensors "
                                 f"must be permuted to [B, H, W, C].")
    if not image.is_floating_point():
        raise ImageContractError(f"{name} must be floating point (ComfyUI uses float32 in 0..1, HDR above 1); got "
                                 f"{_describe(image)}.")
    if image.shape[1] == 0 or image.shape[2] == 0:
        raise ImageContractError(f"{name} has zero height or width ({_describe(image)}).")
    return image


def validate_comfy_mask(mask, image: Optional[torch.Tensor] = None, name: str = "mask") -> torch.Tensor:
    """Check a ComfyUI MASK: float tensor [B, H, W] matching the image's batch and size when one is given."""
    if not isinstance(mask, torch.Tensor):
        raise ImageContractError(f"{name} must be a ComfyUI MASK tensor [batch, height, width]; got {_describe(mask)}.")
    if mask.ndim != 3:
        raise ImageContractError(f"{name} must have 3 dimensions [batch, height, width]; got {_describe(mask)}.")
    if not mask.is_floating_point():
        raise ImageContractError(f"{name} must be floating point; got {_describe(mask)}.")
    if image is not None:
        b, h, w = image.shape[:3]
        if tuple(mask.shape[1:]) != (h, w):
            raise ImageContractError(f"{name} is {mask.shape[2]}x{mask.shape[1]} (width x height) but the image is "
                                     f"{w}x{h}; resize one to match.")
        if mask.shape[0] not in (1, b):
            raise ImageContractError(f"{name} has {mask.shape[0]} frames but the image has {b}; give one mask or "
                                     f"one per image.")
    return mask


@dataclass(frozen=True)
class ImageData:
    """An image batch plus everything needed to interpret it.

    colour: [B, H, W, C] float tensor, C = 1 (L) or 3 (RGB) - colour only, never alpha.
    alpha:  [B, H, W] float tensor or None; alpha_mode says whether colour is straight or premultiplied by it.
    scene_linear: True for scene-linear / HDR data (values > 1 are meaningful), False for display-referred.
    colourspace: a free tag (e.g. "sRGB", "ACEScg", "linear-rec709"); never used to convert implicitly.
    """
    colour: torch.Tensor
    alpha: Optional[torch.Tensor] = None
    alpha_mode: str = "none"
    scene_linear: bool = False
    colourspace: str = "sRGB"
    c2c_contract: str = CONTRACT_NAME
    c2c_contract_version: str = CONTRACT_VERSION

    def __post_init__(self):
        self.validate()

    # derived fields --------------------------------------------------------------------------------------------
    @property
    def layout(self) -> str:
        base = _LAYOUTS[self.colour.shape[-1]]
        return base + ("A" if self.alpha is not None else "")

    @property
    def dtype(self) -> torch.dtype:
        return self.colour.dtype

    @property
    def version(self) -> str:
        return self.c2c_contract_version

    @property
    def is_hdr(self) -> bool:
        return self.scene_linear

    def validate(self) -> "ImageData":
        if self.c2c_contract != CONTRACT_NAME:
            raise ImageContractError(f"not a c2c image (contract {self.c2c_contract!r}, expected {CONTRACT_NAME!r}).")
        _check_version(self.c2c_contract_version)
        c = self.colour
        if not isinstance(c, torch.Tensor) or c.ndim != 4 or c.shape[-1] not in _LAYOUTS:
            raise ImageContractError(f"ImageData.colour must be [batch, height, width, 1 or 3] (alpha goes in "
                                     f".alpha); got {_describe(c)}.")
        if not c.is_floating_point():
            raise ImageContractError(f"ImageData.colour must be floating point; got {_describe(c)}.")
        if self.alpha_mode not in ALPHA_MODES:
            raise ImageContractError(f"alpha_mode must be one of {ALPHA_MODES}; got {self.alpha_mode!r}.")
        if self.alpha is None and self.alpha_mode != "none":
            raise ImageContractError(f"alpha_mode is {self.alpha_mode!r} but there is no alpha channel; use 'none'.")
        if self.alpha is not None:
            if self.alpha_mode == "none":
                raise ImageContractError("an alpha channel is present, so alpha_mode must be 'straight' or "
                                         "'premultiplied', not 'none'.")
            a = self.alpha
            if not isinstance(a, torch.Tensor) or a.ndim != 3 or tuple(a.shape) != tuple(c.shape[:3]):
                raise ImageContractError(f"ImageData.alpha must be [batch, height, width] = {list(c.shape[:3])}; "
                                         f"got {_describe(a)}.")
            if not a.is_floating_point():
                raise ImageContractError(f"ImageData.alpha must be floating point; got {_describe(a)}.")
            if a.device != c.device:
                raise ImageContractError(f"colour is on {c.device} but alpha is on {a.device}; move both to one "
                                         f"device.")
        if not isinstance(self.colourspace, str) or not self.colourspace:
            raise ImageContractError("colourspace must be a non-empty tag string such as 'sRGB' or 'ACEScg'.")
        return self

    def with_(self, **changes) -> "ImageData":
        return replace(self, **changes)


def _check_version(v) -> None:
    mine = CONTRACT_VERSION.split(".")[0]
    theirs = str(v).split(".")[0]
    if theirs != mine:
        raise ContractVersionError(f"this image was made by c2c image contract version {v}, but this pack "
                                   f"understands version {CONTRACT_VERSION} (major {mine}). Update the older pack so "
                                   f"both ship the same c2c_core.")


def adopt(obj) -> ImageData:
    """Accept an ImageData from any vendored copy of c2c_core (duck-typed by contract name + version).

    A newer minor version is accepted (fields added in minors are optional); a different major raises
    ContractVersionError.
    """
    if isinstance(obj, ImageData):
        return obj
    if getattr(obj, "c2c_contract", None) != CONTRACT_NAME:
        raise ImageContractError(f"expected a c2c image (ImageData); got {type(obj).__name__}.")
    _check_version(getattr(obj, "c2c_contract_version", "?"))
    return ImageData(colour=obj.colour, alpha=obj.alpha, alpha_mode=obj.alpha_mode,
                     scene_linear=bool(obj.scene_linear), colourspace=obj.colourspace)


def from_comfy(image, mask=None, *, mask_semantics: str = "comfy", alpha_mode: str = "straight",
               scene_linear: bool = False, colourspace: str = "sRGB") -> ImageData:
    """Wrap a ComfyUI IMAGE (and optional MASK) without copying or changing pixel values.

    A 4-channel IMAGE carries its alpha in the last channel (used as alpha directly). A MASK is read with
    mask_semantics: "comfy" (LoadImage convention, alpha = 1 - mask) or "alpha" (the mask IS alpha, bit-exact).
    Giving both a 4-channel image and a mask is refused (two alphas, ambiguous).
    """
    validate_comfy_image(image)
    if mask_semantics not in MASK_SEMANTICS:
        raise ImageContractError(f"mask_semantics must be one of {MASK_SEMANTICS}; got {mask_semantics!r}.")
    if alpha_mode not in ("straight", "premultiplied"):
        raise ImageContractError(f"alpha_mode for incoming alpha must be 'straight' or 'premultiplied'; got "
                                 f"{alpha_mode!r}.")
    alpha = None
    if image.shape[-1] == 4:
        if mask is not None:
            raise ImageContractError("the image already has an alpha channel (RGBA) and a mask was also given; "
                                     "pass only one of them.")
        colour, alpha = image[..., :3], image[..., 3]
    else:
        colour = image
        if mask is not None:
            validate_comfy_mask(mask, image)
            if mask.shape[0] != image.shape[0]:
                mask = mask.expand(image.shape[0], -1, -1)
            if mask.device != image.device:
                raise ImageContractError(f"image is on {image.device} but mask is on {mask.device}.")
            alpha = mask if mask_semantics == "alpha" else 1.0 - mask
    return ImageData(colour=colour, alpha=alpha, alpha_mode="none" if alpha is None else alpha_mode,
                     scene_linear=scene_linear, colourspace=colourspace)


def to_comfy(data, *, mask_semantics: str = "comfy", rgba: bool = False):
    """Return (IMAGE, MASK or None) for ComfyUI. Values are not clamped (HDR survives) and dtype is kept unless
    the colour is float64 from an exact premultiply - then it is premultiplied colour still; call unpremultiply first
    if straight colour is wanted. rgba=True packs alpha into a 4th IMAGE channel and returns MASK None.
    """
    data = adopt(data)
    if mask_semantics not in MASK_SEMANTICS:
        raise ImageContractError(f"mask_semantics must be one of {MASK_SEMANTICS}; got {mask_semantics!r}.")
    colour = data.colour
    if colour.shape[-1] == 1:
        colour = colour.expand(*colour.shape[:3], 3)
    if data.alpha is None:
        return colour, None
    if rgba:
        return torch.cat([colour, data.alpha.to(colour.dtype).unsqueeze(-1)], dim=-1), None
    mask = data.alpha if mask_semantics == "alpha" else 1.0 - data.alpha
    return colour, mask


def premultiply(data, *, exact: bool = True) -> ImageData:
    """Straight -> premultiplied. exact=True computes in float64 so unpremultiply is a bit-exact inverse where
    alpha > 0. Already-premultiplied or alpha-less data is returned unchanged."""
    data = adopt(data)
    if data.alpha_mode != "straight":
        return data
    c, a = data.colour, data.alpha
    if exact:
        c, a = c.to(torch.float64), a.to(torch.float64)
    return data.with_(colour=c * a.unsqueeze(-1), alpha=a, alpha_mode="premultiplied")


def unpremultiply(data, *, dtype: Optional[torch.dtype] = None) -> ImageData:
    """Premultiplied -> straight; colour is 0 where alpha == 0. dtype casts the result (default: the alpha's
    original dtype is not known, so pass torch.float32 to return to ComfyUI precision)."""
    data = adopt(data)
    if data.alpha_mode != "premultiplied":
        return data
    c, a = data.colour, data.alpha
    a4 = a.unsqueeze(-1)
    safe = torch.where(a4 > 0, a4, torch.ones_like(a4))
    out = torch.where(a4 > 0, c / safe, torch.zeros_like(c))
    if dtype is not None:
        out, a = out.to(dtype), a.to(dtype)
    return data.with_(colour=out, alpha=a, alpha_mode="straight")
