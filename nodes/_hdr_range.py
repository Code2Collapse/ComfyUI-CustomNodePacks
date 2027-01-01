"""L9.700: take a picture with light above white through code that only knows 0..1, and back.

Matching and filling tools clamp to 0..1, so a light of value 4 leaves them as 1. ``HdrRange`` maps the clip's own range
to 0..1 with a signed log curve, the tool runs on those codes, and ``decode`` gives the light back:

    f(x) = sign(x) * log1p(|x| / K),  code = (f(x) - f(lo)) / (f(hi) - f(lo))

One range serves the whole clip, otherwise brightness would flicker from frame to frame. NaN and infinite pixels are kept
out of the range (one of them would spoil the clip); ``encode`` gives the tool a harmless number in their place and
``keep_outside`` puts the source pixel back unchanged wherever the tool had nothing to do.

Do not send codes through 8 bits: one 8-bit step is 2.8 % of the light on a clip up to 8 and 6.5 % on one up to 65504.
Weakness: one very hot pixel squeezes everything else (grey .18 has code .48 on a clip of -.05 to 8, .24 on -.1 to 65504),
so a report has to name the maximum (``describe``).

License: Apache-2.0 (this file). Not a node.
"""
from __future__ import annotations

import logging
import math
from typing import Iterable, NamedTuple, Optional, Tuple, Union

import torch

LOG = logging.getLogger("C2C.HdrRange")
K = 0.18 / 8.0
FRONT_END_EVENT = "c2c.hdr_range"
# Renderers write the largest float32 (3.4e38) for "nothing here". Times the headroom it no longer fits a float32, and
# decode would overflow, so the range stops here; a brighter pixel counts as the end of the range.
LIMIT = 1e36

Picture = Union[torch.Tensor, Tuple[torch.Tensor, Optional[torch.Tensor]]]


def _curve(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * torch.log1p(x.abs() / K)


def _curve_of(v: float) -> float:
    return math.copysign(math.log1p(abs(v) / K), v)


def _frames(image: torch.Tensor) -> Iterable[torch.Tensor]:
    return image if image.ndim > 3 else (image,)


def _by_frame(fn, x: torch.Tensor) -> torch.Tensor:
    """fn(x), one frame at a time: on a whole 4K clip the steps in between would need four more copies of it."""
    if x.ndim < 4 or x.shape[0] < 2:
        return fn(x)
    out = torch.empty(x.shape, dtype=torch.float32, device=x.device)
    for i in range(int(x.shape[0])):
        out[i] = fn(x[i])
    return out


class HdrRange(NamedTuple):
    lo: float
    hi: float

    @classmethod
    def measure(cls, pictures: Iterable[Picture], headroom: float = 1.0) -> "HdrRange":
        """The shared range of channels-last pictures. An entry is a tensor, or (tensor, where) with a bool mask
        [..., H, W] of the pixels that count. 0 is always inside, so black stays black. headroom > 1 leaves room
        above the brightest pixel (for grain and sharpening)."""
        lo = hi = None
        for p in pictures:
            image, where = p if isinstance(p, tuple) else (p, None)
            for i, fr in enumerate(_frames(image)):
                fr = fr[..., :3]
                if where is not None:
                    fr = fr[(where[i] if where.ndim > 2 else where).to(fr.device)]
                if fr.numel() == 0:
                    continue
                a, b = (float(v) for v in torch.aminmax(fr))
                if not (math.isfinite(a) and math.isfinite(b)):
                    fr = fr[torch.isfinite(fr)]
                    if fr.numel() == 0:
                        continue
                    a, b = (float(v) for v in torch.aminmax(fr))
                lo, hi = (a, b) if lo is None else (min(lo, a), max(hi, b))
        if lo is None:
            return cls(0.0, 1.0)
        lo, hi = min(lo, 0.0), max(hi, 0.0) * float(headroom)
        lo, hi = max(lo, -LIMIT), min(hi, LIMIT)
        return cls(lo, hi if hi > lo else lo + 1.0)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Light to code 0..1 (float32). Values outside the range are clamped to it; NaN counts as black."""
        a, b = _curve_of(self.lo), _curve_of(self.hi)

        def one(v):
            v = torch.nan_to_num(v.float(), nan=0.0, posinf=self.hi, neginf=self.lo).clamp(self.lo, self.hi)
            return ((_curve(v) - a) / (b - a)).clamp(0.0, 1.0)
        return _by_frame(one, x)

    def decode(self, code: torch.Tensor) -> torch.Tensor:
        """Code back to light."""
        a, b = _curve_of(self.lo), _curve_of(self.hi)

        def one(c):
            y = c.float() * (b - a) + a
            return torch.sign(y) * K * torch.expm1(y.abs())
        return _by_frame(one, code)

    def describe(self) -> str:
        grey = float(self.encode(torch.tensor(0.18)))
        txt = f"clip range {self.lo:.4g} to {self.hi:.4g}, grey .18 at code {grey:.3f}"
        if self.hi > 100.0:
            txt += f" (the brightest pixel, {self.hi:.4g}, squeezes the rest: matching is coarser)"
        return txt


def keep_outside(result: torch.Tensor, source: torch.Tensor, changed: torch.Tensor) -> torch.Tensor:
    """``result`` where ``changed`` [B,H,W] (bool) is set, the untouched source bits (NaN and Inf too) elsewhere."""
    return torch.where(changed.to(result.device).unsqueeze(-1), result, source.to(result.device, result.dtype))


def outside_sdr(image: torch.Tensor) -> torch.Tensor:
    """[B,H,W] bool: pixels with a channel below 0 or above 1."""
    rgb = image[..., :3]
    return ((rgb < 0.0) | (rgb > 1.0)).any(dim=-1)


def non_finite(image: torch.Tensor) -> int:
    """How many pixels hold a NaN or an infinite value."""
    return sum(int((~torch.isfinite(fr[..., :3])).any(dim=-1).sum()) for fr in _frames(image))


def tell_front_end(node_type: str, preserve_hdr: bool, cut_pixels: int, text: str) -> None:
    """Send the running node's HDR state to the browser (event ``c2c.hdr_range``). Silent outside ComfyUI."""
    try:
        from comfy_execution.utils import get_executing_context
        from server import PromptServer
        ctx, srv = get_executing_context(), getattr(PromptServer, "instance", None)
    except Exception:  # noqa: BLE001 - tests and tools have no server
        return
    if ctx is None or srv is None:
        return
    try:
        srv.send_sync(FRONT_END_EVENT, {"node": str(ctx.node_id), "type": node_type, "preserve_hdr": bool(preserve_hdr),
                                        "cut_pixels": int(cut_pixels), "text": text}, getattr(srv, "client_id", None))
    except Exception as exc:  # noqa: BLE001 - a display message must never stop a render
        LOG.warning("could not send the HDR line to the browser: %s", exc)
