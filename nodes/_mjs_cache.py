"""Browsers must re-check this pack's .mjs modules after an update (L9.687).

ComfyUI's cache middleware sends "no-store" for .js and .css but nothing for .mjs. A browser then guesses how long a
module stays fresh from its age, so after an update it could run old copies of js/lazy/*.mjs next to new .js files for
hours. "no-cache" makes it ask each time; an unchanged file is answered with an empty 304.
"""
from __future__ import annotations

import os

_FLAG = "_c2c_mjs_no_cache"


def install(server, folder: str | None = None) -> bool:
    """Add the header for /extensions/<this pack>/**/*.mjs only. True when it was added now."""
    app = getattr(server, "app", None)
    if app is None or getattr(server, _FLAG, False):
        return False
    name = folder or os.path.basename(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    prefix = f"/extensions/{name}/"

    async def _no_cache(request, response) -> None:
        if request.path.endswith(".mjs") and request.path.startswith(prefix):
            response.headers.setdefault("Cache-Control", "no-cache")

    app.on_response_prepare.append(_no_cache)
    setattr(server, _FLAG, True)
    return True
