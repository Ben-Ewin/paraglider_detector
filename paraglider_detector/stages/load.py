"""Decode whatever the chain was given into an RGB PIL image, honouring EXIF orientation."""
from __future__ import annotations

import hashlib
import io
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from ..chain import Context


class Load:
    def __call__(self, ctx: Context) -> Context:
        src = ctx.source
        if ctx.image_bytes is None:
            if isinstance(src, (str, Path)):
                ctx.image_bytes = Path(src).read_bytes()
                ctx.meta.setdefault("source_file", str(src))
            elif isinstance(src, (bytes, bytearray)):
                ctx.image_bytes = bytes(src)

        if ctx.image_bytes is not None:
            img = Image.open(io.BytesIO(ctx.image_bytes))
            ctx.image_hash = hashlib.sha1(ctx.image_bytes).hexdigest()
        elif isinstance(src, Image.Image):
            img = src
        elif isinstance(src, np.ndarray):          # assumed RGB; convert BGR (OpenCV) frames before passing
            img = Image.fromarray(src)
        else:
            raise TypeError(f"Load: don't know how to read {type(src).__name__}")

        ctx.image = ImageOps.exif_transpose(img).convert("RGB")
        return ctx


class SkipIfUnchanged:
    """Halts the chain when the image is byte-identical to the previous one (website not updated yet).

    This is the one stateful stage; use a separate instance per feed.
    """

    def __init__(self):
        self.last_hash: str | None = None

    def __call__(self, ctx: Context) -> Context:
        if ctx.image_hash is not None and ctx.image_hash == self.last_hash:
            return ctx.halt("stale")
        self.last_hash = ctx.image_hash
        return ctx
