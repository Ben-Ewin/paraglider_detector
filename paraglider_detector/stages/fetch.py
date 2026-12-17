"""Image sources for the live monitor. Each sets ``ctx.image_bytes`` (raw JPEG/PNG bytes).

FetchURL downloads a still from a fixed URL (one instance per camera: it remembers that camera's
ETag / Last-Modified). FolderSource replays a folder of images, one per call, for testing.
"""
from __future__ import annotations

import urllib.error
import urllib.request
from pathlib import Path

from ..chain import Context

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class FetchURL:
    """Conditional GET of a webcam still.

    * Unchanged since last time -> the server answers 304 (no download) -> chain halts as "stale".
    * Network error, non-image response or a truncated JPEG (camera mid-upload) -> raises; the
      monitor logs it and skips the frame without counting as a hit or a miss.
    """

    def __init__(self, url: str, timeout: float = 20.0, user_agent: str = "paraglider-detector/0.1"):
        self.url = url
        self.timeout = timeout
        self.user_agent = user_agent
        self.etag: str | None = None
        self.last_modified: str | None = None

    def __call__(self, ctx: Context) -> Context:
        req = urllib.request.Request(self.url, headers={"User-Agent": self.user_agent})
        if self.etag:
            req.add_header("If-None-Match", self.etag)
        if self.last_modified:
            req.add_header("If-Modified-Since", self.last_modified)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = resp.read()
                headers = resp.headers
        except urllib.error.HTTPError as e:
            if e.code == 304:
                return ctx.halt("stale")
            raise

        ctype = headers.get("Content-Type", "")
        if not ctype.startswith("image/"):
            raise ValueError(f"expected an image, got Content-Type {ctype!r}")
        expected = headers.get("Content-Length")
        if expected is not None and len(data) != int(expected):
            raise IOError(f"short read: {len(data)} of {expected} bytes")
        if data[:2] == b"\xff\xd8" and data.rstrip(b"\x00")[-2:] != b"\xff\xd9":
            raise IOError("truncated JPEG (camera probably mid-upload)")

        # only remember the validators once we have a good image, so a bad one is re-fetched
        self.etag = headers.get("ETag")
        self.last_modified = headers.get("Last-Modified")
        ctx.image_bytes = data
        ctx.meta["url"] = self.url
        ctx.meta["last_modified"] = self.last_modified or ""
        return ctx


class FolderSource:
    """Yields the images in a folder in name order, one per call. Halts the chain when exhausted."""

    def __init__(self, folder: str | Path, loop: bool = False):
        self.files = sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in IMAGE_EXTS)
        if not self.files:
            raise FileNotFoundError(f"no images in {folder}")
        self.loop = loop
        self.i = 0

    @property
    def exhausted(self) -> bool:
        return not self.loop and self.i >= len(self.files)

    def __call__(self, ctx: Context) -> Context:
        if self.exhausted:
            return ctx.halt("source exhausted")
        path = self.files[self.i % len(self.files)]
        self.i += 1
        ctx.image_bytes = path.read_bytes()
        ctx.meta["source_file"] = str(path)
        return ctx
