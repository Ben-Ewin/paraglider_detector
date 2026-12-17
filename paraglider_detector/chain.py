"""The modular chain: a list of stages that each take a Context and return it.

A stage is any callable ``stage(ctx) -> ctx``. Stages run in order; a stage can set
``ctx.halted`` (with a reason) to stop the chain early, e.g. when the feed image is unchanged.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable

Stage = Callable[["Context"], "Context"]


@dataclass
class Context:
    source: Any = None                 # path / bytes / PIL image / ndarray, or None if a Fetch stage supplies it
    image_bytes: bytes | None = None   # raw encoded image (set by Fetch, or by Load when reading a file)
    image: Any = None                  # decoded PIL.Image (RGB), set by Load
    image_hash: str | None = None      # sha1 of image_bytes, set by Load
    timestamp: float = field(default_factory=time.time)
    detections: list[dict] = field(default_factory=list)   # every box >= the model floor
    result: dict = field(default_factory=dict)             # set by Decide
    meta: dict = field(default_factory=dict)               # free-form, e.g. {"url": ...}
    halted: bool = False
    halt_reason: str = ""

    def halt(self, reason: str) -> "Context":
        self.halted, self.halt_reason = True, reason
        return self


class Chain:
    def __init__(self, *stages: Stage):
        self.stages = stages

    def run(self, source: Any = None) -> Context:
        ctx = Context(source=source)
        for stage in self.stages:
            ctx = stage(ctx)
            if ctx.halted:
                break
        return ctx
