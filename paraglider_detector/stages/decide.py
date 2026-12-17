"""Turn detections into a yes/no answer using a confidence threshold per class."""
from __future__ import annotations

from ..chain import Context


def max_conf_by_class(detections: list[dict], classes) -> dict[str, float]:
    out = {c: 0.0 for c in classes}
    for d in detections:
        if d["cls"] in out:
            out[d["cls"]] = max(out[d["cls"]], d["conf"])
    return out


def is_detected(max_conf: dict[str, float], thresholds: dict[str, float]) -> bool:
    """True if any class reaches its threshold. Shared by Decide and replay.py so both agree."""
    return any(max_conf.get(c, 0.0) >= t for c, t in thresholds.items())


class Decide:
    """``thresholds`` maps class name -> minimum confidence. Classes not listed are ignored."""

    def __init__(self, thresholds: dict[str, float], log_classes=None):
        self.thresholds = dict(thresholds)
        # log max confidence for these classes even when they don't count toward `detected`
        self.log_classes = list(log_classes or self.thresholds)

    def __call__(self, ctx: Context) -> Context:
        hits = [d for d in ctx.detections
                if d["cls"] in self.thresholds and d["conf"] >= self.thresholds[d["cls"]]]
        max_conf = max_conf_by_class(ctx.detections, self.log_classes)
        ctx.result = {
            "detected": is_detected(max_conf, self.thresholds),
            "count": len(hits),
            "max_conf": max_conf,
            "detections": hits,
        }
        return ctx
