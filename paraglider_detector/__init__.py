"""Paraglider / hang glider detector: a modular chain around a YOLO model.

    from paraglider_detector import build_detector
    detector = build_detector()                 # reads config.yaml
    detector.run("photo.jpg").result            # {"detected": True, "count": 1, "max_conf": {...}, ...}
"""
from __future__ import annotations

from .chain import Chain, Context
from .config import Camera, Config, load_config
from .trigger import Session, SessionTrigger


def make_detect(cfg: Config):
    """The YOLO stage. Build it once and share it between cameras: the model is loaded only once."""
    from .stages import Detect
    return Detect(str(cfg.path(cfg.weights)), imgsz=cfg.imgsz, floor=cfg.floor, device=cfg.device)


def build_detector(cfg: Config | None = None, *, detect=None, thresholds: dict[str, float] | None = None,
                   source_stage=None, skip_unchanged: bool = False, collect_only: bool = False) -> Chain:
    """[source] -> Load -> [SkipIfUnchanged] -> Detect -> Decide.

    collect_only drops Detect/Decide (just fetch, validate and de-duplicate frames; no model needed).
    """
    from .stages import Decide, Load, SkipIfUnchanged
    cfg = cfg or load_config()
    stages = []
    if source_stage is not None:
        stages.append(source_stage)
    stages.append(Load())
    if skip_unchanged:
        stages.append(SkipIfUnchanged())
    if not collect_only:
        stages += [detect or make_detect(cfg),
                   Decide(thresholds if thresholds is not None else cfg.thresholds, cfg.log_classes)]
    return Chain(*stages)


__all__ = ["Camera", "Chain", "Config", "Context", "Session", "SessionTrigger", "build_detector", "load_config",
           "make_detect"]
