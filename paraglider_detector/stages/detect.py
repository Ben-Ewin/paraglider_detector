"""Run the trained YOLO model. Returns every box above a low floor; Decide applies the real thresholds."""
from __future__ import annotations

from ..chain import Context


class Detect:
    def __init__(self, weights: str, imgsz: int = 1024, floor: float = 0.10, device: str | None = None):
        from ultralytics import YOLO        # imported here so the rest of the package works without it
        self.model = YOLO(weights)
        self.imgsz = imgsz
        self.floor = floor
        self.device = device

    @property
    def class_names(self) -> list[str]:
        names = self.model.names
        return [names[i] for i in sorted(names)] if isinstance(names, dict) else list(names)

    def __call__(self, ctx: Context) -> Context:
        r = self.model.predict(ctx.image, imgsz=self.imgsz, conf=self.floor,
                               device=self.device, verbose=False)[0]
        ctx.detections = [
            {"cls": r.names[int(c)], "conf": round(float(p), 4), "xyxy": [round(float(v), 1) for v in b]}
            for b, c, p in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist())
        ]
        return ctx
