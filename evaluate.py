"""Image-level evaluation: "does this image contain a paraglider / hang glider?" at each threshold.

mAP (printed by training) measures box quality; this measures the yes/no answer the chain gives,
so use it to pick the thresholds in config.yaml.

    python evaluate.py ../nu-marine-annotate/versions/paraglider-v1/data.yaml
    python evaluate.py .../data.yaml --split valid --classes paraglider --weights runs/paraglider/weights/best.pt

An image is ground-truth positive if its label file has a box of one of --classes.
Its score is the highest confidence the model gives any of --classes.
"""
import argparse
import csv
from pathlib import Path

import yaml

from paraglider_detector.config import load_config
from paraglider_detector.stages.fetch import IMAGE_EXTS


def resolve_split(data_yaml: Path, split: str) -> Path:
    cfg = yaml.safe_load(data_yaml.read_text())
    key = {"valid": "val"}.get(split, split)
    if key not in cfg:
        raise SystemExit(f"{data_yaml} has no '{key}' entry")
    base = Path(cfg.get("path") or data_yaml.parent)
    if not base.is_absolute():
        base = data_yaml.parent / base
    rel = str(cfg[key])
    # Roboflow / nu-marine-annotate write "../train/images" while the folders sit next to data.yaml
    for cand in (base / rel, base / rel.removeprefix("../"), data_yaml.parent / rel.removeprefix("../")):
        if cand.is_dir():
            return cand.resolve()
    raise SystemExit(f"can't find the '{split}' images folder from {data_yaml} ({rel})")


def class_names(data_yaml: Path) -> list[str]:
    names = yaml.safe_load(data_yaml.read_text())["names"]
    return [names[i] for i in sorted(names)] if isinstance(names, dict) else list(names)


def gt_positive(label_file: Path, target_ids: set[int]) -> bool:
    if not label_file.exists():
        return False
    for line in label_file.read_text().splitlines():
        parts = line.split()
        if parts and int(float(parts[0])) in target_ids:
            return True
    return False


def metrics(rows, t):
    tp = sum(r["gt"] and r["score"] >= t for r in rows)
    fp = sum((not r["gt"]) and r["score"] >= t for r in rows)
    fn = sum(r["gt"] and r["score"] < t for r in rows)
    tn = len(rows) - tp - fp - fn
    p = tp / (tp + fp) if tp + fp else 1.0
    rc = tp / (tp + fn) if tp + fn else 1.0
    f1 = 2 * p * rc / (p + rc) if p + rc else 0.0
    return dict(t=t, tp=tp, fp=fp, fn=fn, tn=tn, precision=p, recall=rc, f1=f1)


def main():
    cfg = load_config()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data", help="data.yaml of a dataset version")
    ap.add_argument("--split", default="test", choices=["train", "valid", "test"])
    ap.add_argument("--weights", default=str(cfg.path(cfg.weights)))
    ap.add_argument("--classes", nargs="+", default=list(cfg.thresholds), help="classes that count as positive")
    ap.add_argument("--imgsz", type=int, default=cfg.imgsz)
    ap.add_argument("--device", default=cfg.device)
    ap.add_argument("--csv", help="write per-image scores here")
    args = ap.parse_args()

    data_yaml = Path(args.data).resolve()
    names = class_names(data_yaml)
    missing = set(args.classes) - set(names)
    if missing:
        raise SystemExit(f"classes {sorted(missing)} not in dataset classes {names}")
    target_ids = {names.index(c) for c in args.classes}

    img_dir = resolve_split(data_yaml, args.split)
    lbl_dir = img_dir.parent / "labels"
    images = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    if not images:
        raise SystemExit(f"no images in {img_dir}")

    from ultralytics import YOLO
    model = YOLO(args.weights)
    model_names = model.names
    rows = []
    for img in images:
        r = model.predict(str(img), imgsz=args.imgsz, conf=0.01, device=args.device, verbose=False)[0]
        score = max((float(p) for c, p in zip(r.boxes.cls.tolist(), r.boxes.conf.tolist())
                     if model_names[int(c)] in args.classes), default=0.0)
        rows.append({"image": img.name, "gt": gt_positive(lbl_dir / f"{img.stem}.txt", target_ids), "score": score})

    n_pos = sum(r["gt"] for r in rows)
    print(f"{args.split}: {len(rows)} images, {n_pos} positive, {len(rows) - n_pos} negative  (classes: {args.classes})\n")
    print(f"{'thresh':>6} {'TP':>5} {'FP':>5} {'FN':>5} {'TN':>5} {'prec':>6} {'recall':>6} {'F1':>6}")
    table = [metrics(rows, round(t / 100, 2)) for t in range(5, 100, 5)]
    for m in table:
        print(f"{m['t']:>6.2f} {m['tp']:>5} {m['fp']:>5} {m['fn']:>5} {m['tn']:>5} "
              f"{m['precision']:>6.3f} {m['recall']:>6.3f} {m['f1']:>6.3f}")
    best = max(table, key=lambda m: (m["f1"], m["t"]))
    print(f"\nbest F1 at threshold {best['t']:.2f} (precision {best['precision']:.3f}, recall {best['recall']:.3f})")
    print("Favour a lower threshold if a miss costs more than a false alarm, higher if the reverse.")

    t = best["t"]
    fps = [r for r in rows if not r["gt"] and r["score"] >= t]
    fns = [r for r in rows if r["gt"] and r["score"] < t]
    for title, lst in (("false positives", fps), ("missed", fns)):
        if lst:
            print(f"\n{title} at {t:.2f}:")
            for r in sorted(lst, key=lambda r: -r["score"])[:20]:
                print(f"  {r['score']:.3f}  {r['image']}")

    if args.csv:
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["image", "gt", "score"])
            w.writeheader()
            w.writerows(rows)
        print(f"\nper-image scores -> {args.csv}")


if __name__ == "__main__":
    main()
