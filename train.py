"""Train YOLO on a dataset version exported by nu-marine-annotate (Versions -> Generate New Version).

    python train.py ../nu-marine-annotate/versions/paraglider-v1/data.yaml
    python train.py .../data.yaml --model yolo11n.pt --imgsz 1280 --epochs 150 --install

Weights end up in runs/<name>/weights/best.pt; --install copies best.pt to models/best.pt
(where config.yaml points). Pass --device cpu to force CPU.
"""
import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data", help="path to the version's data.yaml")
    ap.add_argument("--model", default="yolo11s.pt", help="starting weights (yolo11n.pt = faster, yolo11s.pt = default)")
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=-1, help="-1 = auto (fits GPU memory)")
    ap.add_argument("--patience", type=int, default=25, help="stop early after this many epochs without improvement")
    ap.add_argument("--device", default=None)
    ap.add_argument("--name", default="paraglider")
    ap.add_argument("--install", action="store_true", help="copy best.pt to models/best.pt when done")
    args = ap.parse_args()

    from ultralytics import YOLO
    model = YOLO(args.model)
    model.train(
        data=str(Path(args.data).resolve()), imgsz=args.imgsz, epochs=args.epochs, batch=args.batch,
        patience=args.patience, device=args.device, project=str(ROOT / "runs"), name=args.name,
        # The dataset version already has augmentation baked in; keep Ultralytics' own light.
        # Sky is always up, so no vertical flips; small rotations only.
        fliplr=0.5, flipud=0.0, degrees=5,
    )
    best = Path(model.trainer.best)
    print(f"\nbest weights: {best}")
    if args.install:
        dst = ROOT / "models" / "best.pt"
        dst.parent.mkdir(exist_ok=True)
        shutil.copy2(best, dst)
        print(f"installed -> {dst}")


if __name__ == "__main__":
    main()
