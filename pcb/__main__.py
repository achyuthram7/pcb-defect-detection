"""Run with python -m pcb."""

import argparse
from dataclasses import replace
import json
from pathlib import Path

import joblib

from .data import CLASS_NAMES, download, load_split, read_gray, read_pair
from .report import annotated, plot_ground_truth, write_image
from .study import run
from .vision import Settings, detect


def main():
    parser = argparse.ArgumentParser(description="Reference-based DeepPCB detector and robustness study")
    commands = parser.add_subparsers(dest="command", required=True)
    fetch = commands.add_parser("download", help="Fetch the official DeepPCB repository archive")
    fetch.add_argument("--data-dir", type=Path, default=Path("data"))
    study = commands.add_parser("study", help="Tune and evaluate the Week 1–4 protocol")
    study.add_argument("--data", type=Path, default=Path("data/DeepPCB-master/PCBData"))
    study.add_argument("--output", type=Path, default=Path("runs/final"))
    study.add_argument("--seed", type=int, default=5639)
    study.add_argument("--workers", type=int, default=4)
    study.add_argument("--bootstrap", type=int, default=1000)
    study.add_argument("--smoke", action="store_true", help="Small end-to-end preview using validation data only")
    overlay = commands.add_parser("ground-truth", help="Draw one ground-truth example per defect class")
    overlay.add_argument("--data", type=Path, default=Path("data/DeepPCB-master/PCBData"))
    overlay.add_argument("--output", type=Path, default=Path("runs/ground_truth"))
    demo = commands.add_parser("detect", help="Inspect a template and test image pair")
    demo.add_argument("--template", type=Path, required=True)
    demo.add_argument("--test", type=Path, required=True)
    demo.add_argument("--output", type=Path, default=Path("runs/detection"))
    demo.add_argument("--run-settings", type=Path, help="Load settings and trusted classifier from one of your run directories")
    demo.add_argument("--white-copper", action="store_true", help="Use white copper for the rule-based classifier")
    cnn = commands.add_parser("cnn", help="Run the optional two-channel CNN comparison after the classical study")
    cnn.add_argument("--data", type=Path, default=Path("data/DeepPCB-master/PCBData"))
    cnn.add_argument("--classical", type=Path, default=Path("runs/final"))
    cnn.add_argument("--output", type=Path, default=Path("runs/cnn"))
    cnn.add_argument("--workers", type=int, default=4)
    cnn.add_argument("--epochs", type=int, default=8)
    args = parser.parse_args()
    if args.command == "download":
        print(download(args.data_dir))
    elif args.command == "study":
        if (args.output / "run.json").exists():
            parser.error(f"Choose a new output directory. A run already exists at {args.output}.")
        run(args.data, args.output, seed=args.seed, workers=args.workers, bootstrap=args.bootstrap, smoke=args.smoke)
    elif args.command == "ground-truth":
        args.output.mkdir(parents=True, exist_ok=True)
        missing = set(range(1, 7))
        samples = {}
        for pair in load_split(args.data, "trainval"):
            _, test, truths = read_pair(pair)
            for box in truths:
                kind = int(box[4])
                if kind in missing:
                    name = CLASS_NAMES[kind - 1]
                    image = annotated(test, [(box[:4], name, (80, 220, 245))])
                    write_image(args.output / f"{kind}-{pair.key}.png", image)
                    samples[kind] = (test, box[:4])
                    missing.remove(kind)
            if not missing:
                break
        if missing:
            raise ValueError(f"Missing training annotations for classes {missing}")
        plot_ground_truth(args.output / "all_classes.png", samples)
    elif args.command == "cnn":
        try:
            from .learned import compare
        except ModuleNotFoundError as error:
            if error.name != "torch":
                raise
            parser.error("Install requirements-optional.txt to run the CNN comparison.")
        compare(args.data, args.classical, args.output, workers=args.workers, epochs=args.epochs)
    else:
        template, test = read_gray(args.template), read_gray(args.test)
        if template.shape != test.shape:
            parser.error("Template and test image dimensions must match.")
        settings, model = Settings(), None
        if args.run_settings:
            metadata = json.loads((args.run_settings / "run.json").read_text(encoding="utf-8"))
            settings = Settings(**metadata["settings"])
            if metadata["classifier"] == "svm":
                model = joblib.load(args.run_settings / "classifier.joblib")
        if args.white_copper:
            if model is not None:
                parser.error("Use the trained classifier with the same copper polarity as its training data.")
            settings = replace(settings, copper_white=True)
        candidates, aligned, status = detect(template, test, settings, model=model)
        args.output.mkdir(parents=True, exist_ok=True)
        rows = [dict(box=[int(v) for v in item.box], label=CLASS_NAMES[item.kind-1], score=item.score)
                for item in candidates]
        image = annotated(aligned, [(row["box"], row["label"], (100, 235, 85)) for row in rows])
        write_image(args.output / "detections.png", image)
        (args.output / "detections.json").write_text(
            json.dumps({"registration": status, "detections": rows}, indent=2) + "\n", encoding="utf-8"
        )
        print(f"{len(rows)} detections in {args.output}")


if __name__ == "__main__":
    main()
