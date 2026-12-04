"""Write reproducible experiment tables, overlays and a run report."""

import csv
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

from .data import CLASS_NAMES, read_pair
from .vision import detect


FACTORS = {
    "gaussian": ("Gaussian noise", "Standard deviation (0–255 scale)"),
    "salt_pepper": ("Salt-and-pepper noise", "Pixels affected (%)"),
    "blur": ("Gaussian blur", "Standard deviation (px)"),
    "integer_shift": ("Whole-pixel shift", "Translation (px)"),
    "fractional_shift": ("Fractional shift", "Translation (px)"),
    "rotation": ("Rotation", "Absolute rotation (degrees)"),
}


def table(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)


def write_image(path, image):
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise ValueError(f"Cannot encode {path}")
    encoded.tofile(path)


def annotated(image, boxes):
    color = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    for (x1, y1, x2, y2), label, tint in boxes:
        cv2.rectangle(color, (x1, y1), (max(x1, x2 - 1), max(y1, y2 - 1)), tint, 2)
        y = max(13, y1 - 3)
        cv2.putText(color, label, (x1, y), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (0, 0, 0), 3)
        cv2.putText(color, label, (x1, y), cv2.FONT_HERSHEY_SIMPLEX, 0.39, tint, 1)
    return color


def examples(folder, pairs, results, settings, prefix):
    directory = folder / prefix
    directory.mkdir(exist_ok=True)
    ranking = sorted(range(len(pairs)), key=lambda i: sum(results[i][0][1:]), reverse=True)
    failures = []
    for idx in ranking[:10]:
        pair, row = pairs[idx], results[idx]
        template, test, truths = read_pair(pair)
        candidates, aligned, _ = detect(template, test, settings, classify_boxes=False)
        matches = dict(row[-1])
        tp, fp, fn = row[0]
        if not fp and not fn:
            continue
        truth_boxes = [(box[:4], CLASS_NAMES[box[4] - 1], (80, 220, 245)) for box in truths]
        predictions = [
            (candidate.box, "TP" if i in matches else "FP", (100, 235, 85) if i in matches else (70, 80, 240))
            for i, candidate in enumerate(candidates)
        ]
        predictions.extend(
            (box[:4], "FN", (15, 175, 255)) for i, box in enumerate(truths) if i not in matches.values()
        )
        ground = annotated(test, truth_boxes)
        predicted = annotated(aligned, predictions)
        composite = np.hstack([ground, predicted])
        write_image(directory / f"{pair.key}.png", composite)

        missed_classes = sorted({CLASS_NAMES[box[4] - 1] for i, box in enumerate(truths) if i not in matches.values()})
        false_indices = [i for i in range(len(candidates)) if i not in matches]
        fragmented = 0
        if false_indices and len(truths):
            from .metrics import iou_matrix

            false_boxes = np.asarray([candidates[i].box for i in false_indices])
            overlaps = iou_matrix(false_boxes, truths[:, :4])
            fragmented = int(np.count_nonzero(overlaps.max(axis=1) > 0))
        failures.append(dict(
            pair=pair.key, tp=tp, fp=fp, fn=fn, missed_classes=", ".join(missed_classes),
            overlapping_false_positives=fragmented, unrelated_false_positives=fp-fragmented,
        ))
    table(directory / "cases.csv", failures)
    if failures:
        lines = ["# Baseline failure review", "", "Each overlay shows truth on the left and predictions on the right.", ""]
        for row in failures:
            missed = row["missed_classes"] or "none"
            lines.append(
                f'- [{row["pair"]}]({row["pair"]}.png) found {row["tp"]} defects, missed {row["fn"]} '
                f'({missed}), and produced {row["fp"]} false positives. '
                f'{row["overlapping_false_positives"]} false positives overlapped a labeled defect, '
                f'which flags candidates for localization or duplicate-detection review.'
            )
        (directory / "review.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_ground_truth(path, samples):
    fig, axes = plt.subplots(2, 3, figsize=(8, 6), layout="constrained")
    for axis, kind in zip(axes.flat, range(1, 7)):
        image, box = samples[kind]
        x1, y1, x2, y2 = box
        x, y = (x1+x2)//2, (y1+y2)//2
        radius = max(42, (max(x2-x1, y2-y1) + 38) // 2)
        top, left = max(0, y-radius), max(0, x-radius)
        crop = image[top:y+radius, left:x+radius]
        axis.imshow(crop, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        axis.add_patch(Rectangle((x1-left-.5, y1-top-.5), x2-x1, y2-y1, fill=False,
                                 edgecolor="#e0a800", linewidth=2))
        axis.set_title(CLASS_NAMES[kind-1].capitalize())
        axis.set_axis_off()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def plot_robustness(path, conditions):
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), layout="constrained")
    clean = next(row for row in conditions if row["factor"] == "clean")
    for axis, (key, (title, unit)) in zip(axes.flat, FACTORS.items()):
        rows = [clean] + [row for row in conditions if row["factor"] == key]
        arms = [(rows, "Clean template")]
        if key == "fractional_shift":
            arms.append((
                [row for row in conditions if row["factor"] == "fractional_shift_blurred_reference"],
                "Blurred template",
            ))
        for series, label in arms:
            if not series:
                continue
            x = [row["level"] for row in series]
            axis.plot(x, [row["retention"] for row in series], ".-", label=label, linewidth=1.4)
            axis.fill_between(x, [row["retention_lo"] for row in series],
                              [row["retention_hi"] for row in series], alpha=0.15)
        axis.axhline(0.8, color="#a30022", linewidth=1, linestyle="--")
        axis.set(title=title, xlabel=unit, ylabel="Detection F1 retention", ylim=(0, 1.10))
        axis.grid(axis="y", alpha=0.2)
        if len(arms) > 1:
            axis.legend(fontsize=8, loc="lower left")
    fig.suptitle("DeepPCB robustness with 95% paired bootstrap intervals")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_confusion(path, confusion):
    fig, axis = plt.subplots(figsize=(7.2, 5.8), layout="constrained")
    image = axis.imshow(confusion, cmap="Blues")
    fig.colorbar(image, ax=axis, shrink=0.75, label="Matched defects")
    axis.set(xticks=range(6), yticks=range(6), xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
             xlabel="Predicted defect", ylabel="True defect", title="Clean test classification on matched detections")
    axis.tick_params(axis="x", rotation=30)
    for row, col in np.ndindex(confusion.shape):
        axis.text(col, row, confusion[row, col], ha="center", va="center",
                  color="white" if confusion[row, col] > confusion.max() * 0.53 else "#142238")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_class_recall(path, conditions):
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), layout="constrained", sharey=True)
    clean = [r for r in conditions if r["factor"] == "clean"]
    for axis, (key, (title, unit)) in zip(axes.flat, FACTORS.items()):
        for name in CLASS_NAMES:
            series = [row for row in clean if row["class"] == name] + [
                row for row in conditions if row["factor"] == key and row["class"] == name
            ]
            axis.plot([r["level"] for r in series], [r["recall"] for r in series], ".-", label=name, linewidth=1.2)
        axis.set(title=title, xlabel=unit, ylabel="Class-aware recall", ylim=(0, 1.02))
        axis.grid(axis="y", alpha=0.2)
    axes[0, 0].legend(ncol=2, fontsize=7, loc="lower left")
    fig.suptitle("End-to-end recall by defect type")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def breakdown(rows):
    results = []
    factors = (*FACTORS, "fractional_shift_blurred_reference")
    for factor in factors:
        tested = sorted((row for row in rows if row["factor"] == factor), key=lambda row: row["level"])
        if not tested:
            continue
        first = next((row["level"] for row in tested if row["retention"] < 0.8), None)
        results.append(dict(factor=factor, breakdown_level=first, max_level=tested[-1]["level"]))
    return results


def run_report(path, rows, boundaries, metadata, class_rows):
    baseline = next(r for r in rows if r["factor"] == "baseline")
    clean = next(r for r in rows if r["factor"] == "clean")
    moderate, severe = sorted((r for r in rows if r["factor"] == "combined"), key=lambda r: r["level"])
    pilot = metadata["test_pairs"] != 500
    heading = "DeepPCB pilot report" if pilot else "DeepPCB project results"
    lines = [
        f"# {heading}", "",
        "EECE 5639 Computer Vision, Group 7", "",
        "## Research question", "",
        "How much do registration and denoising recover as inputs degrade, and which defect types lose the most recall? "
        "In bare-board inspection, small alignment errors can cause differences along otherwise valid copper edges. "
        "We compare an inspection image with its reference to localize defects and identify the type of each one.",
        "", "## Data and methods", "",
        f"Evaluation covered {metadata['test_pairs']} pairs. Settings were selected using {metadata['validation_pairs']} "
        f"validation pairs drawn from the official training partition. DeepPCB pairs are 640 × 640, and the six labels are "
        "open, short, mousebite, spur, pinhole, and spurious copper. Copper appears dark in the released JPEGs.",
        "", "The baseline uses absolute difference, Otsu thresholding, morphological opening, and connected components. "
        "For the full detector, phase correlation estimates translation and ECC refines a rigid transform. Validation "
        "compares filters and thresholds and tunes the minimum component area and bounding-box padding. "
        f"The chosen classifier was **{metadata['classifier']}**. The topology features count changes to copper components "
        "and holes and measure whether copper was added or removed.",
        "", "The original proposal used a clean template and Gaussian noise up to σ = 40. "
        "This study extends the Gaussian sweep, adds salt-and-pepper noise, and compares fractional shifts under a clean "
        "template and a template blurred at σ = 0.6 pixels. A whole-pixel control, blur and rotation sweeps, "
        "and moderate and severe combined conditions round out the study. Every condition uses the same pair IDs.",
        "", "## Holdout results",
        "", "| Condition | Precision | Recall | Detection F1 | Matched classification accuracy | Class-aware F1 | mAP@0.50 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for label, row in (("Week 1 baseline", baseline), ("Full pipeline, clean", clean),
                       ("Moderate combined", moderate), ("Severe combined", severe)):
        values = [row[key] for key in ("precision", "recall", "f1", "accuracy", "class_aware_f1", "map50")]
        rendered = [f"{v:.3f}" for v in values]
        if row["factor"] == "baseline":
            rendered[3:] = ["—"] * 3
        lines.append(f"| {label} | " + " | ".join(rendered) + " |")
    lines.extend(["", "## Proposal targets", ""])
    for label, value, target in (
        ("Baseline precision", baseline["precision"], 0.50), ("Baseline recall", baseline["recall"], 0.70),
        ("Clean detection F1", clean["f1"], 0.85), ("Clean matched classification accuracy", clean["accuracy"], 0.85),
        ("Moderate-condition F1 retention", moderate["retention"], 0.80),
    ):
        lines.append(f"- {label} was **{value:.1%}** against a target of {target:.0%} ({'met' if value >= target else 'missed'}).")
    lines.extend(["", "## Robustness and failure analysis", ""])
    descriptions = {
        "gaussian": ("Gaussian noise", " gray levels of standard deviation"),
        "salt_pepper": ("Salt-and-pepper noise", "% of pixels"),
        "blur": ("Gaussian blur", " px of standard deviation"),
        "integer_shift": ("Whole-pixel shift", " px"),
        "fractional_shift": ("Fractional shift", " px"),
        "rotation": ("Rotation", "°"),
        "fractional_shift_blurred_reference": ("Fractional shift with a blurred reference", " px"),
    }
    for row in boundaries:
        level = row["breakdown_level"]
        label, suffix = descriptions[row["factor"]]
        message = (
            f"first fell below 80% at {level:g}{suffix}." if level is not None
            else f"stayed at or above 80% through {row['max_level']:g}{suffix}."
        )
        lines.append(f"- {label} {message}")
    clean_by_class = {r["class"]: r["recall"] for r in class_rows if r["factor"] == "clean"}
    severe_by_class = {
        r["class"]: r["recall"] for r in class_rows if r["factor"] == "combined" and r["level"] == 2
    }
    if severe_by_class:
        worst = max(severe_by_class, key=lambda kind: clean_by_class[kind] - severe_by_class[kind])
        change = clean_by_class[worst] - severe_by_class[worst]
        if change > 0:
            lines.extend([
                "", f"{worst.capitalize()} had the largest drop in class-aware recall under severe combined stress. "
                f"It went from {clean_by_class[worst]:.1%} to {severe_by_class[worst]:.1%}.",
            ])
    lines.extend(["", "### Ablations", "",
                  "Ablation deltas are measured on the same moderate inputs and relative to the full pipeline.", "",
                  "| Variation | F1 | Full pipeline F1 advantage |", "|---|---:|---:|"])
    for row in rows:
        if row["factor"].startswith("ablation_"):
            label = row["factor"].removeprefix("ablation_").replace("_", " ")
            lines.append(f"| {label} | {row['f1']:.3f} | {moderate['f1'] - row['f1']:+.3f} |")
    lines.extend([
        "", "### Interpretation", "",
        "The breakdown level is the first measured F1 retention below 0.80. Bootstrap bands resample the same "
        "test pair indices for the clean and degraded scores. For both template conditions, retention is relative "
        "to the fully clean image pair. Matching uses an IoU of at least 0.50.",
        "", "DeepPCB uses binarized images and contains artificially introduced defects. All robustness results "
        "here measure the specified synthetic perturbations. The valid-image mask suppresses artificial warp borders. "
        "Every ground-truth box remains eligible, including boxes at the image edges.",
        "", "DeepPCB's published 98.6% mAP uses its own class-aware IoU > 0.33 protocol. "
        "Our mAP@0.50 follows the evaluation defined in the proposal.",
        "", "## Reproducibility", "",
        f"- Seed {metadata['seed']}. Median single-worker detector latency {metadata['single_worker_ms']:.1f} ms per clean pair.",
        "- [Run settings](run.json), [all metrics](conditions.csv), [class metrics](per_class.csv), "
        "[registration outcomes](registration.csv), [robustness curves](robustness.png), "
        "[per-class recall curves](class_recall.png), [confusion matrix](confusion.png), "
        "and [baseline failure review](baseline_failures/review.md).",
        "", "## References", "",
        "- [DeepPCB data and benchmark, Tang et al.](https://github.com/tangsanli5201/DeepPCB)",
        "- [DeepPCB paper, Tang et al.](https://arxiv.org/abs/1902.06197)",
        "- [Enhanced Correlation Coefficient registration, Evangelidis and Psarakis](https://doi.org/10.1109/TPAMI.2008.113)",
        "- [Otsu thresholding](https://doi.org/10.1109/TSMC.1979.4310076)",
    ])
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
