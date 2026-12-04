"""Optional two-channel CNN on the classical detector's candidate boxes."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import csv
import json
from time import perf_counter

import cv2
import joblib
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .data import CLASS_NAMES, load_split, read_pair
from .degrade import CLEAN, apply, grid
from .metrics import f1, intervals, iou_matrix, match, measure, summarize
from .report import table
from .study import partition, write_json
from .vision import Settings, detect


def network():
    return nn.Sequential(
        nn.Conv2d(2, 16, kernel_size=3, padding=1), nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(16, 24, kernel_size=3, padding=1), nn.BatchNorm2d(24), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(24, 32, kernel_size=3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d((3, 3)),
        nn.Flatten(), nn.Linear(288, 7),
    )


def collect(pair, settings, condition, seed):
    return collect_images(*read_pair(pair), settings, condition, seed, pair.key)


def collect_images(template, image, truth, settings, condition, seed, key):
    template, image, mask = apply(template, image, condition, seed, key)
    boxes, aligned, _ = detect(template, image, settings, valid=mask, classify_boxes=False)
    crops = np.empty((len(boxes), 2, 24, 24), dtype=np.uint8)
    for index, box in enumerate(boxes):
        x1, y1, x2, y2 = box.box
        for channel, source in enumerate((template, aligned)):
            crops[index, channel] = cv2.resize(source[y1:y2, x1:x2], (24, 24), interpolation=cv2.INTER_AREA)
    return boxes, crops, truth


def training_data(pool, pairs, settings, seed):
    x, y = [], []
    for candidates, crops, truth in pool.map(lambda pair: collect(pair, settings, CLEAN, seed), pairs):
        boxes = np.asarray([b.box for b in candidates], dtype=int).reshape(-1, 4)
        overlaps = iou_matrix(boxes, truth[:, :4])
        associated = dict(match(overlaps))
        negatives = 0
        for i, crop in enumerate(crops):
            if i in associated:
                x.append(crop)
                y.append(truth[associated[i], 4])
            elif negatives < 12 and (not len(truth) or overlaps[i].max() < 0.25):
                x.append(crop)
                y.append(0)
                negatives += 1
    if not x or len(set(y)) < 2:
        raise ValueError("The candidate training set lacks enough labeled examples for CNN training.")
    return np.stack(x), np.asarray(y)


@torch.inference_mode()
def probabilities(model, crops):
    if not len(crops):
        return np.empty((0, 7))
    inputs = torch.from_numpy(crops)
    return torch.cat([model(batch.float() / 255).softmax(dim=1) for batch in inputs.split(256)]).numpy()


def predict_boxes(boxes, probs, rejection):
    accepted = []
    for candidate, vector in zip(boxes, probs):
        confidence = float(1 - vector[0])
        if confidence >= rejection:
            kind = int(np.argmax(vector[1:])) + 1
            accepted.append(replace(candidate, kind=kind, score=candidate.score * confidence))
    accepted.sort(key=lambda candidate: -candidate.score)
    return accepted


def score_prepared(prepared, model, rejection):
    boxes, crops, truth = prepared
    accepted = predict_boxes(boxes, probabilities(model, crops), rejection)
    return measure(accepted, truth)


def compare(data, classical, output, *, workers=4, epochs=8):
    if workers < 1 or epochs < 1:
        raise ValueError("Workers and epochs must be positive.")
    metadata = json.loads((classical / "run.json").read_text(encoding="utf-8"))
    if metadata["evaluation_partition"] != "official test":
        raise ValueError("The CNN comparison requires settings from a classical study on the official test split.")
    seed = metadata["seed"]
    torch.manual_seed(seed)
    torch.set_num_threads(min(4, workers))
    cv2.setNumThreads(1)
    output.mkdir(parents=True, exist_ok=True)
    training, validation = partition(load_split(data, "trainval"), seed)
    test = load_split(data, "test")
    settings = Settings(**metadata["settings"])
    net = network()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        x, y = training_data(pool, training, settings, seed)
        counts = np.bincount(y, minlength=7)
        weights = torch.tensor(1 / np.sqrt(np.maximum(counts, 1)), dtype=torch.float32)
        criterion = nn.CrossEntropyLoss(weight=weights)
        optimizer = torch.optim.AdamW(net.parameters(), lr=0.002)
        loader = DataLoader(TensorDataset(torch.from_numpy(x), torch.from_numpy(y)), batch_size=128, shuffle=True)
        for epoch in range(epochs):
            net.train()
            losses = []
            for batch, target in loader:
                optimizer.zero_grad()
                loss = criterion(net(batch.float() / 255), target)
                loss.backward()
                optimizer.step()
                losses.append(float(loss.detach()))
            print(f"CNN epoch {epoch+1}/{epochs}: loss={np.mean(losses):.3f}", flush=True)

        net.eval()
        validation_inputs = list(pool.map(lambda pair: collect(pair, settings, CLEAN, seed), validation))
        options = (0.0, 0.35, 0.5, 0.65, 0.8)
        scores = {}
        for level in options:
            stats, *_ = summarize([score_prepared(item, net, level) for item in validation_inputs])
            scores[level] = stats["class_aware_f1"]
        rejection = max(scores, key=scores.get)
        print(f"CNN selected defect confidence threshold {rejection}", flush=True)
        del validation_inputs
        samples = np.random.default_rng(seed + 1).integers(0, len(test), (metadata["bootstrap_replicates"], len(test)))
        rows = []
        class_rows = []
        for condition in grid():
            started = perf_counter()
            result = []
            for chunk in range(0, len(test), 32):
                prepared = list(pool.map(lambda pair: collect(pair, settings, condition, seed), test[chunk:chunk+32]))
                batch_probabilities = probabilities(net, np.concatenate([item[1] for item in prepared]))
                cursors = np.r_[0, np.cumsum([len(boxes) for boxes, _, _ in prepared])]
                for (boxes, _, truth), begin, end in zip(prepared, cursors[:-1], cursors[1:]):
                    result.append(measure(predict_boxes(boxes, batch_probabilities[begin:end], rejection), truth))
            stats, classes, _, counts_by_pair = summarize(result)
            if condition == CLEAN:
                clean_counts = counts_by_pair
            lo, hi, ret_lo, ret_hi = intervals(counts_by_pair, clean_counts, samples)
            clean_f1 = f1(clean_counts.sum(axis=0))
            rows.append(dict(
                factor=condition.factor, level=condition.level, **stats,
                f1_lo=lo, f1_hi=hi, retention=stats["f1"] / clean_f1 if clean_f1 else 0.0,
                retention_lo=ret_lo, retention_hi=ret_hi,
                seconds=perf_counter()-started,
            ))
            class_rows.extend(dict(factor=condition.factor, level=condition.level,
                                   **record, **{"class": CLASS_NAMES[record["kind"]-1]}) for record in classes)
            table(output / "comparison.csv", rows)
            print(f"CNN {condition.factor:34} {condition.level:6g} class-aware F1={stats['class_aware_f1']:.3f}", flush=True)

    timings = []
    classical_model = joblib.load(classical / "classifier.joblib") if metadata["classifier"] == "svm" else None
    for pair in test[:30]:
        images = read_pair(pair)
        started = perf_counter()
        detect(*images[:2], settings, model=classical_model)
        classical_ms = (perf_counter()-started)*1000
        started = perf_counter()
        boxes, crops, _ = collect_images(*images, settings, CLEAN, seed, pair.key)
        predict_boxes(boxes, probabilities(net, crops), rejection)
        timings.append((classical_ms, (perf_counter()-started)*1000))
    classical_ms, cnn_ms = np.median(timings, axis=0)
    torch.save(net.state_dict(), output / "cnn.pt")
    write_json(output / "cnn.json", dict(
        threshold=rejection, seed=seed, epochs=epochs, validation_class_aware_f1=scores,
        training_candidate_counts=dict(zip(("background", *CLASS_NAMES), map(int, counts))),
        classical_ms_per_pair=float(classical_ms), cnn_ms_per_pair=float(cnn_ms),
    ))
    table(output / "per_class.csv", class_rows)
    with (classical / "conditions.csv").open(encoding="utf-8", newline="") as source:
        classical_rows = {(row["factor"], float(row["level"])): row for row in csv.DictReader(source)}
    for row in rows:
        original = classical_rows.get((row["factor"], row["level"]))
        if original is None:
            raise ValueError("The classical study is still missing conditions. CNN metrics are in comparison.csv.")
        for metric in ("f1", "accuracy", "class_aware_f1", "map50"):
            row[f"classical_{metric}"] = original[metric]
    table(output / "comparison.csv", rows)
    clean = rows[0]
    text = f"""# Optional learned comparison

The CNN reclassifies the same classical candidate boxes using a two-channel template and registered test crop. It trained on clean pairs in the training partition, and selected its defect acceptance threshold on the validation subset. It used the same 500 test pairs and perturbation seeds as the classical study.

| Clean-test measure | Classical pipeline | Pipeline plus CNN |
|---|---:|---:|
| Detection F1 | {float(clean['classical_f1']):.3f} | {clean['f1']:.3f} |
| Matched classification accuracy | {float(clean['classical_accuracy']):.3f} | {clean['accuracy']:.3f} |
| Class-aware F1 | {float(clean['classical_class_aware_f1']):.3f} | {clean['class_aware_f1']:.3f} |
| mAP@0.50 | {float(clean['classical_map50']):.3f} | {clean['map50']:.3f} |

The CNN can reject false positives and change class labels. Both methods share the same candidate-generation stage, which sets the ceiling on recall. See [the condition-by-condition comparison](comparison.csv) and [per-class metrics](per_class.csv).

Median clean-pair inference was {classical_ms:.1f} ms for the classical pipeline and {cnn_ms:.1f} ms with the CNN on this machine. Both timings exclude file I/O and metric calculation.
"""
    (output / "report.md").write_text(text, encoding="utf-8")
