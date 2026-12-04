"""Fit on the official training partition and evaluate a frozen experiment."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
import json
import time

import cv2
import joblib
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .data import CLASS_NAMES, load_split, read_pair
from .degrade import CLEAN, MODERATE, apply, grid
from .metrics import f1, intervals, iou_matrix, match, measure, summarize
from .report import breakdown, examples, plot_class_recall, plot_confusion, plot_robustness, run_report, table
from .vision import BASELINE, Settings, detect


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def partition(pairs, seed):
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(pairs))
    size = max(1, min(120, len(pairs) // 5))
    return [pairs[i] for i in order[size:]], [pairs[i] for i in order[:size]]


def evaluate(pool, pairs, settings, condition, seed, *, model=None, classify_boxes=True):
    def process(pair):
        template, test, truths = read_pair(pair)
        template, test, valid = apply(template, test, condition, seed, pair.key)
        boxes, _, status = detect(template, test, settings, model=model, valid=valid, classify_boxes=classify_boxes)
        return measure(boxes, truths), status

    results, status = zip(*pool.map(process, pairs))
    return results, Counter(status)


def detector_summary(results):
    return float(f1(np.asarray([row[0] for row in results]).sum(axis=0)))


def padded(candidate, amount, width, height):
    x1, y1, x2, y2 = candidate.box
    return replace(candidate, box=(max(0, x1-amount), max(0, y1-amount), min(width, x2+amount), min(height, y2+amount)))


def choose_geometry(pool, pairs, settings, condition, seed, grow=(6, 9, 12, 15), areas=(6, 14, 24, 40, 64, 96)):
    options = [(padding, area) for padding in grow for area in areas]

    def process(pair):
        template, test, truth = read_pair(pair)
        template, test, valid = apply(template, test, condition, seed, pair.key)
        boxes, _, _ = detect(template, test, replace(settings, padding=0, min_area=min(areas)),
                             valid=valid, classify_boxes=False)
        sizes = np.asarray([b.area for b in boxes])
        by_margin = {}
        for margin in grow:
            extended = [padded(b, margin, template.shape[1], template.shape[0]).box for b in boxes]
            by_margin[margin] = iou_matrix(np.asarray(extended).reshape(-1, 4), truth[:, :4])
        counts = []
        for margin, area in options:
            overlap = by_margin[margin][sizes >= area]
            true_positives = len(match(overlap))
            counts.append((true_positives, len(overlap)-true_positives, len(truth)-true_positives))
        return counts

    totals = np.asarray(list(pool.map(process, pairs))).sum(axis=0)
    return {option: float(score) for option, score in zip(options, f1(totals))}


def fit(pool, training, validation, folder, seed, smoke=False):
    selection = []
    tune = validation[:min(42, len(validation))]
    base_scores = choose_geometry(pool, tune, BASELINE, CLEAN, seed)
    padding, area = max(base_scores, key=base_scores.get)
    baseline = replace(BASELINE, padding=padding, min_area=area)
    print(f"Week 1 validation geometry: padding={padding}, area={area}, F1={base_scores[padding, area]:.3f}", flush=True)
    choices = [
        Settings(denoise="median", opening=1, threshold_floor=24, max_span=90),
        Settings(denoise="median", opening=2, threshold_floor=24, max_span=90),
        Settings(denoise="gaussian", opening=1, threshold_floor=48, max_span=90),
        Settings(denoise="gaussian", opening=2, threshold_floor=48, max_span=90),
        Settings(denoise="none", opening=2, threshold_floor=38, max_span=90),
        Settings(denoise="median", opening=2, threshold_floor=24, difference="xor", max_span=90),
        Settings(denoise="gaussian", opening=1, threshold_floor=80, threshold="fixed", max_span=90),
        Settings(denoise="median", opening=3, threshold_floor=38, max_span=90),
        Settings(denoise="median", opening=1, threshold_floor=48, difference="tolerant", max_span=90),
        Settings(denoise="gaussian", opening=1, threshold_floor=55, difference="tolerant", max_span=90),
        Settings(denoise="none", opening=1, threshold_floor=45, difference="tolerant", max_span=90),
    ]
    best = -1
    for candidate in choices:
        by_clean = choose_geometry(pool, tune, candidate, CLEAN, seed)
        by_moderate = choose_geometry(pool, tune, candidate, MODERATE, seed)
        for margin, minimum in by_clean:
            score = 0.75 * by_clean[margin, minimum] + 0.25 * by_moderate[margin, minimum]
            configured = replace(candidate, padding=margin, min_area=minimum)
            selection.append(dict(**asdict(configured), clean_f1=by_clean[margin, minimum],
                                  moderate_f1=by_moderate[margin, minimum], score=score))
            if score > best:
                settings, best = configured, score
        print(f"Validation detector: {candidate.denoise}/{candidate.opening}/{candidate.difference} "
              f"best clean {max(by_clean.values()):.3f}, moderate {max(by_moderate.values()):.3f}", flush=True)
    table(folder / "validation_tuning.csv", selection)
    rules, _ = evaluate(pool, validation, settings, CLEAN, seed)
    rules_result, *_ = summarize(rules)
    model = None
    classifier_scores = {"rules": rules_result["accuracy"]}
    if rules_result["accuracy"] < 0.85:
        def features(pair):
            template, test, truth = read_pair(pair)
            boxes, _, _ = detect(template, test, settings)
            associations = measure(boxes, truth)[-1]
            return [(boxes[p].features, truth[g, 4]) for p, g in associations]

        train_set = training[:40] if smoke else training
        records = [record for result in pool.map(features, train_set) for record in result]
        if records and len({label for _, label in records}) > 1:
            x, y = zip(*records)
            svm = make_pipeline(StandardScaler(), SVC(C=8, kernel="rbf", class_weight="balanced", cache_size=256))
            svm.fit(x, y)
            predictions, _ = evaluate(pool, validation, settings, CLEAN, seed, model=svm)
            svm_result, *_ = summarize(predictions)
            classifier_scores["svm"] = svm_result["accuracy"]
            if svm_result["accuracy"] > rules_result["accuracy"]:
                model = svm
                joblib.dump(svm, folder / "classifier.joblib")
    print(f"Validation matched-classification accuracy: {classifier_scores}", flush=True)
    return baseline, settings, model, classifier_scores


def ablations(settings):
    options = {
        "ablation_no_registration": replace(settings, registration="none"),
        "ablation_phase_only": replace(settings, registration="phase"),
        "ablation_no_denoising": replace(settings, denoise="none"),
        "ablation_no_thresholding": replace(settings, threshold="fixed", threshold_floor=0, difference="absolute"),
        "ablation_fixed_threshold": replace(settings, threshold="fixed" if settings.threshold == "otsu" else "otsu"),
        "ablation_no_opening": replace(settings, opening=1),
    }
    if settings.threshold == "fixed":
        options["ablation_otsu_threshold"] = options.pop("ablation_fixed_threshold")
    return [(replace(MODERATE, factor=name), active) for name, active in options.items() if active != settings]


def run(data, output, *, seed=5639, workers=4, bootstrap=1000, smoke=False):
    if workers < 1 or bootstrap < 1:
        raise ValueError("Workers and bootstrap replicates must be positive.")
    cv2.setNumThreads(1)
    train = load_split(data, "trainval")
    test = load_split(data, "test")
    if len(train) != 1000 or len(test) != 500 or {p.key for p in train} & {p.key for p in test}:
        raise ValueError("Expected the official disjoint DeepPCB split with 1000 training and 500 test pairs.")
    training, validation = partition(train, seed)
    if smoke:
        validation = validation[:10]
        test = validation
    output.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        baseline, settings, model, classifier_scores = fit(pool, training, validation, output, seed, smoke)
        classifier = "svm" if model is not None else "rules"
        conditions = grid()
        if smoke:
            factors = {"clean", "gaussian", "salt_pepper", "fractional_shift", "fractional_shift_blurred_reference", "combined"}
            conditions = [c for c in conditions if c.factor in factors and (c.level <= 2 or c.level in (40, 120))]
        plan = [(c, settings) for c in conditions] + ablations(settings)
        selected = {
            "seed": seed, "test_pairs": len(test), "validation_pairs": len(validation), "training_pairs_available": len(training),
            "classifier": classifier, "validation_classifier_accuracy": classifier_scores, "settings": asdict(settings),
            "baseline": asdict(baseline), "bootstrap_replicates": bootstrap, "opencv_version": cv2.__version__,
            "numpy_version": np.__version__, "conditions": [dict(condition=asdict(c), settings=asdict(s)) for c, s in plan],
            "evaluation_partition": "validation preview" if smoke else "official test", "workers": workers,
        }
        write_json(output / "run.json", selected)

        previews, _ = evaluate(pool, validation, baseline, CLEAN, seed, classify_boxes=False)
        examples(output, validation, previews, baseline, "baseline_failures")
        rows = []
        classes = []
        registration = []
        validation_stats, _, _, _ = summarize(previews)
        write_json(output / "week1_validation.json", validation_stats)
        baseline_results, _ = evaluate(pool, test, baseline, CLEAN, seed, classify_boxes=False)
        baseline_stats, class_stats, _, baseline_counts = summarize(baseline_results)
        exp_rng = np.random.default_rng(seed + 1)
        boot = exp_rng.integers(0, len(test), (bootstrap, len(test)))
        baseline_lo, baseline_hi, _, _ = intervals(baseline_counts, baseline_counts, boot)
        rows.append(dict(factor="baseline", level=0, **baseline_stats, f1_lo=baseline_lo, f1_hi=baseline_hi))
        classes.extend(dict(factor="baseline", level=0, **record, **{"class": CLASS_NAMES[record["kind"] - 1]})
                       for record in class_stats)
        print(f"Baseline on {len(test)} pairs: F1={baseline_stats['f1']:.3f}", flush=True)
        for condition, active in plan:
            results, outcomes = evaluate(pool, test, active, condition, seed, model=model)
            stats, class_stats, confusion, counts = summarize(results)
            if condition == CLEAN:
                clean_stats, clean_counts, clean_confusion = stats, counts, confusion
            f1_lo, f1_hi, retention_lo, retention_hi = intervals(counts, clean_counts, boot)
            base = clean_stats["f1"]
            retention = stats["f1"] / base if base else 0.0
            row = dict(
                factor=condition.factor, level=condition.level, **stats, retention=retention,
                f1_lo=f1_lo, f1_hi=f1_hi, retention_lo=retention_lo, retention_hi=retention_hi,
            )
            rows.append(row)
            classes.extend(dict(factor=condition.factor, level=condition.level, **record,
                                **{"class": CLASS_NAMES[record["kind"] - 1]}) for record in class_stats)
            registration.extend(dict(factor=condition.factor, level=condition.level, outcome=k, pairs=v)
                                for k, v in sorted(outcomes.items()))
            table(output / "conditions.csv", rows)
            print(f"{condition.factor:34} {condition.level:6g} F1={stats['f1']:.3f} retention={retention:.3f}", flush=True)
    timings = []
    for pair in test[:30]:
        template, image, _ = read_pair(pair)
        started = time.perf_counter()
        detect(template, image, settings, model=model)
        timings.append((time.perf_counter() - started) * 1000)
    selected["single_worker_ms"] = float(np.median(timings))
    write_json(output / "run.json", selected)
    table(output / "per_class.csv", classes)
    table(output / "registration.csv", registration)
    boundaries = breakdown(rows)
    table(output / "breakdown.csv", boundaries)
    table(output / "confusion.csv", [
        {"true/predicted": name, **dict(zip(CLASS_NAMES, map(int, counts)))}
        for name, counts in zip(CLASS_NAMES, clean_confusion)
    ])
    plot_robustness(output / "robustness.png", rows)
    plot_class_recall(output / "class_recall.png", classes)
    plot_confusion(output / "confusion.png", clean_confusion)
    run_report(output / "report.md", rows, boundaries, selected, classes)
    return selected
