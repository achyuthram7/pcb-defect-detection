"""One-to-one box matching, per-class results, AP and paired bootstrap."""

import numpy as np


def iou_matrix(boxes, truths):
    if len(boxes) == 0 or len(truths) == 0:
        return np.zeros((len(boxes), len(truths)))
    low = np.maximum(boxes[:, None, :2], truths[None, :, :2])
    high = np.minimum(boxes[:, None, 2:], truths[None, :, 2:])
    intersection = np.maximum(0, high - low).prod(axis=2)
    sizes = (boxes[:, 2:] - boxes[:, :2]).prod(axis=1)
    gt_sizes = (truths[:, 2:] - truths[:, :2]).prod(axis=1)
    return intersection / (sizes[:, None] + gt_sizes - intersection)


def match(overlap, threshold=0.50):
    """Match score-ordered predictions to the best remaining eligible truth."""
    available = np.ones(overlap.shape[1], dtype=bool)
    matches = []
    if not len(available):
        return matches
    for pred in np.flatnonzero((overlap >= threshold).any(axis=1)):
        row = overlap[pred]
        best = int(np.argmax(np.where(available, row, -1)))
        if available[best] and row[best] >= threshold:
            matches.append((pred, best))
            available[best] = False
    return matches


def measure(candidates, truth, threshold=0.50):
    boxes = np.asarray([p.box for p in candidates], dtype=int).reshape(-1, 4)
    kinds = np.asarray([p.kind for p in candidates], dtype=int)
    overlaps = iou_matrix(boxes, truth[:, :4])
    matches = match(overlaps, threshold)
    decision = np.bincount(truth[:, 4], minlength=7)
    detected = np.zeros(7, dtype=int)
    confusion = np.zeros((7, 7), dtype=int)
    for pred, gt in matches:
        actual = truth[gt, 4]
        detected[actual] += 1
        confusion[actual, kinds[pred]] += 1
    class_matches = match(np.where(kinds[:, None] == truth[:, 4], overlaps, 0), threshold)
    correct = {p for p, _ in class_matches}
    ap_records = [(p.kind, p.score, index in correct) for index, p in enumerate(candidates) if p.kind > 0]
    counts = (len(matches), len(candidates) - len(matches), len(truth) - len(matches))
    return counts, confusion, decision, detected, ap_records, matches


def f1(counts):
    counts = np.asarray(counts)
    tp, fp, fn = np.moveaxis(counts, -1, 0)
    return np.divide(2 * tp, 2 * tp + fp + fn, out=np.zeros_like(tp, dtype=float), where=(2 * tp + fp + fn) > 0)


def ratio(numerator, denominator):
    return float(numerator / denominator) if denominator else 0.0


def average_precision(records, positive_count):
    if not positive_count or not records:
        return 0.0
    true_pos = np.cumsum([correct for _, correct in sorted(records, key=lambda pair: -pair[0])])
    recalls = np.r_[0, true_pos / positive_count, 1]
    precisions = np.r_[0, true_pos / np.arange(1, len(records) + 1), 0]
    envelope = np.maximum.accumulate(precisions[::-1])[::-1]
    return float(np.sum(np.diff(recalls) * envelope[1:]))


def summarize(rows):
    counts, confusion, truth, found, records, _ = zip(*rows)
    tp, fp, fn = np.sum(counts, axis=0)
    confusion = np.sum(confusion, axis=0)
    truth = np.sum(truth, axis=0)
    found = np.sum(found, axis=0)
    records_by_class = [[] for _ in range(7)]
    for image_records in records:
        for kind, score, correct in image_records:
            records_by_class[kind].append((score, correct))
    typed_tp = 0
    class_rows = []
    for kind in range(1, 7):
        records = records_by_class[kind]
        correct = sum(success for _, success in records)
        typed_tp += correct
        n_pred = len(records)
        matched_class_precision = ratio(confusion[kind, kind], confusion[:, kind].sum())
        matched_class_recall = ratio(confusion[kind, kind], confusion[kind].sum())
        class_rows.append(dict(
            kind=kind, support=int(truth[kind]), localization_recall=ratio(found[kind], truth[kind]),
            matched_precision=matched_class_precision, matched_recall=matched_class_recall,
            matched_f1=ratio(2 * matched_class_precision * matched_class_recall,
                             matched_class_precision + matched_class_recall),
            precision=ratio(correct, n_pred), recall=ratio(correct, truth[kind]),
            f1=ratio(2 * correct, n_pred + truth[kind]),
            ap=average_precision(records, truth[kind]),
        ))
    macro = [row for row in class_rows if row["support"]]
    stats = dict(
        tp=int(tp), fp=int(fp), fn=int(fn), precision=ratio(tp, tp+fp), recall=ratio(tp, tp+fn),
        f1=float(f1([tp, fp, fn])), accuracy=ratio(np.trace(confusion), confusion.sum()),
        matched_macro_f1=ratio(sum(row["matched_f1"] for row in macro), len(macro)),
        class_aware_f1=ratio(2 * typed_tp, 2*tp + fp + fn), map50=ratio(sum(row["ap"] for row in macro), len(macro)),
    )
    return stats, class_rows, confusion[1:, 1:], np.asarray(counts)


def intervals(counts, clean_counts, samples):
    current = f1(counts[samples].sum(axis=1))
    clean = f1(clean_counts[samples].sum(axis=1))
    retention = np.divide(current, clean, out=np.full_like(current, np.nan), where=clean > 0)
    valid_retention = retention[np.isfinite(retention)]
    retention_interval = np.percentile(valid_retention, (2.5, 97.5)) if valid_retention.size else (None, None)
    return (*np.percentile(current, (2.5, 97.5)), *retention_interval)
