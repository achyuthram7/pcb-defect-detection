"""Registration, difference-based localization and signed topology classification."""

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class Settings:
    registration: str = "ecc"
    denoise: str = "median"
    threshold: str = "otsu"
    threshold_floor: int = 24
    opening: int = 1
    min_area: int = 4
    padding: int = 5
    max_span: int = 144
    difference: str = "absolute"
    copper_white: bool = False


BASELINE = Settings(registration="none", denoise="none", threshold_floor=0, opening=2)


@dataclass(frozen=True)
class Candidate:
    box: tuple
    score: float
    kind: int
    features: tuple
    area: int


def align(template, test, method):
    """Return a test-to-template affine and the outcome of registration."""
    transform = np.eye(2, 3, dtype=np.float32)
    if method == "none":
        return transform, "disabled"

    # During estimation, high contrast binary edges and severe noise otherwise dominate.
    reference = cv2.GaussianBlur(template, (5, 5), 0.9).astype(np.float32) / 255
    moving = cv2.GaussianBlur(test, (5, 5), 0.9).astype(np.float32) / 255
    (dx, dy), response = cv2.phaseCorrelate(reference, moving)
    if np.isfinite([dx, dy, response]).all() and response >= 0.04 and max(abs(dx), abs(dy)) <= 40:
        transform[:, 2] = (dx, dy)
        status = "phase"
    else:
        status = "phase_low_response"

    if method == "ecc":
        coarse_size = (max(1, int(template.shape[1] * 0.5)), max(1, int(template.shape[0] * 0.5)))
        ref_small = cv2.resize(reference, coarse_size, interpolation=cv2.INTER_AREA)
        mov_small = cv2.resize(moving, coarse_size, interpolation=cv2.INTER_AREA)
        coarse = transform.copy()
        scale = np.array([coarse_size[0] / template.shape[1], coarse_size[1] / template.shape[0]])
        coarse[:, 2] *= scale
        try:
            criteria = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 18, 1e-5)
            correlation, refined = cv2.findTransformECC(
                ref_small, mov_small, coarse, cv2.MOTION_EUCLIDEAN, criteria, None, 3
            )
            refined[:, 2] /= scale
            angle = abs(np.degrees(np.arctan2(refined[1, 0], refined[0, 0])))
            if np.isfinite(refined).all() and correlation > 0.15 and angle < 5:
                if np.max(np.abs(refined[:, 2])) <= 55:
                    transform, status = refined, "ecc"
            if status != "ecc":
                status = f"{status}_ecc_rejected"
        except cv2.error:
            status = f"{status}_ecc_failed"

    forward = cv2.invertAffineTransform(transform)
    return forward, status


def filter_gray(image, name):
    if name == "median":
        return cv2.medianBlur(image, 3)
    if name == "gaussian":
        return cv2.GaussianBlur(image, (3, 3), 0.8)
    return image


def topology(binary):
    pieces = cv2.connectedComponents(binary, connectivity=8)[0] - 1
    _, background = cv2.connectedComponents(1 - binary, connectivity=4)
    border = np.unique(np.concatenate((background[0], background[-1], background[:, 0], background[:, -1])))
    holes = max(0, int(background.max()) - np.count_nonzero(border))
    return pieces, holes


def classify(template, aligned, component_mask, box, core, copper_white):
    x1, y1, x2, y2 = box
    x, y, width, height, area = core
    pad = 8
    left, top = max(x1 - pad, 0), max(y1 - pad, 0)
    right, bottom = min(x2 + pad, template.shape[1]), min(y2 + pad, template.shape[0])
    t = ((template[top:bottom, left:right] >= 128) == copper_white).astype(np.uint8)
    i = ((aligned[top:bottom, left:right] >= 128) == copper_white).astype(np.uint8)
    signed_region = i[y-top:y-top+height, x-left:x-left+width].astype(np.int8)
    signed_region -= t[y-top:y-top+height, x-left:x-left+width].astype(np.int8)
    signed = signed_region[component_mask]
    signed_fill = float(signed.sum() / area)
    if not np.any(signed):
        signed_fill = float(np.mean(
            aligned[y:y+height, x:x+width][component_mask].astype(float)
            - template[y:y+height, x:x+width][component_mask]
        ) / 255)
        if not copper_white:
            signed_fill = -signed_fill
    n_t, holes_t = topology(t)
    # Edit only the candidate's pixels to isolate it from neighboring defects.
    changed = t.copy()
    roi = changed[y-top:y-top+height, x-left:x-left+width]
    roi[component_mask] = i[y-top:y-top+height, x-left:x-left+width][component_mask]
    n_i, holes_i = topology(changed)
    pieces, holes = n_i - n_t, holes_i - holes_t
    if signed_fill < 0:
        kind = 1 if pieces > 0 else 6 if holes > 0 else 3
    else:
        kind = 2 if pieces < 0 else 5 if pieces > 0 else 4
    extent = area / (width * height)
    contours, _ = cv2.findContours(component_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hull = cv2.convexHull(np.concatenate(contours))
    hull_mask = np.zeros(component_mask.shape, dtype=np.uint8)
    cv2.fillConvexPoly(hull_mask, hull, 1)
    solidity = area / max(1, int(hull_mask.sum()))
    features = (np.log1p(area), np.log(width / height), extent, solidity, signed_fill, pieces, holes)
    return kind, features


def detect(template, test, settings=Settings(), *, model=None, valid=None, classify_boxes=True):
    height, width = template.shape
    warp, registration = align(template, test, settings.registration)
    if settings.registration == "none":
        aligned = test
    else:
        aligned = cv2.warpAffine(test, warp, (width, height), flags=cv2.INTER_LINEAR)
    ref = filter_gray(template, settings.denoise)
    aligned = filter_gray(aligned, settings.denoise)
    if valid is None:
        valid = np.full_like(test, 255)
    if settings.registration != "none":
        valid = cv2.warpAffine(valid, warp, (width, height), flags=cv2.INTER_LINEAR)
    # Exclude interpolation and filter spillover at the border of the valid support.
    valid = cv2.erode(np.uint8(valid == 255), np.ones((5, 5), np.uint8))
    if settings.difference == "xor":
        difference = 255 * np.uint8((ref >= 128) != (aligned >= 128))
    elif settings.difference == "tolerant":
        neighborhood = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
        extra = cv2.subtract(aligned, cv2.dilate(ref, neighborhood))
        missing = cv2.subtract(ref, cv2.dilate(aligned, neighborhood))
        difference = cv2.max(extra, missing)
    else:
        difference = cv2.absdiff(ref, aligned)
    difference[valid == 0] = 0
    threshold = settings.threshold_floor
    if settings.threshold == "otsu" and np.any(valid):
        automatic, _ = cv2.threshold(difference[valid != 0], 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        threshold = max(threshold, automatic)
    mask = np.uint8((difference > threshold) & (valid != 0))
    if settings.opening > 1:
        kernel = np.ones((settings.opening, settings.opening), dtype=np.uint8)
        opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        if settings.opening % 2 == 0:
            # An even kernel shifts the default OpenCV opening by one pixel.
            opened[:-1, :-1] = opened[1:, 1:]
            opened[-1] = 0
            opened[:, -1] = 0
        mask = cv2.bitwise_and(mask, opened)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    candidates = []
    for label, (x, y, w, h, area) in enumerate(stats[1:], start=1):
        if area < settings.min_area or max(w, h) > settings.max_span:
            continue
        region = labels[y:y+h, x:x+w] == label
        p = settings.padding
        box = (max(0, x-p), max(0, y-p), min(width, x+w+p), min(height, y+h+p))
        score = float(difference[y:y+h, x:x+w][region].mean() * area)
        kind, features = 0, ()
        if classify_boxes:
            kind, features = classify(ref, aligned, region, box, (x, y, w, h, area), settings.copper_white)
        candidates.append(Candidate(box, score, kind, features, int(area)))
    candidates.sort(key=lambda candidate: -candidate.score)
    if model is not None and candidates:
        from dataclasses import replace

        types = model.predict([candidate.features for candidate in candidates])
        candidates = [replace(candidate, kind=int(kind)) for candidate, kind in zip(candidates, types)]
    return candidates, aligned, registration
