"""Seeded synthetic degradations, applied before registration."""

from dataclasses import dataclass, replace
import hashlib

import cv2
import numpy as np


@dataclass(frozen=True)
class Condition:
    factor: str = "clean"
    level: float = 0
    gaussian: float = 0
    impulse: float = 0
    blur: float = 0
    shift: float = 0
    fractional: bool = False
    rotation: float = 0
    template_blur: float = 0


CLEAN = Condition()
MODERATE = Condition("combined", 1, gaussian=20, shift=2)
SEVERE = Condition("combined", 2, gaussian=60, blur=1.5, shift=3.5, fractional=True, rotation=1)


def grid():
    gaussian = [Condition("gaussian", s, gaussian=s) for s in (10, 20, 30, 40, 60, 80, 120, 160)]
    impulse = [Condition("salt_pepper", s, impulse=s / 100) for s in (1, 3, 5, 10, 20, 30)]
    blur = [Condition("blur", s, blur=s) for s in (0.5, 1, 1.5, 2)]
    integer = [Condition("integer_shift", s, shift=s) for s in (1, 2, 4, 8)]
    fractional = [
        Condition("fractional_shift", s, shift=s, fractional=True) for s in (0, 0.25, 0.5, 1.5, 3.5, 7.5)
    ]
    degraded_template = [
        replace(condition, factor="fractional_shift_blurred_reference", template_blur=0.6)
        for condition in fractional
    ]
    rotation = [Condition("rotation", a, rotation=a) for a in (0.25, 0.5, 1, 2)]
    return [
        CLEAN, *gaussian, *impulse, *blur, *integer, *fractional[1:],
        *degraded_template, *rotation, MODERATE, SEVERE,
    ]


def random_stream(seed, key, operation):
    entropy = hashlib.blake2b(f"{seed}/{key}/{operation}".encode(), digest_size=8).digest()
    return np.random.default_rng(int.from_bytes(entropy, "little"))


def apply(template, test, condition, seed, key):
    """Perturb copies of the pair and report valid test pixels before registration."""
    valid = np.full_like(test, 255)
    if condition.template_blur:
        template = cv2.GaussianBlur(template, (0, 0), condition.template_blur)
    if condition.shift or condition.rotation:
        rng = random_stream(seed, key, "alignment")
        axis, sign, rotation_sign = rng.integers(0, 2, size=3)
        move = condition.shift * (1 if sign else -1)
        height, width = test.shape
        angle = condition.rotation * (1 if rotation_sign else -1)
        matrix = cv2.getRotationMatrix2D(((width - 1) / 2, (height - 1) / 2), angle, 1)
        matrix[axis, 2] += move
        mode = cv2.INTER_LINEAR if condition.fractional or condition.rotation else cv2.INTER_NEAREST
        test = cv2.warpAffine(test, matrix, (width, height), flags=mode)
        valid = cv2.warpAffine(valid, matrix, (width, height), flags=mode)

    if condition.blur:
        test = cv2.GaussianBlur(test, (0, 0), condition.blur)
    if condition.gaussian:
        rng = random_stream(seed, key, "gaussian")
        noise = rng.standard_normal(test.shape, dtype=np.float32)
        test = np.rint(np.clip(test.astype(np.float32) + noise * condition.gaussian, 0, 255)).astype(np.uint8)
    if condition.impulse:
        rng = random_stream(seed, key, "salt_pepper")
        draw = rng.random(test.shape, dtype=np.float32)
        test = test.copy()
        test[draw < condition.impulse / 2] = 0
        test[draw > 1 - condition.impulse / 2] = 255
    return template, test, valid
