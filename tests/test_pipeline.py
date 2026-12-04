import unittest

import cv2
import numpy as np

from pcb.degrade import Condition, apply
from pcb.metrics import intervals, match, measure, summarize
from pcb.vision import Candidate, Settings, align, detect


class PipelineTests(unittest.TestCase):
    def test_one_ground_truth_cannot_match_twice(self):
        self.assertEqual(match(np.array([[0.71], [0.95]])), [(0, 0)])

    def test_class_error_preserves_localization_but_costs_class_aware_f1(self):
        truth = np.array([[0, 0, 12, 12, 2]])
        boxes = [Candidate((0, 0, 12, 12), 1.0, 1, (), 144)]
        scores, *_ = summarize([measure(boxes, truth)])
        self.assertEqual(scores["f1"], 1.0)
        self.assertEqual(scores["class_aware_f1"], 0.0)
        self.assertEqual(scores["accuracy"], 0.0)

    def test_paired_bootstrap_retention_is_exact_for_identical_inputs(self):
        counts = np.array([[10, 1, 2], [3, 2, 0]])
        samples = np.array([[0, 1], [1, 1], [0, 0]])
        _, _, lo, hi = intervals(counts, counts, samples)
        self.assertEqual((lo, hi), (1.0, 1.0))

    def test_impulse_noise_and_reference_arms_share_perturbations(self):
        image = np.zeros((64, 64), dtype=np.uint8)
        image[12:40, 10:48] = 255
        a = Condition(shift=1.5, fractional=True, impulse=0.08)
        b = Condition(shift=1.5, fractional=True, impulse=0.08, template_blur=0.6)
        ref_a, test_a, mask_a = apply(image, image, a, 5639, "example")
        ref_b, test_b, mask_b = apply(image, image, b, 5639, "example")
        self.assertFalse(np.array_equal(ref_a, ref_b))
        np.testing.assert_equal(test_a, test_b)
        np.testing.assert_equal(mask_a, mask_b)
        self.assertTrue(np.any(mask_a < 255))

    def test_ecc_affine_maps_test_back_into_template_frame(self):
        rng = np.random.default_rng(5639)
        image = rng.integers(0, 256, (192, 192), dtype=np.uint8)
        image = cv2.GaussianBlur(image, (7, 7), 1.4)
        shift = np.float32([[1, 0, 2.5], [0, 1, -1.5]])
        test = cv2.warpAffine(image, shift, (192, 192), borderMode=cv2.BORDER_REFLECT)
        affine, status = align(image, test, "ecc")
        self.assertEqual(status, "ecc")
        np.testing.assert_allclose(affine[:, 2], [-2.5, 1.5], atol=0.35)

    def test_dark_copper_open_and_isolated_copper(self):
        template = np.full((96, 96), 255, dtype=np.uint8)
        template[17:23, 12:60] = 0
        image = template.copy()
        image[17:23, 29:36] = 255
        image[40:47, 54:62] = 0
        settings = Settings(registration="none", denoise="none", padding=1)
        candidates, _, _ = detect(template, image, settings)
        self.assertEqual(sorted(box.kind for box in candidates), [1, 5])
        white_settings = Settings(registration="none", denoise="none", padding=1, copper_white=True)
        inverted, _, _ = detect(255 - template, 255 - image, white_settings)
        self.assertEqual(sorted(box.kind for box in inverted), [1, 5])


if __name__ == "__main__":
    unittest.main()
