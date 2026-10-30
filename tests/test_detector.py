import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from detector import ObjectDetector  # noqa: E402


class DetectorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.detector = ObjectDetector(models_dir=PROJECT_ROOT / "models")
        cls.face_image = cv2.imread(str(PROJECT_ROOT / "exemples" / "exemple_visage.jpg"))
        cls.people_image = cv2.imread(
            str(PROJECT_ROOT / "exemples" / "exemple_personnes.png")
        )
        if cls.face_image is None or cls.people_image is None:
            raise unittest.SkipTest("Images d'exemple absentes.")

    def test_classic_models_are_loaded(self):
        info = self.detector.get_model_info()
        self.assertIsNotNone(self.detector.face_cascade)
        self.assertIsNotNone(self.detector.eye_cascade)
        self.assertIsNotNone(self.detector.hog_people)
        self.assertGreaterEqual(info["total_models"], 3)

    def test_classic_detects_face_and_eyes(self):
        annotated, detections, elapsed_ms = self.detector.detect(
            self.face_image, mode="classique"
        )
        self.assertGreaterEqual(len(detections), 1)
        labels = [det["type"] for det in detections]
        self.assertIn("Visage", labels)
        self.assertIn("Œil", labels)
        self.assertGreaterEqual(elapsed_ms, 0.0)
        self.assertEqual(annotated.shape, self.face_image.shape)
        self.assertIsNot(annotated, self.face_image)

    def test_classic_scores_are_not_fake_probabilities(self):
        _, detections, _ = self.detector.detect(self.face_image, mode="classique")
        for det in detections:
            if det["type"] in {"Visage", "Œil"}:
                self.assertIsNone(det["score"])
                self.assertEqual(det["score_text"], "Score non disponible")
            if det["type"] == "Personne":
                self.assertEqual(det["score_kind"], "svm_score")
                self.assertTrue(det["score_text"].startswith("Score SVM"))

    @unittest.skipUnless(
        (PROJECT_ROOT / "models" / "dnn" / "frozen_inference_graph.pb").exists(),
        "Modèle SSD non installé.",
    )
    def test_dnn_detects_two_people_and_filters_threshold(self):
        _, detections, _ = self.detector.detect(self.people_image, mode="dnn")
        self.assertGreaterEqual(len(detections), 2)
        self.assertTrue(all(det["score_kind"] == "probability" for det in detections))

        _, filtered, _ = self.detector.detect(
            self.people_image, mode="dnn", score_threshold=0.99
        )
        self.assertEqual(filtered, [])

    @unittest.skipUnless(
        (PROJECT_ROOT / "models" / "dnn" / "frozen_inference_graph.pb").exists(),
        "Modèle SSD non installé.",
    )
    def test_auto_uses_dnn_when_available(self):
        _, _, _ = self.detector.detect(self.people_image, mode="auto")
        self.assertTrue(self.detector.last_mode in {"dnn", "classique"})
        if self.detector.dnn_available:
            self.assertEqual(self.detector.last_mode, "dnn")

    def test_missing_dnn_raises_explicit_error(self):
        with tempfile.TemporaryDirectory() as empty_models:
            detector = ObjectDetector(models_dir=empty_models)
            image = np.zeros((32, 32, 3), dtype=np.uint8)
            with self.assertRaises(RuntimeError):
                detector.detect(image, mode="dnn")

    def test_invalid_threshold_is_rejected(self):
        with self.assertRaises(ValueError):
            self.detector.detect(
                self.people_image, mode="dnn", score_threshold=1.5
            )

    def test_format_score_never_invents_percentage(self):
        self.assertEqual(
            self.detector.format_score(None, None), "Score non disponible"
        )
        self.assertEqual(
            self.detector.format_score(0.984, "probability"), "98.4 %"
        )
        self.assertEqual(
            self.detector.format_score(-0.25, "svm_score"), "Score SVM -0.25"
        )

    def test_nms_accepts_negative_svm_scores(self):
        boxes = [[0, 0, 10, 10], [1, 1, 10, 10], [50, 50, 10, 10]]
        scores = [-1.0, -2.0, -0.5]
        keep = self.detector._nms_indices(boxes, scores, iou_threshold=0.4)
        self.assertEqual(keep, [2, 0])


if __name__ == "__main__":
    unittest.main()
