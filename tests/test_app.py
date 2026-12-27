"""Run from the DigitLab folder with python -m unittest discover -s tests -v."""
import base64
import io
import json
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

import app


def decoded(url):
    data = base64.b64decode(url.split(",", 1)[1])
    return np.array(Image.open(io.BytesIO(data)))


class CanvasTests(unittest.TestCase):
    def test_empty_composites_skip_inference(self):
        transparent = np.zeros((100, 120, 4), np.uint8)
        white = np.full((95, 96, 3), 255, np.uint8)
        with patch.object(app, "model", side_effect=AssertionError("Unexpected inference")):
            for canvas in (None, {}, {"composite": None}, {"composite": transparent},
                           {"composite": white}, {"composite": app.png(transparent)}):
                self.assertIn("draw a digit", app.guess(canvas)["message"])

    def test_alpha_and_single_normalization(self):
        rgba = np.zeros((120, 100, 4), np.uint8)
        rgba[10:90, 30:50, 3] = 128
        pixels = app.preprocess_canvas({"composite": app.png(rgba)})
        x = app.to_tensor(pixels)
        self.assertEqual(x.shape, (1, 28, 28, 1))
        self.assertEqual(x.dtype, np.float32)
        self.assertAlmostEqual(float(x.max()), 128 / 255)
        self.assertEqual(float(x.min()), 0)
        rows, cols = np.nonzero(pixels)
        self.assertEqual((np.ptp(rows) + 1, np.ptp(cols) + 1), (20, 5))

    def test_position_color_and_intensity_center(self):
        rgba = np.zeros((160, 180, 4), np.uint8)
        rgba[5:105, 6:22, 3] = 255
        rgba[5:25, 6:54, 3] = 255
        rgb = np.repeat((255 - rgba[:, :, 3, None]), 3, axis=-1)
        a = app.preprocess_canvas({"composite": rgba})
        b = app.preprocess_canvas({"composite": Image.fromarray(np.roll(rgb, 90, axis=1))})
        np.testing.assert_array_equal(a, b)
        for axis in (0, 1):
            center = np.average(np.arange(28), weights=a.sum(axis=axis))
            self.assertLessEqual(abs(center - 13.5), 0.5)
        self.assertEqual(np.count_nonzero(a.sum(axis=1)), 20)

    def test_undo_snapshot_and_repeat(self):
        ink = np.full((160, 160), 255, np.uint8)
        ink[24:137, 65:82] = 0
        canvas = {"composite": app.png(ink)}
        result = app.guess(canvas)
        self.assertEqual(result["digit"], 1)
        self.assertIsNone(result["label"])
        np.testing.assert_array_equal(decoded(result["preview"]), app.preprocess_canvas(canvas))
        self.assertEqual(result, app.guess(canvas))


class SavedModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Independent reference load just for this test suite, never in the web app.
        cls.reference = app.tf.keras.models.load_model(app.MODEL_PATH, compile=False)

    def test_test_split_and_direct_probabilities(self):
        with np.load(app.ROOT / "data" / "mnist_test.npz") as held_out:
            self.assertEqual(held_out["x_test"].shape, (10000, 28, 28))
            for i in (0, 8, 33, 115, 247, 321, 659, 9999):
                with self.subTest(index=i):
                    raw = held_out["x_test"][i]
                    direct = raw[None, :, :, None].astype("float32") / 255.0
                    expected = self.reference(direct, training=False).numpy()[0]
                    with patch.object(app, "preprocess_canvas", side_effect=AssertionError):
                        result = app.guess({"index": i})
                    np.testing.assert_array_equal(result["scores"], expected)
                    self.assertAlmostEqual(sum(result["scores"]), 1, places=6)
                    self.assertEqual(result["digit"], expected.argmax())
                    self.assertEqual(result["confidence"], float(expected.max()) * 100)
                    self.assertEqual(result["label"], held_out["y_test"][i])
                    np.testing.assert_array_equal(decoded(result["preview"]), raw)
                    for layer, side in (("conv1", 26), ("conv2", 11)):
                        maps = result["maps"][layer]
                        self.assertEqual(len(maps), 4)
                        self.assertTrue(all(decoded(m["image"]).shape == (side, side) for m in maps))

    def test_sample_display_and_hidden_label(self):
        first = app.random_test_digit()
        another = app.random_test_digit(first["index"])
        self.assertNotEqual(first["index"], another["index"])
        self.assertEqual(set(first), {"index", "display"})
        np.testing.assert_array_equal(255 - decoded(first["display"]), app.test_images[first["index"]])
        with self.assertRaises(ValueError):
            app.guess({"index": -1})

    def test_performance_artifacts_agree(self):
        folder = app.ROOT / "evaluation"
        counts = np.loadtxt(folder / "confusion_matrix.csv", delimiter=",", dtype=int)
        metrics = json.loads((folder / "metrics.json").read_text())
        self.assertEqual(counts.trace(), metrics["test_correct"])
        self.assertEqual(counts.sum(), len(app.test_labels))
        np.testing.assert_array_equal(counts.sum(axis=1), np.bincount(app.test_labels))
        self.assertIn(f"{metrics['test_accuracy']:.2%}", app.render_performance(folder))


if __name__ == "__main__":
    unittest.main()
