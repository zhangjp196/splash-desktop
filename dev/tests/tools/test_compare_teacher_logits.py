import tempfile
import unittest
from pathlib import Path

import numpy as np

from dev.benchmarks.compare_teacher_logits import compare


class CompareTeacherLogitsTests(unittest.TestCase):
    def test_rows_and_statistics(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            np.array([0, 1, 2, 0, 1], dtype="<u4").tofile(root / "tokens")
            reference = np.array([[0, 2, 1], [1, 2, 0], [0, 1, 3]], dtype="<f4")
            candidate = reference.copy()
            candidate[1] = [3, 0, 0]
            reference.tofile(root / "ref")
            candidate.tofile(root / "candidate")
            for name in ("ref", "candidate"):
                np.array([0, 1, 2, 0, 1], dtype="<u4").tofile(root / (name + ".tokens.u32"))
            result = compare(root / "tokens", 4, 2, root / "ref", root / "candidate")
            self.assertEqual(result["positions"], [1, 2, 3])
            self.assertAlmostEqual(result["top1_agreement"], 2 / 3)
            self.assertGreater(result["kl_mean"], 0)
            self.assertAlmostEqual(result["absolute_logit_difference_max"], 2)
            same = compare(root / "tokens", 4, 2, root / "ref", root / "ref")
            self.assertEqual(same["kl_max"], 0)
            self.assertEqual(same["nll_change_mean"], 0)

    def test_invalid_data_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            np.array([0, 1, 2, 0, 1], dtype="<u4").tofile(root / "tokens")
            np.zeros((3, 3), dtype="<f4").tofile(root / "ref")
            for name in ("ref", "bad"):
                np.array([0, 1, 2, 0, 1], dtype="<u4").tofile(root / (name + ".tokens.u32"))
            np.array([float("nan")] * 9, dtype="<f4").tofile(root / "bad")
            with self.assertRaisesRegex(ValueError, "finite"):
                compare(root / "tokens", 4, 2, root / "ref", root / "bad")
            np.zeros(8, dtype="<f4").tofile(root / "bad")
            with self.assertRaisesRegex(ValueError, "shapes"):
                compare(root / "tokens", 4, 2, root / "ref", root / "bad")
            with self.assertRaisesRegex(ValueError, "window"):
                compare(root / "tokens", 2, 2, root / "ref", root / "ref")
            np.array([0, 1, 2, 1, 1], dtype="<u4").tofile(root / "bad.tokens.u32")
            with self.assertRaisesRegex(ValueError, "token sidecar"):
                compare(root / "tokens", 4, 2, root / "ref", root / "bad")


if __name__ == "__main__":
    unittest.main()
