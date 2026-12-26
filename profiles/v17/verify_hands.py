"""V17 hand decoder regression tests, run with the ML Python."""
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
WS = ROOT / "data/team-v17/workspaces/m5-cascade-v1"
sys.path[:0] = [str(WS / "experiments" / sub) for sub in ("m1_fast_v1", "public_cpr_fullpose")]
from hand_decode import integral, paired_hands, update_shape


class TestHands(unittest.TestCase):
    def setUp(self):
        self.box = np.array([[20., 10., 212., 266.]])
        self.pose = np.zeros((1, 68, 3))
        self.pose[0, 9:11] = [[45, 170, .8], [182, 177, .7]]
        self.pose[0, 5:7] = [[44, 50, .8], [186, 50, .8]]
        self.pose[0, 11:13] = [[44, 190, .8], [186, 190, .8]]
        self.base = self.pose[:, [9, 10]].repeat(21, 1)
        self.flip = self.pose[:, [10, 9]].repeat(21, 1)
        self.flip[:, :, 0] = 231 - self.flip[:, :, 0]

    def paired(self):
        return paired_hands(self.pose, self.base, self.flip, self.box)

    def test_negative_peak_and_coordinate(self):
        raw = np.full((1, 42, 64, 48), -50, np.float32)
        raw[:, :, 23, 6] = -1
        raw[:, :, 23, 8] = -1
        prediction = integral(raw, self.box)
        np.testing.assert_allclose(prediction[0, 0], [48, 102, 1/(1+np.e)], atol=1e-5)

    def test_bad_input(self):
        raw = np.zeros((1, 42, 64, 48))
        with self.assertRaises(ValueError):
            integral(raw, self.box[:, [2, 3, 0, 1]])
        raw[0, 0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            integral(raw, self.box)

    def test_swapped_hands(self):
        np.testing.assert_allclose(self.paired(), self.base)
        self.flip[:, 21:, 0] += 10
        self.assertFalse(self.paired()[:, :21].any())
        np.testing.assert_allclose(self.paired()[:, 21:], self.base[:, 21:])

    def test_missing_wrist_and_outlier(self):
        self.pose[0, 9, 2] = .1
        self.base[0, 24, 1] += 90
        self.flip[0, 3, 1] += 90
        self.flip[0, 2, 2] = .14
        y = self.paired()
        self.assertFalse(y[:, :21].any())
        self.assertFalse(y[0, 23:25].any())
        self.assertGreater(y[0, 25, 2], .15)

    def test_shape_only(self):
        x = np.arange(726, dtype=np.float32)
        before = x.copy()
        old = self.pose.copy()
        audit = dict(hand_visible_fraction=0.)
        update_shape(x, self.pose, self.paired(), audit)
        np.testing.assert_array_equal(self.pose, old)
        np.testing.assert_array_equal(x[:408], before[:408])
        np.testing.assert_array_equal(x[632:], before[632:])
        self.assertTrue(x[608:632].any())
        self.assertEqual(audit["hand_points_accepted"], 42)
        update_shape(x, self.pose, np.zeros_like(self.base), audit)
        self.assertFalse(x[408:632].any())
        self.assertEqual(audit["hand_points_accepted"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
