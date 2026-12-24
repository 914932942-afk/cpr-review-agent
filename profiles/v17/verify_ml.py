"""Use the ML interpreter after installing V17."""
import sys
import unittest
from pathlib import Path

import numpy as np

WS = Path(__file__).resolve().parents[2] / "data/team-v17/workspaces/m5-cascade-v1"
sys.path[:0] = [str(WS / name) for name in ("scripts", "backend", "experiments/m1_fast_v1")]
from module_slots_worker import reusable, sha
from review_runtime import wrist_drift
from shared_samples import Samples, take


class Tests(unittest.TestCase):
    def test_upload_receipt(self):
        file = Path(__file__)
        r = dict(status="passed", policy_sha256=sha(WS / "scripts/vision_worker.py"),
                 video_sha256=sha(file), decoded_frames=300, fps=25, dimensions_hw=[720, 1280])
        self.assertTrue(reusable(r, file))
        self.assertTrue(reusable(dict(r, decoded_frames=1125), file))
        self.assertFalse(reusable(dict(r, decoded_frames=1125, fps=24), file))
        self.assertFalse(reusable(dict(r, decoded_frames=1126, fps=30), file))
        for patch in (dict(status="rejected"), dict(policy_sha256="old"), dict(fps=0),
                      dict(decoded_frames=1126), dict(dimensions_hw=[32, 32]), dict(fps=float("nan"))):
            self.assertFalse(reusable({**r, **patch}, file))
        self.assertFalse(reusable(None, file))
        with self.assertRaisesRegex(ValueError, "MEDIA_CHANGED"):
            reusable(dict(r, video_sha256="other"), file)

    def test_rhythm_coverage(self):
        from tempo17 import window_evidence
        p = np.random.default_rng(1).normal(size=(500, 17, 2))
        p[:, 5:7, 1] += 50
        q = np.ones((500, 17))
        self.assertEqual(len(window_evidence(p, q, 25)), 3)
        self.assertIsNone(window_evidence(p, q, 30))
        self.assertIsNone(window_evidence(p[:447], q[:447], 25))
        q[225:265, 6] = 0
        self.assertIsNone(window_evidence(p, q, 25))

    def test_binding_and_single_use(self):
        image = np.zeros((720, 1280, 3), np.uint8)
        pose = np.zeros((17, 3))
        pose[5:11, 0] = np.arange(6) * 50 + 400
        pose[:, 1] = 200
        key = ("video", "pipeline", "pose", 16)
        samples = Samples()
        for i in range(16):
            samples.add(image, pose)
        for j in range(4):
            samples.publish(*key, range(16))
            other = list(key)
            other[j] = "wrong"
            self.assertIsNone(take(*other))
            self.assertIsNone(take(*key))
        samples.publish(*key, range(15))
        self.assertIsNone(take(*key))
        samples.publish(*key, range(16))
        full, size, local = take(*key)
        self.assertEqual(full.shape, (16, 224, 224, 3))
        self.assertEqual(local.shape, (4, 2, 224, 224, 3))
        self.assertIsNone(take(*key))

    def test_wrist_visibility(self):
        p = np.zeros((100, 17, 2))
        p[:, 5:7, 1] = 100
        p[:, 9, 0] = np.linspace(0, 10, 100)
        q = np.ones((100, 17))
        self.assertEqual(wrist_drift(p, q), 0)
        q[:, 10] = 0
        self.assertGreater(wrist_drift(p, q), 0.06)
        q[20:40, 9] = 0
        self.assertIsNone(wrist_drift(p, q))


if __name__ == "__main__":
    unittest.main(verbosity=2)
