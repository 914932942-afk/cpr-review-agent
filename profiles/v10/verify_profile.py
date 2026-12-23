"""Run with the web Python after installing V10 using start_v10.py --check."""

import hashlib
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock

ROOT = Path(__file__).resolve().parents[2]
WS = ROOT / "data/team-v10/workspaces/m5-cascade-v1"
sys.path.insert(0, str(WS / "backend"))
from cpr_agent import review_policy as policy
from cpr_agent.conflict import ConflictReview, M2, M3
from cpr_agent.modules.contracts import Assessment, Binding, CalibrationInput, Prediction, QualityIndicators


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def header():
    return dict(
        version=policy.VERSION,
        head=policy.HEAD,
        consensus_head=policy.CONSENSUS_HEAD,
        labels=list(policy.LABELS),
        status="ready",
        scores=[0.7] * 11,
        consensus=[[0.55] * 11, [0.5] * 11],
    )


class Checks(unittest.TestCase):
    def test_binding(self):
        path = WS / "data/m5-cascade-v1/pipeline-manifest.json"
        self.assertEqual(digest(path), digest(ROOT / "profiles/v10/pipeline-manifest.json"))
        data = json.loads(path.read_bytes())
        self.assertEqual((data["module_slots"]["M2"], data["module_slots"]["M3"]), (M2, M3))
        self.assertEqual(digest(WS / "experiments/m1_fast_v1/local_consensus.npz"), policy.CONSENSUS_HEAD)
        self.assertNotEqual(digest(path), digest(ROOT / "profiles/v9/pipeline-manifest.json"))

    def test_consensus_provenance(self):
        for delta in [
            dict(consensus_head="0" * 64),
            dict(consensus=None),
            dict(consensus=[[0.7] * 10, [0.5] * 11]),
            dict(consensus=[[True] * 11, [0.1] * 11]),
            dict(consensus=[[0.6] * 11, [0.61] * 11]),
            dict(consensus=[[0.9] * 11, [float("nan")] * 11]),
        ]:
            with self.assertRaises(ValueError):
                policy.local_features(dict(header(), **delta))

    def test_fallback(self):
        for status in ["unsupported", "insufficient", "unavailable"]:
            h = dict(head=policy.HEAD, version=policy.VERSION, status=status)
            self.assertEqual(policy.local_features(h), {})
            self.assertFalse(policy.revise({3, 5}, {6}, {}, 16, 16, {6: (0.9, 0.3)}))
            with self.assertRaises(ValueError):
                policy.local_features(dict(h, consensus=header()["consensus"]))

    def test_minimum(self):
        q = policy.local_features(header())
        self.assertIn("confirm_9", q)
        self.assertNotIn("confirm_11", q)
        q = policy.local_features(dict(header(), consensus=[[0.9] * 11, [0.49] * 11]))
        self.assertNotIn("confirm_9", q)

    def test_hand(self):
        q = {f"roi_{j}": 0.0 for j in policy.LABELS}
        q["roi_9"] = 0.81
        self.assertEqual(policy.revise(set(), {9}, q, 16, 16, {}), {9: (0.81, 0.8)})
        self.assertFalse(policy.revise(set(), set(), q, 16, 16, {}))
        self.assertFalse(policy.revise(set(), {9}, dict(q, roi_1=0.45), 16, 16, {}))
        self.assertFalse(policy.revise(set(), {9}, q, 15, 16, {}))

    def test_motion(self):
        q = {f"roi_{j}": 0.35 for j in policy.LABELS}
        q["motion_6"] = 0.3
        self.assertEqual(set(policy.revise({1, 4}, set(), q, 16, 16, {6: (0.90, 0.4)})), {6})
        self.assertFalse(policy.revise({1, 4}, set(), q, 16, 16, {6: (0.45, 0.4)}))
        self.assertFalse(policy.revise({1}, set(), q, 16, 16, {6: (0.9, 0.4)}))

    def test_multi_vote(self):
        q = {f"roi_{j}": 0.35 for j in policy.LABELS}
        q["confirm_3"] = 0.8
        self.assertEqual(policy.revise({9}, set(), q, 16, 16, {}), {3: (0.8, 0.55)})
        self.assertFalse(policy.revise({9}, set(), dict(q, confirm_2=0.80), 16, 16, {}))

    def test_m3_quality_and_probability(self):
        base = Mock()
        base.assess.return_value = Assessment(
            states={6: "uncertain"},
            source_prediction_ids=["p"],
            calibration_profile="source-quality-selective-v1",
            calibration_status="calibrated",
            calibrated_probabilities={6: 0.53},
        )
        binding = Binding(
            clip_id="a", video_sha256="0" * 64, bundle_sha256="1" * 64, pipeline_sha256="2" * 64
        )
        pred = Prediction(
            prediction_id="p",
            binding=binding,
            supported_label_ids=[6],
            flagged_label_ids=[6],
            score_type="uncalibrated_score",
            scores={6: 0.43},
            thresholds={6: 0.35},
        )

        def run(pose=0.90, used=16, score=0.7):
            q = QualityIndicators(
                rgb_usable_samples=used,
                rgb_requested_samples=16,
                pose_visible_fraction=pose,
                extras={"roi_6": 0.63, "confirm_6": score, "switched_6": 0.0},
            )
            return ConflictReview(base).assess(
                CalibrationInput(target_label_ids=[6], predictions=[pred], quality=q)
            )

        self.assertEqual(run().states[6], "model_flagged")
        self.assertFalse(run().calibrated_probabilities)
        for delta in [dict(pose=0.89), dict(used=15), dict(score=0.699)]:
            self.assertEqual(run(**delta).states[6], "uncertain")
        base.assess.return_value = base.assess.return_value.model_copy(
            update={"calibrated_probabilities": {}}
        )
        self.assertEqual(run().states[6], "uncertain")


if __name__ == "__main__":
    unittest.main(verbosity=2)
