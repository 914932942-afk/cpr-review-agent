"""Contract and abstention checks. Run against the installed V9 workspace."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

root = Path(sys.argv.pop(1)).resolve() / "workspaces/m5-cascade-v1"
sys.path.insert(0, str(root / "backend"))
from cpr_agent.review_policy import HEAD, VERSION, LABELS, local_features, revise, check_local
from cpr_agent.modules.contracts import QualityIndicators
from cpr_agent.conflict import ConflictReview


def packet(motion):
    return dict(
        head=HEAD,
        version=VERSION,
        status="ready",
        labels=list(LABELS),
        scores=[0.9 if k == 4 else 0.30 for k in LABELS],
        motion_scores=motion,
    )


class ReviewTests(unittest.TestCase):
    def test_invalid(self):
        for v in [[1], [0, 0, -1], [0, 1, 1.1], [True, 0, 1], [0, 0, float("nan")], "123"]:
            with self.assertRaises(ValueError):
                local_features(packet(v))
        with self.assertRaises(ValueError):
            local_features(dict(head=HEAD, version=VERSION, status="unsupported", motion_scores=[0, 0, 0]))

    def test_cap_and_coverage(self):
        a = local_features(packet([0.7, 0.9, 0.8]))
        self.assertEqual(revise({4}, set(), a, 16, 16), {11: (0.9, 0.70)})
        for n, m in [(15, 16), (0, 0), (0, None)]:
            self.assertFalse(revise({4}, set(), a, n, m))
        self.assertFalse(revise(set(), set(), a, 16, 16))
        self.assertFalse(revise({4}, set(), local_features(packet(None)), 16, 16))

    def test_boundary(self):
        a = local_features(packet([0.7, 0.1, 0.2]))
        self.assertEqual(set(revise({4}, set(), a, 16, 16)), {6})
        self.assertFalse(revise({4}, set(), dict(a, roi_6=0.2499), 16, 16))
        self.assertFalse(revise({4}, set(), dict(a, motion_6=0.6999), 16, 16))
        self.assertFalse(revise({4, 6}, set(), a, 16, 16))

    def test_replay(self):
        branch = dict(
            scores=[],
            predicted_original_label_ids=[],
            rgb_audit=dict(frames=16, requested_frames=16),
            local_review=packet([0, 0, 0.85]),
        )
        raw = dict(
            branch,
            conflict_v1=dict(before_local=[4]),
            predicted_original_label_ids=[4, 13],
            scores=[dict(original_label_id=13, uncalibrated_score=0.85, threshold=0.7)],
        )
        self.assertEqual(check_local(raw, branch, branch)["switched_13"], 1)
        with self.assertRaises(ValueError):
            check_local(raw, branch, dict(branch, local_review=packet([0, 0, 0.88])))

    def test_m3(self):
        old = SimpleNamespace(
            states={5: "uncertain"}, calibrated_probabilities={5: 0.45}, source_prediction_ids=["p"]
        )
        policy = ConflictReview(SimpleNamespace(assess=lambda r: old))

        def run(*, flag=True, pose=0.5, used=16, **overrides):
            extras = dict(roi_5=0.70, changed_5=0, review_5=0, disagreement_5=1, switched_5=0)
            extras.update(overrides)
            q = QualityIndicators(
                pose_visible_fraction=pose, rgb_usable_samples=used, rgb_requested_samples=16, extras=extras
            )
            p = SimpleNamespace(supported_label_ids=[5], flagged_label_ids=[5] if flag else [])
            return policy.assess(
                SimpleNamespace(
                    target_label_ids=[5], predictions=[p], quality=q, model_copy=lambda update: None
                )
            )

        a = run()
        self.assertEqual(a.states[5], "model_flagged")
        self.assertFalse(a.calibrated_probabilities)
        for m in [dict(flag=False), dict(pose=0.49), dict(used=15), dict(roi_5=0.699), dict(review_5=1)]:
            self.assertEqual(run(**m).states[5], "uncertain")


if __name__ == "__main__":
    unittest.main()
