"""Run with the web Python after installing V13 using start_v13.py --check."""

import hashlib
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock

ROOT = Path(__file__).resolve().parents[2]
WS = ROOT / "data/team-v13/workspaces/m5-cascade-v1"
sys.path.insert(0, str(WS / "backend"))
from cpr_agent import review_policy as policy  # noqa: E402
from cpr_agent.conflict import M2, M3, ConflictReview  # noqa: E402
from cpr_agent.modules.contracts import Assessment, Binding, CalibrationInput, Prediction, QualityIndicators  # noqa: E402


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
        self.assertEqual(digest(path), digest(ROOT / "profiles/v13/pipeline-manifest.json"))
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


class BudgetTests(unittest.TestCase):
    def setUp(self):
        import runpy

        self.m = runpy.run_path(str(ROOT / "profiles/v11/replay.py"))
        self.guard = self.m["TimingGuard"]()
        self.obs = self.m["observe"]({"frames": 362}, self.m["labels"], 180, False, {})

    def choose(self, **kwargs):
        return self.guard.decide(self.m["policy"]["choose"], dict(self.obs, **kwargs), self.m["cfg"])

    def test_consent(self):
        self.assertEqual(self.choose()["profile_id"], self.m["full"])
        self.assertIsNone(self.choose(remaining_budget_seconds=100)["profile_id"])
        d = self.choose(remaining_budget_seconds=100, allow_partial=True)
        self.assertEqual(d["profile_id"], self.m["short"])
        self.assertTrue(d["audit"]["selected"]["partial_scope"])
        self.assertIsNone(self.choose(allow_partial=True, remaining_budget_seconds=60)["profile_id"])

    def test_guard_and_recovery(self):
        self.choose(observed_tool_seconds={"pose.extract": 80}, executed_actions=["pose.extract"])
        self.assertEqual(self.choose()["audit"]["timing_profile"], "slow-prefix")
        self.assertIsNone(self.choose()["profile_id"])
        self.guard.slow_until = 0
        self.assertEqual(self.choose()["audit"]["timing_profile"], "local")

    def test_boundaries(self):
        for n in (None, 308, 492, 900):
            self.assertEqual(self.choose(decoded_frames=n)["audit"]["timing_profile"], "legacy")
        for n in (309, 491):
            self.assertEqual(self.choose(decoded_frames=n)["audit"]["timing_profile"], "local")
        with self.assertRaises(ValueError):
            self.choose(observed_tool_seconds={"pose.extract": float("nan")})

    def test_no_unapproved_work(self):
        self.assertEqual(self.choose(analysis_mode="existing_only")["action"], "STOP")
        self.assertEqual(self.choose(failed_actions=["pose.extract"])["action"], "STOP")
        self.assertEqual(self.choose(covered_label_ids=self.m["labels"])["action"], "STOP")

    def test_shared_worker_isolation(self):
        from tempfile import TemporaryDirectory
        from unittest.mock import patch

        from cpr_agent.branch_vision import BranchVisionTool

        class Child:
            def __init__(self):
                self.stdin = Mock()
                self.kill = Mock()

            def poll(self):
                return None

            def wait(self, timeout):
                return 0

        worker = BranchVisionTool(Mock(vision_timeout_seconds=60), Mock(), Mock())
        worker.stop_event.is_set.return_value = False
        worker.store.get_run.return_value = {"status": "running", "cancel_requested": False, "deadline": None}
        req = Mock(run_id="one", clip_id="a", tool_id="pose.extract")
        import time

        with (
            TemporaryDirectory() as tmp,
            patch("cpr_agent.branch_vision.subprocess.Popen", side_effect=lambda *a, **k: Child()) as popen,
        ):
            path = Path(tmp)
            (path / "inference.done").touch()

            def call():
                worker._stage(req, ["python", "worker"], {}, path, time.monotonic(), "version")

            try:
                call()
                first = worker._session[1]
                req.tool_id = "skeleton.predict"
                call()
                self.assertEqual(popen.call_count, 1)
                req.run_id = "two"
                call()
                first.kill.assert_called_once()
                self.assertEqual(popen.call_count, 2)
                req.tool_id = "fusion.predict"
                call()
                self.assertIsNone(worker._session)
            finally:
                worker.close()


class CompoundTests(unittest.TestCase):
    def test_unique_vote(self):
        q = {f"roi_{j}": 0.35 for j in policy.LABELS}
        q["support_5"] = 0.38
        for used, base, votes, promote in [
            (16, {1, 6}, {1, 5, 6}, True),
            (15, {1, 6}, {1, 5, 6}, False),
            (16, {1}, {1, 5}, False),
            (16, {1, 6}, {1, 5, 6, 7}, False),
            (16, {1, 6}, {1, 6}, False),
        ]:
            result = policy.revise(base, votes, q, used, 16, {})
            self.assertEqual(set(result), {5} if promote else set())

    def test_motion_and_skeleton(self):
        q = {f"roi_{j}": 0.35 for j in policy.LABELS}
        q.update(support_6=0.48, motion_6=0.19, support_5=0.35)
        sk = {6: (0.92, 0.5)}
        self.assertIn(6, policy.revise({1, 4, 9}, set(), q, 16, 16, sk))
        self.assertFalse(policy.revise({1, 4, 9}, {5}, q, 16, 16, sk))
        self.assertFalse(policy.revise({1, 4}, set(), dict(q, motion_6=0), 16, 16, sk))
        self.assertFalse(policy.revise({1, 4}, set(), q, 16, 16, {}))

    def test_hd_no_veto(self):
        h = header()
        h.update(scores=[0.9, 0.04] + [0.2] * 9, consensus=[[0.2] * 11, [0.01] * 11])
        for height in [720, 1080, 2160]:
            q = policy.local_features(dict(h, native_height=height))
            self.assertEqual(2 in policy.revise({1, 2}, {1}, q, 16, 16, {}), height == 2160)
        for invalid in [480, 900, "720", None]:
            with self.assertRaises(ValueError):
                policy.local_features(dict(h, native_height=invalid))


class MobileTests(unittest.TestCase):
    def test_receipt_scope(self):
        from types import SimpleNamespace
        from cpr_agent import m5_validation as mv
        from cpr_agent.vision import VisionError

        manifest = WS / "data/m5-cascade-v1/pipeline-manifest.json"
        settings = SimpleNamespace(branch_manifest=manifest)
        weight = digest(WS / mv.WEIGHTS)
        raw = dict(
            decoded_frames=16, sampling_profile="uniform16-v15", selected_frame_indices=list(range(16)),
            supported_label_ids=mv.LABELS, predicted_original_label_ids=[1],
            rgb_audit=dict(frames=16, requested_frames=16),
            hand_shape_audit=dict(available=False, requested_frames=16, usable_frames=0),
            m5_mobile=dict(algorithm=mv.MOBILE, weights_sha256=weight, pooling="mean",
                           input_size=224, threshold=0.20),
            scores=[dict(original_label_id=i, threshold=0.20, uncalibrated_score=0.95 if i==1 else 0.2)
                    for i in mv.LABELS],
        )
        mv.validate_visual_metadata(raw, settings)
        for bad in [
            dict(selected_frame_indices=list(range(8))),
            dict(supported_label_ids=[2, 1, 5, 7, 9]),
            dict(predicted_original_label_ids=[1, 2]),
            dict(hand_shape_audit=dict(raw["hand_shape_audit"], available=True)),
            dict(m5_mobile=dict(raw["m5_mobile"], weights_sha256="0"*64)),
        ]:
            with self.assertRaises(VisionError):
                mv.validate_visual_metadata(dict(raw, **bad), settings)

    def test_corroboration(self):
        extras = dict(local_vote_5=1, local_vote_13=1, motion_13=0.93)
        def predict(used=16, mobile=None, flags=(13,)):
            return policy.corroborate({}, {1, 4}, extras, used, 16, mobile or {5: 0.98}, flags)
        self.assertEqual(set(predict()), {5, 13})
        self.assertEqual(set(predict(flags=())), {5})
        self.assertFalse(predict(used=15))
        self.assertFalse(predict(mobile={5: 0.89, 13: 1.0}, flags=()))
        self.assertNotIn(5, policy.corroborate({}, {1, 4}, {}, 16, 16, {5: 0.98}, ()))

    def test_no_legacy_rgb_probabilities(self):
        base = Mock()
        base.assess.return_value = Assessment(
            states={5: "not_flagged"}, source_prediction_ids=["p"],
            calibration_profile="source-quality-selective-v1", calibration_status="calibrated",
            calibrated_probabilities={5: 0.04},
        )
        pred = Prediction(
            prediction_id="p",
            binding=Binding(clip_id="a", video_sha256="0"*64, bundle_sha256="1"*64, pipeline_sha256="2"*64),
            supported_label_ids=[5], flagged_label_ids=[], score_type="uncalibrated_score",
            scores={5: 0.01}, thresholds={5: 0.2},
        )
        result = ConflictReview(base).assess(CalibrationInput(
            target_label_ids=[5], predictions=[pred],
            quality=QualityIndicators(extras={"changed_5": 0, "review_5": 0, "disagreement_5": 0}),
        ))
        self.assertEqual(result.calibration_status, "uncalibrated")
        self.assertFalse(result.calibrated_probabilities)


if __name__ == "__main__":
    unittest.main(verbosity=2)
