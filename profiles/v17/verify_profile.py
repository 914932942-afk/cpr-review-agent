"""Run with the web Python after installing V17 using start_v17.py --check."""

import hashlib
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock

ROOT = Path(__file__).resolve().parents[2]
WS = ROOT / "data/team-v17/workspaces/m5-cascade-v1"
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
        self.assertEqual(digest(path), digest(ROOT / "profiles/v17/pipeline-manifest.json"))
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


class CrossCheckTests(unittest.TestCase):
    def test_empty_merge_requires_two_stable_local_findings(self):
        def resolve(extra, observed=16, base=frozenset(), score=0.12):
            return policy.bridge({}, base, extra, observed, 16, {}, {9: score}, ())
        signals = dict(confirm_3=0.72, confirm_9=0.80)
        self.assertEqual(set(resolve(signals)), {3, 9})
        self.assertFalse(resolve(signals, observed=15))
        self.assertFalse(resolve(signals, score=0))
        self.assertFalse(resolve(dict(signals, supplement_only=1)))
        self.assertFalse(resolve(dict(signals, confirm_4=0.80)))
        self.assertFalse(resolve(dict(confirm_3=0.90)))

    def test_anchors_and_competing_votes(self):
        extras = dict(confirm_2=0.9, confirm_4=0.8, floor_5=0.4)
        def resolve(extra, mobile=0.1, base=(2, 4, 11)):
            return policy.bridge({}, set(base), extra, 16, 16, {5: (0.1, 0.5)}, {5: mobile}, (6,))
        self.assertEqual(set(resolve(extras)), {5})
        self.assertFalse(resolve(dict(extras, confirm_4=0.45)))
        self.assertFalse(resolve(extras, mobile=0.001))
        self.assertFalse(resolve(extras, base=(2, 4, 11, 9)))
        self.assertFalse(resolve(dict(extras, mean_6=0.5, motion_6=0.92)))

    def test_temporal_vote_requires_skeleton(self):
        extras = dict(motion_13=0.9, mean_13=0.26)
        def resolve(flags, extra=extras):
            return policy.bridge({}, {2, 4}, extra, 16, 16, {}, {2: 0.8}, flags)
        self.assertEqual(set(resolve((13,))), {13})
        self.assertFalse(resolve(()))
        self.assertFalse(resolve((13,), dict(extras, mean_13=0.1)))

    def test_only_weak_supplements_can_be_retired(self):
        extra = dict(motion_13=0.8, motion_6=0.2, mean_6=0.4)
        def resolve(base, result):
            return policy.bridge(result, base, extra, 16, 16, {}, {2: 0.01}, ())
        self.assertFalse(resolve({2, 13}, {6: (0.6, 0.5)}))
        self.assertEqual(set(resolve({2, 6}, {13: (0.8, 0.5)})), {13})

    def test_consensus_near_threshold(self):
        extra = dict(mean_2=0.60, floor_2=0.45)
        def resolve(score):
            return policy.bridge({}, {3}, extra, 16, 16, {2: (score, 0.5)}, {2: 0.1}, ())
        self.assertEqual(set(resolve(0.48)), {2})
        self.assertFalse(resolve(0.40))

    def test_disagreement_defers_without_rewriting_raw_prediction(self):
        base = Mock()
        base.assess.return_value = Assessment(
            states={2: "model_flagged", 6: "uncertain"}, source_prediction_ids=["p"],
            calibration_profile="source-quality-selective-v1", calibration_status="uncalibrated",
            calibrated_probabilities={},
        )
        pred = Prediction(
            prediction_id="p",
            binding=Binding(clip_id="test", video_sha256="a"*64, bundle_sha256="b"*64, pipeline_sha256="c"*64),
            supported_label_ids=[2, 6], flagged_label_ids=[2, 6], score_type="uncalibrated_score",
            scores={2: 0.66, 6: 0.47}, thresholds={2: 0.5, 6: 0.35},
        )
        def assess(used=16, pose=0.95):
            extras = dict(mean_2=0.42, floor_2=0.3, disagreement_2=1, changed_2=0, review_2=0,
                          mobile_2=0.003, mean_6=0.58, floor_6=0.45, skeleton_6=1, motion_6=0.92)
            return ConflictReview(base).assess(CalibrationInput(
                target_label_ids=[2, 6], predictions=[pred],
                quality=QualityIndicators(rgb_usable_samples=used, rgb_requested_samples=16,
                                          pose_visible_fraction=pose, extras=extras),
            ))
        self.assertEqual(assess().states, {2: "uncertain", 6: "model_flagged"})
        self.assertEqual(assess(15).states[6], "uncertain")
        self.assertEqual(assess(pose=0.4).states[6], "uncertain")
        self.assertEqual(pred.flagged_label_ids, [2, 6])



class V17Tests(unittest.TestCase):
    def test_motion_rescue_requires_consensus(self):
        q = dict(mean_13=0.9, floor_13=0.7, motion_13=0.85)
        def run(data, used=16, changes=None):
            return policy.bridge(changes or {}, set(), data, used, 16, {}, {1: 0.02}, [])
        self.assertEqual(run(q), {13: (0.85, 0.8)})
        self.assertFalse(run(q, 15))
        self.assertFalse(run(dict(q, supplement_only=1)))
        self.assertFalse(run(dict(q, floor_13=0.1)))
        self.assertFalse(run(dict(q, motion_13=0.1)))
        self.assertFalse(run(dict(q, mean_6=0.9, floor_6=0.8, motion_6=0.95)))
        self.assertFalse(run(dict(q, confirm_2=0.9)))

    def test_negative_review_needs_all_evidence(self):
        base = Mock()
        base.assess.return_value = Assessment(
            states={6: "uncertain"}, source_prediction_ids=["p"],
            calibration_profile="source-quality-selective-v1",
            calibration_status="calibrated", calibrated_probabilities={6: 0.5},
        )
        pred = Prediction(
            prediction_id="p",
            binding=Binding(clip_id="test", video_sha256="a"*64, bundle_sha256="b"*64, pipeline_sha256="c"*64),
            supported_label_ids=[6], flagged_label_ids=[], score_type="uncalibrated_score",
            scores={6: 0.29}, thresholds={6: 0.35},
        )
        q = dict(sk_score_6=0.29, skeleton_6=0, switched_6=0, mean_6=0.15, roi_6=0.15, motion_6=0.13)
        def run(data, pose=0.95, used=16):
            return ConflictReview(base).assess(CalibrationInput(
                target_label_ids=[6], predictions=[pred],
                quality=QualityIndicators(rgb_usable_samples=used, rgb_requested_samples=16,
                                          pose_visible_fraction=pose, extras=data),
            ))
        self.assertEqual(run(q).states[6], "not_flagged")
        self.assertEqual(run(q).calibrated_probabilities, {})
        for key in q:
            self.assertEqual(run({k: v for k, v in q.items() if k != key}).states[6], "uncertain")
        self.assertEqual(run(dict(q, sk_score_6=0.55)).states[6], "uncertain")
        self.assertEqual(run(dict(q, skeleton_6=1)).states[6], "uncertain")
        self.assertEqual(run(q, pose=0.89).states[6], "uncertain")
        self.assertEqual(run(q, used=15).states[6], "uncertain")

    def test_bundle_mutation_is_rechecked(self):
        sys.path.insert(0, str(WS / "experiments/m1_fast_v1"))
        from bundle_guard import validate_bundle
        obj = Mock()
        proto = obj.o.parent
        proto.read.return_value = dict(
            schema="cpr-offline-candidate-bundle-v1", active_scalar_fields_including_fallback=70000,
            pinned_sources_and_assets={"a": "expected", "b": "expected"},
        )
        validate_bundle(obj, "path")
        self.assertEqual(proto.check_hashes.call_count, 2)
        proto.check_hashes.side_effect = ValueError("modified")
        with self.assertRaises(ValueError):
            validate_bundle(obj, "path")
        proto.check_hashes.side_effect = None
        proto.read.return_value["active_scalar_fields_including_fallback"] += 1
        with self.assertRaises(ValueError):
            validate_bundle(obj, "path")

    def test_alias_and_shared_frame_split(self):
        sys.path.append(str(ROOT / "profiles/v15"))
        from audit_split import compare, recording
        a, b = "SupDC01/r00/ch0", "SupDC02/r01/ch0"
        self.assertEqual(recording(a), recording("SupDC_Dataset/" + a))
        idx = dict(groups={recording(a): "g", recording(b): "g"}, pools={"eval": [recording(a)]})
        audit = compare([dict(path=a, split="test"), dict(path=b, split="train")], idx)
        self.assertEqual(audit["cross_split_frame_groups"], 1)
        self.assertEqual(audit["eval"]["shared_frame_including_exact"]["train"], 1)
        with self.assertRaises(ValueError):
            compare([dict(path=a, split="test"), dict(path=a, split="train")], idx)



class RhythmTests(unittest.TestCase):
    def test_require_complete_bound_readout(self):
        ok = dict(header(), motion_scores=[0, 0.92, 0], rhythm=[0.8, 1, 0.91])
        self.assertEqual(policy.local_features(ok)["rhythm_floor_11"], 0.8)
        for values in ([0.98], [1, 1, True], [1, 1, float("nan")], [1, 1, 1.2]):
            with self.assertRaises(ValueError):
                policy.local_features(dict(ok, rhythm=values))
        with self.assertRaises(ValueError):
            policy.local_features(dict(ok, motion_scores=None))

    def test_existing_positive_only(self):
        base = Mock()
        base.assess.return_value = Assessment(
            states={11: "uncertain"}, source_prediction_ids=["p"],
            calibration_profile="source-quality-selective-v1",
            calibration_status="calibrated", calibrated_probabilities={11: 0.5},
        )
        def review(used=16, pose=0.95, flag=True, **overrides):
            pred = Prediction(
                prediction_id="p",
                binding=Binding(clip_id="test", video_sha256="a"*64, bundle_sha256="b"*64, pipeline_sha256="c"*64),
                supported_label_ids=[11], flagged_label_ids=[11] if flag else [],
                score_type="uncalibrated_score", scores={11: 0.83 if flag else 0.1}, thresholds={11: 0.35},
            )
            q = dict(mean_11=0.35, floor_11=0.13, skeleton_11=1, motion_11=0.9, rhythm_floor_11=0.86)
            q.update(overrides)
            return ConflictReview(base).assess(CalibrationInput(
                target_label_ids=[11], predictions=[pred],
                quality=QualityIndicators(rgb_usable_samples=used, rgb_requested_samples=16,
                                          pose_visible_fraction=pose, extras=q),
            ))
        self.assertEqual(review().states[11], "model_flagged")
        self.assertEqual(review().calibrated_probabilities, {})
        for change in [dict(used=15), dict(pose=0.89), dict(flag=False), dict(skeleton_11=0),
                       dict(motion_11=0.84), dict(rhythm_floor_11=0.79)]:
            self.assertEqual(review(**change).states[11], "uncertain")


class JointTests(unittest.TestCase):
    def test_drift_requires_all_sources(self):
        evidence = dict(mean_13=0.60, floor_13=0.31, joint_13=0.7, wrist_drift=0.09)

        def run(q, used=16):
            return policy.bridge({}, {3}, q, used, 16, {}, {1: 0.02}, [])

        self.assertEqual(run(evidence), {13: (0.7, 0.65)})
        for k in evidence:
            self.assertFalse(run({a: b for a, b in evidence.items() if a != k}))
        for patch in (dict(motion_13=0.01), dict(wrist_drift=0.8), dict(joint_13=0.5),
                      dict(supplement_only=1), dict(floor_13=0.2)):
            self.assertFalse(run({**evidence, **patch}))
        self.assertFalse(run(evidence, 15))

    def test_header(self):
        for bad in ([1] * 10, [1] * 10 + [float("nan")], None):
            with self.assertRaises(ValueError):
                policy.local_features(dict(header(), joint=bad))
        with self.assertRaises(ValueError):
            policy.local_features(dict(header(), wrist_drift=0.08, motion_scores=[0.1]*3))
        with self.assertRaises(ValueError):
            policy.local_features(dict(header(), wrist_drift=-0.01))
        self.assertEqual(policy.local_features(dict(header(), joint=[0.5]*11))["joint_13"], 0.5)

    def test_joint_binding(self):
        key = "experiments/m1_fast_v1/joint.npy"
        sources = json.loads((ROOT / "profiles/v17/pipeline-manifest.json").read_bytes())["sources"]
        self.assertEqual(digest(WS / key), sources[key])
        self.assertEqual(digest(WS / key), digest(ROOT / "profiles/v16/overlay" / key))


if __name__ == "__main__":
    unittest.main(verbosity=2)
