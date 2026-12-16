"""R2 review scenarios on the current adapter, plus separate deployed-profile checks."""

from copy import deepcopy

import pytest
from cpr_agent.modules.contracts import (
    LABEL_IDS,
    RGB_LABEL_IDS,
    Binding,
    CalibrationInput,
    Prediction,
    QualityIndicators,
)

from experiments.m3_calibration_v1.module import SourceQualityCalibration


def request_for(label, flagged, score, *, used=16, visible=1.0, conflict=0, missing=False):
    binding = Binding(
        clip_id="fixture", video_sha256="1" * 64, bundle_sha256="2" * 64, pipeline_sha256="3" * 64
    )
    prediction = Prediction(
        binding=binding,
        prediction_id="result",
        supported_label_ids=[label],
        flagged_label_ids=[label] if flagged else [],
        score_type="uncalibrated_score",
        scores={label: score},
        thresholds={label: 0.5},
    )
    quality = QualityIndicators(
        pose_visible_fraction=visible,
        rgb_usable_samples=used,
        rgb_requested_samples=16,
        extras={} if conflict is None else {f"disagreement_{label}": conflict},
    )
    return CalibrationInput(
        target_label_ids=[label], predictions=[] if missing else [prediction], quality=quality
    )


@pytest.fixture(scope="module")
def deployed():
    return SourceQualityCalibration()


@pytest.mark.parametrize("label", LABEL_IDS)
@pytest.mark.parametrize("flagged", [True, False])
@pytest.mark.parametrize("condition", ["clear", "borderline", "missing_quality", "no_prediction"])
def test_r2_decision_matrix(deployed, label, flagged, condition):
    # Fixed, symmetric parameters isolate the state logic from the fitted operating point.
    adapter = deepcopy(deployed)
    for pool in adapter.parameters.values():
        pool.update(slope=1.0, bias=0.0, positive_threshold=0.8, negative_threshold=0.8)
    score = 0.51 if condition == "borderline" else 0.99
    quality = {} if condition != "missing_quality" else {"visible": None, "used": None}
    req = request_for(
        label, flagged, score if flagged else 1 - score, missing=condition == "no_prediction", **quality
    )
    before = req.model_dump()
    result = adapter.assess(req)
    assert req.model_dump() == before
    expected = {
        "clear": "model_flagged" if flagged else "not_flagged",
        "borderline": "uncertain",
        "missing_quality": "uncertain",
        "no_prediction": "not_evaluated",
    }
    assert result.states == {label: expected[condition]}
    assert result.source_prediction_ids == ([] if condition == "no_prediction" else ["result"])
    assert (label in result.calibrated_probabilities) == (condition in {"clear", "borderline"})


@pytest.mark.parametrize("label", RGB_LABEL_IDS)
def test_deployed_rgb_quality_and_disagreement(deployed, label):
    def assess(**kw):
        return deployed.assess(request_for(label, True, 0.6, **kw))

    for req in (assess(used=7), assess(conflict=None)):
        assert req.states[label] == "uncertain" and not req.calibrated_probabilities
    p = assess(used=8).calibrated_probabilities[label]
    assert p == assess(used=16).calibrated_probabilities[label]
    assert 0.5 < assess(conflict=1).calibrated_probabilities[label] < p


@pytest.mark.parametrize("label", sorted(set(LABEL_IDS) - set(RGB_LABEL_IDS)))
def test_deployed_skeleton_gates(deployed, label):
    def assess(visible):
        return deployed.assess(request_for(label, True, 0.99, visible=visible, used=None, conflict=None))

    assert assess(0.649).states[label] == "uncertain"
    assert assess(0.65).states[label] == "model_flagged"
    assert assess(0.65).calibrated_probabilities[label] < assess(1).calibrated_probabilities[label]
