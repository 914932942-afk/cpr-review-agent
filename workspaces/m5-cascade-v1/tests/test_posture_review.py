from copy import deepcopy

from cpr_agent.posture_review import disputed_squat, replay_cue


def inputs():
    fused = {
        "predicted_original_label_ids": [7, 8],
        "m2_fusion": {"rgb_weights": {"7": 1.0}, "protected_specialist_label_ids": [7]},
        "rgb_audit": {"requested_frames": 16, "frames": 12},
    }

    def score(label, value):
        return {"original_label_id": label, "uncalibrated_score": value, "threshold": .5}

    skeleton = {"predicted_original_label_ids": [8], "scores": [score(7, .1), score(8, .9)]}
    rgb = {"predicted_original_label_ids": [7], "scores": [score(7, .7)]}
    return fused, skeleton, rgb


def test_cue_needs_opposing_posture_evidence_and_usable_frames():
    fused, skeleton, rgb = inputs()
    original = deepcopy((fused, skeleton, rgb))
    assert disputed_squat(fused, skeleton, rgb)
    assert (fused, skeleton, rgb) == original
    for field, change in [
        ("predicted_original_label_ids", [7]),
        ("rgb_audit", {"requested_frames": 16, "frames": 11}),
        ("m2_fusion", {"rgb_weights": {"7": .5}, "protected_specialist_label_ids": [7]}),
    ]:
        assert not disputed_squat({**fused, field: change}, skeleton, rgb)
    assert not disputed_squat(fused, {**skeleton, "predicted_original_label_ids": [7, 8]}, rgb)
    assert not disputed_squat(fused, skeleton, {**rgb, "predicted_original_label_ids": []})
    rgb["scores"][0]["uncalibrated_score"] = .99999
    assert not disputed_squat(fused, skeleton, rgb)


def test_unavailable_or_narrow_scope_does_not_request_tools():
    assert not replay_cue(None, None, {}, {"status": "unavailable"})
    assert not replay_cue(None, None, {}, {"status": "available", "review": {"displayed_label_ids": [7]}})

