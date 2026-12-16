"""M1 internal representation routing. No label, score or count is manually patched."""

import numpy as np


def needs_check(primary):
    n = int(primary["eligible"][0].sum())
    return n >= 2 and int(primary["predicted_count"][0]) < n


def corroborates(primary, other):
    return bool(
        needs_check(primary)
        and np.array_equal(primary["eligible"], other["eligible"])
        and int(other["predicted_count"][0]) == int(primary["eligible"][0].sum())
    )


def route(primary, original, checks, audit, perception, source, config, params):
    from baseline import FrozenEncoder
    from descriptor import sample_indices, spectrum_features
    from m1_consensus import decide, load
    from m1_vector_stage import transform
    from pipeline import ROOT, skeleton_readout

    diag = dict(checked=False, selected=False, primary_count=int(primary["predicted_count"][0]))
    audit["mirror_review"] = diag
    if "mirror_points" not in perception or not needs_check(primary):
        return primary, original, checks, audit
    p = perception["mirror_points"]
    q = perception["confidence"]
    ix = sample_indices(len(p))
    if (
        p.shape != perception["points"].shape
        or not np.isfinite(p).all()
        or not np.array_equal(p[ix], perception["points"][ix])
    ):
        raise ValueError("Mirror track mismatch")
    shape = tuple(source["fullpose_audit"]["tracker"]["frame_shape"])
    enc = FrozenEncoder(ROOT / "data/public_cpr/weights/k400_posec3d-041f49c6.pth")
    emb = enc.encode([dict(keypoint=p[None], keypoint_score=q[None], img_shape=shape)])
    x, m, other_audit = transform(perception["full"], p, q, config)
    x[:, :512] = emb
    x[:, 1415:] = spectrum_features(p, q, source["reported_fps"])
    raw = skeleton_readout(x, m)
    alt, guard = decide(x, raw, load(params))
    use = corroborates(primary, alt)
    diag.update(
        checked=True,
        selected=use,
        alternate_count=int(alt["predicted_count"][0]),
        same_candidates=bool(np.array_equal(primary["eligible"], alt["eligible"])),
    )
    if not use:
        return primary, original, checks, audit
    other_audit["mirror_review"] = diag
    return alt, raw, guard, other_audit
