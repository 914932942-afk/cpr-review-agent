"""Runtime-independent fusion rules. No file names, dataset annotations or LLM outputs."""

from math import isfinite

LABELS = (1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 13)
HEAD = "a3bdf78752decd527aafd9639c6a632a66ffa1e27b0dd192b4d40cb77fee2473"
VERSION = "paired-roi-v2"
CONSENSUS_HEAD = "b1921734b051fe59014252e235dd6bc96d11b53ce26dee182db3176e86ae2ffb"


VIEW_IDS = (1, 2, 3, 4, 5, 7, 9)
VIEW_DIGEST = "eaa206b6ff7d2f1530715dd24006a16247cc453e9caf3dd91af738f0d5351c50"


def _view_features(header):
    if "view_check" not in header:
        return {}
    v = header["view_check"]

    def number(a):
        return type(a) in (float, int) and isfinite(a) and 0 <= a <= 1

    if (header.get("status") not in ("ready", "insufficient")
            or header.get("native_height") != 2160 or not isinstance(v, dict)
            or v.get("model") != VIEW_DIGEST or v.get("labels") != list(VIEW_IDS)
            or any(type(i) is not int for i in v["labels"])
            or not number(v.get("support")) or v["support"] < 0.78
            or not number(v.get("gap")) or v["gap"] < 0.01
            or not isinstance(v.get("scores"), list) or len(v["scores"]) != 3
            or any(not isinstance(row, list) or len(row) != len(VIEW_IDS)
                   or not all(map(number, row)) for row in v["scores"])):
        raise ValueError("LOCAL_VIEW_CHECK_INVALID")
    return {f"view_{j}_{k}": value for j, row in enumerate(v["scores"])
            for k, value in zip(VIEW_IDS, row)}


def _view_changes(result, base, extras, used, total, skeleton_flags):
    # Never rewrite a multi-error set with a model fitted on single errors.
    if used != 16 or total != 16 or "view_0_9" not in extras:
        return result
    if len(base) > 2:
        return result
    changes = dict(result)
    # Off-axis appearance cannot supply a new tempo error against the motion head.
    if (11 in changes and 11 not in base and 11 not in skeleton_flags
            and extras.get("motion_11", 1.0) < 0.50):
        changes.pop(11)
    selected = set(base).symmetric_difference(changes)
    if len(selected) > 2:
        return changes
    for k in (1, 9):
        high = max(extras[f"view_{j}_{k}"] for j in range(3))
        limit = 0.18 if k == 1 else 0.15
        if k in selected and high < limit:
            if k in base:
                changes[k] = (high, limit)
            else:
                changes.pop(k, None)
    # Require a clear winner in both halves. Do not resurrect a prior veto.
    candidates = {}
    for k in (1, 2, 5, 7, 9):
        if k in base or k in result:
            continue
        low = min(extras[f"view_{j}_{k}"] for j in range(3))
        if low >= 0.30 and all(
            extras[f"view_{j}_{k}"] >= 0.05 + max(extras[f"view_{j}_{b}"] for b in VIEW_IDS if b != k)
            for j in range(3)
        ):
            candidates[k] = (low, 0.30)
    if len(candidates) == 1 and len(set(base).symmetric_difference(changes)) < 2:
        changes.update(candidates)
    return changes



def local_features(header):
    if not isinstance(header, dict) or header.get("version") != VERSION or header.get("head") != HEAD:
        raise ValueError("LOCAL_HEAD_BINDING")
    if header.get("status") in ("insufficient", "unsupported", "unavailable"):
        if (
            "rhythm" in header or "joint" in header or "wrist_drift" in header or "scores" in header
            or header.get("motion_scores") is not None
            or "consensus" in header
            or "consensus_head" in header
        ):
            raise ValueError("LOCAL_FALLBACK_HAS_SCORES")
        return _view_features(header)
    s = header.get("scores")
    if (
        header.get("status") != "ready"
        or header.get("labels") != list(LABELS)
        or not isinstance(s, list)
        or len(s) != len(LABELS)
        or not all(type(x) in (int, float) and isfinite(x) for x in s)
    ):
        raise ValueError("LOCAL_INVALID_SCORES")
    extras = {f"roi_{k}": x for k, x in zip(LABELS, s)}
    height = header.get("native_height", 2160)
    if type(height) is not int or height not in (720, 1080, 2160):
        raise ValueError("LOCAL_INVALID_RESOLUTION")
    if height < 2160:
        extras["supplement_only"] = 1.0
    motion = header.get("motion_scores")
    if motion is not None:
        if (
            type(motion) is not list
            or len(motion) != 3
            or not all(type(x) in (int, float) and 0 <= x <= 1 for x in motion)
        ):
            raise ValueError("INVALID_MOTION_SCORES")
        extras.update({f"motion_{k}": x for k, x in zip((6, 11, 13), motion)})
    evidence = header.get("consensus")
    if header.get("consensus_head") != CONSENSUS_HEAD or type(evidence) is not list or len(evidence) != 2:
        raise ValueError("CONSENSUS_BINDING")
    if any(
        type(a) is not list
        or len(a) != len(LABELS)
        or any(type(v) not in (int, float) or not isfinite(v) for v in a)
        for a in evidence
    ):
        raise ValueError("CONSENSUS_INVALID_SCORES")
    for k, mean, minimum, base in zip(LABELS, *evidence, s):
        if minimum > mean + 1e-6 or minimum > base + 1e-4:
            raise ValueError("CONSENSUS_INCONSISTENT")
        extras[f"mean_{k}"] = mean
        extras[f"floor_{k}"] = minimum
        if mean >= 0.10 and minimum > 0:
            extras[f"local_vote_{k}"] = 1.0
        if k <= 9 and mean >= 0.30 and minimum >= 0.20:
            extras[f"support_{k}"] = mean
        # Only labels 1..9 met minimum support and zero false positives on validation.
        if k <= 9 and mean >= 0.55 and minimum >= 0.50:
            extras[f"confirm_{k}"] = mean
    if "joint" in header:
        joint = header["joint"]
        if (not isinstance(joint, list) or len(joint) != len(LABELS)
                or any(type(x) not in (int, float) or not isfinite(x) for x in joint)):
            raise ValueError("INVALID_JOINT_READOUT")
        extras.update({f"joint_{k}": v for k, v in zip(LABELS, joint)})
    drift = header.get("wrist_drift")
    if drift is not None:
        if type(drift) not in (int, float) or not isfinite(drift) or drift < 0 or motion is not None:
            raise ValueError("INVALID_WRIST_SPAN")
        extras["wrist_drift"] = drift
    rhythm = header.get("rhythm")
    if rhythm is not None:
        if (motion is None or type(rhythm) is not list or len(rhythm) != 3
                or not all(type(x) in (int, float) and 0 <= x <= 1 for x in rhythm)):
            raise ValueError("INVALID_RHYTHM_EVIDENCE")
        extras["rhythm_floor_11"] = min(rhythm)
    extras.update(_view_features(header))
    return extras


def sustained_slow(extras, visible):
    """Resolve only an existing skeleton-positive finding. The two heads share a pose stream."""
    return (
        visible is not None and 0.90 <= visible <= 1
        and extras.get("skeleton_11") == 1
        and extras.get("motion_11", 0) >= 0.85
        and extras.get("rhythm_floor_11", 0) >= 0.80
    )


def original_changes(base, votes, extras, used, total):
    scores = [extras.get(f"roi_{k}") for k in LABELS]
    if all(v is None for v in scores) or not base or not total or total != used:
        return {}
    if not all(v is not None and isfinite(v) for v in scores):
        raise ValueError("LOCAL_INCOMPLETE")
    if not any(v >= (0.50 if k in votes else 0.70) for k, v in zip(LABELS, scores)):
        return {}
    result = {}
    for k, s in zip(LABELS, scores):
        threshold = 0.10 if k in base else 0.50 if k in votes else 0.70
        if (k in base) != (s >= threshold):
            result[k] = (max(0.0, min(1.0, s)), threshold)
    # Only supplement nonempty decisions. A vetoed label cannot be restored.
    candidates = [
        (extras.get(f"motion_{k}", 0), k)
        for k in (6, 11, 13)
        if k not in base and k not in result and extras[f"roi_{k}"] >= 0.25
    ]
    if candidates and set(base).symmetric_difference(result):
        evidence, label = max(candidates)
        if 0.70 <= evidence <= 1:
            result[label] = (evidence, 0.70)
    return result


def corroborate(result, base, extras, used, total, mobile, skeleton_flags):
    """Only recover a missing item with two agreeing sources and complete observations."""
    if total != 16 or used != 16 or not mobile:
        return result
    selected = set(base).symmetric_difference(result)
    if len(selected) not in (2, 3):
        return result
    # M5 can only speak for its five classes. Require independent local evidence.
    candidates = {
        k: (score, 0.90)
        for k, score in mobile.items()
        if k in (1, 2, 5, 7, 9) and k not in selected and k not in result
        and 0.90 <= score <= 1 and extras.get(f"local_vote_{k}") == 1
    }
    # Only the skeleton and its temporal check can support motion-only labels.
    temporal = {
        k: (extras[f"motion_{k}"], 0.85)
        for k in (6, 11, 13)
        if k in skeleton_flags and k not in selected and k not in result
        and 0.85 <= extras.get(f"motion_{k}", 0) <= 1 and extras.get(f"local_vote_{k}") == 1
    }
    if len(candidates) > 1 or len(temporal) > 1 or len(selected) + len(candidates) + len(temporal) > 4:
        return result
    return {**result, **candidates, **temporal}


def bridge(result, base, extras, used, total, skeleton, mobile, skeleton_flags):
    """Reconcile multi-label decisions with a second source of evidence."""
    if used != 16 or total != 16 or not mobile:
        return result
    selected = set(base).symmetric_difference(result)
    shared = (1, 2, 5, 7, 9)
    strong = {k for k in LABELS if extras.get(f"confirm_{k}", 0) >= 0.55}
    # An extra motion finding needs its own support when another motion
    # already explains the clip. Only withdraw supplemental votes.
    motion_labels = {6, 11, 13} & selected
    if len(motion_labels) > 1 and any(extras.get(f"motion_{k}", 0) >= 0.60 for k in motion_labels):
        weak = {
            k for k in motion_labels - set(base)
            if extras.get(f"motion_{k}", 1) < 0.30 and extras.get(f"mean_{k}", 1) < 0.55
        }
        if weak:
            result = {k: v for k, v in result.items() if k not in weak}
            result = corroborate(result, base, extras, used, total, mobile, skeleton_flags)
            selected = set(base).symmetric_difference(result)
    # Only accept one independently corroborated motion label. Never
    # reverse a veto, infer motion from missing hands or use a resized ROI.
    if not selected and not base and not result and not strong and not extras.get("supplement_only"):
        supported = {
            k: (extras[f"motion_{k}"], 0.80)
            for k in (6, 11, 13)
            if 0.80 <= extras.get(f"motion_{k}", 0) <= 1
            and extras.get(f"mean_{k}", 0) >= 0.80 and extras.get(f"floor_{k}", 0) >= 0.65
        }
        if len(supported) == 1:
            return supported
    if not selected:
        # Two stable local detections can survive an empty branch merge. Never
        # undo a prior veto or use reduced resolution for this route.
        if (
            not result and not base and len(strong) == 2 and not extras.get("supplement_only")
            and any(mobile.get(k, 0) >= 0.01 for k in strong & set(shared))
        ):
            return {k: (min(1.0, extras[f"confirm_{k}"]), 0.55) for k in strong}
        return result
    if len(selected) >= 4:
        return result
    missing = set(LABELS) - selected - result.keys()
    candidates = {}
    for k in missing:
        consensus = extras.get(f"mean_{k}", 0)
        floor = extras.get(f"floor_{k}", 0)
        # If the bilateral motion head abstains, require an observable
        # wrist and agreement from both joint and separate kernel fits.
        if (k == 13 and not extras.get("supplement_only") and "motion_13" not in extras
                and 0.06 <= extras.get("wrist_drift", 0) <= 0.5
                and consensus >= 0.55 and floor >= 0.30 and extras.get("joint_13", 0) >= 0.65):
            candidates[k] = (min(1.0, extras["joint_13"]), 0.65)
        elif k in (6, 11, 13) and k in skeleton_flags and len(selected) >= 2:
            motion = extras.get(f"motion_{k}", 0)
            if consensus >= 0.20 and 0.85 <= motion <= 1:
                candidates[k] = (motion, 0.85)
        elif k in shared and k in skeleton and k in mobile and mobile[k] >= 0.01:
            score, threshold = skeleton[k]
            # Near-positive skeleton plus a stable local vote.
            if score >= threshold - 0.05 and consensus >= 0.55 and floor >= 0.40:
                candidates[k] = (min(1.0, consensus), 0.55)
            # Three existing findings, at least two strong anchors, and all
            # local heads supporting the same unresolved shared category.
            elif len(selected) == 3 and len(strong & selected) >= 2 and floor >= 0.30:
                candidates[k] = (min(1.0, floor), 0.30)
    return {**result, **candidates} if len(candidates) == 1 else result


def revise(base, votes, extras, used, total, skeleton, mobile=None, skeleton_flags=()):
    from .consensus import extend

    changes = original_changes(base, votes, extras, used, total)
    if extras.get("supplement_only"):
        # Reduced detail must not veto a decision made on the full clip.
        changes = {k: v for k, v in changes.items() if k not in base}
    result = extend(changes, base, votes, extras, used, total, skeleton)
    result = corroborate(result, base, extras, used, total, mobile, skeleton_flags)
    result = bridge(result, base, extras, used, total, skeleton, mobile, skeleton_flags)
    return _view_changes(result, base, extras, used, total, skeleton_flags)


def near_joint(sk, rgb):
    """Require two near-positive branches for soft support, in their own score domains."""
    return {k for k in sk.keys() & rgb.keys() if min(sk[k], rgb[k]) >= -0.05}


def margins(branch):
    return {r["original_label_id"]: r["uncalibrated_score"] - r["threshold"] for r in branch["scores"]}


def check_local(raw, sk, rgb):
    audit = raw["conflict_v1"]
    base = audit["before_local"]
    if (
        any(type(i) is not int or i not in LABELS for i in base)
        or sorted(set(base)) != base
        or raw["local_review"] != rgb["local_review"]
        or raw["rgb_audit"] != rgb["rgb_audit"]
    ):
        raise ValueError("LOCAL_INCONSISTENT_SOURCE")
    votes = set(sk["predicted_original_label_ids"]) | set(rgb["predicted_original_label_ids"])
    votes |= near_joint(margins(sk), margins(rgb))
    quality = rgb["rgb_audit"]
    changes = revise(
        set(base),
        votes,
        local_features(rgb["local_review"]),
        quality["frames"],
        quality["requested_frames"],
        {r["original_label_id"]: (r["uncalibrated_score"], r["threshold"]) for r in sk["scores"]},
        {r["original_label_id"]: r["uncalibrated_score"] for r in rgb["scores"]},
        sk["predicted_original_label_ids"],
    )
    if set(base) ^ changes.keys() != set(raw["predicted_original_label_ids"]):
        raise ValueError("LOCAL_DECISION_MISMATCH")
    by_id = {r["original_label_id"]: r for r in raw["scores"]}
    for k, (s, t) in changes.items():
        r = by_id[k]
        if abs(r["uncalibrated_score"] - s) > 1e-6 or abs(r["threshold"] - t) > 1e-6:
            raise ValueError("LOCAL_SCORE_MISMATCH")
    flags = {f"switched_{k}": float(k in changes) for k in LABELS}
    local = local_features(rgb["local_review"])
    flags.update(local)
    # A withdrawn finding on which both branches agreed needs human review.
    if "view_0_9" in local and quality["frames"] == quality["requested_frames"] == 16:
        agreed = set(sk["predicted_original_label_ids"]) & set(rgb["predicted_original_label_ids"])
        for k in (1, 9):
            if k in agreed and k not in raw["predicted_original_label_ids"]:
                opposing = max(local[f"view_{j}_{k}"] for j in range(3))
                corroborated = any(
                    b in VIEW_IDS and min(local[f"view_{j}_{b}"] for j in range(3)) >= 0.35
                    for b in raw["predicted_original_label_ids"]
                )
                if opposing >= 0.10 or not corroborated:
                    flags[f"view_conflict_{k}"] = 1.0
    for row in rgb["scores"]:
        flags[f"mobile_{row['original_label_id']}"] = row["uncalibrated_score"]
    for row in sk["scores"]:
        if row["original_label_id"] == 6:
            flags["sk_score_6"] = row["uncalibrated_score"]
    for k in (6, 11, 13):
        flags[f"skeleton_{k}"] = float(k in sk["predicted_original_label_ids"])
    return flags
