"""Corroborate branch decisions, then verify evidence before changing review states."""

from .consensus import confirm, strong_hand

from .conflict_policy import LABELS, M2, M3, SHARED, arbitrate, assess_state
from .modules.baselines import prediction_from_arrays
from .modules.contracts import LABEL_IDS, RGB_LABEL_IDS, Assessment, MLResult


class ConflictFusion:
    def __init__(self, base):
        self.base = base

    def fuse(self, request):
        result = self.base.fuse(request)
        s, r = request.skeleton.arrays, request.rgb.arrays
        if tuple(LABEL_IDS) != LABELS or tuple(RGB_LABEL_IDS) != SHARED:
            raise ValueError("M2_LABEL_ORDER_CHANGED")
        q = request.quality
        arrays = {key: value.copy() for key, value in result.arrays.items()}
        selected, review = arbitrate(
            s["scores"][0],
            s["thresholds"][0],
            s["eligible"][0],
            r["scores"][0],
            r["thresholds"][0],
            r["eligible"][0],
            r["hand_override"][0],
            s["scores"][0, 11] < r["normal_veto_threshold"][0],
            arrays["predictions"][0],
            int(s["predicted_count"][0]),
            q.rgb_usable_samples,
            q.rgb_requested_samples,
        )
        before = set(result.prediction.flagged_label_ids)
        for k in before ^ selected:
            i = LABELS.index(k)
            for key in ("scores", "thresholds", "eligible"):
                arrays[key][0, i] = s[key][0, i]
            arrays["predictions"][0, i] = k in selected
        from .review_policy import revise, near_joint

        prior = set(selected)
        votes = set(request.skeleton.prediction.flagged_label_ids) | set(
            request.rgb.prediction.flagged_label_ids
        )

        def margins(p):
            return {k: v - p.thresholds[k] for k, v in p.scores.items()}

        votes |= near_joint(margins(request.skeleton.prediction), margins(request.rgb.prediction))
        changes = revise(
            prior,
            votes,
            q.extras,
            q.rgb_usable_samples,
            q.rgb_requested_samples,
            {
                k: (s, request.skeleton.prediction.thresholds[k])
                for k, s in request.skeleton.prediction.scores.items()
            },
            request.rgb.prediction.scores,
            request.skeleton.prediction.flagged_label_ids,
        )
        for k, (score, cut) in changes.items():
            i = LABELS.index(k)
            arrays["scores"][0, i] = score
            arrays["thresholds"][0, i] = cut
            arrays["predictions"][0, i] = arrays["eligible"][0, i] = k not in prior
            review.discard(k)
        selected = prior.symmetric_difference(changes)
        if changes:
            arrays["predicted_count"][0] = len(selected)
        audit = dict(
            before_local=sorted(prior),
            algorithm=M2,
            before=sorted(before),
            promoted=sorted(selected - before),
            removed=sorted(before - selected),
            review=sorted(review),
        )
        return MLResult(
            prediction_from_arrays(request, arrays, LABEL_IDS, "predictions"),
            arrays,
            {**result.audit, "conflict_v1": audit},
        )


def extra_flags(raw):
    """Only invoked after controller verification of both branch receipts."""
    marker = raw.get("module_executions", {}).get("M2", {}).get("implementation_id")
    if marker != M2:
        return {}
    a = raw.get("conflict_v1") or {}
    if a.get("algorithm") != M2:
        raise ValueError("M3_MISSING_ARBITRATION")
    before, after = set(a["before"]), set(raw["predicted_original_label_ids"])
    changed, review = before ^ after, set(a["review"])
    if (
        not before <= set(LABELS)
        or not after <= set(LABELS)
        or not (before ^ set(a["before_local"]) | review) <= set(SHARED)
        or changed & review
        or sorted(before - after) != a["removed"]
        or sorted(after - before) != a["promoted"]
    ):
        raise ValueError("M3_INCONSISTENT_ARBITRATION")
    return {
        f"{name}_{label}": float(label in group)
        for name, group in (("review", review), ("changed", changed))
        for label in SHARED
    }


class ConflictReview:
    def __init__(self, base):
        self.base = base

    def assess(self, request):
        # Skip the old RGB calibrator on switched evidence by withholding its
        # required disagreement feature. The raw decision remains auditable.
        extras = request.quality.extras
        filtered = dict(extras)
        for k in SHARED:
            if extras.get(f"changed_{k}") == 1:
                filtered.pop(f"disagreement_{k}", None)
        quality = request.quality.model_copy(update={"extras": filtered})
        switches = {k for k in request.target_label_ids if extras.get(f"switched_{k}") == 1}
        original = [k for k in request.target_label_ids if k not in switches]
        old = self.base.assess(request.model_copy(update={"quality": quality, "target_label_ids": original}))
        states = dict(old.states)
        probabilities = dict(old.calibrated_probabilities)
        for label in SHARED:
            if label not in states or states[label] == "not_evaluated":
                continue
            changed = extras.get(f"changed_{label}")
            review = extras.get(f"review_{label}")
            if changed not in (0, 1) or review not in (0, 1):
                states[label] = "uncertain"
                probabilities.pop(label, None)
                continue
            if changed:
                states[label] = "uncertain"
                used = quality.rgb_usable_samples
                total = quality.rgb_requested_samples
                if (
                    total
                    and used is not None
                    and 0.5 <= used / total <= 1
                    and extras.get(f"disagreement_{label}") == 1
                ):
                    flagged = request.predictions[0].flagged_label_ids
                    states[label] = "model_flagged" if label in flagged else "not_flagged"
            states[label] = assess_state(states[label], review)
            # v1 was fitted on the previous score source. Never publish its
            # probabilities for switched sources or unresolved disagreements.
            if changed or review:
                probabilities.pop(label, None)
        for k in switches:
            probabilities.pop(k, None)
            if not request.predictions or k not in request.predictions[0].supported_label_ids:
                states[k] = "not_evaluated"
            elif (
                not quality.rgb_requested_samples
                or quality.rgb_requested_samples != quality.rgb_usable_samples
                or quality.pose_visible_fraction is None
                or quality.pose_visible_fraction < 0.50
            ):
                states[k] = "uncertain"
            else:
                states[k] = (
                    "model_flagged" if k in request.predictions[0].flagged_label_ids else "not_flagged"
                )
        # Only reconsider a flag already emitted by M2. Never transfer an old
        # calibrated probability to a result changed by local evidence.
        if (
            request.predictions
            and quality.rgb_requested_samples
            and quality.rgb_requested_samples == quality.rgb_usable_samples
            and quality.pose_visible_fraction is not None
            and 0.50 <= quality.pose_visible_fraction <= 1
        ):
            pred = request.predictions[0]
            for k in original:
                if (
                    states.get(k) != "uncertain"
                    or k not in pred.flagged_label_ids
                    or k not in pred.supported_label_ids
                    or (k in SHARED and extras.get(f"disagreement_{k}") not in (0, 1))
                ):
                    continue
                local = (
                    extras.get(f"roi_{k}", 0) >= 0.70
                    and not extras.get(f"changed_{k}")
                    and (not extras.get(f"review_{k}") or strong_hand(k, extras))
                )
                corroborated = quality.rgb_requested_samples == 16 and (
                    confirm(k, extras)
                    or (
                        k not in SHARED
                        and k in old.calibrated_probabilities
                        and quality.pose_visible_fraction >= 0.90
                        and extras.get(f"confirm_{k}", 0) >= 0.70
                        and extras.get(f"switched_{k}") == 0
                    )
                )
                if local or corroborated:
                    states[k] = "model_flagged"
                    probabilities.pop(k, None)
        from .review_policy import sustained_slow

        # Only reconsider flags with real, complete observations. If a
        # confident RGB negative conflicts with a weak local estimate,
        # retain the raw decision for inspection but defer the final call.
        if (
            request.predictions and quality.rgb_requested_samples == quality.rgb_usable_samples == 16
            and quality.pose_visible_fraction is not None and 0.5 <= quality.pose_visible_fraction <= 1
        ):
            pred = request.predictions[0]
            for k in request.target_label_ids:
                if k not in pred.flagged_label_ids or k not in pred.supported_label_ids:
                    continue
                mean = extras.get(f"mean_{k}")
                floor = extras.get(f"floor_{k}")
                if mean is None or floor is None:
                    continue
                if (
                    k in SHARED and states.get(k) == "model_flagged"
                    and extras.get(f"mobile_{k}", 1) < 0.01 and mean < 0.65
                    and extras.get(f"disagreement_{k}") == 1
                ):
                    states[k] = "uncertain"
                    probabilities.pop(k, None)
                if (k == 11 and states.get(k) == "uncertain"
                        and len(request.predictions) == 1
                        and sustained_slow(extras, quality.pose_visible_fraction)):
                    states[k] = "model_flagged"
                    probabilities.pop(k, None)
                if (
                    k in (6, 11, 13) and states.get(k) == "uncertain"
                    and extras.get(f"skeleton_{k}") == 1
                    and mean >= 0.55 and floor >= 0.30
                    and (extras.get(f"motion_{k}", 0) >= 0.85 or (mean >= 0.65 and floor >= 0.40))
                ):
                    states[k] = "model_flagged"
                    probabilities.pop(k, None)
        # A weak jump score alone can leave many clear negatives unresolved.
        # Require three measured negatives and full coverage. Missing motion
        # evidence, low visibility and positive branch votes remain unresolved.
        if (
            states.get(6) == "uncertain"
            and len(request.predictions) == 1
            and 6 in request.predictions[0].supported_label_ids
            and 6 not in request.predictions[0].flagged_label_ids
            and quality.rgb_requested_samples == quality.rgb_usable_samples == 16
            and quality.pose_visible_fraction is not None and 0.90 <= quality.pose_visible_fraction <= 1
            and extras.get("skeleton_6") == 0
            and extras.get("switched_6") == 0
            and extras.get("mean_6", 1) <= 0.20
            and extras.get("roi_6", 1) <= 0.25
            and 0 <= extras.get("motion_6", 1) <= 0.25
            and (extras.get("sk_score_6", 1) < 0.35 or extras.get("mean_6", 1) <= 0.05)
        ):
            states[6] = "not_flagged"
            probabilities.pop(6, None)
        # The old RGB calibrator is not valid for the MobileNet score distribution.
        for k in SHARED:
            probabilities.pop(k, None)
        for k in (1, 9):
            if extras.get(f"view_conflict_{k}") and states.get(k) == "not_flagged":
                states[k] = "uncertain"
                probabilities.pop(k, None)
        return Assessment(
            states=states,
            source_prediction_ids=old.source_prediction_ids,
            calibration_profile=M3,
            calibrated_probabilities=probabilities,
            calibration_status="calibrated" if probabilities else "uncalibrated",
        )
