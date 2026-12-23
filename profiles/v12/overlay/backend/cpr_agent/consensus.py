"""Additional evidence shared by fusion and independent receipt verification."""

from math import isfinite
from .conflict_policy import logit, LABELS, SHARED


def paired(changes, base, votes, extras, used, total, skeleton):
    if not total or used != total or total != 16:
        return changes
    roi = [extras.get("roi_" + str(k)) for k in LABELS]
    if any(x is None or not isfinite(x) for x in roi):
        return changes
    if not base and not changes and 9 in votes and roi[8] >= 0.80 and max(roi[:8] + roi[9:]) < 0.45:
        return {9: (min(1.0, roi[8]), 0.80)}
    # A score above threshold can be excluded by the branch count cap.
    # Never override a local veto or remove a selected item. Allow at most
    # one temporal rescue and only when two other labels already survive.
    if (
        len(base) >= 2
        and 6 not in base
        and 6 not in changes
        and 6 in skeleton
        and not (set(changes) & base)
        and not set(changes) & {11, 13}
    ):
        motion = extras.get("motion_6", 0)
        s, t = skeleton[6]
        # A strong skeleton vote corroborated by the two local heads.
        if (
            logit(s) - logit(t) >= 1.5
            and 0.20 <= motion <= 1
            and roi[5] >= 0.25
            and motion * roi[5] > 0.25**2
        ):
            return {**changes, 6: (min(1.0, (motion * roi[5]) ** 0.5), 0.25)}
    return changes


def strong_hand(k, extras):
    return (
        k == 9
        and extras.get("review_9") == 1
        and extras.get("changed_9") == 0
        and extras.get("switched_9") == 0
        and extras.get("disagreement_9") == 1
        and extras.get("roi_9", 0) >= 0.90
    )


def primary(changes, base, votes, extras, used, total, skeleton):
    decision = paired(changes, base, votes, extras, used, total, skeleton)
    if not base or total != 16 or used != 16 or decision or not all(f"roi_{k}" in extras for k in LABELS):
        return decision
    missing = [k for k in LABELS if k not in base and f"confirm_{k}" in extras]
    if len(missing) == 1:
        k = missing[0]
        return {k: (min(1.0, extras[f"confirm_{k}"]), 0.55)}
    return decision


def confirm(k, extras):
    return (
        k in SHARED
        and extras.get(f"confirm_{k}", 0) >= 0.55
        and extras.get(f"disagreement_{k}") == 1
        and extras.get(f"changed_{k}") == 0
        and extras.get(f"review_{k}") in (0, 1)
        and extras.get(f"switched_{k}") == 0
    )

def extend(changes, base, votes, extras, used, total, skeleton):
    result = primary(changes, base, votes, extras, used, total, skeleton)
    if used != 16 or total != 16 or not all(f"roi_{k}" in extras for k in LABELS):
        return result
    selected = set(base).symmetric_difference(result)
    if len(selected) not in (2, 3):
        return result
    # Recover at most one omitted label. Never reintroduce a local veto.
    candidates = {}
    remaining = set(votes) - selected
    if not remaining.intersection(base) and len(remaining) == 1:
        k = next(iter(remaining))
        strength = extras.get(f"support_{k}", 0)
        if k in SHARED and strength >= 0.30:
            candidates[k] = (min(strength, 1.0), 0.30)
    # For a count-limited skeleton readout, require temporal support and a
    # strong positive log-odds margin even after the other labels changed.
    if 6 not in selected and 6 not in result and 6 in skeleton:
        s, t = skeleton[6]
        strength = extras.get("support_6", 0)
        if strength >= 0.45 and extras.get("motion_6", 0) >= 0.15 and logit(s) - logit(t) >= 2:
            candidates[6] = (min(strength, 1.0), 0.45)
    return {**result, **candidates} if len(candidates) == 1 else result
