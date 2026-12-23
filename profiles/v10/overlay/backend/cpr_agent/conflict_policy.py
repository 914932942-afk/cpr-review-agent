"""Count-constrained arbitration for shared CPR labels. No labels from the dataset at runtime."""

from math import isfinite, log

M2 = "consensus-fusion-v10"
M3 = "consensus-review-v5"
LABELS = (1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 13)
SHARED = (1, 2, 5, 7, 9)


def logit(value):
    if not isfinite(value) or not 0 <= value <= 1:
        raise ValueError("M2_INVALID_PROBABILITY_DOMAIN")
    x = max(1e-7, min(1 - 1e-7, float(value)))
    return log(x / (1 - x))


def arbitrate(sk, st, sf, rg, rt, rf, override, gate, pred, count, used, total):
    """Treat the count as a budget for additions, never as a quota."""
    base = {k for i, k in enumerate(LABELS) if pred[i]}
    selected = set(base)
    add, drop, review = [], [], set()
    if used is None or total is None:
        return selected, review
    if not 0 <= used <= total or total <= 0 or count < 0:
        raise ValueError("M2_INVALID_BUDGET")
    anchors = {k for i, k in enumerate(LABELS) if sf[i] and k in base}
    for j, k in enumerate(SHARED):
        i = LABELS.index(k)
        a = logit(sk[i]) - logit(st[i])
        b = logit(rg[j]) - logit(rt[j])
        if k not in base and sf[i] and not rf[j]:
            if (gate or override[j]) and a >= 1.5 and -1 <= b < 0 and used / total >= 0.75:
                add.append((a + b, k))
            if a >= 1.5 and b >= -2:
                review.add(k)
        if k in base and rf[j] and not sf[i] and a <= -1.5 and b >= 0:
            # Protect isolated specialist calls and observed hand overrides.
            if anchors and not override[j] and (b <= 0.75 or a <= -3 and -a >= 1.5 * b):
                drop.append((a + b, k))
            if len(base) > 1 and (not override[j] or len(base) > count + 1) and (b <= 0.75 or -a >= 1.5 * b):
                review.add(k)
        if sf[i] and rf[j] and k not in base:
            review.add(k)
    drop.sort(reverse=True)
    while drop and len(selected) > max(1, count):
        selected.remove(drop.pop()[1])
    for _, k in sorted(add, reverse=True):
        if len(selected) == count and drop:
            selected.remove(drop.pop()[1])
        if len(selected) < count:
            selected.add(k)
    # A free slot does not require a second finding. Reconsider only original
    # RGB-only calls when an independent skeleton-backed finding survives.
    if gate and count >= 1 and used == total and any(
        sf[i] and k in selected for i, k in enumerate(LABELS)
    ):
        for j, k in enumerate(SHARED):
            i = LABELS.index(k)
            if k not in base or k not in selected or override[j] or sf[i] or not rf[j]:
                continue
            a = logit(sk[i]) - logit(st[i])
            b = logit(rg[j]) - logit(rt[j])
            if a <= -3 and 0 <= b <= 0.75:
                selected.remove(k)
    return selected, review - (selected ^ base)


def assess_state(state, review):
    return "uncertain" if review and state != "not_evaluated" else state
