"""Offline two-policy replay. No model accuracy or user outcomes are inferred."""

import json
import runpy
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1] / "workspaces/m5-cascade-v1"
MODULE = Path("experiments/m4_policy_v2")
policy = runpy.run_path(str(BASE / MODULE / "algorithm.py"))
TimingGuard = runpy.run_path(str(HERE / "overlay" / MODULE / "timing.py"))["TimingGuard"]
cfg = json.loads((HERE / "overlay/data/m4-exploration-v2/parameters.json").read_bytes())
data = json.loads((HERE / "timings.json").read_bytes())
full, short = policy["PATHS"]
labels = policy["LABELS"]


def observe(row, target, budget, allow, done):
    return dict(
        analysis_mode="adaptive",
        target_label_ids=target,
        remaining_budget_seconds=budget,
        allow_partial=allow,
        executed_actions=list(done),
        observed_tool_seconds=done,
        available_actions=list(policy["ACTIONS"].values()),
        available_profile_ids=[full, short],
        decoded_frames=row["frames"],
    )


def replay(adaptive, stress=False, sequential=True):
    out = dict(complete=0, partial=0, stopped=0, interrupted=0, over_budget=0)
    targets = [labels] if stress else [labels, [4], [1, 4], [7, 9], [3, 8, 11]]
    budgets = (
        [100, 120, 150, 180, 200, 230, 300, 900] if stress else [60, 100, 125, 150, 180, 200, 230, 300, 900]
    )
    for budget in budgets:
        guard = TimingGuard()
        for row in data["stress" if stress else "held"]:
            times = dict(zip(policy["PATHS"][full], row["seconds"], strict=True))
            for target in targets:
                for allow in [False] if stress else [False, True]:
                    used = {}
                    route = None
                    while True:
                        remaining = budget - sum(used.values())
                        if remaining < cfg["closing_reserve_seconds"]:
                            out["over_budget"] += 1
                            break
                        obs = observe(row, target, remaining, allow, used)
                        if route == short and not set(target) <= set(policy["BODY_LABELS"]):
                            obs["committed_partial_route"] = short
                        d = (
                            guard.decide(policy["choose"], obs, cfg)
                            if adaptive
                            else policy["choose"](obs, cfg)
                        )
                        route = d["profile_id"]
                        if route is None:
                            out["interrupted" if used else "stopped"] += 1
                            break
                        selected = d["audit"]["selected"]
                        assert not selected["partial_scope"] or allow
                        assert selected["upper_seconds"] + cfg["closing_reserve_seconds"] <= remaining
                        missing = selected["missing_tools"]
                        for s in missing[:1] if sequential else missing:
                            used[s] = times[s]
                        if "fusion.predict" in used:
                            if sum(used.values()) + cfg["closing_reserve_seconds"] > budget:
                                out["over_budget"] += 1
                            else:
                                out["partial" if selected["partial_scope"] else "complete"] += 1
                            break
    return out


if __name__ == "__main__":
    result = {
        k: {v: replay(v == "v11", k == "slow", k != "initial") for v in ("v10", "v11")}
        for k in ("initial", "replan", "slow")
    }
    print(json.dumps(result, indent=2))
    assert result["initial"]["v10"]["stopped"] == 150
    for k in ("initial", "replan"):
        row = result[k]["v11"]
        assert sum(row.values()) == 270 and row["stopped"] < 67.5
        assert not row["over_budget"] and not row["interrupted"]
    assert sum(result["slow"]["v11"].values()) == 56
    assert not result["slow"]["v11"]["over_budget"]
    path = HERE / "timing-results.json"
    if path.exists():
        assert json.loads(path.read_bytes()) == result
    else:
        path.write_bytes((json.dumps(result, indent=2) + "\n").encode())
