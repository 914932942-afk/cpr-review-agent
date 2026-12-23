"""Recount the paired decisions with the Python standard library."""
import json
from pathlib import Path

def measure(rows, key):
    tp = fp = fn = exact = unsure = 0
    for row in rows:
        target = set(row["labels"])
        pred = set(row[key]["yes"])
        tp += len(target & pred)
        fp += len(pred - target)
        fn += len(target - pred)
        exact += int(pred == target)
        unsure += len(row[key]["u"])
    return dict(n=len(rows), groups=len({r["group"] for r in rows}), exact=exact,
                tp=tp, fp=fp, fn=fn, micro_f1=round(2*tp/(2*tp+fp+fn), 6) if tp else None,
                uncertain=unsure)

def check(path):
    data = json.loads(path.read_bytes())
    rows = data["pairs"]
    assert len(rows) == len({(r["index"], r["height"]) for r in rows}) == 255
    for height in [2160, 1080, 720]:
        subset = [r for r in rows if r["height"] == height and r["scope"] == "full"]
        assert len(subset) == (187 if height == 2160 else 26)
        if height != 2160:
            assert len({r["group"] for r in subset}) == 26
        for title, selected in [
            ("all", subset),
            ("3+", [r for r in subset if len(r["labels"]) >= 3]),
            ("normal", [r for r in subset if not r["labels"]]),
            ("extra", [r for r in subset if r["cohort"] == "extra_samples"]),
        ]:
            if not selected:
                continue
            old, new = (measure(selected, k) for k in ("v11", "v12"))
            print(height, title, old, new)
            assert new["exact"] >= old["exact"] and new["fp"] <= old["fp"]
        for r in subset:
            target = set(r["labels"])
            old, new = (set(r[k]["yes"]) for k in ("v11", "v12"))
            assert new - target <= old - target and target - new <= target - old
    partial = [r for r in rows if r["scope"] == "partial"]
    assert len(partial) == 16 and all(r["v11"] == r["v12"] for r in partial)


if __name__ == "__main__":
    check(Path(__file__).with_name("paired.json"))
