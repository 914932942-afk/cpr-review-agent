"""Recount M3 flagged-set matches from anonymised V12/V13 paired decisions."""
import hashlib
import json
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent


def main():
    v12 = (ROOT.parent / "v12/paired.json").read_bytes()
    data = json.loads((ROOT / "paired.json").read_bytes())
    if hashlib.sha256(v12).hexdigest() != data["v12_pairs_sha256"]:
        raise ValueError("V12 reference changed")
    rows = []
    seen = set()
    for ref, run in zip(json.loads(v12)["pairs"], data["pairs"], strict=True):
        key = run["index"], run["height"]
        if key in seen or key != (ref["index"], ref["height"]):
            raise ValueError(f"Duplicate or unmatched video {key}")
        seen.add(key)
        rows.append(dict(run, labels=ref["labels"], scope=ref["scope"],
                         v12=ref["v12"]["yes"], group=ref["group"]))

    for height, scope, minimum in [(2160, "full", 0), (2160, "full", 3),
                                   (1080, "full", 0), (720, "full", 0), (2160, "partial", 0)]:
        selected = [r for r in rows if r["height"] == height and r["scope"] == scope
                    and len(r["labels"]) >= minimum]
        print(height, scope, f">={minimum}", "groups", len({r["group"] for r in selected}))
        correct = {}
        for model in ("v12", "direct8", "direct16", "final"):
            tp = fp = fn = 0
            correct[model] = set()
            for row in selected:
                truth, pred = set(row["labels"]), set(row[model])
                tp += len(truth & pred)
                fp += len(pred - truth)
                fn += len(truth - pred)
                if truth == pred:
                    correct[model].add(row["index"])
            print(f"  {model}: {len(correct[model])}/{len(selected)}, TP={tp} FP={fp} FN={fn}"
                  f" micro-F1={2*tp/(2*tp+fp+fn):.2%}")
        print("  gained", sorted(correct["final"] - correct["v12"]),
              "lost", sorted(correct["v12"] - correct["final"]))
    times = data["m5_seconds_mib"]
    for version in ("v12", "v13"):
        print(version, "M5 median seconds / median peak allocated MiB",
              *(median(t[version][j] for t in times) for j in (0, 1)))


if __name__ == "__main__":
    main()
