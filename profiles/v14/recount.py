"""Report exact set matching, strict matching, error counts and review burden."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def stats(rows, model):
    exact = strict = tp = fp = fn = pending = lost = 0
    for row in rows:
        ref = set(row["labels"])
        target = row[model]
        labels = set(target["yes"])
        unsure = set(target["u"])
        if labels & unsure:
            raise ValueError("Overlapping review states")
        exact += labels == ref
        strict += labels == ref and not unsure
        lost += labels != ref and set(row["v12"]["yes"]) == ref
        pending += len(unsure)
        tp += len(labels & ref)
        fp += len(labels - ref)
        fn += len(ref - labels)
    print(f"  {model} exact {exact}/{len(rows)}, strict {strict}/{len(rows)}, "
          f"FP {fp}, FN {fn}, pending {pending}, micro-F1 {2*tp/(2*tp+fp+fn):.2%}, "
          f"lost vs V12 {lost}")


def main():
    data = json.loads((ROOT / "paired.json").read_bytes())
    for version in ("v12", "v13", "v14"):
        file = "pipeline-manifest.json" if version == "v14" else "paired.json"
        if hashlib.sha256((ROOT.parent / version / file).read_bytes()).hexdigest() != data[version]:
            raise ValueError(f"{version} reference changed")
    old, first = [json.loads((ROOT.parent / v / "paired.json").read_bytes())["pairs"]
                  for v in ("v12", "v13")]
    dev = []
    seen = set()
    for a, b, c in zip(old, first, data["replay"], strict=True):
        key = c["index"], c["height"]
        if key in seen or any((r["index"], r["height"]) != key for r in (a, b)):
            raise ValueError(f"Unmatched or duplicate index {key}")
        seen.add(key)
        dev.append(dict(a, v13=dict(yes=b["final"], u=b["u"]), v14=c))
    groups = {}
    for row in dev:
        key = f'{row["height"]}p / {row["scope"]}'
        groups.setdefault(key, []).append(row)
        if key == "2160p / full" and len(row["labels"]) >= 3:
            groups.setdefault("2160p / full, three or more", []).append(row)
    extra = data["additional"]
    if len(extra) != 16 or len({r["index"] for r in extra}) != 16:
        raise ValueError("Incomplete additional sample")
    groups["additional / supported labels only"] = extra
    for key, rows in groups.items():
        print(key)
        for version in ("v12", "v13", "v14"):
            stats(rows, version)


if __name__ == "__main__":
    main()
