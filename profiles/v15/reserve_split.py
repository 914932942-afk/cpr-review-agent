"""Prepare a separate M5 retraining list. No media copied or deployed assets changed."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

from audit_split import compare, recording


def reserve(data, index):
    groups = index["groups"]
    held = {groups[k] for k in index["pools"]["all_recordings"]}
    buckets = defaultdict(list)
    counts = Counter()
    seen = set()
    for clip in data["clips"]:
        key = recording(clip["path"])
        if key in seen:
            raise ValueError("Repeated recording")
        seen.add(key)
        if key not in groups:
            counts["no_frame_index"] += 1
        elif groups[key] in held:
            counts["reserved_replay"] += 1
        else:
            buckets[groups[key]].append(clip)

    def order(g):
        return sha256(("CSIT998-M5-reserve-1/" + g).encode()).digest()

    n = len(buckets)
    if n < 10:
        raise ValueError("Too few distinct groups")
    rows = []
    for i, group in enumerate(sorted(buckets, key=order)):
        split = "train" if i < n * 8 // 10 else "val" if i < n * 9 // 10 else "test"
        rows.extend(dict(c, split=split) for c in buckets[group])
        counts[split] += len(buckets[group])
    audit = compare(rows, index)
    if audit["cross_split_frame_groups"] or audit["all_recordings"]["shared_frame_including_exact"]:
        raise ValueError("Partition leakage")
    for split in ("train", "val", "test"):
        subset = [c["labels"] for c in rows if c["split"] == split]
        if not subset or any(len(labels) != 5 for labels in subset):
            raise ValueError("Expected five labels")
        if any(set(col) != {0, 1} for col in zip(*subset)):
            raise ValueError("Insufficient class coverage in " + split)
    return dict(data, clips=rows), counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    idx = json.loads(Path(__file__).with_name("groups.json").read_bytes())
    result, report = reserve(json.loads(args.input.read_bytes()), idx)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(dict(report))
