"""Compare a team clips.json with the V15 replay index. Never used during inference."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path


def recording(path):
    parts = path.replace("\\", "/").strip("/").split("/")
    if parts[0].startswith("Sup") and parts[0].endswith("_Dataset"):
        parts = parts[1:]
    if len(parts) < 3 or parts[-1] != "ch0":
        raise ValueError("Expected relative ch0 clip path")
    return sha256("/".join(parts).encode()).hexdigest()[:24]


def compare(clips, index):
    by_path, by_group = {}, defaultdict(set)
    for clip in clips:
        key = recording(clip["path"])
        split = clip["split"]
        if split not in {"train", "val", "test"} or key in by_path:
            raise ValueError("Invalid split or duplicate recording")
        by_path[key] = split
        if key in index["groups"]:
            by_group[index["groups"][key]].add(split)
    stats = {
        "rows": len(clips),
        "handover_count_matches": len(clips) == 578,
        "unknown_frame_groups": len(set(by_path) - index["groups"].keys()),
        "cross_split_frame_groups": sum(len(s) > 1 for s in by_group.values()),
    }
    for name, ids in index["pools"].items():
        exact = Counter(by_path.get(k, "absent") for k in ids)
        shared = Counter(split for k in ids for split in by_group[index["groups"][k]])
        stats[name] = {"n": len(ids), "exact": dict(exact), "shared_frame_including_exact": dict(shared)}
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clips", type=Path)
    args = parser.parse_args()
    data = args.clips.read_bytes()
    index = json.loads(Path(__file__).with_name("groups.json").read_bytes())
    print("Provided list SHA256", sha256(data).hexdigest())
    print(json.dumps(compare(json.loads(data)["clips"], index), indent=2))
    print("List comparison only. Match the list to the training log and checkpoint separately.")
