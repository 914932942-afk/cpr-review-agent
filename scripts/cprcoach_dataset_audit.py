"""Audit an extracted CPR-Coach dataset without changing the application.

The audit is intentionally label/read-only: it verifies that the public
annotation lists resolve to frame directories, that all four camera views are
paired, and that declared frame counts / labels are internally consistent.
It never creates a training split and never writes inside the dataset.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

LABELS = {
    0: "Correct",
    1: "Overlap Hands",
    2: "Clenching Hands",
    3: "Single Hand",
    4: "Bending Arms",
    5: "Tilting Arms",
    6: "Jump Pressing",
    7: "Squatting",
    8: "Standing",
    9: "Wrong Position",
    10: "Insufficient Pressing",
    11: "Slow Frequency",
    12: "Excessive Pressing",
    13: "Random Position Pressing",
}
LISTS = (
    "trainlist.txt",
    "testlist.txt",
    "all_errors_testlist.txt",
    "double_errors_testlist.txt",
    "triquad_errors_testlist.txt",
)
LINE = re.compile(r"^(?P<path>\S+)\s+(?P<frames>\d+)\s+(?P<labels>[-\d ]+)?$")


def parse_line(line: str) -> tuple[str, int, list[int]]:
    parts = line.strip().split()
    if len(parts) < 2:
        raise ValueError(f"Malformed annotation line: {line!r}")
    path, frames = parts[0], int(parts[1])
    labels = [int(value) for value in parts[2:]]
    return path, frames, labels


def audit(root: Path, selected_lists: tuple[str, ...] = LISTS) -> dict:
    ann = root / "ann"
    result = {
        "dataset_root": str(root),
        "annotation_lists": {},
        "label_names": LABELS,
        "errors": [],
        "views": {f"ch{i}": 0 for i in range(4)},
        "paired_four_view_samples": 0,
        "single_view_samples": 0,
    }
    path_meta: dict[str, tuple[int, tuple[int, ...]]] = {}
    all_paths: set[str] = set()
    for name in selected_lists:
        file = ann / name
        if not file.is_file():
            result["errors"].append(f"missing annotation list: {name}")
            continue
        counts = Counter()
        rows = 0
        invalid_labels = 0
        list_paths: set[str] = set()
        for raw in file.read_text(encoding="utf-8").splitlines():
            if not raw.strip():
                continue
            try:
                rel, declared, labels = parse_line(raw)
            except (ValueError, TypeError) as exc:
                result["errors"].append(f"{name}: {exc}")
                continue
            rows += 1
            counts.update(labels)
            if any(label not in LABELS for label in labels):
                invalid_labels += 1
            all_paths.add(rel)
            list_paths.add(rel)
            path_meta.setdefault(rel, (declared, tuple(labels)))
        result["annotation_lists"][name] = {
            "rows": rows,
            "unique_paths": len(list_paths),
            "label_frequency": dict(sorted(counts.items())),
            "invalid_label_rows": invalid_labels,
        }

    for rel, (declared, labels) in path_meta.items():
        directory = root / rel
        if not directory.is_dir():
            result.setdefault("missing_extracted_paths", []).append(rel)
            continue
        frames = sorted(directory.glob("*.jpg"))
        actual = len(frames)
        if actual != declared:
            result["errors"].append(f"frame count mismatch: {rel} declared={declared} actual={actual}")
        match = re.search(r"/(ch[0-3])$", rel.replace("\\", "/"))
        if match:
            result["views"][match.group(1)] += 1
            if match.group(1) == "ch0":
                siblings = [root / re.sub(r"/ch0$", f"/ch{i}", rel.replace("\\", "/")) for i in range(4)]
                if all(item.is_dir() for item in siblings):
                    sibling_counts = [len(list(item.glob("*.jpg"))) for item in siblings]
                    if len(set(sibling_counts)) != 1 or sibling_counts[0] != declared:
                        result["errors"].append(f"four-view frame mismatch: {rel} counts={sibling_counts}")
                    else:
                        result["paired_four_view_samples"] += 1
                else:
                    result["errors"].append(f"missing paired view: {rel}")

    result["missing_extracted_paths"] = result.get("missing_extracted_paths", [])
    result["resolved_annotated_paths"] = len(path_meta) - len(result["missing_extracted_paths"])
    result["single_view_samples"] = result["views"]["ch0"]
    result["unique_annotated_paths"] = len(path_meta)
    result["error_count"] = len(result["errors"])
    result["complete"] = not result["missing_extracted_paths"]
    result["passed"] = result["error_count"] == 0 and result["paired_four_view_samples"] > 0 and result["complete"]
    result["usable_extracted_subset_passed"] = result["error_count"] == 0 and result["paired_four_view_samples"] > 0
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--lists", nargs="+", choices=LISTS, default=list(LISTS))
    args = parser.parse_args()
    value = audit(args.dataset.resolve(), tuple(args.lists))
    text = json.dumps(value, indent=2, ensure_ascii=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    print(text, end="")
    raise SystemExit(0 if value["passed"] else 1)


if __name__ == "__main__":
    main()
