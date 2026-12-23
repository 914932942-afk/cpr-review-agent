# -*- coding: utf-8 -*-
"""
CPR-Coach 模块05 数据准备脚本
功能：
  1. 解析官方标注清单（trainlist/testlist/all_errors_testlist）
  2. 只保留单视角 ch0
  3. 排除两个深度相关标签（Insufficient Pressing=10, Excessive Pressing=12）
  4. 构建 11 类多标签样本
  5. 按录制分组划分 train/val/test（不泄漏）
  6. 输出 clips.json 与统计

用法：
  python prepare_data.py --ann_dir <ann目录> --out_dir <输出目录>
"""
import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

# 13 类错误（索引 1..13），0 = Correct
# ActionList.txt 顺序：0 Correct, 1 Overlap Hands, 2 Clenching Hands, 3 Single Hand,
# 4 Bending Arms, 5 Tilting Arms, 6 Jump Pressing, 7 Squatting, 8 Standing,
# 9 Wrong Position, 10 Insufficient Pressing, 11 Slow Frequency,
# 12 Excessive Pressing, 13 Random Position Pressing
CLASS_NAMES = [
    "Correct", "OverlapHands", "ClenchingHands", "SingleHand", "BendingArms",
    "TiltingArms", "JumpPressing", "Squatting", "Standing", "WrongPosition",
    "InsufficientPressing", "SlowFrequency", "ExcessivePressing", "RandomPosition",
]

# 深度相关标签（RGB 不可测，排除）
DEPTH_CLASSES = {10, 12}  # InsufficientPressing, ExcessivePressing

# 目标 5 类 = 仓库 RGB 范围（静态视觉类）；其余 6 类归骨架模块
TARGET_CLASSES = [1, 2, 5, 7, 9]   # OverlapHands, ClenchingHands, TiltingArms, Squatting, WrongPosition
SKELETON_CLASSES = {3, 4, 6, 8, 11, 13}  # SingleHand, BendingArms, JumpPressing, Standing, SlowFrequency, RandomPosition

# 单类清单 / 复合清单
SINGLE_LISTS = ["trainlist.txt", "testlist.txt"]
COMPOSITE_LISTS = ["all_errors_testlist.txt"]


def parse_line(line):
    """返回 (path, frames, labels[list])。chX 是 path 最后一段。"""
    parts = line.strip().split()
    if len(parts) < 3:
        return None
    path = parts[0]
    frames = int(parts[1])
    labels = [int(x) for x in parts[2:]]
    return path, frames, labels


def recording_key(path):
    """录制分组 key = 去掉最后一个 chX 段。"""
    return str(Path(path).parent)


def channel(path):
    return Path(path).name  # ch0 / ch1 / ch2 / ch3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ann_dir", default=r"e:\Item\harness\998\ji\data\raw\ann")
    ap.add_argument("--out_dir", default=r"e:\Item\harness\998\ji\data\processed")
    args = ap.parse_args()

    ann = Path(args.ann_dir)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # ---- 1. 解析所有清单 ----
    records = []  # (path, frames, labels, channel, rec_key)
    for fn in SINGLE_LISTS + COMPOSITE_LISTS:
        fp = ann / fn
        for line in fp.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            parsed = parse_line(line)
            if parsed is None:
                continue
            path, frames, labels = parsed
            records.append({
                "path": path,
                "frames": frames,
                "labels": labels,
                "channel": channel(path),
                "rec": recording_key(path),
                "src": fn,
            })

    print(f"总清单记录数（全部通道）: {len(records)}")

    # ---- 2. 只保留 ch0 ----
    ch0 = [r for r in records if r["channel"] == "ch0"]
    print(f"ch0 记录数: {len(ch0)}")

    # ---- 3. 构建 11 类多标签，并标记深度 ----
    clips = []
    depth_only_count = 0
    for r in ch0:
        target_labels = [l for l in r["labels"] if l in TARGET_CLASSES]
        depth_labels = [l for l in r["labels"] if l in DEPTH_CLASSES]
        skeleton_labels = [l for l in r["labels"] if l in SKELETON_CLASSES]
        # 仅含深度错误的片段（无 RGB 也无骨架错误）：整段移除
        if depth_labels and not (target_labels or skeleton_labels):
            depth_only_count += 1
            continue
        # 多热标签（5 维 RGB 类）
        hot = [0] * len(TARGET_CLASSES)
        for l in target_labels:
            hot[TARGET_CLASSES.index(l)] = 1
        clips.append({
            "path": r["path"],
            "frames": r["frames"],
            "labels": hot,
            "raw_labels": r["labels"],
            "rec": r["rec"],
            "dataset": Path(r["path"]).parts[0],
            "src": r["src"],
            "has_depth": bool(depth_labels),
            "is_correct": set(r["labels"]) <= {0},
        })

    print(f"ch0 保留片段（排除仅深度错误后）: {len(clips)}")
    print(f"仅深度错误被移除片段: {depth_only_count}")

    # 正确片段（is_correct 标记）
    correct_clips = [c for c in clips if c["is_correct"]]
    rgb_negative = [c for c in clips if sum(c["labels"]) == 0 and not c["is_correct"]]
    multi_clips = [c for c in clips if sum(c["labels"]) > 0]
    single_target = [c for c in multi_clips if sum(c["labels"]) == 1]
    multi_target = [c for c in multi_clips if sum(c["labels"]) >= 2]
    print(f"正确片段: {len(correct_clips)}")
    print(f"无RGB错误但含骨架/深度错误片段（RGB负样本）: {len(rgb_negative)}")
    print(f"含RGB错误片段: {len(multi_clips)}")
    print(f"  单RGB错误片段: {len(single_target)}")
    print(f"  多RGB错误片段: {len(multi_target)}")

    # 各类阳性样本数
    per_class_pos = Counter()
    for c in clips:
        for i, v in enumerate(c["labels"]):
            if v:
                per_class_pos[i] += 1
    print("各类阳性样本数（11类顺序）:")
    for i, cls in enumerate(TARGET_CLASSES):
        print(f"  {CLASS_NAMES[cls]:22s} : {per_class_pos.get(i, 0)}")

    # ---- 4. 划分（按录制分组，不泄漏）----
    groups = defaultdict(list)
    for c in clips:
        groups[c["rec"]].append(c)

    rec_ids = sorted(groups.keys())
    print(f"\n录制分组数: {len(rec_ids)}")

    # 固定种子随机打乱录制分组，再 8:1:1，保证可复现
    rng = random.Random(42)
    rng.shuffle(rec_ids)
    n = len(rec_ids)
    train_rec = set(rec_ids[: int(n * 0.8)])
    val_rec = set(rec_ids[int(n * 0.8): int(n * 0.9)])
    test_rec = set(rec_ids[int(n * 0.9):])

    split_of = {}
    for c in clips:
        if c["rec"] in train_rec:
            split_of[c["path"]] = "train"
        elif c["rec"] in val_rec:
            split_of[c["path"]] = "val"
        else:
            split_of[c["path"]] = "test"

    split_count = Counter(split_of.values())
    print(f"划分结果: {dict(split_count)}")

    # 各 split 的类别分布（按目标类统计阳性数）
    split_cls = {s: Counter() for s in ("train", "val", "test")}
    for c in clips:
        for i, v in enumerate(c["labels"]):
            if v:
                split_cls[split_of[c["path"]]][i] += 1
    print("各 split 各类阳性样本数（11类顺序）:")
    for s in ("train", "val", "test"):
        vals = [split_cls[s].get(i, 0) for i in range(len(TARGET_CLASSES))]
        print(f"  {s:5s}: {vals}")

    # ---- 5. 写出结果 ----
    output = {
        "target_classes": [CLASS_NAMES[i] for i in TARGET_CLASSES],
        "target_class_idx": TARGET_CLASSES,
        "depth_classes": sorted(DEPTH_CLASSES),
        "clips": clips,
    }
    # 给每个 clip 加上 split 字段
    for c in output["clips"]:
        c["split"] = split_of[c["path"]]

    with open(out / "clips.json", "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    print(f"\n已写出: {out / 'clips.json'}")


if __name__ == "__main__":
    main()
