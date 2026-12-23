# -*- coding: utf-8 -*-
"""
模块05 区域掩码生成脚本
功能：
  1. 读取 keypoints .pkl（Alphapose，1920x1080，68关键点，前17为COCO顺序）
  2. 将 frame_dir 归一化为标注 path
  3. 只保留 clips.json 中的 1320 个 ch0 片段
  4. 关键点坐标归一化到 [0,1]
  5. 生成 CPR 关键区域的高斯掩码（手部/上肢/躯干）
  6. 输出 per-clip .npz + kp_index.json

用法：
  python region_mask.py
"""
import json
import pickle
from pathlib import Path

import numpy as np

RAW = Path(r"e:\Item\harness\998\ji\data\raw")
PROC = Path(r"e:\Item\harness\998\ji\data\processed")

# COCO 前17关键点：5/6 肩, 7/8 肘, 9/10 腕, 11/12 髋, 13/14 膝, 15/16 踝
# 17 头, 18 颈
REGIONS = {
    "hands": [9, 10],               # 手部（腕）——手位类错误
    "arms": [5, 6, 7, 8, 9, 10],    # 上肢（肩-肘-腕）——手臂弯曲/倾斜
    "torso": [11, 12, 17, 18],      # 躯干（髋+头+颈）——下蹲/站立/体态
}

GRID = 14       # 区域掩码分辨率（对应 stride-16 特征图）
SIGMA = 1.0     # 高斯核宽度（网格单元）

# 关键点坐标归一化尺度：CPR-Coach 视频为 4K (4096x2160)。
# 实测关键点 x∈[0,~4234] y∈[0,~2832]，与 4K 尺度一致（略溢出由 clamp 处理）。
# 注意：RGB 帧实际按 1080p (1920x1080) 存储，训练时需按实际 resize 方式对齐。
KPT_W = 4096.0
KPT_H = 2160.0


def normalize_frame_dir(fd: str) -> str:
    """keypoint frame_dir -> 标注 path"""
    if fd.startswith("CPR_"):
        return fd.replace("_BIG", "")
    if fd.startswith("SupC"):
        return "SupC14_Dataset/" + fd
    if fd.startswith("SupDC"):
        return "SupDC59_Dataset/" + fd
    if fd.startswith("SupMC"):
        return "SupMC15_Dataset/" + fd
    return fd


def render_region_masks(kp_norm, scores, region_indices, grid=GRID, sigma=SIGMA):
    """
    kp_norm: (T, 68, 2) 归一化坐标 [0,1]
    scores : (T, 68)    置信度
    返回   : (T, grid, grid) 该区域的高斯掩码（逐帧）
    """
    T = kp_norm.shape[0]
    yy, xx = np.mgrid[0:grid, 0:grid]
    mask = np.zeros((T, grid, grid), dtype=np.float32)
    for idx in region_indices:
        cx = kp_norm[:, idx, 0][:, None, None] * grid  # (T,1,1)
        cy = kp_norm[:, idx, 1][:, None, None] * grid
        s = scores[:, idx][:, None, None]
        g = np.exp(-((xx[None] - cx) ** 2 + (yy[None] - cy) ** 2) / (2 * sigma ** 2)) * s
        mask = np.maximum(mask, g)
    return mask


def main():
    clips = json.load(open(PROC / "clips.json", encoding="utf-8"))["clips"]
    clip_by_path = {c["path"]: c for c in clips}
    print("clips.json 片段数:", len(clips))

    out_dir = PROC / "clips"
    out_dir.mkdir(parents=True, exist_ok=True)

    pkl_files = [
        RAW / "Keypoints" / "train_keypoints.pkl",
        RAW / "Keypoints" / "test_keypoints.pkl",
        RAW / "Keypoints" / "all_errors_keypoints.pkl",
        RAW / "Keypoints" / "double_errors_keypoints.pkl",
    ]

    index = {}
    assigned = 0
    for pf in pkl_files:
        print("processing", pf.name, "...")
        with open(pf, "rb") as f:
            obj = pickle.load(f)
        for e in obj:
            path = normalize_frame_dir(e["frame_dir"])
            c = clip_by_path.get(path)
            if c is None or path in index:
                continue  # 非 ch0、已排除的深度片段，或已在其他 pkl 中出现过
            kp = e["keypoint"][0]          # (T, 68, 2)
            sc = e["keypoint_score"][0]    # (T, 68)
            T = kp.shape[0]

            # 归一化坐标 [0,1]（4K 尺度，截断到 [0,1]）
            kp_norm = np.stack(
                [kp[:, :, 0] / KPT_W, kp[:, :, 1] / KPT_H], axis=-1
            ).astype(np.float16)
            kp_norm = np.clip(kp_norm, 0.0, 1.0)

            # 生成区域掩码 (T, grid, grid) per region
            masks = {}
            for name, inds in REGIONS.items():
                masks[name] = render_region_masks(kp_norm, sc, inds).astype(np.float16)

            i = len(index)
            npz_path = out_dir / f"{i:05d}.npz"
            np.savez_compressed(
                npz_path,
                keypoint=kp_norm,            # (T,68,2) float16
                score=sc.astype(np.float16), # (T,68) float16
                **{k: v for k, v in masks.items()},
            )
            index[path] = {
                "idx": i,
                "npz": f"clips/{i:05d}.npz",
                "frames": T,
                "labels": c["labels"],
                "split": c["split"],
                "dataset": c["dataset"],
                "rec": c["rec"],
            }
            assigned += 1

    print("已生成掩码片段数:", assigned)

    with open(PROC / "kp_index.json", "w", encoding="utf-8") as f:
        json.dump({
            "regions": REGIONS,
            "grid": GRID,
            "sigma": SIGMA,
            "kpt_scale": [KPT_W, KPT_H],
            "clips": index,
        }, f, ensure_ascii=False, indent=2)

    print("已写出:", PROC / "kp_index.json")
    print("掩码目录:", out_dir)


if __name__ == "__main__":
    main()
