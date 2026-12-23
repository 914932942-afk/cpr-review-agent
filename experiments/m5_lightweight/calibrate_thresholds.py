# -*- coding: utf-8 -*-
"""
为 M5 蒸馏学生计算「val 上无泄漏」的全局阈值，写出 thresholds.json（仓库 M3 会用它做决策门限）。

用法（在本机 ML 环境，非 Web .venv）：
  python calibrate_thresholds.py [checkpoint.pt] [out.json]

阈值只在 val 上选择，test 不参与 —— 与仓库 public_rgb_protocol 一致。
"""
import json
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "module05_rgb"))
import cfg
from cpr_dataset import CPRDataset
from model import CPRNet
from eval import per_class_f1

THRESHS = [0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]


def main():
    ckpt = sys.argv[1] if len(sys.argv) > 1 else os.path.join(cfg.PROCESSED, "student_region_s0.pt")
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(cfg.PROCESSED, "thresholds.json")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = CPRNet("mobilenet_v2").to(dev)
    model.load_state_dict(torch.load(ckpt, map_location=dev))
    model.eval()

    ds = CPRDataset("val")
    dl = DataLoader(ds, batch_size=cfg.BATCH_SIZE, shuffle=False, num_workers=0)
    probs, tgts = [], []
    with torch.no_grad():
        for rgb, _m, labels in dl:
            logit, _ = model(rgb.to(dev))
            probs.append(torch.sigmoid(logit).cpu().numpy())
            tgts.append(labels.numpy())
    probs, tgts = np.concatenate(probs), np.concatenate(tgts)

    best_th, best_f1 = 0.5, -1.0
    for th in THRESHS:
        *_, mf1 = per_class_f1(probs, tgts, thresh=th)
        print(f"  val thr={th:.2f} -> macro-F1 {mf1:.4f}")
        if mf1 > best_f1:
            best_th, best_f1 = th, mf1

    payload = {"default": best_th, "normal_veto_threshold": 0.5, "val_macro_f1": best_f1, "ckpt": ckpt}
    with open(out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"wrote {out}: {payload}")


if __name__ == "__main__":
    main()
