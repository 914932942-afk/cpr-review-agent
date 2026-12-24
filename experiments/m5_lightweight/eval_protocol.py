# -*- coding: utf-8 -*-
"""
严格无泄漏评估协议（修正 sweep_thresh.py 的测试集扫阈值泄漏）：
  1) 阈值只在 val 上选择（全局阈值，非逐类）；
  2) test 只用选定阈值评一次；
  3) 同时报告 macro-F1、mAP（阈值无关）、逐类 F1（带正样本数）、
     Correct 误报率（Wilson 95% CI）、参数量、推理耗时。

用法：
  python eval_protocol.py
"""
import json
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
import cfg
from cpr_dataset import CPRDataset
from model import CPRNet
from m5_metrics import per_class_f1, average_precision, wilson_ci, count_params, measure_latency

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
THRESHS = [0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]

MODELS = [
    # (name, backbone, temporal, filename) —— 5 类 RGB 口径
    ("DINOv2-small + linear (22M)",    "dino_small", "avg", "student_dino.pt"),
    ("DINOv2-small fine-tuned (22M)",  "dino_small_ft", "avg", "student_dino_ft.pt"),
    ("M0 baseline (MV2 2.23M)",        "mobilenet_v2", "avg", "student_m0_578_5c.pt"),
    ("Tiny M0 (w0.35 0.40M)",          "mobilenet_v2_w035", "avg", "student_tiny035_m0.pt"),
    ("Tiny logit-distill (w0.35)",     "mobilenet_v2_w035", "avg", "student_tiny035_logit.pt"),
    ("Tiny region-distill (w0.35)",    "mobilenet_v2_w035", "avg", "student_tiny035_region.pt"),
]


def macro_f1_at(probs, tgts, th):
    p, r, f1, mf1 = per_class_f1(probs, tgts, thresh=th)
    return mf1, p, r, f1


def collect(backbone, temporal, ckpt, split):
    model = CPRNet(backbone, temporal=temporal).to(DEVICE)
    model.load_state_dict(torch.load(ckpt, map_location=DEVICE, weights_only=True))
    model.eval()
    ds = CPRDataset(split)
    dl = DataLoader(ds, batch_size=cfg.BATCH_SIZE, shuffle=False, num_workers=cfg.NUM_WORKERS)
    probs, tgts = [], []
    with torch.no_grad():
        for rgb, _m, labels in dl:
            logit, _ = model(rgb.to(DEVICE))
            probs.append(torch.sigmoid(logit).cpu().numpy())
            tgts.append(labels.numpy())
    correct = np.array([bool(c["is_correct"]) for c in ds.items])
    return np.concatenate(probs), np.concatenate(tgts), correct


def main():
    print(f"device={DEVICE}  THRESHS={THRESHS}")
    print("=" * 100)

    for name, backbone, temporal, fn in MODELS:
        ckpt = os.path.join(cfg.PROCESSED, fn)
        if not os.path.exists(ckpt):
            print(f"[skip] {name}: {fn} not found")
            continue

        val_p, val_t, _ = collect(backbone, temporal, ckpt, "val")
        # 1) select threshold on VAL only
        best_th, best_val = -1, -1.0
        for th in THRESHS:
            mf1, *_ = macro_f1_at(val_p, val_t, th)
            if mf1 > best_val:
                best_val, best_th = mf1, th

        # 2) evaluate TEST once at val-selected threshold
        test_p, test_t, test_correct = collect(backbone, temporal, ckpt, "test")
        mf1, prec, rec, f1 = macro_f1_at(test_p, test_t, best_th)

        # mAP (threshold-free)
        aps = [average_precision(test_p[:, i], test_t[:, i]) for i in range(cfg.NUM_CLASSES)]
        mAP = float(np.mean(aps))

        # Correct false-alarm rate（用 is_correct，而非"无 RGB 错误"）
        correct = test_correct
        n_correct = int(correct.sum())
        flagged = int((test_p[correct].max(axis=1) > best_th).sum()) if n_correct else 0
        lo, hi = wilson_ci(flagged, n_correct)

        # params + latency
        model = CPRNet(backbone, temporal=temporal).to(DEVICE)
        model.load_state_dict(torch.load(ckpt, map_location=DEVICE, weights_only=True))
        params = count_params(model)
        sample_rgb, _, _ = CPRDataset("test")[0]
        lat, lat_std = measure_latency(model, sample_rgb, DEVICE, n=20)
        del model
        torch.cuda.empty_cache()

        print(f"\n### {name}  [{backbone}]")
        print(f"    val macro-F1 @best_thr={best_th:.2f} = {best_val:.4f}")
        print(f"    TEST macro-F1 @{best_th:.2f} = {mf1:.4f}   |  mAP = {mAP:.4f}")
        print(f"    params={params:.2f}M  latency={lat:.2f}+-{lat_std:.2f} ms/clip")
        print(f"    Correct clips: {flagged}/{n_correct} flagged  (95% CI {lo:.1%}-{hi:.1%})")
        print(f"    per-class F1 @{best_th:.2f} (class : prec / rec / F1 / #pos):")
        names = json.load(open(os.path.join(cfg.PROCESSED, "clips.json"), encoding="utf-8"))["target_classes"]
        for i, nm in enumerate(names):
            npos = int(test_t[:, i].sum())
            print(f"      {nm:20s} {prec[i]:.3f} {rec[i]:.3f} {f1[i]:.3f}  n={npos}")

    print("\n" + "=" * 100)
    print("NOTE: threshold selected on val only; test evaluated once. Verify split provenance separately.")


if __name__ == "__main__":
    main()
