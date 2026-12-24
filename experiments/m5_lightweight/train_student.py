# -*- coding: utf-8 -*-
"""
模块05 训练脚本（学生 + 区域引导蒸馏）

支持：
  --temporal avg|conv1d|attn        时序聚合方式（学生与教师统一）
  --teacher-backbone / --teacher-ckpt   特征教师（默认 ResNet-50 + cfg.TEACHER_CKPT）
  --logit-teacher-backbone / --logit-teacher-ckpt  可选：logit 教师与特征教师分离
      （例如特征蒸馏用 ResNet-50、logit 蒸馏用排序更好的 M0，避免 mAP 退化）
  --lambda-feat / --lambda-logit / --tau / --no-region / --no-quality-gate

用法：
  python train_student.py --epochs 20 --lambda-feat 0 --lambda-logit 0 --out student_m0.pt
  python train_student.py --temporal attn --lambda-feat 0 --lambda-logit 0 --out student_m0_attn.pt
  python train_student.py --teacher-backbone mobilenet_v2 --teacher-ckpt data/processed/student_m0_s0.pt \
      --lambda-feat 0 --lambda-logit 0.5 --tau 2 --out student_selfdistill.pt
  python train_student.py --logit-teacher-backbone mobilenet_v2 \
      --logit-teacher-ckpt data/processed/student_m0_s0.pt \
      --lambda-feat 0.05 --lambda-logit 0.5 --tau 2 --out student_dual_region.pt
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import cfg
from cpr_dataset import CPRDataset
from distill_loss import RegionGuidedDistillLoss
from model import CHANNELS, CPRNet


def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)


def check_data_available():
    root = Path(cfg.DATA_ROOT)
    if not root.exists():
        return False
    return any(root.rglob("*.jpg")) or any(root.rglob("*.png"))


@torch.no_grad()
def macro_f1(pred, target, thresh=0.5):
    pred = (pred > thresh).float()
    tp = (pred * target).sum(0)
    fp = (pred * (1 - target)).sum(0)
    fn = ((1 - pred) * target).sum(0)
    prec = tp / (tp + fp + 1e-8)
    rec = tp / (tp + fn + 1e-8)
    f1 = 2 * prec * rec / (prec + rec + 1e-8)
    return f1.mean().item()


def build(backbone, temporal, ckpt, device, filter_head=False):
    model = CPRNet(backbone, temporal=temporal).to(device)
    if ckpt:
        state = torch.load(ckpt, map_location=device, weights_only=True)
        if filter_head:
            # 只载入骨干特征，丢弃分类头（用于把 11 类教师复用为 5 类特征教师）
            state = {k: v for k, v in state.items() if not k.startswith("head.")}
        model.load_state_dict(state, strict=(not filter_head))
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=cfg.EPOCHS)
    ap.add_argument("--lr", type=float, default=cfg.LR)
    ap.add_argument("--device", default=cfg.DEVICE)
    ap.add_argument("--out", default=str(Path(cfg.PROCESSED) / "student_best.pt"))
    ap.add_argument("--temporal", default=cfg.TEMPORAL, choices=["avg", "conv1d", "attn"])
    ap.add_argument("--student-backbone", default=cfg.STUDENT_BACKBONE,
                    help="学生骨干（mobilenet_v2 / mobilenet_v2_w05 / mobilenet_v2_w035）")
    ap.add_argument("--teacher-backbone", default=cfg.TEACHER_BACKBONE)
    ap.add_argument("--teacher-ckpt", default=cfg.TEACHER_CKPT,
                    help="特征教师权重；传空串表示仅用 ImageNet 预训练")
    ap.add_argument("--teacher-filter-head", action="store_true",
                    help="只载入教师骨干特征、丢弃分类头（用于 11 类教师 -> 5 类特征教师）")
    ap.add_argument("--logit-teacher-backbone", default=None,
                    help="可选：logit 教师骨干；默认与特征教师相同")
    ap.add_argument("--logit-teacher-ckpt", default=None,
                    help="logit 教师权重；默认与特征教师相同")
    ap.add_argument("--lambda-feat", type=float, default=cfg.LAMBDA_FEAT)
    ap.add_argument("--lambda-logit", type=float, default=cfg.LAMBDA_LOGIT)
    ap.add_argument("--no-region", action="store_true",
                    help="常规蒸馏对照：区域掩码替换成全 1")
    ap.add_argument("--no-quality-gate", action="store_true",
                    help="关闭逐帧姿态质量加权")
    ap.add_argument("--tau", type=float, default=cfg.DISTILL_TAU)
    ap.add_argument("--augment", action="store_true")
    args = ap.parse_args()

    set_seed(cfg.SEED)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    if not check_data_available():
        print("[!] 未找到 RGB 帧。")
        return

    train_ds = CPRDataset("train", augment=args.augment)
    val_ds = CPRDataset("val")
    train_dl = DataLoader(train_ds, batch_size=cfg.BATCH_SIZE, shuffle=True, num_workers=cfg.NUM_WORKERS)
    val_dl = DataLoader(val_ds, batch_size=cfg.BATCH_SIZE, shuffle=False, num_workers=cfg.NUM_WORKERS)
    print(f"train={len(train_ds)}  val={len(val_ds)}  temporal={args.temporal}")

    student = CPRNet(args.student_backbone, temporal=args.temporal).to(device)
    distill_on = (args.lambda_feat > 0) or (args.lambda_logit > 0)
    teacher = None
    logit_teacher = None
    if distill_on:
        teacher = build(args.teacher_backbone, args.temporal, args.teacher_ckpt, device,
                        filter_head=args.teacher_filter_head)
        if args.logit_teacher_backbone is not None:
            logit_teacher = build(args.logit_teacher_backbone, args.temporal,
                                  args.logit_teacher_ckpt, device)
            print(f"logit-teacher: {args.logit_teacher_backbone} <- {args.logit_teacher_ckpt}")

    optimizer = torch.optim.AdamW(student.parameters(), lr=args.lr, weight_decay=cfg.WEIGHT_DECAY)
    cls_crit = nn.BCEWithLogitsLoss()
    distill_crit = RegionGuidedDistillLoss(
        student_channels=CHANNELS[args.student_backbone],
        teacher_channels=CHANNELS[args.teacher_backbone],
        tau=args.tau,
        lambda_feat=args.lambda_feat,
        lambda_logit=args.lambda_logit,
        quality_gate=not args.no_quality_gate,
    ).to(device)

    if args.lambda_feat == 0 and args.lambda_logit == 0:
        exp_name = "M0 基线（无蒸馏）"
    elif args.no_region:
        exp_name = "常规蒸馏（无掩码）"
    elif args.lambda_feat == 0:
        exp_name = "纯 logit 蒸馏"
    else:
        exp_name = "区域引导蒸馏"
    print(f"[{exp_name}] teacher={args.teacher_backbone} lambda_feat={args.lambda_feat} "
          f"lambda_logit={args.lambda_logit} tau={args.tau} no_region={args.no_region} "
          f"quality_gate={not args.no_quality_gate}")

    best_f1 = -1.0
    for epoch in range(args.epochs):
        student.train()
        t0 = time.time()
        total_loss = 0.0
        feat_sum = logit_sum = n_batches = 0
        for rgb, masks, labels in train_dl:
            rgb = rgb.to(device)
            masks = masks.to(device)
            labels = labels.to(device)
            if args.no_region:
                masks = torch.ones_like(masks)

            s_logit, s_feat = student(rgb)
            cls_loss = cls_crit(s_logit, labels)
            if teacher is not None:
                with torch.no_grad():
                    t_logit, t_feat = teacher(rgb)
                    if logit_teacher is not None:
                        t_logit, _ = logit_teacher(rgb)
                distill_loss, dl_detail = distill_crit(s_feat, t_feat, s_logit, t_logit, masks)
                loss = cfg.LAMBDA_CLS * cls_loss + distill_loss
            else:
                distill_loss = 0.0
                dl_detail = {"feat": 0.0, "logit": 0.0}
                loss = cfg.LAMBDA_CLS * cls_loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            feat_sum += dl_detail["feat"]
            logit_sum += dl_detail["logit"]
            n_batches += 1

        student.eval()
        val_loss = 0.0
        preds, tgts = [], []
        with torch.no_grad():
            for rgb, masks, labels in val_dl:
                rgb, labels = rgb.to(device), labels.to(device)
                s_logit, s_feat = student(rgb)
                val_loss += cls_crit(s_logit, labels).item()
                preds.append(torch.sigmoid(s_logit).cpu())
                tgts.append(labels.cpu())
        val_f1 = macro_f1(torch.cat(preds), torch.cat(tgts))
        avg_loss = total_loss / len(train_dl)
        val_loss = val_loss / len(val_dl)
        print(f"epoch {epoch:2d} | loss {avg_loss:.4f} (feat {feat_sum/n_batches:.3f} "
              f"logit {logit_sum/n_batches:.4f}) | val_loss {val_loss:.4f} "
              f"| val_macroF1 {val_f1:.4f} | {time.time()-t0:.0f}s")

        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save(student.state_dict(), args.out)
            print(f"  -> 保存最优模型到 {args.out}")

    print(f"完成。最优 val macro-F1 = {best_f1:.4f}")


if __name__ == "__main__":
    main()
