# -*- coding: utf-8 -*-
"""验证：训练出的 checkpoint 能载入适配器模型，且 5 类映射输出有界 [0,1]。"""
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
import torch
from m5_rgb_member import CPRNet, RGB_IDX, RGB_LABEL_IDS, FULL_LABEL_IDS

CKPT = r"E:\Item\harness\998\ji\data\processed\student_region_s0.pt"

model = CPRNet("mobilenet_v2", "avg", 11)
state = torch.load(CKPT, map_location="cpu", weights_only=True)
missing, unexpected = model.load_state_dict(state)
print("state_dict keys match:", "OK" if (not missing and not unexpected) else f"missing={missing} unexpected={unexpected}")

print("RGB_LABEL_IDS:", RGB_LABEL_IDS)
print("RGB_IDX:", RGB_IDX)
print("mapped names:", [FULL_LABEL_IDS[i] for i in RGB_IDX])

model.eval()
x = torch.randn(1, 8, 3, 224, 224)
with torch.no_grad():
    logits, feat = model(x)
probs = torch.sigmoid(logits)[0]
rgb = probs[RGB_IDX]
print("logits:", tuple(logits.shape), " feat:", tuple(feat.shape))
print("5-class scores:", [round(float(v), 3) for v in rgb.tolist()])
print("bounded [0,1]:", bool((rgb >= 0).all() and (rgb <= 1).all()))
assert rgb.shape == (5,) and (rgb >= 0).all() and (rgb <= 1).all()
print("ADAPTER LOAD OK")
