# -*- coding: utf-8 -*-
"""
M5 成员适配器：把「区域引导蒸馏」训练出的轻量 MobileNetV2 学生，
包装成 cpr-review-agent 仓库的 RGBModule 接口（predict(RGBInput) -> MLResult）。

放置位置建议：backend/cpr_agent/modules/m5_rgb_member.py（或 experiments/ 下自建目录）。
本文件自包含（不依赖 module05_rgb/cfg.py 的硬编码路径），仅依赖 torch/torchvision/cv2/numpy。

契约要点（对应 contracts.py）：
  - Prediction.score_type = "uncalibrated_score"（sigmoid 后有界 [0,1]）
  - supported_label_ids 必须是 LABEL_IDS 的子集；本适配器只输出 RGB 5 类 {1,2,5,7,9}，
    其余 6 类由骨架(M1)/融合(M2)负责 —— 与仓库现有 RGB 专家范围一致。
  - arrays 需提供 label_ids / scores / thresholds / eligible(bool) / hand_override(bool) /
    normal_veto_threshold，供 M2 融合直接使用（见 pipeline.merge_readouts）。
  - audit 必须含有序唯一采样索引与请求帧数。
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torchvision.models as models

# ---- 类别映射：11 类顺序与仓库 LABEL_IDS 对齐 ----
FULL_LABEL_IDS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 13]
RGB_LABEL_IDS = [1, 2, 5, 7, 9]                       # 仓库 RGB 范围
RGB_IDX = [FULL_LABEL_IDS.index(x) for x in RGB_LABEL_IDS]  # [0,1,4,6,8]

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
CHANNELS = {"mobilenet_v2": 1280, "resnet50": 2048}

# 环境变量可覆盖：权重、阈值、类别数、采样帧数、时序方式
CKPT = os.environ.get("M5_DISTILL_CKPT", "")
THRESHOLDS_JSON = os.environ.get("M5_DISTILL_THRESHOLDS", "")
NUM_CLASSES = int(os.environ.get("M5_DISTILL_NUM_CLASSES", "11"))
T = int(os.environ.get("M5_DISTILL_T", "8"))
TEMPORAL = os.environ.get("M5_DISTILL_TEMPORAL", "avg")


def _mobilenet_v2_features():
    # 推理时无需下载预训练权重：checkpoint 已包含全部参数（结构不变，load_state_dict 覆盖）
    m = models.mobilenet_v2(weights=None)
    return nn.Sequential(*list(m.features.children()))


class TemporalAgg(nn.Module):
    def __init__(self, mode="avg", channels=None):
        super().__init__()
        self.mode = mode
        if mode == "conv1d":
            self.conv = nn.Conv1d(channels, channels, kernel_size=3, padding=1, groups=channels)
        elif mode == "attn":
            h = max(channels // 8, 1)
            self.attn = nn.Sequential(nn.Linear(channels, h), nn.ReLU(inplace=True), nn.Linear(h, 1))

    def forward(self, x):
        B, T, C, H, W = x.shape
        if self.mode == "avg":
            return x.mean(dim=1)
        if self.mode == "conv1d":
            y = x.permute(0, 3, 4, 2, 1).reshape(B * H * W, C, T)
            y = self.conv(y)
            return y.mean(dim=2).reshape(B, H, W, C).permute(0, 3, 1, 2)
        if self.mode == "attn":
            pooled = x.mean(dim=(3, 4))
            w = torch.softmax(self.attn(pooled).squeeze(-1), dim=1)
            return (x * w[:, :, None, None, None]).sum(dim=1)
        raise ValueError(f"unknown temporal: {self.mode}")


class CPRNet(nn.Module):
    def __init__(self, backbone="mobilenet_v2", temporal="avg", num_classes=11):
        super().__init__()
        self.backbone = _mobilenet_v2_features()
        c = CHANNELS["mobilenet_v2"]
        self.temporal = TemporalAgg(temporal, channels=c)
        self.head = nn.Linear(c, num_classes)

    def forward(self, x):  # x: (1, T, 3, H, W)
        B, T, C, H, W = x.shape
        feat = self.backbone(x.reshape(B * T, C, H, W))
        _, c, h, w = feat.shape
        feat_t = feat.reshape(B, T, c, h, w)
        agg = self.temporal(feat_t)
        return self.head(agg.mean(dim=(2, 3))), feat_t


class DistillRGB:
    """M5 = 区域引导蒸馏学生。输入单视角视频 + 共享人体关键点，输出 5 类 RGB 识别结果。"""

    def __init__(self):
        self._model = None
        self._device = None
        self._thresholds = None

    def _load(self):
        if self._model is not None:
            return
        if not CKPT or not Path(CKPT).exists():
            raise ValueError("M5_DISTILL_CKPT missing or not found; set env before constructing")
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._model = CPRNet("mobilenet_v2", TEMPORAL, NUM_CLASSES).to(self._device)
        state = torch.load(CKPT, map_location=self._device, weights_only=True)
        self._model.load_state_dict(state)
        self._model.eval()
        if THRESHOLDS_JSON and Path(THRESHOLDS_JSON).exists():
            self._thresholds = json.loads(Path(THRESHOLDS_JSON).read_text(encoding="utf-8"))
        else:
            self._thresholds = {"default": 0.5}

    def _threshold_for(self, label_id):
        return float(self._thresholds.get(str(label_id), self._thresholds.get("default", 0.5)))

    @torch.no_grad()
    def predict(self, request):
        self._load()
        decoded = request.decoded_frames or len(request.points)
        # 有序唯一均匀采样 T 帧
        indices = np.unique(np.linspace(0, decoded - 1, T).round().astype(int)).tolist()
        frames = self._read_frames(request.video_path, indices)

        tensor = torch.from_numpy(np.stack(frames)).float().permute(0, 3, 1, 2)  # (T,3,H,W)
        tensor = tensor.to(self._device) / 255.0
        mean = torch.tensor(IMAGENET_MEAN, device=self._device).view(1, 3, 1, 1)
        std = torch.tensor(IMAGENET_STD, device=self._device).view(1, 3, 1, 1)
        tensor = (tensor - mean) / std
        logits, _ = self._model(tensor.unsqueeze(0))          # (1, 11)
        probs = torch.sigmoid(logits).cpu().numpy()[0]        # (11,)

        rgb_probs = probs[RGB_IDX]                            # (5,)
        thr = np.array([self._threshold_for(l) for l in RGB_LABEL_IDS])
        eligible = (rgb_probs > thr).astype(bool)

        arrays = {
            "label_ids": np.asarray(RGB_LABEL_IDS),
            "scores": rgb_probs[None, :],
            "thresholds": thr[None, :],
            "eligible": eligible[None, :],
            "hand_override": np.zeros((1, len(RGB_LABEL_IDS)), dtype=bool),
            "normal_veto_threshold": np.asarray([self._thresholds.get("normal_veto_threshold", 0.5)]),
        }
        audit = {
            "selected_frame_indices": indices,
            "requested_frames": T,
            "decoded_frames": decoded,
            "sampling_profile": getattr(request, "sampling_profile", None),
            "ckpt": CKPT,
            "temporal": TEMPORAL,
        }
        # 复用仓库的 prediction_from_arrays，避免重复实现 Prediction 构造
        from cpr_agent.modules.baselines import prediction_from_arrays
        from cpr_agent.modules.contracts import MLResult
        return MLResult(prediction_from_arrays(request, arrays, RGB_LABEL_IDS), arrays, audit)

    def _read_frames(self, video_path, indices):
        import cv2
        cap = cv2.VideoCapture(str(video_path))
        frames, idx_set = [], set(indices)
        i = 0
        max_i = max(indices)
        while True:
            ok, frame = cap.read()
            if not ok or i > max_i:
                break
            if i in idx_set:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                rgb = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_AREA)
                frames.append(rgb.astype(np.float32))
            i += 1
        cap.release()
        if len(frames) != len(indices):
            raise ValueError(f"frame read mismatch: wanted {len(indices)}, got {len(frames)}")
        return frames
