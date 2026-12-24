# -*- coding: utf-8 -*-
"""学生/教师模型：2D 骨干 + 轻量时序聚合 + 多标签分类头。"""
import os
import torch
import torch.nn as nn
import torchvision.models as models

import cfg

# 特征通道数（224 输入、7x7 特征图）
CHANNELS = {
    # 注意：torchvision 的 MobileNetV2 在 width_mult<=1 时，末层仍输出 1280 通道
    #（width_mult 只缩放内部通道数），所以 w05/w035 的末层通道都是 1280。
    "mobilenet_v2": 1280,
    "mobilenet_v2_w05": 1280,
    "mobilenet_v2_w035": 1280,
    "resnet50": 2048,
    "dino_small": 384,
    "dino_small_ft": 384,
}


class DINOFeatures(nn.Module):
    """DINOv2-small，取 CLS token 作为逐帧特征（384 维，1x1 空间）。

    frozen=True：冻结骨干（线性探针）；frozen=False：全量微调。
    作为"重骨干"基线：22.1M 参数、ViT 结构，与轻量 MobileNetV2 对照。
    """

    def __init__(self, frozen=True):
        super().__init__()
        # 禁用 transformers 5.x 的 hub-kernels JIT（它会拉取 kernels-community 内核并触发信任检查）
        os.environ["USE_HUB_KERNELS"] = "NO"
        from transformers import AutoModel
        self.model = AutoModel.from_pretrained("facebook/dinov2-small", trust_remote_code=False)
        self._frozen = frozen
        if frozen:
            self.model.eval()
            for p in self.model.parameters():
                p.requires_grad_(False)

    def train(self, mode=True):
        # 冻结时即使外层切到 train()，DINO 也保持 eval；微调时随外层一起切
        super().train(mode)
        if self._frozen:
            self.model.eval()
        return self

    def forward(self, x):  # (B, 3, H, W)
        out = self.model(x)
        cls = out.last_hidden_state[:, 0]       # (B, 384)
        return cls.unsqueeze(-1).unsqueeze(-1)  # (B, 384, 1, 1)


def _mobilenet_v2_features(width=1.0, pretrained=True):
    if width != 1.0:
        pretrained = False  # 官方预训练权重只对应 width=1.0
    weights = models.MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
    m = models.mobilenet_v2(weights=weights, width_mult=width)
    return nn.Sequential(*list(m.features.children()))  # (B, int(1280*width), 7, 7)


def _resnet50_features():
    m = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
    return nn.Sequential(
        m.conv1, m.bn1, m.relu, m.maxpool,
        m.layer1, m.layer2, m.layer3, m.layer4,
    )  # (B, 2048, 7, 7)


def get_backbone(name):
    if name == "mobilenet_v2":
        return _mobilenet_v2_features(1.0, True)
    if name == "mobilenet_v2_w05":
        return _mobilenet_v2_features(0.5, False)
    if name == "mobilenet_v2_w035":
        return _mobilenet_v2_features(0.35, False)
    if name == "resnet50":
        return _resnet50_features()
    if name == "dino_small":
        return DINOFeatures(frozen=True)
    if name == "dino_small_ft":
        return DINOFeatures(frozen=False)
    raise ValueError(f"未知骨干: {name}")


class TemporalAgg(nn.Module):
    """把 (B, T, C, H, W) 聚合成 (B, C, H, W)。支持 avg / conv1d / attn。"""

    def __init__(self, mode="avg", channels=None):
        super().__init__()
        self.mode = mode
        if mode == "conv1d":
            # 深度可分离时序卷积：每通道独立时序平滑，参数极少（保持轻量）
            self.conv = nn.Conv1d(channels, channels, kernel_size=3, padding=1, groups=channels)
        elif mode == "attn":
            # 轻量时序注意力：逐帧全局池化 -> 分数 -> softmax 加权
            h = max(channels // 8, 1)
            self.attn = nn.Sequential(
                nn.Linear(channels, h),
                nn.ReLU(inplace=True),
                nn.Linear(h, 1),
            )

    def forward(self, x):
        B, T, C, H, W = x.shape
        if self.mode == "avg":
            return x.mean(dim=1)
        if self.mode == "conv1d":
            # 每个空间位置上做跨通道的时序 1D 卷积（权重在所有空间位置共享）
            y = x.permute(0, 3, 4, 2, 1).reshape(B * H * W, C, T)  # (B*H*W, C, T)
            y = self.conv(y)                                       # (B*H*W, C, T)
            y = y.mean(dim=2).reshape(B, H, W, C).permute(0, 3, 1, 2)  # (B, C, H, W)
            return y
        if self.mode == "attn":
            pooled = x.mean(dim=(3, 4))            # (B, T, C)
            w = self.attn(pooled).squeeze(-1)      # (B, T)
            w = torch.softmax(w, dim=1)
            return (x * w[:, :, None, None, None]).sum(dim=1)
        raise ValueError(f"未知时序聚合: {self.mode}")


class CPRNet(nn.Module):
    """轻量 RGB 视频识别网络。

    forward 返回 (logits, per_frame_feat)：
      - logits: (B, NUM_CLASSES)
      - per_frame_feat: (B, T, C, H, W)，用于区域引导蒸馏
    """

    def __init__(self, backbone="mobilenet_v2", temporal=None):
        super().__init__()
        self.backbone = get_backbone(backbone)
        self.c_channels = CHANNELS[backbone]
        self.temporal = TemporalAgg(temporal or cfg.TEMPORAL, channels=self.c_channels)
        self.head = nn.Linear(self.c_channels, cfg.NUM_CLASSES)

    def forward(self, x):
        B, T, C, H, W = x.shape
        feat = self.backbone(x.reshape(B * T, C, H, W))   # (B*T, C, h, w)
        _, c, h, w = feat.shape
        feat_t = feat.reshape(B, T, c, h, w)              # 逐帧特征
        agg = self.temporal(feat_t)                       # (B, C, h, w)
        pooled = agg.mean(dim=(2, 3))                     # (B, C)
        logits = self.head(pooled)                        # (B, NUM_CLASSES)
        return logits, feat_t


class Projector(nn.Module):
    """1x1 卷积对齐学生特征通道到教师通道。"""

    def __init__(self, in_c, out_c):
        super().__init__()
        self.proj = nn.Conv2d(in_c, out_c, kernel_size=1)

    def forward(self, x):
        return self.proj(x)
