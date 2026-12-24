# -*- coding: utf-8 -*-
"""区域引导蒸馏损失：区域加权的特征蒸馏 + 温度 softmax 的 logit 蒸馏。"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from model import Projector


class RegionGuidedDistillLoss(nn.Module):
    def __init__(self, student_channels, teacher_channels,
                 tau=4.0, lambda_feat=0.5, lambda_logit=0.5, quality_gate=True):
        super().__init__()
        self.projector = Projector(student_channels, teacher_channels)
        self.tau = tau
        self.lambda_feat = lambda_feat
        self.lambda_logit = lambda_logit
        self.quality_gate = quality_gate

    def feature_loss(self, s_feat, t_feat, masks):
        """
        s_feat: (B, T, Cs, h, w)
        t_feat: (B, T, Ct, h, w)
        masks : (B, R, T, g, g)  区域掩码，R 个区域
        """
        B, T, _, h, w = s_feat.shape
        s_proj = self.projector(s_feat.reshape(B * T, -1, h, w))   # (B*T, Ct, h, w)
        t = t_feat.reshape(B * T, -1, h, w)                         # (B*T, Ct, h, w)

        # 合并 R 个区域掩码为单个重要性掩码（取 max，避免重复计数）
        mask = masks.max(dim=1)[0]                                   # (B, T, g, g)
        mask = F.interpolate(mask, size=(h, w), mode="bilinear", align_corners=False)  # (B,T,h,w)

        diff = (s_proj - t).reshape(B, T, -1, h, w) ** 2             # (B,T,Ct,h,w)
        mask_exp = mask.reshape(B, T, 1, h, w)
        weighted = diff * mask_exp                                    # (B,T,Ct,h,w)
        Ct = diff.shape[2]

        if self.quality_gate:
            # 每帧姿态质量 = 掩码平均强度（无姿态帧自动降权）；归一化保持整体尺度
            q = mask.reshape(B, T, -1).mean(dim=2)                   # (B,T)
            q = q / (q.sum() + 1e-8) * (B * T)
            num = (weighted.sum(dim=(2, 3, 4)) * q).sum()
            denom = (mask_exp.sum(dim=(2, 3, 4)) * q).sum() * Ct + 1e-8
            return num / denom
        denom = mask_exp.sum() * Ct + 1e-8
        return weighted.sum() / denom

    def logit_loss(self, s_logit, t_logit):
        """多标签 logit 蒸馏：逐类 sigmoid + 二值交叉熵（而非 softmax）。

        softmax 假设单标签、强制 5 类概率和为 1，与多标签任务（一个片段可同时有
        多个错误）不匹配，会把学生的输出概率压低、损害召回。逐类 sigmoid 才正确。
        """
        t = torch.sigmoid(t_logit / self.tau)  # 教师逐类软概率
        loss = F.binary_cross_entropy_with_logits(s_logit / self.tau, t, reduction="mean")
        return (self.tau ** 2) * loss

    def forward(self, s_feat, t_feat, s_logit, t_logit, masks):
        lf = self.feature_loss(s_feat, t_feat, masks)
        ll = self.logit_loss(s_logit, t_logit)
        return self.lambda_feat * lf + self.lambda_logit * ll, {
            "feat": lf.item(),
            "logit": ll.item(),
        }
