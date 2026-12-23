# -*- coding: utf-8 -*-
"""模块05 训练配置"""

# ---- 数据路径 ----
DATA_ROOT = r"e:\Item\harness\998\ji\data\raw\rgb_frames"   # RGB 帧根目录（含各数据集子目录）
PROCESSED = r"e:\Item\harness\998\ji\data\processed"     # clips.json / kp_index.json / clips/

# RGB 帧目录命名：关键点用 *_BIG（如 CPR_Dataset_S0_BIG），标注用无后缀。
# 若实际帧在 *_BIG 目录下，设为 "_BIG"；否则设为 ""。
FRAME_DIR_SUFFIX = "_BIG"

# ---- 数据 ----
NUM_CLASSES = 5
T = 8                 # 每个片段采样帧数（训练用；接入仓库的 16 帧由适配器 M5_DISTILL_T 环境变量控制）
IMG_SIZE = 224        # 输入分辨率

# ---- 模型 ----
TEACHER_BACKBONE = "resnet50"
STUDENT_BACKBONE = "mobilenet_v2"
TEMPORAL = "avg"       # avg | conv1d

# ---- 蒸馏 ----
DISTILL_TAU = 4.0
LAMBDA_FEAT = 0.5
LAMBDA_LOGIT = 0.5
LAMBDA_CLS = 1.0

# ---- 训练 ----
BATCH_SIZE = 8
NUM_WORKERS = 4       # 并行解码（Dataset 已可 pickle）
EPOCHS = 10
LR = 1e-4
WEIGHT_DECAY = 1e-4
SEED = 42
DEVICE = "cuda"  # 或 "cpu"

# 教师权重路径（可选；为空则用 ImageNet 预训练权重）
TEACHER_CKPT = r"e:\Item\harness\998\ji\data\processed\teacher_r50_s0.pt"
