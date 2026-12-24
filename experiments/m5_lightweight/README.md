# M5 · MobileNetV2

Xiaoyu Li（MeteorLUX）在 [PR #1](https://github.com/914932942-afk/cpr-review-agent/pull/1) 中提供了轻量模型与实验代码。运行已交接的模型请按 [V13 说明](../../profiles/v13/README.md) 安装，无须重新训练或修改模块注册表。

## 原始实验

组员报告使用 CPR-Coach ch0 的 578 段数据，验证集选择阈值，测试集报告五类结果。表中数字来自交接说明，未取得逐条划分清单，无法独立复核划分。两个 DINO 对照均为组员的单骨干实验，未覆盖 V12 的多区域专家级联。毫秒计时仅针对模型推理。

|骨干|参数|Macro-F1|mAP|每片推理|
|---|---:|---:|---:|---:|
|冻结 DINOv2-small 加线性头|22M|0.562|0.602|15 ms|
|微调 DINOv2-small|22M|0.957|0.981|16 ms|
|微调 MobileNetV2|2.23M|0.969|0.994|4.5 ms|

## 代码与权重

- `model.py` 实现 CPRNet。交接权重 `student_m0_578_5c.pt` 使用 MobileNetV2、平均池化与五类线性头。原实验均匀采 8 帧，V13 依据系统级对照改用最多 16 帧。标签 1、2、5、7、9 分别为双手重叠、握拳、手臂倾斜、下蹲、位置不当。
- `m5_rgb_member.py` 将输出转换成现有 M5 契约。`test_adapter_load.py` 检查权重、参数量、8/16 帧同设备输出一致性及指标函数。安装权重后，在含 PyTorch、torchvision、NumPy 和 pytest 的环境运行 `python -m pytest experiments/m5_lightweight/test_adapter_load.py`。
- 研究脚本从本目录执行。设置 `CPR_COACH_ROOT`，其下放置 `raw/ann` 和 `raw/rgb_frames`，在 `cfg.py` 确认帧目录后缀。用 `prepare_data.py` 生成 `processed` 清单。保留录制组和分割记录，先核验未跨集合共享帧，再训练和评测。
- `train_student.py` 支持硬标签训练和可选蒸馏。`region_mask.py` 仅使用可信关键点文件。区域蒸馏未用于当前部署推理。`eval_protocol.py` 和 `calibrate_thresholds.py` 用于离线评估，运行前核对数据及检查点名称。新训练的权重不会自动覆盖交接模型。
