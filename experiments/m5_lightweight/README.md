# M5 Lightweight RGB Recognition (MobileNetV2)

Alternative implementation of Module 05 that replaces the frozen DINOv2-small + pose-context +
hand-HOG cascade (`m5_cascade_v1`) with a single **fine-tuned MobileNetV2**.

## Result (CPR-Coach, 5-class RGB scope, leak-free)

Threshold selected on validation only; test evaluated once.

| Model | Params | Test macro-F1 | mAP | Latency |
|---|---|---|---|---|
| DINOv2-small, frozen + linear | 22M | 0.562 | 0.602 | 15 ms |
| DINOv2-small, fine-tuned | 22M | 0.957 | 0.981 | 16 ms |
| **MobileNetV2, fine-tuned (this)** | **2.23M** | **0.969** | **0.994** | **4.5 ms** |

The lightweight model matches or exceeds the heavy backbone at **one tenth of the parameters** and
**3.6x lower latency**.

## Approach

- Single `MobileNetV2` backbone + temporal average pooling + 5-way linear head.
- `region_mask.py` renders keypoint-derived hands/arms/torso masks.
- Region-guided distillation (region-weighted feature MSE + multi-label logit KD) is evaluated in
  `train_student.py` / `distill_loss.py`. On the near-saturated 5-class task it adds no significant
  gain over hard-label training (reported honestly).
- The logit KD uses per-class **sigmoid** (binary cross-entropy), not softmax: softmax assumes a
  single label and under-reports multi-label probabilities.

## Files

- `model.py` — CPRNet + backbones (`mobilenet_v2`, `mobilenet_v2_w0.35`, `dino_small`, `dino_small_ft`).
- `train_student.py` — M0 baseline or distillation training.
- `distill_loss.py` — region-guided feature KD + multi-label logit KD.
- `eval_protocol.py` — leak-free evaluation (macro-F1 / mAP / per-class F1 / false-positive rate).
- `cpr_dataset.py`, `prepare_data.py`, `region_mask.py` — data, labels and region masks.
- `m5_rgb_member.py` — self-contained `RGBModule` adapter (5 classes, `cpr-modules-v1` contract).
- `members_snippet.py`, `calibrate_thresholds.py`, `test_adapter_load.py` — registration, threshold
  calibration and adapter smoke test.

## Run

```bash
# data -> clips.json + masks (needs CPR-Coach ch0 frames + AlphaPose keypoints)
python prepare_data.py

# baseline
python train_student.py --student-backbone mobilenet_v2 --lambda-feat 0 --lambda-logit 0 \
    --out student_m0.pt

# evaluate (leak-free)
python eval_protocol.py
```

Checkpoint `student_m0_578_5c.pt` (2.23M, test macro-F1 0.969) is produced by the baseline run above.
