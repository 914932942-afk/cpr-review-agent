"""M5 full-frame MobileNetV2 inference, Xiaoyu Li's five-label checkpoint."""
from pathlib import Path

import numpy as np
import hashlib

WEIGHT = "student_m0_578_5c.pt"
SHA = "fb0e252b02fb8c8a26a2c8663bf5dddfb665574e07a368ba4717346b82ed7a0c"
LABELS = (1, 2, 5, 7, 9)


def load(path):
    import torch
    from torchvision.models import mobilenet_v2

    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA:
        raise ValueError("M5_MOBILE_WEIGHT_MISMATCH")
    net = torch.nn.Module()
    net.backbone = mobilenet_v2(weights=None).features
    net.head = torch.nn.Linear(1280, len(LABELS))
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
    return net.eval().to("cuda" if torch.cuda.is_available() else "cpu")


def frames(video, indices):
    import cv2

    cap = cv2.VideoCapture(str(video), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 3])
    try:
        out = []
        for i in range(indices[-1]+1):
            if not cap.grab():
                raise ValueError("M5_MOBILE_MISSING_FRAME")
            if i in indices:
                ok, image = cap.retrieve()
                if not ok:
                    raise ValueError("M5_MOBILE_DECODE_FAILED")
                out.append(cv2.resize(image, (224, 224), interpolation=cv2.INTER_AREA)[:, :, ::-1])
        return np.stack(out)
    finally:
        cap.release()


def infer(net, pixels):
    import torch

    with torch.inference_mode():
        x = torch.as_tensor(pixels, device=net.head.weight.device).float() / 255
        x = (x - x.new_tensor([0.485, 0.456, 0.406])) / x.new_tensor([0.229, 0.224, 0.225])
        feat = net.backbone(x.permute(0, 3, 1, 2).contiguous())
        logits = net.head(feat.mean(0).mean((1, 2)))
        if not torch.isfinite(logits).all():
            raise ValueError("M5_MOBILE_INVALID_OUTPUT")
        return logits.sigmoid().cpu().numpy()


class MobileRGB:
    """V13 uses 16 real observations for M2. No HOG features or hand overrides."""

    def __init__(self):
        self.net = load(Path(__file__).resolve().parents[2] / "data/m5-mobile" / WEIGHT)

    def predict(self, request):
        return self.predict_sampled(request, None)

    def predict_sampled(self, request, pixels):
        from cpr_agent.modules.baselines import prediction_from_arrays
        from cpr_agent.modules.contracts import MLResult, RGB_LABEL_IDS

        n = request.decoded_frames
        if tuple(RGB_LABEL_IDS) != LABELS or request.sampling_profile != "uniform16-v15":
            raise ValueError("M5_MOBILE_PROFILE_MISMATCH")
        if n < 8:
            raise ValueError("M5_MOBILE_INSUFFICIENT_FRAMES")
        indices = np.linspace(0, n - 1, min(n, 16)).round().astype(int).tolist()
        if pixels is None:
            pixels = frames(request.video_path, indices)
        elif pixels.shape != (len(indices), 224, 224, 3) or pixels.dtype != np.uint8:
            raise ValueError("M5_INVALID_CACHED_SAMPLES")
        scores = infer(self.net, pixels).astype(float)[None]
        thresholds = np.full((1, len(LABELS)), 0.20)
        arrays = dict(
            label_ids=np.asarray(LABELS, dtype=np.int32), scores=scores,
            thresholds=thresholds, eligible=scores > thresholds,
            hand_override=np.zeros_like(scores, dtype=bool), normal_veto_threshold=np.array([0.5]),
        )
        count = len(indices)
        audit = dict(
            selected_frame_indices=indices, sampling_profile=request.sampling_profile,
            rgb_audit=dict(frames=count, requested_frames=count),
            hand_shape_audit=dict(available=False, requested_frames=count, usable_frames=0),
            m5_mobile=dict(algorithm="mobilenet-v2-avg-v1", weights_sha256=SHA,
                           pooling="mean", input_size=224, threshold=0.20),
        )
        return MLResult(prediction_from_arrays(request, arrays, list(LABELS)), arrays, audit)
