"""Run with the ML Python. No network, external checkpoint paths or CUDA required."""
import importlib.util
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent


def adapter():
    spec = importlib.util.spec_from_file_location("mobile_adapter", HERE / "m5_rgb_member.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_invalid_weights(tmp_path):
    pytest.importorskip("torch")
    bad = tmp_path / "bad.pt"
    bad.write_bytes(b"not a model")
    with pytest.raises(ValueError, match="WEIGHT_MISMATCH"):
        adapter().load(bad)


def test_adapter_equivalence(monkeypatch):
    torch = pytest.importorskip("torch")
    np = pytest.importorskip("numpy")
    m = adapter()
    file = HERE.parents[1] / "data/m5-mobile" / m.WEIGHT
    if not file.is_file():
        pytest.skip("Install the handover archive with scripts/start_v13.py --weights first")
    net = m.load(file)
    monkeypatch.syspath_prepend(str(HERE))
    import model

    original = model._mobilenet_v2_features
    monkeypatch.setattr(model, "_mobilenet_v2_features", lambda width, pretrained: original(width, False))
    ref = model.CPRNet("mobilenet_v2", temporal="avg")
    ref.load_state_dict(torch.load(file, map_location="cpu", weights_only=True))
    device = net.head.weight.device
    ref.to(device).eval()
    assert m.LABELS == (1, 2, 5, 7, 9)
    assert sum(p.numel() for p in net.parameters()) == 2230277
    for count in (8, 16):
        pixels = np.random.default_rng(count).integers(0, 256, (count, 224, 224, 3), dtype=np.uint8)
        actual = m.infer(net, pixels)
        x = torch.tensor(pixels, device=device).float() / 255
        x = (x - x.new_tensor([0.485, 0.456, 0.406])) / x.new_tensor([0.229, 0.224, 0.225])
        with torch.inference_mode():
            expected = ref(x.permute(0, 3, 1, 2).contiguous().unsqueeze(0))[0][0].sigmoid().cpu().numpy()
        np.testing.assert_allclose(expected, actual, atol=1e-6, rtol=1e-6)

def test_metrics():
    import numpy as np

    spec = importlib.util.spec_from_file_location("m5_metrics", HERE / "m5_metrics.py")
    metrics = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(metrics)
    y = np.asarray([[1, 0], [0, 1]])
    _, _, f1, macro = metrics.per_class_f1(np.array([[0.8, 0.2], [0.4, 1.0]]), y, 0.2)
    np.testing.assert_allclose(f1, [2/3, 1.0])
    assert macro == pytest.approx(5/6)
