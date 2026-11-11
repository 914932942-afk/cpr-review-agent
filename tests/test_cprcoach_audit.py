from pathlib import Path
import importlib.util


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("cprcoach_audit", ROOT / "scripts/cprcoach_dataset_audit.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def make_dataset(tmp_path: Path) -> Path:
    root = tmp_path / "dataset"
    (root / "ann").mkdir(parents=True)
    for name in module.LISTS:
        (root / "ann" / name).write_text("CPR_Dataset_S0/C00_S0/r00/ch0 2 0\n", encoding="utf-8")
    for view in range(4):
        directory = root / f"CPR_Dataset_S0/C00_S0/r00/ch{view}"
        directory.mkdir(parents=True)
        for index in range(2):
            (directory / f"{index:08d}.jpg").write_bytes(b"frame")
    return root


def test_audit_accepts_consistent_four_view_public_shape(tmp_path):
    result = module.audit(make_dataset(tmp_path))
    assert result["passed"] is True
    assert result["paired_four_view_samples"] == 1
    assert result["single_view_samples"] == 1


def test_audit_rejects_frame_count_drift(tmp_path):
    root = make_dataset(tmp_path)
    (root / "CPR_Dataset_S0/C00_S0/r00/ch3/00000001.jpg").unlink()
    result = module.audit(root)
    assert result["passed"] is False
    assert any("frame count mismatch" in error or "four-view frame mismatch" in error for error in result["errors"])
