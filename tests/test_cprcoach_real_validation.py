from pathlib import Path
import importlib.util

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("cprcoach_real_validation", ROOT / "scripts/cprcoach_real_validation.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_choose_representative_rows_is_label_bound(tmp_path):
    dataset = tmp_path / "dataset"
    (dataset / "ann").mkdir(parents=True)
    rows = [
        "CPR_Dataset_S0/C00_S0/r11/ch0 2 0",
        "CPR_Dataset_S0/C01_S0/r11/ch0 2 1",
        "CPR_Dataset_S0/C04_S0/r11/ch0 2 4",
        "CPR_Dataset_S0/C10_S0/r11/ch0 2 10",
        "CPR_Dataset_S0/C11_S0/r11/ch0 2 11",
    ]
    (dataset / "ann/testlist.txt").write_text("\n".join(rows), encoding="utf-8")
    selected = module.choose(module.parse_list(dataset / "ann/testlist.txt"), [])
    assert [row[2] for row in selected] == [[0], [1], [4], [10], [11]]
