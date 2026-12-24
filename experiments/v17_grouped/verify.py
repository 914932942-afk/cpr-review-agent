"""Local integrity and regression checks. Does not open any new evaluation data."""

from pathlib import Path
import sys
import json
import tempfile
import numpy as np
from prepare import sha, plan
from evaluate import check_groups, lock, save
from model import forward, PAIR
from tempo import candidate


def reject(fn):
    try:
        fn()
    except (ValueError, FileExistsError):
        return
    raise AssertionError("invalid input was accepted")


def verify(d):
    overlay = (
        Path(__file__).resolve().parents[2]
        / "profiles/v9/overlay/experiments/m1_fast_v1"
    )
    sys.path.insert(0, str(overlay))
    required = {
        "S0.npz": "202a863a5909ee6166b94867b2dee4de73ac5acd231e440a5af77bdbe288cac9",
        "S1.npz": "9285b02b7149a5e4f436fb1d65914e102f2b6b8f4045b18326df27030c03fa8f",
        "supp.npz": "f6ca64272e4c0e2bdd6c2821e5d1f6d6adec97acc50cbe8816a75e71dfa7997d",
        "motion340.npz": "08508baeb2120d98b25cac0b40d38adbcf1c878ae1eba1fd06c47a7729f8ac44",
    }
    if any(sha(d / f) != s for f, s in required.items()):
        raise ValueError("reference data or forest changed")
    if lock(d) != json.loads((d / "freeze.json").read_text()):
        raise ValueError("linear model or code changed")
    check_groups(
        *[
            np.load(d / (name + ".npz"), allow_pickle=False)["ids"]
            for name in ("S0", "S1", "supp")
        ]
    )
    reject(lambda: check_groups(["a", "b"], ["b", "c"]))
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "ann").mkdir()
        (root / "ann/trainlist.txt").write_text("unexpected recording")
        reject(lambda: plan(root, root))
        save(root / "result.json", {})
        reject(lambda: save(root / "result.json", {}))
    with (
        np.load(d / "linear.npz", allow_pickle=False) as model,
        np.load(d / "S0.npz", allow_pickle=False) as f,
    ):
        x, z = f["x"][:2], f["z"][:2, PAIR]
        np.testing.assert_allclose(
            forward(model, x, z)[0], forward(model, x[:1], z[:1])[0], atol=1e-10
        )
        reject(lambda: forward(model, x, z[:, :1]))
    with np.load(d / "motion340.npz", allow_pickle=False) as model:
        p = np.random.default_rng(42).normal(size=(224, 17, 2)) * 5 + 50
        p[:, 5:7, 1] += 100
        q = np.ones((224, 17))
        value = candidate(p, q, 25, model)
        if not 0 <= value <= 1:
            raise ValueError("model did not produce a score")
        for a, b, fps in [
            (p, q, 30),
            (p[:200], q[:200], 25),
            (p, 0 * q, 25),
            (p * np.nan, q, 25),
        ]:
            if candidate(a, b, fps, model) is not None:
                raise ValueError("unsafe inference")
    print("Data, freeze, group, input, export and fallback checks passed.")


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
