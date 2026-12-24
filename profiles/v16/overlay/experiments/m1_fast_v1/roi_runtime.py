"""Portable per-recording M1 evidence. NumPy only. No record identifiers or target labels."""

from pathlib import Path
import hashlib
import numpy as np


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


class LocalConsensus:
    def __init__(self, path, digest):
        path = Path(path)
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError("MODEL_BINDING")
        with np.load(path, allow_pickle=False) as f:
            self.m = dict(f)
        m = self.m
        if (
            any(
                m[k].shape != shape
                for k, shape in {
                    "center": (219,),
                    "spread": (219,),
                    "ref": (571, 219),
                    "means": (571, 4, 384),
                    "disp": (571, 4, 384),
                    "coef": (5, 571, 11),
                }.items()
            )
            or any(not np.isfinite(a).all() for a in m.values())
            or np.any(m["spread"] < 0.025)
        ):
            raise ValueError("INVALID_MODEL")

    def forward(self, x, z, joint=False):
        x = np.asarray(x, dtype=float)
        z = np.asarray(z, dtype=float)
        if (
            x.shape != (219,)
            or z.shape != (4, 2, 2, 384)
            or not np.isfinite(z).all()
            or not np.isfinite(x).all()
        ):
            raise ValueError("INVALID_FEATURES")
        m = self.m
        v = unit(z).reshape(4, 4, 384)
        d = 1 - np.einsum("ijk,jk->ij", m["means"], unit(v.mean(0)))
        dt = 1 - np.einsum("ijk,jk->ij", m["disp"], unit(v.std(0)))
        e = np.square(m["ref"] - np.clip((x - m["center"]) / m["spread"], -4, 4))
        pose = np.exp(-0.5 * e[:, :69].mean(1))
        motion = np.exp(-0.5 * e[:, 69:].mean(1))
        rgb = np.exp(-2 * d.mean(1))
        temporal = np.exp(-1.5 * dt.mean(1))
        hands = np.exp(-2 * d[:, 2:].mean(1))
        arms = np.exp(-2 * d[:, :2].mean(1))
        kernels = np.stack(
            [
                0.30 * pose + 0.70 * rgb,
                0.15 * pose + 0.1 * motion + 0.5 * rgb + 0.25 * temporal,
                0.12 * pose + 0.08 * motion + 0.8 * hands,
                0.20 * pose + 0.15 * motion + 0.65 * arms,
                rgb,
            ]
        )
        s = np.einsum("ij,ijk->ik", kernels, m["coef"])
        if not np.isfinite(s).all():
            raise ValueError("NONFINITE_OUTPUT")
        if joint:
            path = Path(__file__).with_name("joint.npy")
            if hashlib.sha256(path.read_bytes()).hexdigest() != "1ee49d9d225650e64f6cb77adc82646fa2b738483f27ced90cd883342b80527a":
                raise ValueError("JOINT_BINDING")
            weights = np.load(path, allow_pickle=False)
            if weights.shape != (571, 11) or not np.isfinite(weights).all():
                raise ValueError("JOINT_INVALID")
            return s.mean(0), s.min(0), s[0], kernels.mean(0) @ weights
        return s.mean(0), s.min(0), s[0]

    def attach(self, header, x, z):
        if header.get("status") != "ready":
            return header
        avg, low, base, joint = self.forward(x, z, joint=True)
        if np.shape(header["scores"]) != (11,) or not np.allclose(header["scores"], base, atol=1e-4, rtol=0):
            raise ValueError("SOURCE_MISMATCH")
        return dict(header, joint=joint.tolist(), consensus=[avg.tolist(), low.tolist()])
