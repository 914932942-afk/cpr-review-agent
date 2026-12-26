"""V17 view guard and paired replay checks. Run under the ML environment."""
import hashlib
import json
import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WS = HERE.parents[1] / "data/team-v17/workspaces/m5-cascade-v1"
sys.path[:0] = [str(WS / "backend"), str(WS / "experiments/m1_fast_v1")]
from cpr_agent import review_policy as p
from view_head import observe, _model


def header():
    return dict(head=p.HEAD, version=p.VERSION, status="insufficient", native_height=2160,
                view_check=dict(model=p.VIEW_DIGEST, labels=list(p.VIEW_IDS), support=0.9,
                                gap=0.06, scores=[[0.05] * len(p.VIEW_IDS) for _ in range(3)]))


class ViewTests(unittest.TestCase):
    def test_fallback(self):
        for status in ["unsupported", "insufficient", "unavailable"]:
            self.assertEqual(p.local_features(dict(head=p.HEAD, version=p.VERSION, status=status)), {})
        for size in [720, 1080]:
            self.assertIsNone(observe(np.zeros(69), np.zeros((4, 2, 2, 384)), size))

    def test_binding(self):
        m = _model()
        self.assertEqual(len(m["z"]), 463)
        self.assertIsNone(observe(m["mu"], np.zeros((4, 2, 2, 384)), 2160))
        self.assertIsNone(observe(m["mu"], np.full((4, 2, 2, 384), np.nan), 2160))
        for z in m["z"][m["cam"] == 0][::10]:
            self.assertIsNone(observe(m["mu"], np.tile(z.reshape(1, 2, 2, 384), (4,1,1,1)), 2160))

    def test_malformed(self):
        for key, value in [("scores", []), ("scores", [[True]*7]*3), ("scores", [[float("nan")]*7]*3),
                           ("model", "0"*64), ("labels", list(reversed(p.VIEW_IDS))),
                           ("gap", 0.009), ("support", 0.77)]:
            h = header()
            h["view_check"][key] = value
            with self.assertRaises(ValueError):
                p.local_features(h)
        for change in (dict(native_height=720), dict(status="unsupported")):
            with self.assertRaises(ValueError):
                p.local_features(dict(header(), **change))

    def test_guard(self):
        e = p.local_features(header())
        def apply(base, used=16):
            return p._view_changes({}, base, e, used, 16, set())
        self.assertFalse(apply({1, 9}, 15))
        self.assertFalse(apply({1, 5, 9}))
        self.assertEqual(set(apply({9})), {9})
        e["view_2_9"] = 0.20
        self.assertFalse(apply({9}))
        e["view_0_2"] = e["view_1_2"] = 0.8
        self.assertFalse(apply({9}))
        e["view_2_2"] = 0.8
        self.assertEqual(set(apply({9})), {2})
        e["view_1_3"] = 0.78
        self.assertFalse(apply({9}))

    def test_paired_results(self):
        a = json.loads((HERE / "view-audit.json").read_bytes())
        self.assertEqual(hashlib.sha256((HERE / "pipeline-manifest.json").read_bytes()).hexdigest(), a["pipeline"])
        groups = []
        for split in ("fit", "development", "check", "paired"):
            keys = a["fit"] if split == "fit" else [r["k"] for r in a[split]]
            g = {k.rsplit("/", 1)[0] for k in keys}
            self.assertTrue(all(g.isdisjoint(other) for other in groups))
            groups.append(g)
        for part, expected in [("development", [(22,46,13,13), (30,14,5,31)]),
                               ("check", [(6,7,4,6), (8,3,2,8)]),
                               ("paired", [(6, 13, 6, 5), (10, 8, 2, 11)])]:
            for mode, numbers in zip(("b","t"), expected):
                tp = fp = fn = exact = 0
                for r in a[part]:
                    truth, flags = {r["y"]}-{0}, set(r[mode][0])
                    self.assertFalse(set(r[mode][1]) & set(r[mode][2]))
                    if r["k"].endswith("/ch0"):
                        self.assertEqual(r["b"],r["t"])
                    tp += len(flags & truth)
                    fp += len(flags - truth)
                    fn += len(truth - flags)
                    exact += int(flags == truth)
                self.assertEqual((tp,fp,fn,exact), numbers)


if __name__ == "__main__":
    unittest.main(verbosity=2)
