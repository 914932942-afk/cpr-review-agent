"""Semantic equivalence and safety checks against the accepted M1, not mock outputs."""
import importlib.util
import sys
import unittest
from dataclasses import asdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


old = load('accepted_m1_for_sparse_tests', ROOT/'workspaces/m5-cascade-v1/experiments/m1_fast_v1/algorithm.py')
new = load('candidate_m1_for_sparse_tests', Path(__file__).with_name('algorithm.py'))


def movement(length=120):
    t = np.arange(length)
    p = np.tile(np.arange(34).reshape(17, 2)[None].astype(float)*3, (length, 1, 1))
    p[:, 11:13, 1] += 80
    p += np.stack([2*np.sin(t/6), 3*np.cos(t/6)], 1)[:, None]
    return p, np.full((length, 17), .95)


class M1SparseTests(unittest.TestCase):
    def same(self, p, q, **kwargs):
        a = old.stabilize(p, q, old.Config(**kwargs))
        b = new.stabilize(p, q, new.Config(**kwargs))
        for x, y in zip(a[:3], b[:3]):
            np.testing.assert_array_equal(x, y)
        for k, v in a[3].items():
            if k not in {'implementation_revision', 'burst_rule'}:
                self.assertEqual(v, b[3][k], k)
        ag, am, _ = old.features(p, q, old.Config(**kwargs))
        bg, bm, _ = new.features(p, q, new.Config(**kwargs))
        np.testing.assert_array_equal(ag, bg)
        np.testing.assert_array_equal(am, bm)

    def test_high_confidence_motion(self):
        self.same(*movement())

    def test_random_finite_inputs_and_temporal_edges(self):
        rng = np.random.default_rng(20261107)
        for n in [8, 17, 121, 900]:
            p, q = movement(n)
            p += rng.normal(0, 4, p.shape)
            q[:] = rng.uniform(0, 1, q.shape)
            self.same(p, q, offset_deviation=.06)

    def test_isolated_and_burst_corruption(self):
        p, q = movement()
        p[0, 9] += 50; q[0, 9] = .25
        p[35, 10] += 60; q[35, 10] = .25
        p[50:54, 9] += [35, 25]; q[50:54, 9] = .25
        p[-1, 7] += 50; q[-1, 7] = .25
        self.same(p, q, offset_deviation=.06)

    def test_missing_short_and_long(self):
        p, q = movement()
        p[30:33, 7] = 0; q[30:33, 7] = 0
        p[70:82, 8] = 0; q[70:82, 8] = 0
        self.same(p, q)
        repaired, _, supported, audit = new.stabilize(p, q)
        self.assertTrue(supported[30:33, 7].all())
        self.assertFalse(supported[70:82, 8].any())
        self.assertTrue(np.isnan(repaired[70:82, 8]).all())
        self.assertFalse(audit['reconstructed_points_are_observations'])

    def test_confidence_bound_and_nondefault_configs(self):
        rng = np.random.default_rng(818)
        p, q = movement()
        q[:] = rng.uniform(.1, 1, q.shape)
        p += rng.normal(0, 10, p.shape)
        for ratio in [0, .25, .5, 1, 1.2]:
            self.same(p, q, relative_confidence=ratio, burst_enabled=False)

    def test_empty_candidate_set(self):
        p, q = movement()
        _, _, _, a = new.stabilize(p, q)
        self.assertEqual(a['regression_candidate_points'], 0)
        self.assertEqual(a['regression_dense_points'], 120*17)

    def test_all_low_confidence_and_no_reference(self):
        p, q = movement()
        q[:] = 0
        self.same(p, q)

    def test_input_immutability(self):
        p, q = movement()
        previous = p.copy(), q.copy()
        g, m, _ = new.features(p, q)
        self.assertEqual(g.shape, (271,)); self.assertEqual(m.shape, (176,))
        self.assertTrue(np.isfinite(g).all() and np.isfinite(m).all())
        np.testing.assert_array_equal(p, previous[0]); np.testing.assert_array_equal(q, previous[1])

    def test_invalid_input(self):
        p, q = movement()
        for pp, qq in [(p[:4], q[:4]), (p, q*2), (p[:,:16], q[:,:16]), (p, q*np.nan)]:
            with self.assertRaises(ValueError):
                new.stabilize(pp, qq)


if __name__ == '__main__':
    unittest.main(verbosity=2)
