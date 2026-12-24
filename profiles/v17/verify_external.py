"""Protocol tests on synthetic inputs only."""

from pathlib import Path
import json
from tempfile import TemporaryDirectory
import unittest

from external import PROFILES, commit, freeze, score, slow


def run_at(rate):
    return dict(
        verified=True, occlusions=[], strokes=[i * 60 / rate for i in range(20)]
    )


class BlindProtocol(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.labels = self.root / "key.json"
        self.hashes = []
        self.truth = {
            k: dict(
                recording=k,
                participant=k,
                independent=True,
                sha256=k * 64,
                segment=run_at(80 if k == "a" else 135),
            )
            for k in "ab"
        }
        for version in PROFILES:
            state = "uncertain" if version == "v16" else "model_flagged"
            data = {"a": ["a" * 64, state], "b": ["b" * 64, "not_flagged"]}
            self.hashes.append(
                commit(
                    self.root / (version + ".json"),
                    dict(pipeline=freeze(version), rows=data),
                )
            )

    def call(self):
        self.labels.write_text(json.dumps(self.truth))
        return score(self.root, self.hashes, self.labels)

    def test_frozen_predictions_before_labels(self):
        with self.assertRaisesRegex(ValueError, "predictions changed"):
            score(self.root, ["changed"] * 2, self.labels)

    def test_exclude_overlap(self):
        self.truth["a"]["participant"] = "b"
        with self.assertRaisesRegex(ValueError, "repeated"):
            self.call()

    def test_unknown_origin(self):
        self.truth["a"]["independent"] = False
        with self.assertRaisesRegex(ValueError, "provenance"):
            self.call()

    def test_slow_only(self):
        self.assertTrue(slow(run_at(90)))
        self.assertFalse(slow(run_at(100)))
        self.assertFalse(slow(run_at(135)))
        with self.assertRaises(ValueError):
            slow(dict(run_at(90), verified=False))

    def test_coverage_and_reuse(self):
        result = self.call()
        self.assertEqual(result["v16"]["deferred_positive"], 1)
        self.assertEqual(result["v17"]["tp"], 1)
        self.assertEqual(result["v17"]["tn"], 1)
        with self.assertRaises(FileExistsError):
            self.call()


if __name__ == "__main__":
    unittest.main()
