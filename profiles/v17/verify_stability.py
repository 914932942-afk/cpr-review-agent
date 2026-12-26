"""Exercise the V17 upload budget and demo reuse with no network or user data."""
import hashlib
from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
WS = ROOT / "data/team-v17/workspaces/m5-cascade-v1"
sys.path[:0] = [str(WS / "backend"), str(ROOT / "scripts")]
from cpr_agent import upload_validation as u
import start_defence as demo


class Stability(unittest.TestCase):
    def test_upload_guard(self):
        inspector = u.UploadInspector(SimpleNamespace(ml_python=sys.executable))
        with patch.object(u.subprocess, "run") as run:
            run.side_effect = subprocess.TimeoutExpired("probe", 90)
            with self.assertRaises(u.DomainError) as err:
                inspector.inspect("fake.mp4")
            self.assertEqual(err.exception.code, "UPLOAD_CHECK_TIMEOUT")
            self.assertEqual(run.call_args.kwargs["timeout"], 90)
            run.side_effect = None
            policy = hashlib.sha256((WS / "scripts/vision_worker.py").read_bytes()).hexdigest()
            meta = dict(decoded_frames=917, fps=25, dimensions_hw=[2160,3840])
            def probe():
                result = dict(policy_sha256=policy, metadata=meta, status="passed")
                run.return_value = SimpleNamespace(returncode=0, stdout=json.dumps(result).encode())
                return inspector.inspect("fake.mp4")
            self.assertEqual(probe()["duration_seconds"], 36.68)
            meta["decoded_frames"] = 1126
            with self.assertRaises(u.DomainError):
                probe()
            meta.update(decoded_frames=901, fps=20)
            with self.assertRaises(u.DomainError):
                probe()

    def test_prevent_stale_demo(self):
        h = hashlib.sha256((ROOT / "profiles/v17/integrity.json").read_bytes()).hexdigest()
        with patch.object(demo.urllib.request, "urlopen") as load, patch.object(demo,"ROOT",ROOT):
            load.return_value = BytesIO(b'{"ui_manifest_sha256":"old"}')
            with self.assertRaises(SystemExit):
                demo.verify_active()
            load.return_value = BytesIO(json.dumps(dict(ui_manifest_sha256=h)).encode())
            demo.verify_active()


if __name__ == "__main__":
    unittest.main(verbosity=2)
