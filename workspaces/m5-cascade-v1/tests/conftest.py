import pytest


@pytest.fixture
def baseline_profile(tmp_path, monkeypatch):
    """Build a throwaway baseline against current code without changing release manifests."""
    import runpy
    import sys

    from cpr_agent.config import ROOT

    path = tmp_path / "current-slots.json"
    with monkeypatch.context() as patch:
        patch.setattr(sys, "argv", ["build_module_profile.py", "--output", str(path)])
        runpy.run_path(str(ROOT / "scripts/build_module_profile.py"), run_name="__main__")
    return path
