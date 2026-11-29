"""Bind completed local product acceptance to the exact default UI build.

Run only after the current browser, real-video and regression suites pass.
Does not run inference, replace historical CV reports or change any module.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import xml.etree.ElementTree as ET

from product_frontend import verify_product

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/product-ux-v2"


def read(name):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def main():
    product = verify_product()
    browser, real = read("browser-acceptance.json"), read("real-flow.json")
    readiness = read("readiness.json")
    journeys = read("followup-journeys.json")
    for name, report in (("browser", browser), ("real_video", real), ("readiness", readiness), ("followup", journeys)):
        if report.get("passed") is not True or report.get("browser_errors"):
            raise ValueError(f"Incomplete acceptance: {name}")
        if report.get("ui_manifest_sha256") != product["ui_manifest_sha256"]:
            raise ValueError(f"Acceptance is for an older UI build: {name}")
    if browser["external_requests"] or real["llm_calls"] != 0:
        raise ValueError("Unexpected external calls in offline acceptance")
    if readiness["submitted_turns"] != 0 or not real.get("consistency"):
        raise ValueError("Missing source reconciliation or unexpected review during recovery")

    # A live-provider check is optional. Only attach evidence from this exact build.
    live_path = OUT / "live-followup.json"
    live = read(live_path.name) if live_path.is_file() else None
    if live and live.get("ui_manifest_sha256") != product["ui_manifest_sha256"]:
        live = None
    if live and not (live.get("passed") is True and live.get("called") is True and
                     live.get("original_source") is True and live.get("vision_tools") == 0 and
                     live.get("status") == "completed"):
        raise ValueError("Incomplete live follow-up evidence")

    tests = {}
    regression_name = "regression-final.xml" if (OUT / "regression-final.xml").is_file() else "regression-tests.xml"
    for name in (regression_name, "presentation-tests.xml"):
        suites = ET.parse(OUT / name).getroot().iter("testsuite")
        counts = {key: 0 for key in ("tests", "failures", "errors", "skipped")}
        for suite in suites:
            for key in counts:
                counts[key] += int(suite.get(key, "0"))
        if not counts["tests"] or counts["failures"] or counts["errors"]:
            raise ValueError(f"Regression suite failed: {name}")
        tests[name] = counts

    baseline = read("before.json")
    changed, protected = [], 0
    for name, expected in baseline["files"].items():
        if name in {"scripts/run_main.py", "scripts/team_assets.py", "README.md"}:
            continue
        protected += 1
        path = ROOT / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            changed.append(name)
    if changed:
        raise ValueError("Protected analysis/config files changed: " + ", ".join(changed))

    record = {"passed": True, "checked_at": datetime.now(timezone.utc).isoformat(),
              **product, "scope": "Default UI, submission recovery and real-video user journey; no algorithm changes",
              "analysis_files_and_private_config_unchanged": protected,
              "module_sources_and_weights_unchanged": True,
              "new_training": False, "new_manual_labels": False,
              "tests": tests, "browser": browser, "real_video": real, "readiness": readiness,
              "followup_journeys": journeys, "live_followup": live, "deepseek_live_tested": bool(live),
              "limitations": ["One real public CPR clip validates the engineering journey, not clinical accuracy or generalisation.",
                              "Browser fault injection and the full video flow use offline mode. Any live provider sample is reported separately.",
                              "Practice search covers the 50 most recent records. Browser drafts require available local storage."]}
    # Bind the runner versions as well as UI assets; never copy the private .env.
    record["acceptance_script_hashes"] = {
        name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
        for name in ("scripts/product_ux_acceptance.cjs", "scripts/product_real_flow.cjs",
                     "scripts/product_followup_acceptance.cjs", "scripts/product_readiness_acceptance.cjs", "scripts/product_review_assertions.cjs",
                     "tests/test_product_frontend.py")}
    record["delivery_guides"] = {
        name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
        for name in ("docs/当前主线-演示与交付.html", "docs/当前主线-启动与交付.txt")
    }
    destination = ROOT / "docs/product-ux-verification.json"
    destination.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"passed": True, "file": str(destination), "tests": tests,
                      "protected_files_unchanged": protected}))


if __name__ == "__main__":
    main()
