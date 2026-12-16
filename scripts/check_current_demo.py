"""Read-only rehearsal check against the running mainline. Does not start an analysis."""

import argparse
import hashlib
import json
from pathlib import Path

import httpx

CATALOG = Path(__file__).resolve().parents[1] / "data/mainline-delivery-v1/demo-cases.json"


def verify(client):
    # Resolve by the live service fingerprint, even when two local releases run side by side.
    actual = client.get("/api/presentation").raise_for_status().json()["analysis_pipeline_sha256"]
    for version in ("v8", "v9"):
        root = CATALOG.parents[4] / "CPR_M1_Stream/refine/head" / ("final" + version)
        alt = root / "data/mainline-delivery-v1/demo-cases.json"
        if alt.exists() and json.loads(alt.read_bytes()).get("pipeline_sha256") == actual:
            samples = {"sample11", "sample40", "sample17", "sample70", "sample110"}
            if version == "v9":
                samples.update({"sample48", "sample3"})
            return verify_catalogue(client, alt, samples)
    return verify_catalogue(client, CATALOG, {"D01", "D02", "D03"})


def verify_catalogue(client, catalogue, expected_ids):
    cases = json.loads(catalogue.read_bytes())["cases"]
    if {r["id"] for r in cases} != expected_ids or len(cases) != len(expected_ids):
        raise ValueError("Unexpected demo catalogue")
    guide = client.get("/demo").raise_for_status().text
    for case in cases:
        key = case["id"]
        url = "/demo/open/" + key
        if url not in guide:
            raise ValueError(f"{key}: guide link missing")
        res = client.get(url, headers={"Accept": "application/json"})
        if res.status_code != 200 or "cpr.workspace" not in res.text:
            raise ValueError(f"{key}: cannot open saved case ({res.status_code}): {res.text[:180]}")
        asset = "/api/assets/" + case["workspace"]["asset_id"]
        expected = client.get(asset).raise_for_status().json()["sha256"]
        digest = hashlib.sha256()
        with client.stream("GET", asset + "/media") as video:
            video.raise_for_status()
            for chunk in video.iter_bytes():
                digest.update(chunk)
        if digest.hexdigest() != expected:
            raise ValueError(f"{key}: media hash mismatch")
        print(f"{key}: navigation and video verified")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8013)
    args = parser.parse_args()
    with httpx.Client(base_url=f"http://127.0.0.1:{args.port}", timeout=60, trust_env=False) as client:
        verify(client)
