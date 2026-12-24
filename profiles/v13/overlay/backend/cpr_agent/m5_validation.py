"""Lightweight RGB receipt checks, independent of the inference process."""
import json
from pathlib import Path
from zipfile import ZipFile

MOBILE = "mobilenet-v2-avg-v1"
WEIGHTS = "data/m5-mobile/student_m0_578_5c.pt"
LABELS = [1, 2, 5, 7, 9]


def validate_visual_metadata(raw, settings):
    from .vision import VisionError

    profile = json.loads(settings.branch_manifest.read_bytes())
    if profile["module_slots"]["M5"] != MOBILE:
        raise VisionError("M5_MOBILE_PROFILE_INVALID")
    n = raw.get("decoded_frames")
    if type(n) is not int or n < 8:
        raise VisionError("M5_VISUAL_SUPPORT_INVALID")
    count = min(n, 16)
    indices = [round(i * (n - 1) / (count - 1)) for i in range(count)]
    scores = raw.get("scores", [])
    if (
        raw.get("selected_frame_indices") != indices
        or raw.get("sampling_profile") != "uniform16-v15"
        or raw.get("rgb_audit") != dict(frames=count, requested_frames=count)
        or raw.get("hand_shape_audit") != dict(available=False, requested_frames=count, usable_frames=0)
        or raw.get("m5_mobile") != dict(algorithm=MOBILE, weights_sha256=profile["sources"][WEIGHTS],
                                       pooling="mean", input_size=224, threshold=0.20)
        or "m5_cascade" in raw
        or raw.get("supported_label_ids") != LABELS
        or [s["original_label_id"] for s in scores] != LABELS
        or any(s["threshold"] != 0.20 or not 0 <= s["uncalibrated_score"] <= 1 for s in scores)
        or raw["predicted_original_label_ids"] != [
            s["original_label_id"] for s in scores if s["uncalibrated_score"] > 0.20
        ]
    ):
        raise VisionError("M5_MOBILE_RECEIPT_INVALID")


def validate_visual_archive(raw, artifact):
    from .vision import VisionError

    array = Path(artifact).parent / raw["files"][0]["name"]
    keys = ["label_ids", "scores", "thresholds", "eligible", "normal_veto_threshold", "hand_override"]
    with ZipFile(array) as z:
        if sorted(z.namelist()) != sorted(k + ".npy" for k in keys):
            raise VisionError("M5_MOBILE_ARCHIVE_INVALID")


def visual_summary(store, settings, prediction):
    from .branch_vision import artifact_path, validate_branch

    if (
        not prediction
        or prediction.analysis_route != "full-v15"
        or getattr(settings, "vision_pipeline", "monolithic") != "branches"
    ):
        return None
    profile = json.loads(settings.branch_manifest.read_text(encoding="utf-8"))
    if profile.get("module_slots", {}).get("M5") != MOBILE:
        return None
    final = store.get_tool(prediction.execution_id)
    source = store.get_tool(final["request"]["input_bindings"]["rgb_receipt_id"])
    receipt = validate_branch(source["output"], store, settings)
    raw = json.loads(artifact_path(receipt, settings).read_text(encoding="utf-8"))
    audit = raw.get("m5_mobile")
    if not audit:
        return None
    return {
        "mode": "lightweight",
        "sampled_frames": raw["rgb_audit"]["frames"],
        "requested_frames": raw["rgb_audit"]["requested_frames"],
        "hand_details_available": raw["hand_shape_audit"]["available"],
        "scope_unchanged": True,
        "source_execution_id": receipt.execution_id,
    }
