"""Read-only replay cue for a verified whole-clip review. No ML imports in the web process."""

import json
import math

from .branch_vision import artifact_path
from .evidence import read_bound_artifact
from .models import BranchReceipt, ClipPrediction
from .store import DomainError
from .vision import VisionError


# The normal-veto implication below and score semantics were checked for this worker profile.
PROFILE = "single-view-v15-branches-v1:4b98f9a009847580c82b50d5862b375b1a18917b190f5955957c1cb8b51ce4c8"
REPLAY_NOTE = (
    '<aside class="notice" aria-label="Posture replay cue"><strong>Replay the squat and standing posture</strong>'
    '<p>The combined model flagged both postures. The skeleton branch supports standing and gives evidence '
    'against squatting, while the RGB branch supports squatting. Watch the hips and knees across the whole '
    'clip before accepting the squat flag. The saved findings and confidence estimates are shown below.</p></aside>'
)


def _margin(branch, label):
    row, = [s for s in branch["scores"] if s["original_label_id"] == label]

    def logit(value):
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError("Invalid branch score")
        value = min(max(value, 1e-7), 1 - 1e-7)
        return math.log(value / (1 - value))

    return logit(row["uncalibrated_score"]) - logit(row["threshold"])


def disputed_squat(fused, skeleton, rgb):
    flags = fused["predicted_original_label_ids"]
    if not {7, 8}.issubset(flags):
        return False
    audit = fused["m2_fusion"]
    if audit["rgb_weights"]["7"] != 1 or 7 not in audit["protected_specialist_label_ids"]:
        return False
    # For class 7 in this profile a fully weighted, protected RGB positive reaches the
    # final flags only with the normal veto open; hand overrides apply to classes 1 and 2.
    used, requested = (fused["rgb_audit"][k] for k in ("frames", "requested_frames"))
    if not 0 < requested or not .75 * requested <= used <= requested:
        return False
    if 7 in skeleton["predicted_original_label_ids"] or 8 not in skeleton["predicted_original_label_ids"]:
        return False
    if 7 not in rgb["predicted_original_label_ids"]:
        return False
    support = min(-_margin(skeleton, 7), _margin(skeleton, 8))
    return support > 0 and support >= .25 * max(0., _margin(rgb, 7))


def replay_cue(store, settings, snapshot, evidence):
    review = evidence.get("review") or {}
    if evidence.get("status") != "available" or not {7, 8}.issubset(review.get("displayed_label_ids", [])):
        return False
    try:
        pred = ClipPrediction.model_validate(snapshot["response"]["prediction"])
        if pred.profile_id != PROFILE or pred.analysis_route != "full-v15" or not {7, 8}.issubset(pred.predicted_label_ids):
            return False
        if (review["source_execution_id"], review["artifact_sha256"]) != (pred.execution_id, pred.artifact_sha256):
            return False
        final = read_bound_artifact(pred, settings.data_dir)
        bindings = store.get_tool(pred.execution_id)["request"]["input_bindings"]
        branches = []
        for name in ("skeleton", "rgb"):
            tool = name + ".predict"
            execution = store.get_tool(bindings[name + "_receipt_id"])
            receipt = BranchReceipt.model_validate(execution["output"])
            if (execution["status"] != "succeeded" or receipt.tool_id != tool
                    or receipt.artifact_sha256 != final["dependencies"][tool]
                    or receipt.clip_id != pred.clip_id or receipt.video_sha256 != pred.video_sha256
                    or receipt.profile_id != pred.profile_id or receipt.bundle_sha256 != pred.bundle_sha256):
                return False
            branches.append(json.loads(artifact_path(receipt, settings).read_bytes()))
        if branches[0]["shared_pose_sha256"] != branches[1]["shared_pose_sha256"]:
            return False
        return disputed_squat(final, *branches)
    except (KeyError, ValueError, TypeError, OSError, DomainError, VisionError):
        # A review cue is optional; lack of its supporting evidence must never break an export.
        return False

