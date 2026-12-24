"""Single-use, process-local samples from the completed pose stage. No disk cache."""
from contextvars import ContextVar

import cv2
import numpy as np

_slot = ContextVar("pose_samples", default=None)


def clear():
    _slot.set(None)


def take(video_sha, pipeline_sha, pose_sha, count):
    entry = _slot.get()
    clear()
    if entry is None or entry[0] != (video_sha, pipeline_sha, pose_sha, count):
        return None
    return entry[1]


class Samples:
    def __init__(self):
        clear()
        self.full = []
        self.local = []
        self.size = None

    def add(self, frame, pose):
        from local_review import TESTED_SIZES, crop_pair

        self.size = frame.shape[1], frame.shape[0]
        i = len(self.full)
        self.full.append(cv2.resize(frame, (224, 224), interpolation=cv2.INTER_AREA)[:, :, ::-1])
        if i in (2, 6, 10, 13) and self.size in TESTED_SIZES:
            try:
                self.local.append(crop_pair(frame, pose[:17, :2].astype(float)))
            except (ValueError, cv2.error):
                # Local review will retry its own checked decoder.
                pass

    def publish(self, video_sha, pipeline_sha, pose_sha, count, anchors):
        expected = np.linspace(0, count - 1, 16).round().astype(int).tolist()
        if len(self.full) != 16 or sorted(anchors) != expected:
            return
        local = np.stack(self.local) if len(self.local) == 4 else None
        payload = (np.stack(self.full), self.size, local)
        _slot.set(((video_sha, pipeline_sha, pose_sha, count), payload))
