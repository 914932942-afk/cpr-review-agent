"""Mirror-view consistency for the 17 body joints. Keep the 16 shared RGB anchors intact."""

import numpy as np
import torch
from pose_batch import infer


def agree(original, mirror, boxes):
    other = mirror[:, [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]].copy()
    boxes = np.asarray(boxes)
    width = boxes[:, 2] - boxes[:, 0]
    other[:, :, 0] = (boxes[:, 0] + boxes[:, 2] - width / 192)[:, None] - other[:, :, 0]
    result = original.copy()
    main = result[:, :17]
    mask = (
        (np.linalg.norm(main[:, :, :2] - other[:, :, :2], axis=2) < 0.04 * width[:, None])
        & (main[:, :, 2] >= 0.2)
        & (other[:, :, 2] >= 0.35)
    )
    main[mask, :2] = (main[mask, :2] + other[mask, :2]) / 2
    return result


@torch.inference_mode()
def paired(net, images, boxes):
    primary = infer(net, images, boxes)
    reflected = infer(net, [a[:, ::-1].copy() for a in images], boxes)
    return agree(primary, reflected, boxes)
