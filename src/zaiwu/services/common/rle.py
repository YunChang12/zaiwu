"""RLE (Run-Length Encoding) helpers for binary masks."""
from __future__ import annotations

import json

import numpy as np


def mask_to_rle(mask: np.ndarray) -> str:
    """Encode a binary mask [H, W] to a COCO RLE JSON string."""
    from pycocotools import mask as mask_util

    h, w = mask.shape[:2]
    rle = mask_util.encode(np.asfortranarray(mask.astype(np.uint8)))
    counts = rle["counts"]
    if isinstance(counts, bytes):
        counts = counts.decode("utf-8")
    return json.dumps({"size": [h, w], "counts": counts})


def rle_to_mask(rle_str: str) -> np.ndarray:
    """Decode a COCO RLE JSON string to a binary mask [H, W] (uint8)."""
    from pycocotools import mask as mask_util

    obj = json.loads(rle_str)
    counts = obj["counts"]
    if isinstance(counts, str):
        counts = counts.encode("utf-8")
    rle = {"size": obj["size"], "counts": counts}
    return mask_util.decode(rle).astype(np.uint8)


__all__ = ["mask_to_rle", "rle_to_mask"]
