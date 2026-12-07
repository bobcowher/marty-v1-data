"""The one place marty's camera frames get resized.

Marty's wrist camera gives 640x360 (H=360, W=640) and frames are never cropped.
Reductions are integer ratios only, as in franka-kitchen-data: at an integer ratio
every output pixel is exactly an NxN block average, so PIL, cv2 and torch all agree
and a resize done anywhere (a GPU training loop, a model's own processor) matches this
one. The one fractional path is resize_vlm, for a pretrained model's input size.
"""
import numpy as np
from PIL import Image

SOURCE_SIZE = (360, 640)
# (height, width) at the common divisors of 360 and 640 (1, 2, 4, 5, 8, 10)
SUPPORTED_SIZES = ((360, 640), (180, 320), (90, 160), (72, 128), (45, 80), (36, 64))


def _batch(frames):
    single = frames.ndim == 3
    frames = np.ascontiguousarray(frames[None] if single else frames)
    if frames.shape[1:3] != SOURCE_SIZE:
        raise ValueError(f"frames are {frames.shape[2]}x{frames.shape[1]}, expected marty's "
                         f"{SOURCE_SIZE[1]}x{SOURCE_SIZE[0]}")
    return frames, single


def _resample(frames, size, method):
    out = np.empty((len(frames), size[0], size[1], 3), dtype=np.uint8)
    for i, frame in enumerate(frames):
        out[i] = np.asarray(Image.fromarray(frame).resize((size[1], size[0]), method))
    return out


def resize(frames, size):
    """Reduce (H,W,3) or (N,H,W,3) frames to size = (height, width), BOX-averaged."""
    size = tuple(size)
    if size not in SUPPORTED_SIZES:
        raise ValueError(f"{size} is not a supported size; use one of {list(SUPPORTED_SIZES)} "
                         f"(integer reductions of {SOURCE_SIZE}), or resize_vlm for a model's input")
    frames, single = _batch(frames)
    out = frames.copy() if size == SOURCE_SIZE else _resample(frames, size, Image.Resampling.BOX)
    return out[0] if single else out


def resize_vlm(frames, size):
    """Lanczos to a pretrained model's input size; any (height, width) no larger than the source."""
    size = tuple(size)
    if size[0] > SOURCE_SIZE[0] or size[1] > SOURCE_SIZE[1]:
        raise ValueError(f"{size} would upsample {SOURCE_SIZE} frames")
    frames, single = _batch(frames)
    out = _resample(frames, size, Image.Resampling.LANCZOS)
    return out[0] if single else out
