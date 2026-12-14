"""sample_batch(augment=True) shifts and colour-jitters each frame on its own."""
import numpy as np

from marty_v1_data.dataset import Dataset


def buffer(frames, root):
    """A Dataset holding frames as one long episode, everything usable."""
    d = Dataset(str(root))
    d.load(len(frames), frames.shape[1:3])   # an empty root: buffers sized, nothing read
    d.camera_scene_memory[:] = frames
    d.task_description_memory[:] = 'task'
    d.episode_end_memory[:] = len(frames)
    d.mem_ctr = len(frames)
    return d


def sampled(d, augment, batch=32):
    """(frames sampled, the stored frames for the same rows)."""
    state, *_ = d.sample_batch(batch, augment=augment, vary_phrases=False)
    return state['camera_scene'], d.camera_scene_memory[state['row']]


def textured(n=20, seed=0):
    return np.random.default_rng(seed).integers(0, 256, (n, 90, 160, 3), dtype=np.uint8)


def test_off_returns_stored_frames(tmp_path):
    out, stored = sampled(buffer(textured(), tmp_path), augment=False)
    assert (out == stored).all()


def test_keeps_shape_and_dtype(tmp_path):
    out, stored = sampled(buffer(textured(), tmp_path), augment=True)
    assert out.shape == stored.shape and out.dtype == np.uint8


def test_shift_is_at_most_8_px_and_differs_per_frame(tmp_path):
    """Brightness and the rest change values, so match by correlation rather than equality."""
    out, stored = sampled(buffer(textured(), tmp_path), augment=True)
    found = []
    for o, x in zip(out.astype(np.float32), stored.astype(np.float32)):
        inner = o[20:70, 20:140].mean(axis=2)
        scores = {(dy, dx): np.corrcoef(inner.ravel(), x[20 - dy:70 - dy, 20 - dx:140 - dx].mean(axis=2).ravel())[0, 1]
                  for dy in range(-8, 9) for dx in range(-8, 9)}
        best = max(scores, key=scores.get)
        assert scores[best] > 0.9
        found.append(best)
    assert len(set(found)) > 1


def test_gray_stays_gray(tmp_path):
    """No tint is ever added (hue is left alone), but brightness varies per frame."""
    out, _ = sampled(buffer(np.full((20, 90, 160, 3), 128, np.uint8), tmp_path), augment=True)
    assert (out[..., 0] == out[..., 1]).all() and (out[..., 1] == out[..., 2]).all()
    assert len(np.unique(out[:, 45, 80, 0])) > 1


def test_buffer_is_never_changed(tmp_path):
    d = buffer(textured(), tmp_path)
    before = d.camera_scene_memory.copy()
    sampled(d, augment=True)
    assert (d.camera_scene_memory == before).all()
