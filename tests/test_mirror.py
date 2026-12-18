"""sample_batch(mirror=True) swaps left and right in half the samples: frame, joints and actions together."""
import numpy as np

from marty_v1_data.dataset import MIRROR_SLIDE, Dataset

W = 160
SLIDE = round(W * MIRROR_SLIDE)


def loaded(root, task='pick up the cup', n=40):
    """A Dataset holding one long episode of random frames, joints and actions, everything usable."""
    rng = np.random.default_rng(0)
    d = Dataset(str(root))
    d.load(n, (90, W))   # an empty root: buffers sized, nothing read
    d.camera_scene_memory[:] = rng.integers(0, 256, d.camera_scene_memory.shape, dtype=np.uint8)
    d.joint_pos_memory[:] = rng.uniform(1, 40, d.joint_pos_memory.shape)
    d.action_memory[:] = rng.uniform(0.1, 1, d.action_memory.shape)
    d.task_description_memory[:] = task
    d.episode_end_memory[:] = n
    d.mem_ctr = n
    return d


def test_frame_joints_and_actions_flip_together(tmp_path):
    d = loaded(tmp_path)
    state, actions, _, _ = d.sample_batch(200, chunk_size=4, mirror=True, vary_phrases=False)
    sign = np.array([-1, 1, 1, 1, -1, 1])   # base and spinner change sides, the rest don't
    flipped = 0
    for i, row in enumerate(state['row']):
        frame, joints = d.camera_scene_memory[row], d.joint_pos_memory[row]
        chunk = d.action_memory[np.minimum(row + np.arange(4), d.mem_ctr - 1)]
        if state['joint_pos'][i, 0] < 0:
            flipped += 1
            np.testing.assert_array_equal(state['camera_scene'][i][:, SLIDE:], frame[:, ::-1][:, :W - SLIDE])
            np.testing.assert_allclose(state['joint_pos'][i], joints * sign)
            np.testing.assert_allclose(actions[i], chunk * sign)
        else:
            np.testing.assert_array_equal(state['camera_scene'][i], frame)
            np.testing.assert_allclose(state['joint_pos'][i], joints)
            np.testing.assert_allclose(actions[i], chunk)
    assert 60 < flipped < 140


def test_off_by_default(tmp_path):
    state, actions, _, _ = loaded(tmp_path).sample_batch(100, vary_phrases=False)
    assert (state['joint_pos'] > 0).all() and (actions > 0).all()


def test_a_task_that_names_a_side_is_never_mirrored(tmp_path):
    state, actions, _, _ = loaded(tmp_path, 'Pick up the LEFT cup').sample_batch(100, mirror=True, vary_phrases=False)
    assert (state['joint_pos'] > 0).all() and (actions > 0).all()


def test_the_loaded_data_is_never_changed(tmp_path):
    d = loaded(tmp_path)
    before = [m.copy() for m in (d.camera_scene_memory, d.joint_pos_memory, d.action_memory)]
    d.sample_batch(100, chunk_size=4, mirror=True, augment=True, vary_phrases=False)
    for m, b in zip((d.camera_scene_memory, d.joint_pos_memory, d.action_memory), before):
        np.testing.assert_array_equal(m, b)
