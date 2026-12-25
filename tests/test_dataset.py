import io
import json

import numpy as np
import pytest
from PIL import Image

from marty_v1_data import SCHEMA_VERSION, Dataset

TASK = "Pick up the RED cup!"


def jpeg(color):
    buf = io.BytesIO()
    Image.new('RGB', (640, 360), color).save(buf, 'JPEG')
    return buf.getvalue()


def step(i, joint_pos=None):
    data = jpeg((i * 20 % 256, 40, 90))
    obs = {'camera_scene': np.asarray(Image.open(io.BytesIO(data)).convert('RGB')),
           'joint_pos': np.array(joint_pos if joint_pos is not None else [i, 1, 2, 3, 4, 0.5], np.float32),
           'joint_vel': np.zeros(6, np.float32)}
    info = {'jpeg': data, 'applied_action': None, 'link_ok': True, 'state_t': 100.0 + i * 0.05,
            'frame_t': 99.99 + i * 0.05, 'client_t': 5.0 + i * 0.05, 'frame_age_ms': 10.0, 'obs_age_ms': 3.0}
    return obs, info


def shard(tmp_path, n=5, max_size=50):
    return Dataset(str(tmp_path)).new_shard(TASK, max_size, control_hz=20, gripper_present=True,
                                            calibration={'zeros': [1, 2, 3, 4, 5]}, marty_commit='abc',
                                            data_commit='def')


def fill(s, actions, done=None, exclude=None, link_ok=None, joint_pos=None):
    for i, a in enumerate(actions):
        obs, info = step(i, joint_pos)
        if link_ok is not None:
            info['link_ok'] = link_ok[i]
        s.store(obs, np.array(a, float), info, done=bool(done and done[i]),
                exclude_action=bool(exclude and exclude[i]))


MOVE, IDLE = [0.5, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0]


def test_task_slug():
    assert Dataset.task_slug(TASK) == "pick_up_the_red_cup"
    assert len(Dataset.task_slug("word " * 40)) <= 60


def test_save_round_trip(tmp_path):
    s = shard(tmp_path)
    fill(s, [MOVE, IDLE, MOVE, IDLE, MOVE])
    path = s.save()
    assert path.startswith(str(tmp_path / 'pick_up_the_red_cup' / 'shard_')) and path.endswith('.npz')
    data = np.load(path)
    assert str(data['schema_version']) == SCHEMA_VERSION == "marty-1"
    assert str(data['task_description']) == TASK and str(data['task_name']) == "pick_up_the_red_cup"
    assert str(data['robot']) == "marty-v1" and str(data['done_source']) == "press"
    decoded = Dataset.decode_frames(data)
    assert decoded.shape == (5, 360, 640, 3)
    for i in range(5):
        assert np.array_equal(decoded[i], step(i)[0]['camera_scene'])
    assert list(data['idle']) == [False, True, False, True, False]
    assert np.isnan(data['applied_action']).all()
    assert json.loads(str(data['calibration'])) == {'zeros': [1, 2, 3, 4, 5]}
    for key in ('joint_pos', 'joint_vel', 'action', 'done', 'exclude_action', 'link_ok', 'reward', 'state_t',
                'frame_t', 'client_t', 'frame_age_ms', 'obs_age_ms', 'control_hz', 'gripper_present',
                'marty_commit', 'data_commit', 'camera_jpeg', 'camera_jpeg_offsets'):
        assert key in data.files, key
    assert data['action'].shape == (5, 6) and data['joint_pos'].shape == (5, 6)


def test_overrun_raises(tmp_path):
    s = shard(tmp_path, max_size=2)
    fill(s, [MOVE, MOVE])
    with pytest.raises(ValueError):
        fill(s, [MOVE])


def loaded(tmp_path, actions, keep_idle=0.0, **kw):
    s = shard(tmp_path)
    fill(s, actions, **kw)
    s.save()
    d = Dataset(str(tmp_path))
    d.load((90, 160), keep_idle=keep_idle)
    return d


def test_reader_drops_idle_but_keeps_done(tmp_path):
    actions = [MOVE] * 5 + [IDLE] * 3 + [IDLE, IDLE]
    done = [False] * 8 + [True, True]
    assert loaded(tmp_path, actions, done=done).mem_ctr == 7
    assert loaded(tmp_path / 'b', actions, keep_idle=1.0, done=done).mem_ctr == 10


def test_reader_keeps_a_fraction_of_idle(tmp_path):
    actions = [MOVE] * 5 + [IDLE] * 10
    d = loaded(tmp_path, actions, keep_idle=0.2)
    assert d.mem_ctr == 7
    assert (d.action_memory[:d.mem_ctr].any(axis=1)).sum() == 5


def test_keep_idle_out_of_range(tmp_path):
    with pytest.raises(ValueError):
        loaded(tmp_path, [MOVE], keep_idle=1.5)


def test_reader_keeps_the_same_idle_steps_every_load(tmp_path):
    s = shard(tmp_path)
    fill(s, [MOVE] * 10 + [IDLE] * 40)
    s.save()
    picks = []
    for _ in range(2):
        d = Dataset(str(tmp_path))
        d.load((90, 160), keep_idle=0.25)
        picks.append(d.joint_pos_memory[:d.mem_ctr, 0])  # joint 0 is the step number in fill()
    assert len(picks[0]) == 10 + 10
    assert (picks[0][:10] == np.arange(10)).all()
    assert (picks[0] == picks[1]).all()


def test_reader_reduces_frames(tmp_path):
    d = loaded(tmp_path, [MOVE] * 3)
    assert d.camera_scene_memory.shape[1:] == (90, 160, 3)


def test_action_mask_excludes_done_fumble_and_link_drops(tmp_path):
    d = loaded(tmp_path, [MOVE] * 4, done=[False, False, False, True],
               exclude=[False, True, False, False], link_ok=[True, True, False, True])
    assert list(d.action_ok_memory[:4]) == [True, False, False, False]
    state, actions, mask, tasks = d.sample_batch(8)
    assert state['camera_scene'].shape == (8, 90, 160, 3)
    assert actions.shape == (8, 1, 6) and tasks[0] == TASK


def test_nan_joint_names_the_shard(tmp_path):
    s = shard(tmp_path)
    fill(s, [MOVE], joint_pos=[np.nan, 1, 2, 3, 4, 0.5])
    path = s.save()
    with pytest.raises(ValueError, match=path.split('/')[-1]):
        Dataset(str(tmp_path)).load((90, 160))


def test_reader_rejects_franka_shard(tmp_path):
    (tmp_path / 'x').mkdir()
    np.savez(tmp_path / 'x' / 'shard_old.npz', schema_version=2, action=np.zeros((1, 9)))
    with pytest.raises(ValueError, match='marty-1'):
        Dataset(str(tmp_path)).load((90, 160))


def with_phrases(tmp_path):
    s = shard(tmp_path)
    fill(s, [MOVE] * 5)
    s.save()
    d = Dataset(str(tmp_path))
    d.set_phrases('pick_up_the_red_cup', ["Grab the red cup", "Lift the red cup"], ["Take the red cup"])
    d.load((90, 160))
    return d


def test_batches_draw_from_the_description_and_train_phrases_never_eval(tmp_path):
    np.random.seed(0)
    d = with_phrases(tmp_path)
    seen = set()
    for _ in range(20):
        seen.update(d.sample_batch(16)[3])
    assert seen == {TASK, "Grab the red cup", "Lift the red cup"}


def test_vary_phrases_off_keeps_the_stored_description(tmp_path):
    d = with_phrases(tmp_path)
    assert set(d.sample_batch(64, vary_phrases=False)[3]) == {TASK}


def test_dataset_lists_each_tasks_phrases_for_eval(tmp_path):
    d = with_phrases(tmp_path)
    assert d.phrases('pick_up_the_red_cup') == {'train': [TASK, "Grab the red cup", "Lift the red cup"],
                                                'eval': ["Take the red cup"]}


def test_a_task_without_phrases_trains_on_its_description(tmp_path):
    d = loaded(tmp_path, [MOVE] * 5)
    assert set(d.sample_batch(16)[3]) == {TASK}
    assert d.phrases('pick_up_the_red_cup') == {'train': [TASK], 'eval': []}


def test_making_a_dataset_reads_nothing(tmp_path):
    d = Dataset(str(tmp_path / 'not_there_yet'))
    assert d.tasks() == [] and not d.loaded
    with pytest.raises(RuntimeError, match='load'):
        d.sample_batch(4)


def test_joint_offset_is_per_batch_and_never_changes_the_data(tmp_path):
    d = loaded(tmp_path, [MOVE] * 5)
    before = d.joint_pos_memory.copy()
    state, *_ = d.sample_batch(64)
    assert (state['joint_pos'] == d.joint_pos_memory[state['row']]).all()   # off by default
    state, *_ = d.sample_batch(64, joint_offset=3.0)
    noise = state['joint_pos'] - d.joint_pos_memory[state['row']]
    assert np.abs(noise).max() <= 3.0 and np.abs(noise).max() > 0
    assert (d.joint_pos_memory == before).all()


def test_load_again_replaces_what_was_loaded(tmp_path):
    d = loaded(tmp_path, [MOVE] * 5)
    d.load((90, 160))
    assert d.mem_ctr == 5


def test_load_sizes_buffers_to_exact_step_count(tmp_path):
    d = loaded(tmp_path, [MOVE] * 5 + [IDLE] * 4, keep_idle=0.5)
    assert d.mem_ctr == d.mem_size == 7
    assert d.camera_scene_memory.shape == (7, 90, 160, 3)
    assert len(d.action_memory) == 7

    empty = Dataset(str(tmp_path / 'empty'))
    empty.load((90, 160))
    assert empty.mem_ctr == empty.mem_size == 0
    assert empty.camera_scene_memory.shape == (0, 90, 160, 3)


def test_task_power_weights_mixed_batches(tmp_path):
    """Two tasks with a 9:1 step ratio: power 1 -> 90/10, power 0.5 -> 75/25, power 0 -> 50/50."""
    ds = Dataset(str(tmp_path))
    for task, n in [("Big task", 90), ("Small task", 10)]:
        s = ds.new_shard(task, n, control_hz=20, gripper_present=True, calibration={},
                         marty_commit='abc', data_commit='def')
        fill(s, [MOVE] * n)
        s.save()
    ds.load((90, 160))

    np.random.seed(0)
    for power, expected_big in [(1.0, 0.90), (0.5, 0.75), (0.0, 0.50)]:
        _, _, _, tasks = ds.sample_batch(4000, vary_phrases=False, task_power=power)
        big_share = sum(t == "Big task" for t in tasks) / len(tasks)
        assert abs(big_share - expected_big) < 0.03, f"power={power}: got {big_share:.3f}"
        # Mixed batches: both tasks appear together in a single batch.
        assert set(tasks) == {"Big task", "Small task"}

    with pytest.raises(ValueError, match="task_power"):
        ds.sample_batch(4, task_power=-0.5)
