import os
from datetime import date

import numpy as np

from marty_v1_data import Dataset

MOVE, IDLE = [0.5, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0]


def save(root, task, stamp, actions, fumble=(), link_drop=()):
    """A shard of len(actions) steps at 20 Hz, saved as shard_<stamp>.npz."""
    s = Dataset(str(root)).new_shard(task, 100, control_hz=20, gripper_present=True, calibration={},
                                     marty_commit='a', data_commit='b')
    for i, a in enumerate(actions):
        obs = {'joint_pos': np.zeros(6, np.float32), 'joint_vel': np.zeros(6, np.float32)}
        info = {'jpeg': b'\xff\xd8', 'applied_action': None, 'link_ok': i not in link_drop,
                'state_t': 0.0, 'frame_t': 0.0, 'client_t': 0.0, 'frame_age_ms': 0.0, 'obs_age_ms': 0.0}
        s.store(obs, np.array(a, float), info, done=False, exclude_action=i in fumble or i in link_drop)
    path = s.save()
    os.replace(path, os.path.join(os.path.dirname(path), f"shard_{stamp}.npz"))


def test_summary_counts_demos_and_time_per_task(tmp_path):
    save(tmp_path, "Pick up the stapler", "2026_12_06_10_00_00", [MOVE] * 40)
    save(tmp_path, "Pick up the stapler", "2026_12_07_10_00_00", [MOVE] * 30 + [IDLE] * 10, fumble={3})
    save(tmp_path, "Open the drawer", "2026_12_07_11_00_00", [MOVE] * 20, link_drop={5})
    s = Dataset(str(tmp_path)).summary(today=date(2026, 12, 7))

    stapler_bytes = sum(f.stat().st_size for f in (tmp_path / 'pick_up_the_stapler').iterdir())
    drawer_bytes = sum(f.stat().st_size for f in (tmp_path / 'open_the_drawer').iterdir())
    assert s['total'] == {'demos': 3, 'today': 2, 'seconds': 5.0, 'bytes': stapler_bytes + drawer_bytes}
    drawer, stapler = s['tasks']                       # sorted by task name
    assert stapler == {'task': 'pick_up_the_stapler', 'description': 'Pick up the stapler',
                       'demos': 2, 'today': 1, 'seconds': 4.0, 'mean_seconds': 2.0,
                       'idle_frac': 10 / 80, 'fumbled': 1, 'last': '2026-12-07 10:00:00',
                       'bytes': stapler_bytes, 'phrases': {'train': 1, 'eval': 0}}
    assert drawer['demos'] == 1 and drawer['fumbled'] == 0   # a link drop isn't a fumble


def test_summary_an_empty_or_missing_root(tmp_path):
    empty = {'total': {'demos': 0, 'today': 0, 'seconds': 0.0, 'bytes': 0}, 'tasks': []}
    assert Dataset(str(tmp_path)).summary() == empty
    assert Dataset(str(tmp_path / 'nope')).summary() == empty


def test_summary_skips_temp_files_and_sees_new_shards(tmp_path):
    d = Dataset(str(tmp_path))   # one Dataset throughout, as the station keeps one: its cache must see new shards
    save(tmp_path, "Pick up the stapler", "2026_12_07_10_00_00", [MOVE] * 20)
    (tmp_path / 'pick_up_the_stapler' / 'shard_2026_12_07_10_00_05.npz.tmp').write_bytes(b'half')
    assert d.summary()['total']['demos'] == 1
    shard = tmp_path / 'pick_up_the_stapler' / 'shard_2026_12_07_10_00_00.npz'
    assert d.summary()['total']['bytes'] == shard.stat().st_size   # not the .tmp
    save(tmp_path, "Pick up the stapler", "2026_12_07_10_01_00", [MOVE] * 20)
    assert d.summary()['total']['demos'] == 2


def test_summary_counts_each_tasks_phrases(tmp_path):
    save(tmp_path, "Pick up the stapler", "2026_12_07_10_00_00", [MOVE] * 20)
    d = Dataset(str(tmp_path))
    d.set_phrases('pick_up_the_stapler', ["Grab the stapler", "Lift the stapler"], ["Take it"])
    stapler, = d.summary()['tasks']
    assert stapler['phrases'] == {'train': 3, 'eval': 1}   # the description and two more
    shard = tmp_path / 'pick_up_the_stapler' / 'shard_2026_12_07_10_00_00.npz'
    assert stapler['bytes'] == shard.stat().st_size   # demo bytes only
