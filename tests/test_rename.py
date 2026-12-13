import os

import numpy as np
import pytest

from marty_v1_data.rename import rename_task
from tests.test_stats import MOVE, save


def shards(root, task):
    d = os.path.join(root, task)
    return sorted(os.listdir(d)) if os.path.isdir(d) else []


def label(root, task, name):
    with np.load(os.path.join(root, task, name)) as z:
        return str(z['task_name']), str(z['task_description'])


def test_rename_relabels_every_shard_and_moves_the_folder(tmp_path):
    save(tmp_path, "Put the purple cube in the box", "2026_12_07_10_00_00", [MOVE] * 5)
    save(tmp_path, "Put the purple cube in the box", "2026_12_07_10_01_00", [MOVE] * 5)
    result = rename_task(str(tmp_path), 'put_the_purple_cube_in_the_box', "Put the purple block in the box")

    assert result == {'task': 'put_the_purple_block_in_the_box', 'moved': 2, 'merged': False}
    assert not os.path.exists(tmp_path / 'put_the_purple_cube_in_the_box')
    names = shards(tmp_path, 'put_the_purple_block_in_the_box')
    assert names == ['shard_2026_12_07_10_00_00.npz', 'shard_2026_12_07_10_01_00.npz']   # stamps kept
    for n in names:
        assert label(tmp_path, 'put_the_purple_block_in_the_box', n) == \
            ('put_the_purple_block_in_the_box', "Put the purple block in the box")


def test_rename_keeps_the_demo_data(tmp_path):
    save(tmp_path, "Old", "2026_12_07_10_00_00", [MOVE] * 7)
    with np.load(tmp_path / 'old' / 'shard_2026_12_07_10_00_00.npz') as z:
        before = {k: z[k] for k in z.files}
    rename_task(str(tmp_path), 'old', "New")
    with np.load(tmp_path / 'new' / 'shard_2026_12_07_10_00_00.npz') as z:
        after = {k: z[k] for k in z.files}
    assert set(after) == set(before)
    for k in before:
        if k not in ('task_name', 'task_description'):
            np.testing.assert_array_equal(after[k], before[k])


def test_rename_into_an_existing_task_merges(tmp_path):
    save(tmp_path, "Pick up the purple cube", "2026_12_07_10_00_00", [MOVE] * 5)
    save(tmp_path, "Pick up the purple block", "2026_12_07_11_00_00", [MOVE] * 5)
    result = rename_task(str(tmp_path), 'pick_up_the_purple_block', "Pick up the purple cube")

    assert result == {'task': 'pick_up_the_purple_cube', 'moved': 1, 'merged': True}
    assert shards(tmp_path, 'pick_up_the_purple_cube') == ['shard_2026_12_07_10_00_00.npz',
                                                          'shard_2026_12_07_11_00_00.npz']
    assert not os.path.exists(tmp_path / 'pick_up_the_purple_block')


def test_rename_with_the_same_slug_rewrites_the_description_in_place(tmp_path):
    save(tmp_path, "pick up the stapler", "2026_12_07_10_00_00", [MOVE] * 5)
    result = rename_task(str(tmp_path), 'pick_up_the_stapler', "Pick up the stapler")
    assert result == {'task': 'pick_up_the_stapler', 'moved': 1, 'merged': False}
    assert label(tmp_path, 'pick_up_the_stapler', 'shard_2026_12_07_10_00_00.npz')[1] == "Pick up the stapler"


def test_rename_refuses_a_clashing_shard_name_and_changes_nothing(tmp_path):
    save(tmp_path, "A", "2026_12_07_10_00_00", [MOVE] * 5)
    save(tmp_path, "B", "2026_12_07_10_00_00", [MOVE] * 5)   # same second, other task
    with pytest.raises(FileExistsError):
        rename_task(str(tmp_path), 'a', "B")
    assert label(tmp_path, 'a', 'shard_2026_12_07_10_00_00.npz')[1] == "A"
    assert label(tmp_path, 'b', 'shard_2026_12_07_10_00_00.npz')[1] == "B"


@pytest.mark.parametrize('old, new', [('missing', "X"), ('../etc', "X"), ('', "X"), ('a', "  "), ('a', "!!!")])
def test_rename_refuses_bad_input(tmp_path, old, new):
    save(tmp_path, "A", "2026_12_07_10_00_00", [MOVE] * 5)
    with pytest.raises(ValueError):
        rename_task(str(tmp_path), old, new)
    assert label(tmp_path, 'a', 'shard_2026_12_07_10_00_00.npz')[1] == "A"


def test_rename_leaves_no_temp_files(tmp_path):
    save(tmp_path, "A", "2026_12_07_10_00_00", [MOVE] * 5)
    rename_task(str(tmp_path), 'a', "C")
    assert [f for _, _, fs in os.walk(tmp_path) for f in fs if f.endswith('.tmp')] == []


def test_phrases_move_with_the_task(tmp_path):
    from marty_v1_data.phrases import read_phrases, write_phrases
    save(tmp_path, "Pick up the purple cube", "2026_12_07_10_00_00", [MOVE] * 5)
    write_phrases(str(tmp_path / 'pick_up_the_purple_cube'), ["Grab the purple cube"], ["Lift the purple cube"])
    rename_task(str(tmp_path), 'pick_up_the_purple_cube', "Pick up the purple block")
    assert not (tmp_path / 'pick_up_the_purple_cube').exists()
    assert read_phrases(str(tmp_path / 'pick_up_the_purple_block')) == {'train': ["Grab the purple cube"],
                                                                        'eval': ["Lift the purple cube"]}


def test_merging_combines_both_tasks_phrases(tmp_path):
    from marty_v1_data.phrases import read_phrases, write_phrases
    save(tmp_path, "Pick up the purple cube", "2026_12_07_10_00_00", [MOVE] * 5)
    save(tmp_path, "Pick up the purple block", "2026_12_07_11_00_00", [MOVE] * 5)
    write_phrases(str(tmp_path / 'pick_up_the_purple_cube'), ["Grab the purple cube", "Take it"], [])
    write_phrases(str(tmp_path / 'pick_up_the_purple_block'), ["Grab the purple block"], ["Take it"])
    rename_task(str(tmp_path), 'pick_up_the_purple_cube', "Pick up the purple block")
    assert not (tmp_path / 'pick_up_the_purple_cube').exists()
    assert read_phrases(str(tmp_path / 'pick_up_the_purple_block')) == {
        'train': ["Grab the purple block", "Grab the purple cube"], 'eval': ["Take it"]}


def test_rewording_in_place_keeps_the_phrases(tmp_path):
    from marty_v1_data.phrases import read_phrases, write_phrases
    save(tmp_path, "Pick up the cup", "2026_12_07_10_00_00", [MOVE] * 5)
    write_phrases(str(tmp_path / 'pick_up_the_cup'), ["Grab the cup"], [])
    rename_task(str(tmp_path), 'pick_up_the_cup', "Pick up the CUP")
    assert read_phrases(str(tmp_path / 'pick_up_the_cup')) == {'train': ["Grab the cup"], 'eval': []}
