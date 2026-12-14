"""Dataset.phrases / set_phrases: the ways to say a task, kept in dataset/<task>/phrases.json."""
import json
import os

import pytest

from marty_v1_data import Dataset
from tests.test_stats import MOVE, save

TASK, FOLDER = "Pick up the stapler", 'pick_up_the_stapler'


@pytest.fixture
def d(tmp_path):
    save(tmp_path, TASK, "2026_12_07_10_00_00", [MOVE] * 5)
    return Dataset(str(tmp_path))


def test_a_task_without_a_phrase_file_trains_on_its_description(d):
    assert d.phrases(FOLDER) == {'train': [TASK], 'eval': []}


def test_set_then_read_round_trips_and_the_file_holds_only_the_extras(d, tmp_path):
    d.set_phrases(FOLDER, ["Grab the stapler", "Lift the stapler"], ["Take the stapler"])
    assert d.phrases(FOLDER) == {'train': [TASK, "Grab the stapler", "Lift the stapler"], 'eval': ["Take the stapler"]}
    assert json.load(open(tmp_path / FOLDER / 'phrases.json')) == {'train': ["Grab the stapler", "Lift the stapler"],
                                                                   'eval': ["Take the stapler"]}


def test_listing_the_description_is_harmless(d, tmp_path):
    """What phrases() returns can go straight back into set_phrases."""
    d.set_phrases(FOLDER, [TASK, "Grab the stapler"], [])
    d.set_phrases(FOLDER, **dict(zip(('train', 'eval_'), d.phrases(FOLDER).values())))
    assert d.phrases(FOLDER) == {'train': [TASK, "Grab the stapler"], 'eval': []}
    assert json.load(open(tmp_path / FOLDER / 'phrases.json'))['train'] == ["Grab the stapler"]


def test_set_drops_blanks_whitespace_and_repeats(d):
    d.set_phrases(FOLDER, ["  Grab it ", "", "Grab it", "   "], [" Lift it", "Lift it"])
    assert d.phrases(FOLDER) == {'train': [TASK, "Grab it"], 'eval': ["Lift it"]}


@pytest.mark.parametrize('train, eval_', [(["Grab it"], ["Grab it"]), ([], [TASK])])
def test_a_phrase_in_both_lists_is_refused_and_nothing_written(d, tmp_path, train, eval_):
    """Including the description: it always trains, so it can't be held out."""
    with pytest.raises(ValueError, match="in both"):
        d.set_phrases(FOLDER, train, eval_)
    assert not os.path.exists(tmp_path / FOLDER / 'phrases.json')


def test_clearing_the_phrases_keeps_an_empty_file(d, tmp_path):
    # sync_data.sh only deletes on lab alongside shard deletions; an emptied file still syncs
    d.set_phrases(FOLDER, ["Grab it"], [])
    d.set_phrases(FOLDER, [], [])
    assert json.load(open(tmp_path / FOLDER / 'phrases.json')) == {'train': [], 'eval': []}
    assert d.phrases(FOLDER) == {'train': [TASK], 'eval': []}


def test_set_leaves_no_temp_file(d, tmp_path):
    d.set_phrases(FOLDER, ["Grab it"], [])
    assert sorted(os.listdir(tmp_path / FOLDER)) == ['phrases.json', 'shard_2026_12_07_10_00_00.npz']


@pytest.mark.parametrize('task', ['missing', '..', '', '../etc', 'a/b'])
def test_anything_but_a_task_folder_is_refused(d, task):
    with pytest.raises(ValueError):
        d.phrases(task)
    with pytest.raises(ValueError):
        d.set_phrases(task, ["Grab it"], [])
