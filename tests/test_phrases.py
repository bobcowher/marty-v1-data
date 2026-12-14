import json
import os

import pytest

from marty_v1_data.phrases import merge_phrases, read_phrases, write_phrases


def test_a_task_without_a_phrase_file_has_no_extra_phrases(tmp_path):
    assert read_phrases(str(tmp_path)) == {'train': [], 'eval': []}


def test_write_then_read_round_trips(tmp_path):
    write_phrases(str(tmp_path), ["Grab the stapler", "Lift the stapler"], ["Pick the stapler up"])
    assert read_phrases(str(tmp_path)) == {'train': ["Grab the stapler", "Lift the stapler"],
                                            'eval': ["Pick the stapler up"]}
    assert json.load(open(tmp_path / 'phrases.json')) == read_phrases(str(tmp_path))


def test_write_drops_blanks_whitespace_and_repeats(tmp_path):
    write_phrases(str(tmp_path), ["  Grab it ", "", "Grab it", "   "], [" Lift it", "Lift it"])
    assert read_phrases(str(tmp_path)) == {'train': ["Grab it"], 'eval': ["Lift it"]}


def test_a_phrase_in_both_lists_is_refused_and_nothing_written(tmp_path):
    with pytest.raises(ValueError, match="Grab it"):
        write_phrases(str(tmp_path), ["Grab it"], ["Grab it"])
    assert not os.path.exists(tmp_path / 'phrases.json')


def test_clearing_the_phrases_keeps_an_empty_file(tmp_path):
    # sync_data.sh only deletes on lab alongside shard deletions; an emptied file still syncs
    write_phrases(str(tmp_path), ["Grab it"], [])
    write_phrases(str(tmp_path), [], [])
    assert json.load(open(tmp_path / 'phrases.json')) == {'train': [], 'eval': []}
    assert read_phrases(str(tmp_path)) == {'train': [], 'eval': []}


def test_write_leaves_no_temp_file(tmp_path):
    write_phrases(str(tmp_path), ["Grab it"], [])
    assert os.listdir(tmp_path) == ['phrases.json']


def test_merge_keeps_both_and_eval_wins_a_clash():
    a = {'train': ["Grab the cube", "Lift the cube"], 'eval': ["Take the cube"]}
    b = {'train': ["Take the cube", "Grab the cube", "Raise the cube"], 'eval': ["Hoist the cube"]}
    assert merge_phrases(a, b) == {'train': ["Grab the cube", "Lift the cube", "Raise the cube"],
                                   'eval': ["Take the cube", "Hoist the cube"]}
