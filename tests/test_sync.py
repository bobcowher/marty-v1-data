"""scripts/sync_data.sh against two local directories (rsync works the same locally)."""
import os
import subprocess

SCRIPT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'scripts', 'sync_data.sh')


def shard(root, task, name, data=b'x'):
    os.makedirs(root / task, exist_ok=True)
    (root / task / name).write_bytes(data)


def sync(local, remote, *args, answer=''):
    env = {**os.environ, 'MARTY_DATA_LOCAL': str(local), 'MARTY_DATA_REMOTE': str(remote) + '/'}
    return subprocess.run(['bash', SCRIPT, *args], env=env, input=answer, capture_output=True, text=True)


def files(root):
    return sorted(os.path.relpath(os.path.join(d, f), root) for d, _, fs in os.walk(root) for f in fs)


def test_push_copies_new_shards_and_says_in_sync(tmp_path):
    local, remote = tmp_path / 'local', tmp_path / 'remote'
    shard(local, 'pick_up_the_cup', 'shard_1.npz')
    shard(local, 'pick_up_the_cup', 'shard_2.npz.tmp')      # a save in progress: never sent
    r = sync(local, remote)
    assert r.returncode == 0, r.stderr
    assert files(remote) == ['pick_up_the_cup/shard_1.npz']
    assert 'In sync: 1 shards' in r.stdout


def test_lab_only_shards_come_here_and_nothing_is_deleted(tmp_path):
    # The desktop is the primary copy: demos recorded on lab's station come down to it
    local, remote = tmp_path / 'local', tmp_path / 'remote'
    shard(local, 'cup', 'shard_1.npz')
    shard(remote, 'cup', 'shard_2.npz')
    shard(remote, 'bowl', 'shard_3.npz')
    shard(remote, 'cup', 'notes.txt')                         # not a shard: left alone, not fetched
    r = sync(local, remote)
    assert r.returncode == 0, r.stderr
    assert files(local) == ['bowl/shard_3.npz', 'cup/shard_1.npz', 'cup/shard_2.npz']
    assert files(remote) == ['bowl/shard_3.npz', 'cup/notes.txt', 'cup/shard_1.npz', 'cup/shard_2.npz']
    assert 'In sync: 3 shards (1 sent, 2 fetched)' in r.stdout


def test_a_shard_deleted_here_comes_back_from_lab(tmp_path):
    # No deletion for now (2026-12-14): a shard only goes away once it is gone from both
    local, remote = tmp_path / 'local', tmp_path / 'remote'
    shard(local, 'cup', 'shard_1.npz'); shard(local, 'cup', 'shard_2.npz')
    sync(local, remote)
    (local / 'cup' / 'shard_2.npz').unlink()
    r = sync(local, remote)
    assert r.returncode == 0, r.stderr
    assert files(local) == files(remote) == ['cup/shard_1.npz', 'cup/shard_2.npz']


def test_a_shard_in_two_tasks_is_reported(tmp_path):
    # A rename on one machine, then a sync, leaves the old copy too: the same demo twice
    local, remote = tmp_path / 'local', tmp_path / 'remote'
    shard(local, 'cup', 'shard_1.npz')
    sync(local, remote)
    os.makedirs(local / 'mug')
    (local / 'cup' / 'shard_1.npz').rename(local / 'mug' / 'shard_1.npz')
    r = sync(local, remote)
    assert r.returncode == 0, r.stderr
    assert 'shard_1.npz' in r.stderr and 'cup' in r.stderr and 'mug' in r.stderr


def test_old_flags_are_refused(tmp_path):
    local, remote = tmp_path / 'local', tmp_path / 'remote'
    shard(local, 'cup', 'shard_1.npz')
    r = sync(local, remote, '--yes')
    assert r.returncode == 2 and not remote.exists()


def test_refuses_with_no_local_shards(tmp_path):
    # A broken symlink or unmounted /data looks like "everything deleted": never mirror that
    local, remote = tmp_path / 'local', tmp_path / 'remote'
    shard(remote, 'cup', 'shard_1.npz')
    local.mkdir()
    r = sync(local, remote)
    assert r.returncode != 0 and 'no shards' in r.stderr
    assert files(remote) == ['cup/shard_1.npz'] and files(local) == []


def test_status_reports_without_changing_anything(tmp_path):
    local, remote = tmp_path / 'local', tmp_path / 'remote'
    shard(local, 'cup', 'shard_1.npz')
    shard(remote, 'cup', 'shard_old.npz')
    r = sync(local, remote, '--status')
    assert r.returncode == 0, r.stderr
    assert 'send    cup/shard_1.npz' in r.stdout and 'fetch   cup/shard_old.npz' in r.stdout
    assert files(remote) == ['cup/shard_old.npz'] and files(local) == ['cup/shard_1.npz']


def test_phrases_go_to_lab_and_edits_follow(tmp_path):
    local, remote = tmp_path / 'local', tmp_path / 'remote'
    shard(local, 'cup', 'shard_1.npz')
    (local / 'cup' / 'phrases.json').write_text('{"train": ["Grab the cup"], "eval": []}')
    r = sync(local, remote)
    assert r.returncode == 0, r.stderr
    assert files(remote) == ['cup/phrases.json', 'cup/shard_1.npz']
    (local / 'cup' / 'phrases.json').write_text('{"train": [], "eval": []}')
    assert sync(local, remote).returncode == 0
    assert (remote / 'cup' / 'phrases.json').read_text() == '{"train": [], "eval": []}'


def test_the_newer_phrases_win_either_way(tmp_path):
    local, remote = tmp_path / 'local', tmp_path / 'remote'
    shard(local, 'cup', 'shard_1.npz')
    (local / 'cup' / 'phrases.json').write_text('{"train": ["Grab the cup"], "eval": []}')
    sync(local, remote)
    edited = remote / 'cup' / 'phrases.json'
    edited.write_text('{"train": ["Lift the cup"], "eval": []}')   # edited on lab's station
    os.utime(edited, (edited.stat().st_mtime + 60,) * 2)
    assert sync(local, remote).returncode == 0
    assert (local / 'cup' / 'phrases.json').read_text() == '{"train": ["Lift the cup"], "eval": []}'
