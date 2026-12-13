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


def test_shards_deleted_here_are_deleted_on_lab_after_yes(tmp_path):
    local, remote = tmp_path / 'local', tmp_path / 'remote'
    shard(local, 'cup', 'shard_1.npz'); shard(local, 'cup', 'shard_2.npz')
    sync(local, remote)
    (local / 'cup' / 'shard_2.npz').unlink()
    shard(remote, 'cup', 'notes.txt')                         # not a shard: left alone
    r = sync(local, remote, answer='y\n')
    assert r.returncode == 0, r.stderr
    assert 'cup/shard_2.npz' in r.stdout                      # listed before deleting
    assert files(remote) == ['cup/notes.txt', 'cup/shard_1.npz']


def test_declining_keeps_lab_shards_and_fails(tmp_path):
    local, remote = tmp_path / 'local', tmp_path / 'remote'
    shard(local, 'cup', 'shard_1.npz'); shard(local, 'cup', 'shard_2.npz')
    sync(local, remote)
    (local / 'cup' / 'shard_2.npz').unlink()
    shard(local, 'cup', 'shard_3.npz')
    r = sync(local, remote, answer='n\n')
    assert r.returncode != 0
    assert files(remote) == ['cup/shard_1.npz', 'cup/shard_2.npz']   # nothing changed at all


def test_yes_skips_the_question(tmp_path):
    local, remote = tmp_path / 'local', tmp_path / 'remote'
    shard(local, 'cup', 'shard_1.npz'); shard(local, 'cup', 'shard_2.npz')
    sync(local, remote)
    (local / 'cup' / 'shard_1.npz').unlink()
    r = sync(local, remote, '--yes')
    assert r.returncode == 0, r.stderr
    assert files(remote) == ['cup/shard_2.npz']


def test_refuses_with_no_local_shards(tmp_path):
    # A broken symlink or unmounted /data looks like "everything deleted": never mirror that
    local, remote = tmp_path / 'local', tmp_path / 'remote'
    shard(remote, 'cup', 'shard_1.npz')
    local.mkdir()
    r = sync(local, remote, '--yes')
    assert r.returncode != 0 and 'no shards' in r.stderr
    assert files(remote) == ['cup/shard_1.npz']


def test_status_reports_without_changing_anything(tmp_path):
    local, remote = tmp_path / 'local', tmp_path / 'remote'
    shard(local, 'cup', 'shard_1.npz')
    shard(remote, 'cup', 'shard_old.npz')
    r = sync(local, remote, '--status')
    assert r.returncode == 0, r.stderr
    assert 'cup/shard_1.npz' in r.stdout and 'cup/shard_old.npz' in r.stdout
    assert files(remote) == ['cup/shard_old.npz']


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
