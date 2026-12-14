"""What's in a dataset: demos, time, idle and fumbles per task.

summarize() reads only the small per-step arrays of each shard (never the frames) and caches
each shard's numbers by path and mtime, so calling it after every kept demo stays cheap.
"""
import glob
import os
import re
import threading
from datetime import date, datetime

import numpy as np

from marty_v1_data.phrases import read_phrases

_STAMP = re.compile(r'shard_(\d{4})_(\d\d)_(\d\d)_(\d\d)_(\d\d)_(\d\d)\.npz$')
_cache = {}  # path -> (mtime, shard numbers)
_lock = threading.Lock()


def _shard(path):
    """Numbers for one shard: (description, steps, seconds, idle steps, fumbled, recorded at)."""
    with np.load(path) as z:
        steps = len(z['action'])
        fumble = z['exclude_action'] & z['link_ok']  # excluded with the link up = a fumble mark
        numbers = (str(z['task_description']), steps, steps / float(z['control_hz']),
                   int(z['idle'].sum()), bool(fumble.any()))
    m = _STAMP.search(os.path.basename(path))
    recorded = datetime(*map(int, m.groups())) if m else datetime.fromtimestamp(os.path.getmtime(path))
    return numbers + (recorded,)


def _cached(path):
    mtime = os.path.getmtime(path)
    with _lock:
        hit = _cache.get(path)
    if hit and hit[0] == mtime:
        return hit[1]
    numbers = _shard(path)
    with _lock:
        _cache[path] = (mtime, numbers)
    return numbers


def summarize(root='dataset', today=None):
    """{'total': {demos, today, seconds, bytes}, 'tasks': [per task, sorted by name]}. Each task:
    task (folder name), description, demos, today, seconds, mean_seconds, idle_frac,
    fumbled (demos with a fumble mark), last ('YYYY-MM-DD HH:MM:SS'), bytes (on disk),
    phrases ({'train': n, 'eval': n}: extra phrases in the task's phrases.json)."""
    today = today or date.today()
    tasks = []
    for task in sorted(os.listdir(root)) if os.path.isdir(root) else []:
        paths = sorted(glob.glob(os.path.join(root, task, 'shard_*.npz')))
        shards = [_cached(p) for p in paths]
        if not shards:
            continue
        steps = sum(s[1] for s in shards)
        seconds = sum(s[2] for s in shards)
        tasks.append({'task': task, 'description': shards[-1][0], 'demos': len(shards),
                      'today': sum(s[5].date() == today for s in shards),
                      'seconds': seconds, 'mean_seconds': seconds / len(shards),
                      'idle_frac': sum(s[3] for s in shards) / steps if steps else 0.0,
                      'fumbled': sum(s[4] for s in shards),
                      'last': max(s[5] for s in shards).strftime('%Y-%m-%d %H:%M:%S'),
                      'bytes': sum(os.path.getsize(p) for p in paths),
                      'phrases': {k: len(v) for k, v in read_phrases(os.path.join(root, task)).items()}})
    total = {'demos': sum(t['demos'] for t in tasks), 'today': sum(t['today'] for t in tasks),
             'seconds': sum(t['seconds'] for t in tasks), 'bytes': sum(t['bytes'] for t in tasks)}
    return {'total': total, 'tasks': tasks}
