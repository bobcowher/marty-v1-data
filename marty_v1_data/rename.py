"""Rename a task: relabel every shard under dataset/<task>/ and move it to the new phrase's folder.

Each shard is rewritten to a temp file in the destination and renamed into place before
the original is removed, so an interrupted rename leaves every demo readable, relabelled
or not. Shard filenames (their timestamps) are kept. Renaming onto a task that already
exists merges the two, phrases.json included.
"""
import glob
import os

import numpy as np

from marty_v1_data.dataset import task_slug
from marty_v1_data.phrases import FILE as PHRASES_FILE, merge_phrases, read_phrases, write_phrases


def rename_task(root, old_task, new_description):
    """Relabel task folder old_task as new_description. Returns {task, moved, merged}."""
    new_description = new_description.strip()
    if not old_task or old_task in ('.', '..') or os.sep in old_task or (os.altsep and os.altsep in old_task):
        raise ValueError(f"not a task folder: {old_task!r}")
    src = os.path.join(root, old_task)
    if not os.path.isdir(src):
        raise ValueError(f"no task {old_task!r} in {root}")
    new_task = task_slug(new_description)
    if not new_task:
        raise ValueError(f"{new_description!r} has no letters or digits to name a task by")

    names = sorted(os.path.basename(p) for p in glob.glob(os.path.join(src, 'shard_*.npz')))
    dst = os.path.join(root, new_task)
    moving = new_task != old_task
    merged = moving and bool(glob.glob(os.path.join(dst, 'shard_*.npz')))
    if moving:
        clashes = [n for n in names if os.path.exists(os.path.join(dst, n))]
        if clashes:
            raise FileExistsError(f"{new_task} already has {', '.join(clashes)}; nothing was changed")
        os.makedirs(dst, exist_ok=True)

    for name in names:
        with np.load(os.path.join(src, name)) as z:
            arrays = {k: z[k] for k in z.files}
        arrays['task_name'] = np.array(new_task)
        arrays['task_description'] = np.array(new_description)
        target = os.path.join(dst, name)
        with open(f"{target}.tmp", 'wb') as fh:
            np.savez(fh, **arrays)
        os.replace(f"{target}.tmp", target)
        if moving:
            os.remove(os.path.join(src, name))

    src_phrases = os.path.join(src, PHRASES_FILE)
    if moving and os.path.exists(src_phrases):  # the phrases follow the demos; a merge keeps both lists
        phrases = merge_phrases(read_phrases(dst), read_phrases(src))
        write_phrases(dst, phrases['train'], phrases['eval'])
        os.remove(src_phrases)
    if moving and not os.listdir(src):
        os.rmdir(src)
    return {'task': new_task, 'moved': len(names), 'merged': merged}
