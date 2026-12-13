"""Other ways to say a task: dataset/<task>/phrases.json = {"train": [...], "eval": [...]}.

The description stored in the task's shards is always a training phrase; this file holds
the extra ones. Training batches draw from description + train (Dataset.sample_batch);
eval phrases are held out so a policy can be tested on wording it never trained on.
A phrase is in one list or the other, never both.
"""
import json
import os

FILE = 'phrases.json'


def _clean(phrases):
    out = []
    for p in phrases:
        p = p.strip()
        if p and p not in out:
            out.append(p)
    return out


def read_phrases(task_dir):
    """{'train': [...], 'eval': [...]} for a task folder; empty lists if it has no file."""
    try:
        with open(os.path.join(task_dir, FILE)) as fh:
            data = json.load(fh)
    except FileNotFoundError:
        return {'train': [], 'eval': []}
    return {'train': _clean(data.get('train', [])), 'eval': _clean(data.get('eval', []))}


def write_phrases(task_dir, train, eval_):
    """Replace a task's extra phrases. ValueError if one is in both lists. Emptied lists still
    write a file: sync_data.sh only deletes on lab alongside deleted shards."""
    train, eval_ = _clean(train), _clean(eval_)
    both = [p for p in train if p in eval_]
    if both:
        raise ValueError(f"in both TRAIN and EVAL: {', '.join(both)}")
    path = os.path.join(task_dir, FILE)
    with open(f"{path}.tmp", 'w') as fh:
        json.dump({'train': train, 'eval': eval_}, fh, indent=2)
        fh.write('\n')
    os.replace(f"{path}.tmp", path)


def merge_phrases(a, b):
    """Both tasks' phrases, a's first; a phrase held out in either stays held out."""
    eval_ = _clean(a['eval'] + b['eval'])
    return {'train': [p for p in _clean(a['train'] + b['train']) if p not in eval_], 'eval': eval_}
