"""Rename a task (relabels its shards, merging into an existing task if the phrase matches one).

Usage: python scripts/rename_task.py <task_folder> "New phrase" [dataset]
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from marty_v1_data import Dataset

if len(sys.argv) not in (3, 4):
    sys.exit(__doc__)
r = Dataset(sys.argv[3] if len(sys.argv) > 3 else 'dataset').rename_task(sys.argv[1], sys.argv[2])
print(f"{r['moved']} demos {'merged into' if r['merged'] else 'now under'} {r['task']}")
