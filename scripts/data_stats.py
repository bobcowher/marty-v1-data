"""Shards, steps and minutes per task. Usage: python scripts/data_stats.py [dataset]"""
import glob
import os
import sys

import numpy as np

root = sys.argv[1] if len(sys.argv) > 1 else 'dataset'
for task in sorted(os.listdir(root)):
    files = glob.glob(os.path.join(root, task, '*.npz'))
    steps = idle = 0
    seconds = 0.0
    description = ''
    for f in files:
        with np.load(f) as z:
            n = len(z['action'])
            steps += n
            idle += int(z['idle'].sum())
            seconds += n / float(z['control_hz'])
            description = str(z['task_description'])
    print(f"{task:40s} {len(files):4d} shards {steps:7d} steps "
          f"{100 * idle / max(steps, 1):5.1f}% idle {seconds / 60:6.1f} min   \"{description}\"")
