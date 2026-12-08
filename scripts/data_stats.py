"""Demos, minutes, idle and fumbles per task. Usage: python scripts/data_stats.py [dataset]"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from marty_v1_data.stats import summarize

s = summarize(sys.argv[1] if len(sys.argv) > 1 else 'dataset')
for t in s['tasks']:
    print(f"{t['task']:40s} {t['demos']:4d} demos ({t['today']} today) {t['seconds'] / 60:6.1f} min "
          f"{100 * t['idle_frac']:5.1f}% idle {t['fumbled']:3d} fumbled {t['bytes'] / 1e6:7.0f} MB   \"{t['description']}\"")
total = s['total']
print(f"{'total':40s} {total['demos']:4d} demos ({total['today']} today) {total['seconds'] / 60:6.1f} min {total['bytes'] / 1e6:7.0f} MB")
