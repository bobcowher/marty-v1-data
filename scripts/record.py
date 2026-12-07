"""Record marty demos from this machine. Usage: python scripts/record.py [--host marty.local] [--no-gripper]

Start it once and leave it running: it connects to marty, shows up on the dashboard's
RECORD tab, and records whenever a demo is started (there or with this pad's Start).
"""
import argparse
import os
import socket
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pygame_controllers import Pad

from marty_gym import make_env
from marty_v1_data.recorder import DemoRecorder

parser = argparse.ArgumentParser()
parser.add_argument('--host', default='marty.local')
parser.add_argument('--root', default='dataset', help="where shards go (dataset/ is a symlink to /data/datasets/marty-v1)")
parser.add_argument('--no-gripper', action='store_true', help="the gripper is out: its action stays 0")
args = parser.parse_args()

env = make_env('live', host=args.host, client_name=f"recorder@{socket.gethostname()}")
print("Waiting for a pad...")
pad = Pad(wait=True)
recorder = DemoRecorder(env, pad, root=args.root, no_gripper=args.no_gripper)
period = 1.0 / env.control_hz
print(f"Connected to {args.host}. Set a task on the dashboard's RECORD tab, then press Start.")
try:
    while not pad.quit_requested:
        start = time.monotonic()
        recorder.tick()
        if recorder.mode in ('idle', 'review'):  # step() paces itself; waiting doesn't
            time.sleep(max(0.0, period - (time.monotonic() - start)))
finally:
    env.close()
