#!/bin/bash
# Start the demo recorder: ./build.sh [--host marty.local] [--no-gripper]

source ~/anaconda3/etc/profile.d/conda.sh

conda activate marty-v1-data

python scripts/record.py "$@"
