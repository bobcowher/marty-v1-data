# marty-v1-data

The demo recorder for marty, and the code that defines its data. It's the marty counterpart of franka-kitchen-data. Projects consume the data; they don't own it.

The recorder runs on **your machine**, not on marty. It drives the arm through `MartyEnv` (the `marty_gym` package in marty-v1), which is the same env a policy will run in. Observations recorded here therefore have the same staleness, and actions the same network latency, as they will in deployment. Shards are written locally.

## Install

    conda create -n marty-v1-data python=3.12
    conda activate marty-v1-data
    pip install -r requirements.txt
    pip install -e ~/c++projects/marty-v1     # marty_gym, until requirements.txt pins it

## Recording

1. Plug a pad into this machine and start the recorder: `./build.sh`, or `./build.sh --no-gripper` while the gripper is out. Leave it running. It connects to marty and appears on the dashboard's **RECORD** tab (http://marty.local:8080).
2. Type the task on the RECORD tab, in free text: "pick up the red cup".
3. Press **Start** on the pad, or START on the tab. The arm homes, then recording begins.
4. Do the task. **Start** again marks it done. Keep driving or let go: 20 more steps are recorded as done. Then the arm homes by itself.
5. The **right** face button keeps the demo, the **left** one discards it (or KEEP / DISCARD on the tab). Buttons are named by position, Xbox style: on the 8BitDo, whose labels are Nintendo's, that's **A** to keep and **Y** to discard. The pad buzzes once when a demo is saved, twice when it's discarded, and three times when it's saved but the network dropped out during it.

| Pad | Does |
|---|---|
| Start | Start a demo (idle) / done (recording) |
| Right / left face button (Xbox B / X, 8BitDo A / Y) | Keep / discard (after done) |
| Back | Go home. During a demo, that discards it |
| D-pad | Start or end a fumble. Its steps stay out of the action loss |

The robot's own pad on marty always wins. Touch its sticks and the client's commands are ignored for as long as you're touching them. If this machine goes quiet mid-motion, the arm stops within about 100 ms.

`scripts/sync_data.sh` pushes shards to `lab:/data/datasets/marty-v1/`. `scripts/data_stats.py` counts them.

## Data

From the repo root, `dataset` is a symlink to `/data/datasets/marty-v1`. Each shard is one demo: `dataset/<task_slug>/shard_<time>.npz`, recorded at 20 Hz.

| Field | Meaning |
|---|---|
| `schema_version` | `"marty-1"` |
| `robot` | `"marty-v1"` |
| `task_name`, `task_description` | Folder slug; the task exactly as typed |
| `camera_jpeg`, `camera_jpeg_offsets` | Per step: the wrist camera's JPEG, 640x360, as the camera sent it. Use `decode_frames()` |
| `joint_pos`, `joint_vel` | (N, 6): five joints in degrees from their zeros, then gripper 0 (open) to 1 (closed) |
| `action` | (N, 6): what was commanded, `[base, shoulder, elbow, tilt, spinner, gripper]` in −1..1. The training target |
| `applied_action` | (N, 6): what the arm got after soft limits. NaN when nothing was applied. Audit only |
| `done` | The done press through the 20 steps after it |
| `exclude_action` | Inside a fumble, or the link dropped |
| `link_ok` | False when this machine wasn't in control, the state was stale, or marty stopped the arm for a dropout |
| `idle` | The action was all zero. Every step is recorded; the reader filters |
| `reward` | Zeros, for reader compatibility |
| `state_t`, `frame_t`, `client_t`, `frame_age_ms`, `obs_age_ms` | Timing. `state_t`/`frame_t` use marty's clock |
| `done_source` | `"press"` |
| `control_hz`, `gripper_present`, `calibration`, `marty_commit`, `data_commit` | What produced the shard |

### Reader

`Dataset(max_size, image_size=(180, 320)).load_data("dataset")`, then `sample_batch(batch, chunk_size)`, returning franka-kitchen-data's tuple.

- Frames are never cropped. Reductions are whole-number ratios of 360x640 only: (180, 320), (90, 160), (72, 128), (45, 80), (36, 64). `resize_vlm` is the one fractional path, for a pretrained model's input size.
- Idle steps are dropped unless `keep_idle=True`, so default training data has no stretches of standing still. Done steps are always kept.
- Done, fumble and link-drop steps stay out of the action loss. Done steps still reach the done head.
- vla2 currently assumes square 896 frames. It needs non-square image support before it can train on these shards.
