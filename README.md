# marty-v1-data

The code that defines marty's demo data: the shard format, the loader, frame resizing, stats and sync. It's the marty counterpart of franka-kitchen-data. Projects consume the data; they don't own it.

Recording lives in marty-v1's **station** (`./station.sh` there, http://localhost:8080): a web app on the machine collecting demos, driving marty over the network through `MartyEnv`, the same env a policy will run in. It writes shards with the `DatasetShard` that `Dataset.new_shard` returns.

## Install

    pip install -e ~/pythonprojects/marty-v1-data      # or: pip install git+https://github.com/bobcowher/marty-v1-data@<hash>

`scripts/sync_data.sh` syncs this machine and `lab:/data/datasets/marty-v1/` both ways: shards only here go up, shards only on lab (recorded at lab's station) come down, and the newer `phrases.json` wins (`--status` only reports). It never deletes, so a shard deleted or renamed on one machine comes back from the other; it warns when a shard name sits in two task folders. It refuses to run if it finds no local shards, so a broken `dataset` link can't fill the wrong disk. Only `shard_*.npz` and `phrases.json` files are touched. `scripts/data_stats.py` counts them. `scripts/rename_task.py <task> "New phrase"` relabels a task's shards (merging if the phrase is an existing task); the station's DATASET panel does the same.

## Using it

One object covers the whole dataset folder. Making one reads nothing:

```python
from marty_v1_data import Dataset

ds = Dataset("dataset")
ds.tasks()                                  # task folders that hold demos
ds.summary()                                # demos, minutes, idle, fumbles, bytes and phrase counts per task
ds.phrases(task) / ds.set_phrases(task, train, eval)
ds.rename_task(task, "New phrase")          # relabels the demos; merges if the phrase is an existing task
shard = ds.new_shard("Pick up the cup", max_size, control_hz=20, ...)   # a DatasetShard: store() steps, then save()

ds.load(max_size, image_size=(180, 320), keep_idle=0.0)                 # read every demo into memory
ds.sample_batch(batch, chunk_size, augment=False, joint_offset=0.0, vary_phrases=True, mirror=False, group_by_task=False, task_power=1.0)
```

`Dataset.task_slug(text)` gives the folder a task description records into, and `Dataset.decode_frames(shard)` decodes an opened shard's frames.

Each task folder can hold a `phrases.json`: other ways to say the task. `phrases(task)` gives `{"train": [...], "eval": [...]}`, where `train` starts with the description stored in the task's demos. `sample_batch` gives each sample a random training phrase (`vary_phrases=False` turns this off). `eval` phrases never reach a batch; they're for evaluating on wording the policy never trained on. The stored description always trains, so `set_phrases` refuses to hold it out and doesn't need it listed. The station's DATASET panel edits phrases; renaming a task carries them along, minus the old description.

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

`load(max_size, image_size=(180, 320))`, then `sample_batch(batch, chunk_size)`, returning franka-kitchen-data's tuple. Its options only randomize the batch; the loaded data never changes.

- Frames are never cropped. Reductions are whole-number ratios of 360x640 only: (180, 320), (90, 160), (72, 128), (45, 80), (36, 64). `resize_vlm` is the one fractional path, for a pretrained model's input size.
- `load(..., keep_idle=0.0)` keeps that fraction (0 to 1) of each shard's idle steps, picked at random but the same every load. The default drops them all, so training data has no stretches of standing still. Done steps are always kept.
- Done, fumble and link-drop steps stay out of the action loss. Done steps still reach the done head.
- `sample_batch(..., augment=True)` shifts each sampled frame up to 8 px (edge-padded) and scales its brightness, contrast and saturation by 0.8 to 1.2, every frame on its own. Hue is never changed, because tasks name colours. Off by default, so validation batches from the same Dataset stay clean.
- `sample_batch(..., mirror=True)` swaps left and right in half the samples: it flips the frame, slides it so the gripper (a little right of centre) stays where the live camera shows it, and negates the base and spinner in both joints and actions. Samples whose task text says left or right are never mirrored. Off by default.
- `sample_batch(..., group_by_task=True)` draws the whole batch from one task. Each batch picks a task with probability proportional to its usable steps to the power `task_power`. At the default of 1, every step is drawn as often as without grouping, so only the batch's makeup changes. At 0, every task is picked equally often, however many demos it has. Off by default.
- `sample_batch(..., joint_offset=x)` adds uniform noise of up to x (a number, or one per joint) to each sample's joint readings, standing in for calibration error.
- vla2 currently assumes square 896 frames. It needs non-square image support before it can train on these shards.
