# marty-v1-data

The code that defines marty's demo data: the shard format, the loader, frame resizing, stats and sync. It's the marty counterpart of franka-kitchen-data. Projects consume the data; they don't own it.

Recording lives in marty-v1's **station** (`./station.sh` there, http://localhost:8080): a web app on the machine collecting demos, driving marty over the network through `MartyEnv`, the same env a policy will run in. It writes shards with `marty_v1_data.dataset.DatasetShard` from this repo.

## Install

    pip install -e ~/pythonprojects/marty-v1-data      # or: pip install git+https://github.com/bobcowher/marty-v1-data@<hash>

`scripts/sync_data.sh` makes `lab:/data/datasets/marty-v1/` match this machine: new shards go up, shards deleted here are deleted there after you confirm the list (`--yes` skips the question, `--status` only reports). It refuses to run if it finds no local shards, so a broken `dataset` link can never empty lab. Only `shard_*.npz` and `phrases.json` files are touched. `scripts/data_stats.py` counts them. `scripts/rename_task.py <task> "New phrase"` relabels a task's shards (merging if the phrase is an existing task); the station's DATASET panel does the same.

Each task folder can hold a `phrases.json` (`{"train": [...], "eval": [...]}`): other ways to say the task. `Dataset.sample_batch` gives each sample a random training phrase (the stored description or one of `train`; `Dataset(..., vary_phrases=False)` turns this off). `eval` phrases never reach a batch; `Dataset.phrases` lists them for evaluating on unseen wording. The station's DATASET panel edits them; renaming a task carries them along.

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
- `load_data(path, keep_idle=0.0)` keeps that fraction (0 to 1) of each shard's idle steps, picked at random but the same every load. The default drops them all, so training data has no stretches of standing still. Done steps are always kept.
- Done, fumble and link-drop steps stay out of the action loss. Done steps still reach the done head.
- `sample_batch(..., augment=True)` shifts each sampled frame up to 8 px (edge-padded) and scales its brightness, contrast and saturation by 0.8 to 1.2, every frame on its own. Hue is never changed, because tasks name colours. Off by default, so validation batches from the same Dataset stay clean; the loaded frames are never changed.
- vla2 currently assumes square 896 frames. It needs non-square image support before it can train on these shards.
