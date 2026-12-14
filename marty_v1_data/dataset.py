"""Marty demo shards: the writer (DatasetShard) and the reader (Dataset).

One shard is one demo, an .npz under dataset/<task_slug>/. Frames are kept as the
camera's own JPEG bytes (one byte array plus offsets): a decoded 640x360 frame is
691 KB, its JPEG ~40 KB, and decoding gives exactly what MartyEnv returned, so nothing
is lost and nothing is re-encoded.

Every control step is recorded; `idle` marks steps whose action was all zero. The
reader keeps the keep_idle share of the idle steps (done ones always stay), 0 by default, so
default training data has no stretches of standing still, as franka-kitchen-data's never
did. Which idle steps survive is random but fixed per shard, so a run can be repeated.

Done, fumble (exclude_action) and link-drop (link_ok False) steps stay out of the
action loss; done steps still reach the done head.
"""
import glob
import io
import json
import os
import re
import zlib
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import numpy as np
from PIL import Image

from marty_v1_data import frames
from marty_v1_data.phrases import read_phrases

SCHEMA_VERSION = "marty-1"
N_ACTIONS = 6
N_JOINTS = 6
WORKERS = 8


def task_slug(text):
    """Folder name for a free-text task: lower case, runs of non-alphanumerics -> '_'."""
    return re.sub(r'[^a-z0-9]+', '_', text.lower()).strip('_')[:60].rstrip('_')


def decode_frames(data):
    """(N, 360, 640, 3) uint8 from an opened shard's JPEG bytes."""
    jpeg, offsets = data['camera_jpeg'], data['camera_jpeg_offsets']
    out = []
    for i in range(len(offsets) - 1):
        with Image.open(io.BytesIO(jpeg[offsets[i]:offsets[i + 1]].tobytes())) as img:
            out.append(np.asarray(img.convert('RGB')))
    return np.stack(out) if out else np.zeros((0, *frames.SOURCE_SIZE, 3), np.uint8)


class DatasetShard:
    """One demo as it is recorded. Overrunning max_size raises: a shard is one episode."""

    def __init__(self, max_size, task_description, control_hz, gripper_present, calibration,
                 marty_commit, data_commit, root='dataset'):
        self.mem_size = max_size
        self.mem_ctr = 0
        self.task_description = task_description
        self.task_name = task_slug(task_description)
        self.meta = {'control_hz': float(control_hz), 'gripper_present': bool(gripper_present),
                     'calibration': json.dumps(calibration), 'marty_commit': marty_commit,
                     'data_commit': data_commit}
        self.root = root
        self.jpegs = []
        n = max_size
        self.arrays = {
            'joint_pos': np.zeros((n, N_JOINTS), np.float32), 'joint_vel': np.zeros((n, N_JOINTS), np.float32),
            'action': np.zeros((n, N_ACTIONS)), 'applied_action': np.full((n, N_ACTIONS), np.nan),
            'done': np.zeros(n, bool), 'exclude_action': np.zeros(n, bool), 'link_ok': np.ones(n, bool),
            'idle': np.zeros(n, bool), 'reward': np.zeros(n),
            'state_t': np.zeros(n), 'frame_t': np.zeros(n), 'client_t': np.zeros(n),
            'frame_age_ms': np.zeros(n), 'obs_age_ms': np.zeros(n),
        }

    def __len__(self):
        return self.mem_ctr

    def store(self, obs, action, info, done, exclude_action):
        """obs and info from MartyEnv (the observation the action was chosen from)."""
        if self.mem_ctr >= self.mem_size:
            raise ValueError(f"shard is full at {self.mem_size} steps")
        i, a = self.mem_ctr, self.arrays
        action = np.asarray(action, dtype=float)
        self.jpegs.append(bytes(info['jpeg']))
        a['joint_pos'][i] = obs['joint_pos']
        a['joint_vel'][i] = obs['joint_vel']
        a['action'][i] = action
        if info.get('applied_action') is not None:
            a['applied_action'][i] = info['applied_action']
        a['done'][i] = done
        a['exclude_action'][i] = exclude_action
        a['link_ok'][i] = info['link_ok']
        a['idle'][i] = not np.any(action)
        for key in ('state_t', 'frame_t', 'client_t', 'frame_age_ms', 'obs_age_ms'):
            a[key][i] = info[key]
        self.mem_ctr += 1

    def save(self):
        """Write the shard (temp file, then rename, so readers never see half of one); its path."""
        directory = os.path.join(self.root, self.task_name)
        os.makedirs(directory, exist_ok=True)
        filename = os.path.join(directory, f"shard_{datetime.now().strftime('%Y_%m_%d_%H_%M_%S')}.npz")
        if os.path.exists(filename):
            raise FileExistsError(f"{filename} already exists (shard names are second-resolution)")
        offsets = np.zeros(len(self.jpegs) + 1, np.int64)
        offsets[1:] = np.cumsum([len(j) for j in self.jpegs])
        n = self.mem_ctr
        with open(f"{filename}.tmp", 'wb') as fh:
            np.savez(fh, schema_version=SCHEMA_VERSION, robot="marty-v1", task_name=self.task_name,
                     task_description=self.task_description, done_source="press",
                     camera_jpeg=np.frombuffer(b''.join(self.jpegs), np.uint8), camera_jpeg_offsets=offsets,
                     **{k: v[:n] for k, v in self.arrays.items()}, **self.meta)
        os.replace(f"{filename}.tmp", filename)
        print(f"Saved {filename} ({n} steps, {os.path.getsize(filename) / 1e6:.1f} MB)")
        return filename


class Dataset:
    """Every shard under a folder, frames reduced to image_size = (height, width), in memory.

    sample_batch returns franka-kitchen-data's tuple, so vla2's training loop can read it
    once its model takes non-square frames.
    """

    def __init__(self, max_size, image_size, n_actions=N_ACTIONS, n_joints=N_JOINTS, joint_offset=0.0,
                 vary_phrases=True, augment=False):
        """vary_phrases: each sample's task text is a random training phrase for its task
        (the stored description or one from the task's phrases.json) instead of the description.
        augment: each sampled frame is shifted and colour-jittered (see sample_batch)."""
        self.mem_size = max_size
        self.vary_phrases = vary_phrases
        self.augment = augment
        self.phrases = {}  # description -> {'train': [description, ...], 'eval': [...]}
        self.mem_ctr = 0
        self.image_size = tuple(image_size)
        self.joint_offset = joint_offset
        self.camera_scene_memory = np.zeros((max_size, *self.image_size, 3), np.uint8)
        self.joint_pos_memory = np.zeros((max_size, n_joints), np.float32)
        self.action_memory = np.zeros((max_size, n_actions))
        self.terminal_memory = np.zeros(max_size, bool)
        self.task_description_memory = np.zeros(max_size, dtype=object)
        self.episode_end_memory = np.zeros(max_size, np.int64)
        self.action_ok_memory = np.ones(max_size, bool)

    def load_data(self, path, keep_idle=0.0):
        """Load every shard under path, keeping keep_idle (0 to 1) of each shard's idle steps."""
        if not 0.0 <= keep_idle <= 1.0:
            raise ValueError(f"keep_idle must be between 0 and 1, got {keep_idle}")
        files = sorted(glob.glob(os.path.join(path, '**', '*.npz'), recursive=True))
        with ThreadPoolExecutor(WORKERS) as pool:
            for filename, camera, data in pool.map(lambda f: self._read(f, keep_idle), files):
                end = self.mem_ctr + len(camera)
                if end > self.mem_size:
                    raise ValueError(f"{path} holds more than max_size={self.mem_size} steps; raise it")
                i = slice(self.mem_ctr, end)
                self.camera_scene_memory[i] = camera
                self.joint_pos_memory[i] = data['joint_pos']
                self.action_memory[i] = data['action']
                self.terminal_memory[i] = data['done']
                self.task_description_memory[i] = data['task_description']
                self._add_phrases(data['task_description'], os.path.dirname(filename))
                self.episode_end_memory[i] = end
                self.action_ok_memory[i] = ~(data['done'] | data['exclude_action'] | ~data['link_ok'])
                self.mem_ctr = end
        print(f"Loaded {len(files)} shards from {path}, {self.mem_ctr} steps in all")

    def _add_phrases(self, description, task_dir):
        if description not in self.phrases:
            extra = read_phrases(task_dir)
            self.phrases[description] = {'train': [description] + [p for p in extra['train'] if p != description],
                                         'eval': extra['eval']}

    def _read(self, filename, keep_idle):
        with np.load(filename) as z:
            if 'schema_version' not in z.files or str(z['schema_version']) != SCHEMA_VERSION:
                raise ValueError(f"{filename} is not a {SCHEMA_VERSION} shard")
            raw = {k: z[k] for k in z.files}
        # Every non-idle step plus round(keep_idle * idle count) idle ones. The generator is seeded
        # by the shard's file name, so the same idle steps are picked on every load.
        idle = raw['idle'] & ~raw['done']
        idle_steps = np.flatnonzero(idle)
        rng = np.random.default_rng(zlib.crc32(os.path.basename(filename).encode()))
        keep = ~idle
        keep[rng.choice(idle_steps, int(round(keep_idle * len(idle_steps))), replace=False)] = True
        if np.isnan(raw['joint_pos'][keep]).any():
            raise ValueError(f"{filename} has NaN joint readings")
        camera = frames.resize(decode_frames(raw)[keep], self.image_size)
        data = {k: raw[k][keep] for k in ('joint_pos', 'action', 'done', 'exclude_action', 'link_ok')}
        data['task_description'] = str(raw['task_description'])
        return filename, camera, data

    def sample_batch(self, batch_size, chunk_size=1):
        """As franka-kitchen-data: (state, actions (B, chunk, 6), action_mask, task descriptions)."""
        usable = self.action_ok_memory[:self.mem_ctr] | self.terminal_memory[:self.mem_ctr]
        batch = np.random.choice(np.flatnonzero(usable), batch_size)
        episode_end = self.episode_end_memory[batch][:, None]
        steps = batch[:, None] + np.arange(chunk_size)
        action_mask = steps < episode_end
        steps = np.minimum(steps, episode_end - 1)
        action_mask &= self.action_ok_memory[steps]
        joints = self.joint_pos_memory[batch]
        images = self.camera_scene_memory[batch]
        if self.augment:
            # The real-robot stand-in for the sim's CameraJitter: a real frame can't be re-rendered
            # from another camera pose, so each one is shifted up to 8 px each way (edge-padded, as
            # in DrQ and Diffusion Policy) and its brightness, contrast and saturation scaled by
            # 0.8 to 1.2. Hue is left alone: tasks name colours ("the purple cube"), and a hue shift
            # would teach the model that the words don't matter.
            b, h, w, _ = images.shape
            padded = np.pad(images, ((0, 0), (8, 8), (8, 8), (0, 0)), mode='edge')
            dy, dx = np.random.randint(0, 17, (2, b))
            x = np.stack([padded[i, dy[i]:dy[i] + h, dx[i]:dx[i] + w] for i in range(b)]).astype(np.float32)
            gray_weights = np.array([0.299, 0.587, 0.114], np.float32)
            brightness, contrast, saturation = np.random.uniform(0.8, 1.2, (3, b, 1, 1, 1)).astype(np.float32)
            x = x * brightness
            mean = (x @ gray_weights).mean(axis=(1, 2))[:, None, None, None]
            x = (x - mean) * contrast + mean
            gray = (x @ gray_weights)[..., None]
            x = (x - gray) * saturation + gray
            images = np.clip(np.rint(x), 0, 255).astype(np.uint8)
        state = {'camera_scene': images,
                 'joint_pos': (joints + np.random.uniform(-self.joint_offset, self.joint_offset,
                                                          joints.shape)).astype(np.float32),
                 'row': batch}
        tasks = list(self.task_description_memory[batch])
        if self.vary_phrases:
            tasks = [str(np.random.choice(self.phrases[t]['train'])) for t in tasks]
        return state, self.action_memory[steps], action_mask, tasks
