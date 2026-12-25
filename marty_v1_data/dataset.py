"""Marty's demo data: Dataset, the whole dataset folder, and DatasetShard, one demo being written.

The folder is dataset/<task_slug>/, one shard_<time>.npz per demo plus an optional
phrases.json. One shard is one demo. Frames are kept as the camera's own JPEG bytes (one
byte array plus offsets): a decoded 640x360 frame is 691 KB, its JPEG ~40 KB, and
decoding gives exactly what MartyEnv returned, so nothing is lost and nothing is re-encoded.

Every control step is recorded; `idle` marks steps whose action was all zero. load keeps
the keep_idle share of the idle steps (done ones always stay), 0 by default, so default
training data has no stretches of standing still, as franka-kitchen-data's never did.
Which idle steps survive is random but fixed per shard, so a run can be repeated.

Done, fumble (exclude_action) and link-drop (link_ok False) steps stay out of the
action loss; done steps still reach the done head.
"""
import glob
import io
import json
import os
import re
import threading
import zlib
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime

import numpy as np
from PIL import Image

from marty_v1_data import frames

SCHEMA_VERSION = "marty-1"
N_ACTIONS = 6
N_JOINTS = 6
WORKERS = 8
PHRASES_FILE = 'phrases.json'
# For sample_batch(mirror=True). Base and spinner turn left or right; the other joints are the same in a mirror.
MIRRORED_JOINTS = [0, 4]
# How far right to slide a flipped frame, as a share of its width: twice the gripper's distance from the
# frame's centre. Measured 12 to 15 px of 320 on each day of 2026-12-11 to 17; measure again if the camera moves.
MIRROR_SLIDE = 14 / 320
_STAMP = re.compile(r'shard_(\d{4})_(\d\d)_(\d\d)_(\d\d)_(\d\d)_(\d\d)\.npz$')


class DatasetShard:
    """One demo as it is recorded; Dataset.new_shard makes one. Overrunning max_size raises:
    a shard is one episode."""

    def __init__(self, max_size, task_description, control_hz, gripper_present, calibration,
                 marty_commit, data_commit, root='dataset'):
        self.mem_size = max_size
        self.mem_ctr = 0
        self.task_description = task_description
        self.task_name = Dataset.task_slug(task_description)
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
    """The dataset folder: its tasks, their phrases, its stats, new demos, and training batches.

    Making one is cheap (it only holds root). load reads every shard into memory, frames
    reduced to image_size, and sample_batch then draws training batches from it, as
    franka-kitchen-data's tuple so vla2's training loop can read them.
    """

    def __init__(self, root='dataset'):
        self.root = root
        self.mem_ctr = 0
        self.loaded = False
        self._summary_cache = {}  # shard path -> (mtime, numbers); summary reads each shard once
        self._summary_lock = threading.Lock()

    @staticmethod
    def task_slug(text):
        """Folder name for a free-text task: lower case, runs of non-alphanumerics -> '_'."""
        return re.sub(r'[^a-z0-9]+', '_', text.lower()).strip('_')[:60].rstrip('_')

    @staticmethod
    def decode_frames(shard):
        """(N, 360, 640, 3) uint8 from an opened shard's JPEG bytes."""
        jpeg, offsets = shard['camera_jpeg'], shard['camera_jpeg_offsets']
        out = []
        for i in range(len(offsets) - 1):
            with Image.open(io.BytesIO(jpeg[offsets[i]:offsets[i + 1]].tobytes())) as img:
                out.append(np.asarray(img.convert('RGB')))
        return np.stack(out) if out else np.zeros((0, *frames.SOURCE_SIZE, 3), np.uint8)

    @staticmethod
    def _clean(phrases):
        """Stripped, without blanks or repeats, in order."""
        out = []
        for p in phrases:
            p = p.strip()
            if p and p not in out:
                out.append(p)
        return out

    def _task_dir(self, task):
        """The folder of an existing task; ValueError for anything that isn't one."""
        path = os.path.join(self.root, task or '')
        if not task or task in ('.', '..') or os.sep in task or (os.altsep and os.altsep in task) \
                or not os.path.isdir(path):
            raise ValueError(f"no task {task!r} in {self.root}")
        return path

    def tasks(self):
        """Task folder names that hold at least one demo, sorted."""
        if not os.path.isdir(self.root):
            return []
        return [t for t in sorted(os.listdir(self.root)) if glob.glob(os.path.join(self.root, t, 'shard_*.npz'))]

    def new_shard(self, task_description, max_size, control_hz, gripper_present, calibration,
                  marty_commit, data_commit):
        """A DatasetShard that saves into this dataset."""
        return DatasetShard(max_size, task_description, control_hz, gripper_present, calibration,
                            marty_commit, data_commit, root=self.root)

    def phrases(self, task):
        """{'train': [...], 'eval': [...]}: the ways to say a task. train starts with the description
        stored in the task's demos and goes on with phrases.json's; eval is held out from training,
        for testing a policy on wording it never trained on."""
        task_dir = self._task_dir(task)
        try:
            with open(os.path.join(task_dir, PHRASES_FILE)) as fh:
                extra = json.load(fh)
        except FileNotFoundError:
            extra = {}
        shards = sorted(glob.glob(os.path.join(task_dir, 'shard_*.npz')))
        stored = []
        if shards:
            with np.load(shards[-1]) as z:
                stored = [str(z['task_description'])]
        return {'train': self._clean(stored + extra.get('train', [])), 'eval': self._clean(extra.get('eval', []))}

    def set_phrases(self, task, train, eval_):
        """Replace a task's phrases. The stored description always trains, so it can't be held
        out and needn't be listed. ValueError if a phrase is in both lists. Emptied lists still
        write a file: sync_data.sh only deletes on lab alongside deleted shards."""
        task_dir = self._task_dir(task)
        stored = self.phrases(task)['train'][:1]
        train, eval_ = self._clean(train), self._clean(eval_)
        both = [p for p in train + stored if p in eval_]
        if both:
            raise ValueError(f"in both TRAIN and EVAL: {', '.join(both)}")
        path = os.path.join(task_dir, PHRASES_FILE)
        with open(f"{path}.tmp", 'w') as fh:
            json.dump({'train': [p for p in train if p not in stored], 'eval': eval_}, fh, indent=2)
            fh.write('\n')
        os.replace(f"{path}.tmp", path)

    def rename_task(self, old_task, new_description):
        """Relabel every demo of task folder old_task as new_description and move them to its folder.
        Returns {task, moved, merged}.

        Each shard is rewritten to a temp file in the destination and renamed into place before
        the original is removed, so an interrupted rename leaves every demo readable, relabelled
        or not. Shard filenames (their timestamps) are kept. Renaming onto a task that already
        exists merges the two, phrases.json included: a phrase held out in either stays held out."""
        new_description = new_description.strip()
        src = self._task_dir(old_task)
        new_task = self.task_slug(new_description)
        if not new_task:
            raise ValueError(f"{new_description!r} has no letters or digits to name a task by")

        names = sorted(os.path.basename(p) for p in glob.glob(os.path.join(src, 'shard_*.npz')))
        dst = os.path.join(self.root, new_task)
        moving = new_task != old_task
        merged = moving and bool(glob.glob(os.path.join(dst, 'shard_*.npz')))
        if moving:
            clashes = [n for n in names if os.path.exists(os.path.join(dst, n))]
            if clashes:
                raise FileExistsError(f"{new_task} already has {', '.join(clashes)}; nothing was changed")
        # Both tasks' extra phrases, read before anything changes and written after the shards move.
        # The old stored descriptions aren't carried over: a rename that fixes a typo shouldn't keep
        # training on it.
        src_phrases = os.path.join(src, PHRASES_FILE)
        carry_phrases = moving and os.path.exists(src_phrases)
        train, eval_ = [], []
        if carry_phrases:
            a = self.phrases(new_task) if merged else {'train': [], 'eval': []}
            b = self.phrases(old_task)
            stored = a['train'][:1] + (b['train'][:1] if names else [])
            eval_ = self._clean(a['eval'] + b['eval'])
            if new_description in eval_:
                raise ValueError(f"{new_description!r} is held out as an eval phrase; nothing was changed")
            train = [p for p in self._clean(a['train'] + b['train']) if p not in eval_ and p not in stored]
        if moving:
            os.makedirs(dst, exist_ok=True)

        for name in names:
            with np.load(os.path.join(src, name)) as z:
                arrays = {k: z[k] for k in z.files}
            arrays['task_name'] = np.array(new_task)
            arrays['task_description'] = np.array(new_description)
            target = os.path.join(dst, name)
            with open(f"{target}.tmp", 'wb') as fh:
                np.savez(fh, **arrays)
            os.replace(f"{target}.tmp", target)
            if moving:
                os.remove(os.path.join(src, name))

        if carry_phrases:
            self.set_phrases(new_task, train, eval_)
            os.remove(src_phrases)
        if moving and not os.listdir(src):
            os.rmdir(src)
        return {'task': new_task, 'moved': len(names), 'merged': merged}

    def summary(self, today=None):
        """{'total': {demos, today, seconds, bytes}, 'tasks': [per task, sorted by name]}. Each task:
        task (folder name), description, demos, today, seconds, mean_seconds, idle_frac,
        fumbled (demos with a fumble mark), last ('YYYY-MM-DD HH:MM:SS'), bytes (on disk),
        phrases ({'train': n, 'eval': n}, as phrases() lists them).

        Reads only the small per-step arrays of each shard (never the frames) and remembers each
        shard's numbers by path and mtime, so calling it after every kept demo stays cheap."""
        today = today or date.today()
        tasks = []
        for task in self.tasks():
            paths = sorted(glob.glob(os.path.join(self.root, task, 'shard_*.npz')))
            shards = []  # (description, steps, seconds, idle steps, fumbled, recorded at) per demo
            for path in paths:
                mtime = os.path.getmtime(path)
                with self._summary_lock:
                    hit = self._summary_cache.get(path)
                if hit and hit[0] == mtime:
                    shards.append(hit[1])
                    continue
                with np.load(path) as z:
                    steps = len(z['action'])
                    fumble = z['exclude_action'] & z['link_ok']  # excluded with the link up = a fumble mark
                    numbers = (str(z['task_description']), steps, steps / float(z['control_hz']),
                               int(z['idle'].sum()), bool(fumble.any()))
                m = _STAMP.search(os.path.basename(path))
                numbers += (datetime(*map(int, m.groups())) if m else datetime.fromtimestamp(mtime),)
                with self._summary_lock:
                    self._summary_cache[path] = (mtime, numbers)
                shards.append(numbers)
            steps = sum(s[1] for s in shards)
            seconds = sum(s[2] for s in shards)
            tasks.append({'task': task, 'description': shards[-1][0], 'demos': len(shards),
                          'today': sum(s[5].date() == today for s in shards),
                          'seconds': seconds, 'mean_seconds': seconds / len(shards),
                          'idle_frac': sum(s[3] for s in shards) / steps if steps else 0.0,
                          'fumbled': sum(s[4] for s in shards),
                          'last': max(s[5] for s in shards).strftime('%Y-%m-%d %H:%M:%S'),
                          'bytes': sum(os.path.getsize(p) for p in paths),
                          'phrases': {k: len(v) for k, v in self.phrases(task).items()}})
        total = {'demos': sum(t['demos'] for t in tasks), 'today': sum(t['today'] for t in tasks),
                 'seconds': sum(t['seconds'] for t in tasks), 'bytes': sum(t['bytes'] for t in tasks)}
        return {'total': total, 'tasks': tasks}

    def _allocate(self, size, image_size):
        """Allocate in-memory buffers for exactly size steps at image_size = (height, width)."""
        self.mem_size = size
        self.mem_ctr = 0
        self.image_size = tuple(image_size)
        self.camera_scene_memory = np.zeros((size, *self.image_size, 3), np.uint8)
        self.joint_pos_memory = np.zeros((size, N_JOINTS), np.float32)
        self.action_memory = np.zeros((size, N_ACTIONS))
        self.terminal_memory = np.zeros(size, bool)
        self.task_description_memory = np.zeros(size, dtype=object)
        self.episode_end_memory = np.zeros(size, np.int64)
        self.action_ok_memory = np.ones(size, bool)
        self.train_phrases = {}  # description -> phrases(task)['train'], for sample_batch
        self._usable_by_task = None  # list of usable-row arrays per task, precomputed in load()

    def load(self, image_size=(180, 320), keep_idle=0.0):
        """Read every demo into memory for training, frames reduced to image_size = (height, width),
        keeping keep_idle (0 to 1) of each shard's idle steps. Sizes buffers to the dataset; replaces
        anything loaded before."""
        if not 0.0 <= keep_idle <= 1.0:
            raise ValueError(f"keep_idle must be between 0 and 1, got {keep_idle}")

        def kept_count(filename):  # metadata only, no JPEG decode
            with np.load(filename) as z:
                if 'schema_version' not in z.files or str(z['schema_version']) != SCHEMA_VERSION:
                    raise ValueError(f"{filename} is not a {SCHEMA_VERSION} shard")
                idle = z['idle'] & ~z['done']
                n_idle = int(idle.sum())
                return len(idle) - n_idle + int(round(keep_idle * n_idle))

        def read(filename):  # one shard, run on the thread pool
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
            camera = frames.resize(self.decode_frames(raw)[keep], self.image_size)
            data = {k: raw[k][keep] for k in ('joint_pos', 'action', 'done', 'exclude_action', 'link_ok')}
            data['task_description'] = str(raw['task_description'])
            return filename, camera, data

        files = sorted(glob.glob(os.path.join(self.root, '**', '*.npz'), recursive=True))
        with ThreadPoolExecutor(WORKERS) as pool:
            total = sum(pool.map(kept_count, files))
            self._allocate(total, image_size)
            for filename, camera, data in pool.map(read, files):
                end = self.mem_ctr + len(camera)
                if end > self.mem_size:
                    raise ValueError(f"{self.root} grew during load past {self.mem_size} steps")
                i = slice(self.mem_ctr, end)
                description = data['task_description']
                self.camera_scene_memory[i] = camera
                self.joint_pos_memory[i] = data['joint_pos']
                self.action_memory[i] = data['action']
                self.terminal_memory[i] = data['done']
                self.task_description_memory[i] = description
                if description not in self.train_phrases:
                    task = os.path.basename(os.path.dirname(filename))
                    extra = self.phrases(task)['train']
                    self.train_phrases[description] = [description] + [p for p in extra if p != description]
                self.episode_end_memory[i] = end
                self.action_ok_memory[i] = ~(data['done'] | data['exclude_action'] | ~data['link_ok'])
                self.mem_ctr = end
        usable = np.flatnonzero(self.action_ok_memory[:self.mem_ctr] | self.terminal_memory[:self.mem_ctr])
        if len(usable):
            _, inv = np.unique(self.task_description_memory[usable], return_inverse=True)
            self._usable_by_task = [usable[inv == k] for k in range(inv.max() + 1)]
        else:
            self._usable_by_task = []
        self.loaded = True
        print(f"Loaded {len(files)} shards from {self.root}, {self.mem_ctr} steps in all")

    def sample_batch(self, batch_size, chunk_size=1, augment=False, joint_offset=0.0, vary_phrases=True, mirror=False,
                     task_power=1.0):
        """As franka-kitchen-data: (state, actions (B, chunk, 6), action_mask, task descriptions).
        The loaded data is never changed; each option randomizes only the batch:
          augment:      shift and colour-jitter each frame.
          joint_offset: add uniform noise of up to this much (a number, or one per joint) to the joint readings.
          vary_phrases: each sample's task text is a random training phrase for its task.
          mirror:       swap left and right in half the samples: the frame, and the base and spinner in
                        the joints and actions. Never in a sample whose task text says left or right.
          task_power:   each sample picks a task with probability proportional to its usable steps to this power
                        (mixed-task batches). 1.0 = uniform over steps; 0.5 = square-root; 0.0 = equal per task."""
        if not self.loaded:
            raise RuntimeError("nothing loaded: call load() first")
        if task_power < 0:
            raise ValueError(f"task_power must be >= 0, got {task_power}")
        if task_power == 1.0:
            usable = self.action_ok_memory[:self.mem_ctr] | self.terminal_memory[:self.mem_ctr]
            batch = np.random.choice(np.flatnonzero(usable), batch_size)
        else:
            by_task = self._usable_by_task
            if by_task is None:
                rows = np.flatnonzero(self.action_ok_memory[:self.mem_ctr] | self.terminal_memory[:self.mem_ctr])
                _, inv = np.unique(self.task_description_memory[rows], return_inverse=True)
                by_task = [rows[inv == k] for k in range(inv.max() + 1)]
            weights = np.array([len(r) for r in by_task], dtype=np.float64) ** task_power
            chosen = np.random.choice(len(by_task), batch_size, p=weights / weights.sum())
            batch = np.array([by_task[t][np.random.randint(len(by_task[t]))] for t in chosen])
        episode_end = self.episode_end_memory[batch][:, None]
        steps = batch[:, None] + np.arange(chunk_size)
        action_mask = steps < episode_end
        steps = np.minimum(steps, episode_end - 1)
        action_mask &= self.action_ok_memory[steps]
        joints = self.joint_pos_memory[batch]
        images = self.camera_scene_memory[batch]
        actions = self.action_memory[steps]
        tasks = list(self.task_description_memory[batch])
        if vary_phrases:
            tasks = [str(np.random.choice(self.train_phrases[t])) for t in tasks]
        if mirror:
            sided = np.array([re.search(r'\b(left|right)\b', t, re.IGNORECASE) is not None for t in tasks])
            flip = (np.random.random(batch_size) < 0.5) & ~sided
            # The gripper sits right of the frame's centre, so a plain flip would leave it left of centre:
            # slide the flipped frame back until the gripper is where the live camera shows it.
            width = images.shape[2]
            slide = round(width * MIRROR_SLIDE)
            padded = np.pad(images[flip][:, :, ::-1], ((0, 0), (0, 0), (slide, 0), (0, 0)), mode='edge')
            images[flip] = padded[:, :, :width]
            # Both joints are 0 straight ahead, so the other side is the same angle (and speed) negated.
            joints[np.ix_(flip, MIRRORED_JOINTS)] *= -1
            actions[np.ix_(flip, np.arange(chunk_size), MIRRORED_JOINTS)] *= -1
        if augment:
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
                 'joint_pos': (joints + np.random.uniform(-joint_offset, joint_offset, joints.shape)).astype(np.float32),
                 'row': batch}
        return state, actions, action_mask, tasks
