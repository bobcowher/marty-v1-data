"""sample_batch(group_by_task=True) draws each batch from one task, tasks picked by usable steps ** task_power."""
import numpy as np

from marty_v1_data.dataset import Dataset

SIZES = {'pick up the cup': 300, 'stack the cubes': 100}


def loaded(root):
    """A Dataset of two tasks, 300 and 100 usable steps, plus 50 unusable steps of a third."""
    d = Dataset(str(root))
    d.load(450, (36, 64))   # an empty root: buffers sized, nothing read
    d.task_description_memory[:300] = 'pick up the cup'
    d.task_description_memory[300:400] = 'stack the cubes'
    d.task_description_memory[400:] = 'never usable'
    d.action_ok_memory[400:] = False
    d.episode_end_memory[:] = np.repeat([300, 400, 450], [300, 100, 50])
    d.mem_ctr = 450
    return d


def picks(d, n=2000, **kw):
    tasks = [d.sample_batch(8, vary_phrases=False, group_by_task=True, **kw)[3] for _ in range(n)]
    assert all(len(set(t)) == 1 for t in tasks)
    return np.mean([t[0] == 'pick up the cup' for t in tasks])


def test_each_batch_is_one_task_picked_by_its_steps(tmp_path):
    np.random.seed(0)
    assert abs(picks(loaded(tmp_path)) - 0.75) < 0.04   # 300 of 400 usable steps


def test_task_power_0_picks_every_task_equally(tmp_path):
    np.random.seed(0)
    assert abs(picks(loaded(tmp_path), task_power=0.0) - 0.5) < 0.04


def test_unusable_steps_are_never_drawn(tmp_path):
    d = loaded(tmp_path)
    np.random.seed(0)
    rows = np.concatenate([d.sample_batch(8, vary_phrases=False, group_by_task=True)[0]['row'] for _ in range(200)])
    assert rows.max() < 400


def test_without_grouping_batches_mix_tasks(tmp_path):
    np.random.seed(0)
    tasks = loaded(tmp_path).sample_batch(64, vary_phrases=False)[3]
    assert len(set(tasks)) == 2
