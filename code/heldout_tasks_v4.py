"""Deterministic, duplicate-free task construction for the V4 held-out-duration study."""
from __future__ import annotations

from itertools import product
from typing import Iterable, List, Sequence, Tuple

import numpy as np

from mg_resync_env_pandapower import Task

EV_WINDOWS = [(0, 7), (16, 24)]


class DurationFilteredEnv:
    """Delegate to the physical environment while restricting gradient-training durations."""

    def __init__(self, env, train_durations: Sequence[int]):
        self.env = env
        self.train_durations = tuple(int(value) for value in train_durations)
        if not self.train_durations:
            raise ValueError("At least one training duration is required")

    def __getattr__(self, name):
        return getattr(self.env, name)

    def sample_task(self, ood: bool = False):
        task = self.env.sample_task(ood=ood)
        if not ood:
            task.K = int(self.env.rng.choice(self.train_durations))
        return task


def task_key(task: Task) -> Tuple:
    """Stable key used for duplicate detection and audit hashes."""
    return (
        int(task.K),
        round(float(task.load_scale), 10),
        round(float(task.grid_strength), 10),
        round(float(task.soc_b0), 10),
        round(float(task.soc_e0), 10),
        round(float(task.renewable), 10),
    )


def assert_unique_tasks(tasks: Sequence[Task], label: str = "tasks") -> None:
    keys = [task_key(task) for task in tasks]
    duplicates = len(keys) - len(set(keys))
    if duplicates:
        raise ValueError(f"{label} contains {duplicates} duplicate configuration(s)")


def _sample_without_replacement(items: Sequence[Tuple], n: int, seed: int) -> List[Tuple]:
    if int(n) > len(items):
        raise ValueError(f"Requested {n} unique tasks but only {len(items)} combinations exist")
    rng = np.random.default_rng(int(seed))
    order = rng.permutation(len(items))[: int(n)]
    return [items[int(index)] for index in order]


def _to_task(duration_h: int, values: Tuple[float, float, float, float, float]) -> Task:
    load_scale, grid_strength, soc_b0, soc_e0, renewable = values
    return Task(
        int(duration_h),
        float(load_scale),
        float(grid_strength),
        float(soc_b0),
        float(soc_e0),
        float(renewable),
        EV_WINDOWS,
    )


def make_source_validation_tasks(
    n_per_duration: int = 12,
    durations: Sequence[int] = (4, 12),
    seed: int = 84_012,
) -> List[Task]:
    """
    Fixed source-duration validation set used for checkpoint selection.

    Durations are restricted to K={4,12}; operating values lie inside the
    training envelope but between the original discrete grid values. K=8 is
    not used for checkpoint selection.
    """
    combinations = list(product(
        [0.85, 1.15, 1.20],  # load
        [0.75, 1.50],        # grid strength
        [0.40, 0.60],        # BESS SoC
        [0.40, 0.60],        # EV SoC
        [1.00, 2.00],        # renewable MW
    ))
    tasks: List[Task] = []
    for index, duration in enumerate(tuple(int(value) for value in durations)):
        selected = _sample_without_replacement(
            combinations,
            int(n_per_duration),
            int(seed) + index * 10_003,
        )
        tasks.extend(_to_task(duration, values) for values in selected)
    assert_unique_tasks(tasks, "source validation tasks")
    return tasks


def make_unique_ood_test_tasks(
    n_tasks: int,
    duration_h: int = 8,
    seed: int = 82_001,
) -> List[Task]:
    """Unique K=8 OOD tasks matching the manuscript stress envelope."""
    combinations = list(product(
        [1.40, 1.50],
        [0.40],
        [0.30, 0.50, 0.70],
        [0.30, 0.50, 0.70],
        [0.30],
    ))
    selected = _sample_without_replacement(combinations, int(n_tasks), int(seed))
    tasks = [_to_task(duration_h, values) for values in selected]
    assert_unique_tasks(tasks, "OOD test tasks")
    return tasks


def make_unique_id_holdout_tasks(
    n_tasks: int,
    duration_h: int = 8,
    seed: int = 83_001,
) -> List[Task]:
    """Unique K=8 tasks on the original in-distribution operating grid."""
    combinations = list(product(
        [0.70, 1.00, 1.30],
        [0.50, 1.00, 2.00],
        [0.30, 0.50, 0.70],
        [0.30, 0.50, 0.70],
        [0.50, 1.50, 2.50],
    ))
    selected = _sample_without_replacement(combinations, int(n_tasks), int(seed))
    tasks = [_to_task(duration_h, values) for values in selected]
    assert_unique_tasks(tasks, "ID test tasks")
    return tasks


def task_to_dict(task: Task) -> dict:
    return {
        "duration_h": int(task.K),
        "load_scale": float(task.load_scale),
        "grid_strength": float(task.grid_strength),
        "soc_b0": float(task.soc_b0),
        "soc_e0": float(task.soc_e0),
        "renewable_mw": float(task.renewable),
    }
