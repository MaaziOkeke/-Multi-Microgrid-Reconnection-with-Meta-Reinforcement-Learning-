"""Common source-duration validation utilities for both V4 trainers."""
from __future__ import annotations

import hashlib
import json
import random
from typing import Dict, Sequence

import numpy as np
import torch

from heldout_tasks_v4 import task_to_dict


def tasks_sha256(tasks: Sequence) -> str:
    payload = json.dumps(
        [task_to_dict(task) for task in tasks],
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def validate_fixed_adaptation(
    agent,
    env,
    tasks: Sequence,
    adaptation_steps: int,
    support_transitions_per_step: int,
    updates_per_step: int,
    seed_base: int,
) -> Dict[str, float]:
    """Evaluate zero-update and fixed-step adapted performance on fixed tasks."""
    torch_state = torch.get_rng_state()
    numpy_state = np.random.get_state()
    python_state = random.getstate()

    records = []
    for task_index, task in enumerate(tasks):
        baseline = agent.deterministic_episode(env, agent.actor, task)
        state = agent.adapt_fixed(
            env,
            task,
            inner_steps=int(adaptation_steps),
            support_transitions_per_step=int(support_transitions_per_step),
            updates_per_step=int(updates_per_step),
            support_seed=int(seed_base) + task_index * 101,
        )
        adapted = agent.deterministic_episode(env, state.actor, task)
        records.append({
            "duration": int(task.K),
            "zero_return": float(baseline["return"]),
            "adapted_return": float(adapted["return"]),
            "gain": float(adapted["return"] - baseline["return"]),
            "voltage_delta": float(adapted["volt"] - baseline["volt"]),
            "ramp_delta": float(adapted["ramp"] - baseline["ramp"]),
        })

    torch.set_rng_state(torch_state)
    np.random.set_state(numpy_state)
    random.setstate(python_state)

    def summarize(items, prefix: str) -> Dict[str, float]:
        gains = np.asarray([item["gain"] for item in items], dtype=float)
        return {
            f"{prefix}zero_return_mean": float(np.mean([item["zero_return"] for item in items])),
            f"{prefix}adapted_return_mean": float(np.mean([item["adapted_return"] for item in items])),
            f"{prefix}gain_mean": float(np.mean(gains)),
            f"{prefix}gain_median": float(np.median(gains)),
            f"{prefix}positive_fraction": float(np.mean(gains > 0.0)),
            f"{prefix}voltage_delta_mean": float(np.mean([item["voltage_delta"] for item in items])),
            f"{prefix}ramp_delta_mean": float(np.mean([item["ramp_delta"] for item in items])),
            f"{prefix}task_count": float(len(items)),
        }

    output = summarize(records, "validation_")
    for duration in sorted(set(item["duration"] for item in records)):
        subset = [item for item in records if item["duration"] == duration]
        output.update(summarize(subset, f"validation_K{duration}_"))
    return output
