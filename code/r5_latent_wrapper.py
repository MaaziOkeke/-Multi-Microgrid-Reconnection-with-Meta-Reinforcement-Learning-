from __future__ import annotations
from dataclasses import dataclass
import types
import numpy as np

@dataclass(frozen=True)
class R5LatentTask:
    K: int
    load_scale: float
    grid_strength: float
    soc_b0: float
    soc_e0: float
    renewable: float
    ev_windows: tuple
    _bess_energy_multiplier: float
    _net_load_bias: float

class R5LatentEnv:
    """Composition wrapper around the exact MicrogridResyncEnv.

    The two latent scalars are deliberately kept outside the base task object that the
    physical environment exposes through self.task.
    """
    def __init__(self, base_env, base_task_cls):
        object.__setattr__(self, "_base", base_env)
        object.__setattr__(self, "_Task", base_task_cls)
        object.__setattr__(self, "_current_latent_task", None)

    def __getattr__(self, name):
        return getattr(self._base, name)

    def __setattr__(self, name, value):
        if name in {"_base","_Task","_current_latent_task"}:
            object.__setattr__(self, name, value)
        else:
            setattr(self._base, name, value)

    @staticmethod
    def apply_absolute08(base_env):
        base_env.island_start_hour = 8.0
        def _hour_of(self, step):
            return (8.0 + float(step)*float(self.dt_h)) % 24.0
        base_env._hour_of = types.MethodType(_hour_of, base_env)

    def reset(self, task, island_offset_steps=0):
        if not isinstance(task, R5LatentTask):
            raise TypeError("R5LatentEnv.reset requires R5LatentTask")

        object.__setattr__(self, "_current_latent_task", task)

        # Hidden BESS usable-energy shift; converter rating and SoC bounds unchanged.
        self._base.E_B = 4.0 * float(task._bess_energy_multiplier)

        nominal = self._Task(
            int(task.K), float(task.load_scale), float(task.grid_strength),
            float(task.soc_b0), float(task.soc_e0), float(task.renewable),
            [tuple(x) for x in task.ev_windows],
        )
        obs = self._base.reset(nominal, island_offset_steps=island_offset_steps)

        # Persistent physical load realization error after the nominal schedule/reference is issued.
        factor = 1.0 + float(task._net_load_bias)
        self._base._scaled_load_p = self._base._scaled_load_p * factor
        self._base._scaled_load_q = self._base._scaled_load_q * factor
        self._base.net.load["p_mw"] = self._base._scaled_load_p.copy()
        self._base.net.load["q_mvar"] = self._base._scaled_load_q.copy()
        self._base._run_pf()
        return self._base._get_obs()

    def step(self, action):
        return self._base.step(action)

    def hidden_latents(self):
        t = self._current_latent_task
        return dict(
            bess_energy_multiplier=float(t._bess_energy_multiplier),
            net_load_bias=float(t._net_load_bias)
        ) if t is not None else None

def make_r5_task(base_row, bess_mult, bias):
    return R5LatentTask(
        K=int(base_row["K"]),
        load_scale=float(base_row["load_scale"]),
        grid_strength=float(base_row["grid_strength"]),
        soc_b0=float(base_row["soc_b0"]),
        soc_e0=float(base_row["soc_e0"]),
        renewable=float(base_row["renewable"]),
        ev_windows=tuple(tuple(x) for x in base_row.get("ev_windows", [(0,7),(16,24)])),
        _bess_energy_multiplier=float(bess_mult),
        _net_load_bias=float(bias),
    )
