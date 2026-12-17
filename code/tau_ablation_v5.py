"""Urgency-signal (tau) ablation for the V4 held-out-duration protocol.

The urgency signal tau lives at index 5 of the 13-dimensional actor observation
built by MicrogridResyncEnv._get_obs:

    [V_pcc, V_min, P_pcc, Q_pcc, df, tau, SoC_b, SoC_ev, eta,
     P_base, Q_base, P_nl, P_ren]

Because tau is an observation component, replacing it with a constant removes
the information from every consumer automatically: rollout collection, the
support and query replay buffers, the inner-loop SAC updates, the outer-loop
meta-gradient, source validation, and deterministic evaluation. No trainer
patch is required.

The ablation is implemented as a process-level toggle rather than an
irreversible monkeypatch so that a single evaluation process can score both
ablated and non-ablated cells without cross-contamination. The toggle is
explicit and asserted by test_tau_ablation_v5.py.

The privileged critic vector z = [R_rem, J_MILP, d_plan] does not contain tau,
so critic conditioning is unaffected by this ablation.
"""
from __future__ import annotations

import numpy as np

from mg_resync_env_pandapower import MicrogridResyncEnv

TAU_INDEX = 5
TAU_CONSTANT = 0.5

_ABLATION_ACTIVE = False
_ORIGINAL_GET_OBS = MicrogridResyncEnv._get_obs
_PATCH_INSTALLED = False


def _patched_get_obs(self):
    obs = _ORIGINAL_GET_OBS(self)
    if _ABLATION_ACTIVE:
        if getattr(self, "partial_obs", False):
            raise RuntimeError(
                "tau ablation assumes the full 13-dimensional observation; "
                "partial_obs is not supported by this experiment"
            )
        obs = np.array(obs, dtype=np.float32, copy=True)
        obs[TAU_INDEX] = np.float32(TAU_CONSTANT)
    return obs


def install_patch() -> None:
    """Install the toggleable observation hook exactly once."""
    global _PATCH_INSTALLED
    if not _PATCH_INSTALLED:
        MicrogridResyncEnv._get_obs = _patched_get_obs
        _PATCH_INSTALLED = True


def set_ablation(active: bool) -> None:
    """Enable or disable the tau ablation for all envs in this process."""
    global _ABLATION_ACTIVE
    install_patch()
    _ABLATION_ACTIVE = bool(active)


def ablation_active() -> bool:
    return _ABLATION_ACTIVE


def cell_name(meta: bool, ablate_tau: bool) -> str:
    method = "FOMAML-SAC" if meta else "Standard SAC"
    signal = "tau_ablated" if ablate_tau else "tau_present"
    return f"{method} | {signal}"


def observed_tau_values(env, task, steps: int = 6):
    """Collect the tau component of consecutive observations for auditing."""
    obs = env.reset(task=task)
    values = [float(obs[TAU_INDEX])]
    for _ in range(int(steps) - 1):
        obs, _, done, _ = env.step(np.zeros(4, dtype=np.float32))
        values.append(float(obs[TAU_INDEX]))
        if done:
            break
    return values
