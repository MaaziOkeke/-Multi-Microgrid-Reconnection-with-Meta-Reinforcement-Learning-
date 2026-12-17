"""Engineering safety metrics for the V9 confirmation.

WHY THIS EXISTS
---------------
The V8 evaluator reported `volt` and `ramp`, which are accumulated REWARD PENALTY
terms, not engineering violation measures. A reviewer asking "did the higher
return come at the cost of unsafe operation?" cannot answer that from a penalty
sum. The V9 success criterion requires quantities tied to the limits actually
encoded in the environment:

    voltage deadband     env.eps_v      (0.05 pu)
    local PCC ramp limit env.dP_ramp    (0.30 MW per control step)

WHAT IS MEASURED
----------------
Per episode, derived from the same per-step quantities the reward already uses,
with no additional power-flow solves and no change to dynamics:

    volt_viol_steps        steps with any energized bus outside 1.0 +/- eps_v
    volt_viol_step_frac    that count divided by episode steps
    volt_viol_max_pu       worst single-bus excursion beyond the deadband
    vm_min_pu, vm_max_pu   voltage extremes across the episode
    ramp_viol_steps        steps where |dP_pcc| exceeded dP_ramp
    ramp_viol_step_frac    that count divided by episode steps
    ramp_excess_max_mw     worst single-step exceedance
    peak_ramp_mw           largest |dP_pcc| observed
    diverged_steps         steps where the AC power flow failed to converge

DESIGN CONSTRAINT
-----------------
This module does NOT modify the environment or the trainer. It re-implements the
deterministic rollout of MAMLSACFOMAMLV3.deterministic_episode exactly, reading
additional quantities from the environment's public state after each step. The
standard metrics it returns are asserted to match deterministic_episode bit for
bit by test_safety_metrics_v9.py, so adding safety reporting cannot silently
change any previously reported number.

SYNCHRO-CHECK NOTE
------------------
One of the three synchro-check quantities IS recoverable. The upstream network is
modelled as a 1.0 pu slack, so the pre-closure voltage-magnitude mismatch across
the breaker is dV = |V_pcc - 1| at the reconnection step. That maps directly onto
eps_V in Section 3.5 and is reported as dv_at_reconnect_pu.

Frequency and phase-angle mismatch are NOT recoverable and no instrumentation can
fix that. The environment solves a quasi-steady-state AC power flow with no
frequency state (the manuscript already describes xi_P as a static balance
surrogate rather than a measured frequency deviation), and phase angle across an
OPEN breaker has no physical content in a steady-state solve because the islanded
network and the upstream grid carry independent angle references. Closure
dynamics remain the domain of the separate reduced-order screen.
"""
from __future__ import annotations

from typing import Dict

import numpy as np


def deterministic_episode_with_safety(agent, env, actor, task) -> Dict[str, float]:
    """Mirror of deterministic_episode, plus engineering-limit metrics."""
    obs = env.reset(task)
    done = False

    result = {
        "return": 0.0, "volt": 0.0, "ramp": 0.0, "cost": 0.0,
        "freq": 0.0, "plan": 0.0, "ens_mwh": 0.0,
        "converged_steps": 0.0, "steps": 0.0,
        # energy-weighted ENS percentage: shed energy / total islanded demand.
        # Matches the manuscript definition, eq. for ENS in Section 4.6.
        "_load_mwh": 0.0,
    }
    safety = {
        "volt_viol_steps": 0.0,
        "volt_viol_max_pu": 0.0,
        "vm_min_pu": np.inf,
        "vm_max_pu": -np.inf,
        "ramp_viol_steps": 0.0,
        "ramp_excess_max_mw": 0.0,
        "peak_ramp_mw": 0.0,
        "diverged_steps": 0.0,
        "pcc_at_reconnect_mw": float("nan"),
        "v_pcc_at_reconnect_pu": float("nan"),
        "dv_at_reconnect_pu": float("nan"),
    }

    prev_p_pcc = float(env.prev_p_pcc)
    while not done:
        action = actor.act(obs, deterministic=True)
        obs, reward, done, info = env.step(action)
        terms = info.get("terms", {})

        result["return"] += float(reward)
        for key in ("volt", "ramp", "cost", "freq", "plan"):
            result[key] += float(terms.get(key, 0.0))
        result["ens_mwh"] += float(info.get("shed_mw", 0.0)) * float(env.dt_h)
        shed = float(info.get("shed_mw", 0.0))
        frac = float(info.get("ens_frac", 0.0))
        # total served-plus-shed demand this step, recovered from shed/frac
        step_load = shed / frac if frac > 1e-12 else float(
            getattr(env, "_scaled_load_p", np.zeros(1)).sum())
        result["_load_mwh"] += step_load * float(env.dt_h)
        converged = bool(info.get("converged", True))
        result["converged_steps"] += float(converged)
        result["steps"] += 1.0

        if not converged:
            safety["diverged_steps"] += 1.0
            prev_p_pcc = float(info.get("p_pcc", prev_p_pcc))
            continue

        # Voltage: same energized-bus selection the reward uses.
        vm = env.net.res_bus.vm_pu.values
        vm_valid = vm[~np.isnan(vm)]
        if vm_valid.size:
            excursion = float(np.max(np.abs(vm_valid - 1.0)))
            beyond = max(0.0, excursion - float(env.eps_v))
            if beyond > 0.0:
                safety["volt_viol_steps"] += 1.0
            safety["volt_viol_max_pu"] = max(safety["volt_viol_max_pu"], beyond)
            safety["vm_min_pu"] = min(safety["vm_min_pu"], float(np.min(vm_valid)))
            safety["vm_max_pu"] = max(safety["vm_max_pu"], float(np.max(vm_valid)))

        # Ramp: same quantity the reward penalises, before the deadband.
        p_pcc = float(info.get("p_pcc", prev_p_pcc))
        delta = abs(p_pcc - prev_p_pcc)
        safety["peak_ramp_mw"] = max(safety["peak_ramp_mw"], delta)
        excess = max(0.0, delta - float(env.dP_ramp))
        if excess > 0.0:
            safety["ramp_viol_steps"] += 1.0
        safety["ramp_excess_max_mw"] = max(safety["ramp_excess_max_mw"], excess)

        if int(env.t) == int(env.reconnect_step):
            safety["pcc_at_reconnect_mw"] = p_pcc
            # Pre-closure voltage-magnitude mismatch across the breaker.
            # The PCC bus itself is DE-ENERGIZED while islanded (the tie line is
            # out of service), so its vm_pu is NaN. The meaningful quantity is
            # the MICROGRID-SIDE terminal of the open tie, which the local DG
            # energises. The upstream side is a 1.0 pu slack, so
            # dV = |V_mg_side - 1|. This is a genuine synchro-check quantity
            # (eps_V in Section 3.5). Frequency and phase-angle mismatch are NOT
            # recoverable from a quasi-steady-state solve.
            try:
                line = env.net.line
                f = int(line.at[env.pcc_line, "from_bus"])
                tb = int(line.at[env.pcc_line, "to_bus"])
                mg_side = tb if f == int(env.pcc_bus) else f
                v_mg = float(env.net.res_bus.vm_pu.at[mg_side])
                if np.isfinite(v_mg):
                    safety["v_pcc_at_reconnect_pu"] = v_mg
                    safety["dv_at_reconnect_pu"] = abs(v_mg - 1.0)
            except Exception:
                pass

        prev_p_pcc = p_pcc

    steps = max(result["steps"], 1.0)
    result["conv_frac"] = result["converged_steps"] / steps
    result["ens_pct"] = (100.0 * result["ens_mwh"] / result["_load_mwh"]
                         if result["_load_mwh"] > 1e-9 else 0.0)
    result.pop("_load_mwh", None)
    safety["volt_viol_step_frac"] = safety["volt_viol_steps"] / steps
    safety["ramp_viol_step_frac"] = safety["ramp_viol_steps"] / steps
    if not np.isfinite(safety["vm_min_pu"]):
        safety["vm_min_pu"] = float("nan")
    if not np.isfinite(safety["vm_max_pu"]):
        safety["vm_max_pu"] = float("nan")

    result.update(safety)
    return result


SAFETY_FIELDS = (
    "volt_viol_steps", "volt_viol_step_frac", "volt_viol_max_pu",
    "vm_min_pu", "vm_max_pu",
    "ramp_viol_steps", "ramp_viol_step_frac", "ramp_excess_max_mw",
    "peak_ramp_mw", "diverged_steps", "pcc_at_reconnect_mw",
    "v_pcc_at_reconnect_pu", "dv_at_reconnect_pu",
)
