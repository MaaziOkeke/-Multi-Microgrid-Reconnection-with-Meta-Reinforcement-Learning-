#!/usr/bin/env python3
"""Frozen, resumable R10B matched system evaluator."""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import importlib.util
import json
import math
import multiprocessing
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, minimize


VERSION = "R10B_MATCHED_SYSTEM_EVALUATION_v1.0"
METHODS = ("MAML", "SAC", "AC_MILP_REFERENCE", "NONLINEAR_AC_MPC")
SCHEDULES = ("optimized_4_8_13", "simultaneous_8_8_8")
LEARNED = {"MAML", "SAC"}
AGG_BUDGET_MW = 0.90
LOCAL_RAMP_BUDGET_MW = 0.30
LOCAL_HORIZON = 6
LOCAL_BLOCK_SIZE = 2
LOCAL_POWELL_MAXITER = 8
JOINT_HORIZON = 2
JOINT_POWELL_MAXITER = 5
JOINT_POWELL_MAXFEV = 450
JOINT_SLACK_PENALTY = 1000.0
EXPECTED_SYSTEM_ROWS = 960
EXPECTED_SYSTEM_STEP_ROWS = 24000

_CTX: dict = {}


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def canonical_hash(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict]) -> None:
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def atomic_json(path: Path, obj) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, sort_keys=True, separators=(",", ":")) + "\n", encoding="utf-8")
    tmp.replace(path)


def import_file(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def worker_init(project: str, package_root: str, checkpoint_resolution: str) -> None:
    project_path = Path(project)
    package = Path(package_root)
    resolution = json.loads(Path(checkpoint_resolution).read_text(encoding="utf-8-sig"))
    if str(project_path) not in sys.path:
        sys.path.insert(0, str(project_path))
    _CTX.clear()
    _CTX.update({
        "project": project_path,
        "package": package,
        "envmod": import_file("r10b_locked_env", project_path / "mg_resync_env_pandapower.py"),
        "learner": import_file("r10b_locked_learner", project_path / "maml_sac_fomaml_v3.py"),
        "wrapper": import_file("r10b_locked_wrapper", package / "work" / "r5_latent_wrapper.py"),
        "checkpoints": {(r["family"], int(r["seed"])): Path(r["path"]) for r in resolution["checkpoints"]},
        "actors": {},
    })


def get_actor(family: str, seed: int):
    key = (family, int(seed))
    if key not in _CTX["actors"]:
        import torch

        learner = _CTX["learner"]
        payload = torch.load(str(_CTX["checkpoints"][key]), map_location="cpu", weights_only=True)
        actor = learner.Actor().to(learner.DEVICE)
        actor.load_state_dict(payload["actor"], strict=True)
        actor.eval()
        _CTX["actors"][key] = actor
    return _CTX["actors"][key]


def reference_mapping(schedule: str, mg: int, K: int) -> tuple[int, int]:
    if schedule == "optimized_4_8_13":
        if (mg, K) not in {(0, 4), (1, 8), (2, 13)}:
            raise RuntimeError(f"Invalid optimized mapping MG={mg}, K={K}")
        return 13, mg
    if schedule == "simultaneous_8_8_8":
        if K != 8:
            raise RuntimeError(f"Invalid simultaneous K={K}")
        return 888, mg
    raise ValueError(schedule)


def build_envs(row: dict, schedule: str):
    envmod = _CTX["envmod"]
    wrapper = _CTX["wrapper"]
    package = _CTX["package"]
    refdir = package / schedule
    envs = []
    ks = []
    for mg in range(3):
        K = int(row[f"mg{mg}_{'optimized' if schedule == 'optimized_4_8_13' else 'simultaneous'}_K_h"])
        file_k, file_mg = reference_mapping(schedule, mg, K)
        envmod.MicrogridResyncEnv._K_TO_FILE = {K: (file_k, file_mg)}
        base = envmod.MicrogridResyncEnv(
            dt_minutes=30,
            seed=int(row[f"mg{mg}_task_seed"]),
            milp_ref_dir=str(refdir),
            feasibility_gate=False,
        )
        wrapper.R5LatentEnv.apply_absolute08(base)
        latent_env = wrapper.R5LatentEnv(base, envmod.Task)
        task = wrapper.R5LatentTask(
            K=K,
            load_scale=float(row[f"mg{mg}_load_scale"]),
            grid_strength=float(row[f"mg{mg}_grid_strength"]),
            soc_b0=float(row[f"mg{mg}_soc_b0"]),
            soc_e0=float(row[f"mg{mg}_soc_e0"]),
            renewable=float(row[f"mg{mg}_renewable_mw"]),
            ev_windows=((0, 7), (16, 24)),
            _bess_energy_multiplier=float(row["bess_energy_multiplier"]),
            _net_load_bias=float(row["net_load_bias"]),
        )
        latent_env.reset(task)
        base._r10_mg = mg
        base._r10_file_k = file_k
        base._r10_file_mg = file_mg
        base._r10_refdir = str(refdir)
        if sorted({str(r.get("source")) for r in base._milp_ref}) != ["milp"]:
            raise RuntimeError(f"{schedule} MG{mg} loaded non-MILP reference")
        envs.append(base)
        ks.append(K)

    shared_h = max(int(e.H) for e in envs)
    for e in envs:
        if int(e.H) != shared_h:
            e.H = shared_h
            envmod.MicrogridResyncEnv._K_TO_FILE = {int(e.K): (int(e._r10_file_k), int(e._r10_file_mg))}
            e._milp_ref = e._load_milp_reference()
    expected_h = 30 if schedule == "optimized_4_8_13" else 20
    if shared_h != expected_h:
        raise RuntimeError(f"Unexpected shared horizon {shared_h} for {schedule}")
    expected_reconnect = [8, 16, 26] if schedule == "optimized_4_8_13" else [16, 16, 16]
    if [int(e.reconnect_step) for e in envs] != expected_reconnect:
        raise RuntimeError(f"Unexpected reconnect steps {[e.reconnect_step for e in envs]}")
    return envs, ks, shared_h


def reference_action(env) -> np.ndarray:
    ref = env._milp_ref[min(int(env.t), len(env._milp_ref) - 1)]
    eta = float(env._ev_availability(env.t))
    pb = float(np.clip(float(ref["P_base_bess"]) / max(float(env.S_B), 1e-9), -1.0, 1.0))
    pe = 0.0 if eta < 1e-9 else float(np.clip(float(ref["P_base_ev"]) / (float(env.S_E) * eta), -1.0, 1.0))
    return np.asarray([pb, 0.0, pe, 0.0], dtype=float)


def nominal_prediction_env(actual):
    """Remove hidden R1 latents while retaining the currently observable state."""
    e = copy.deepcopy(actual)
    e.E_B = 4.0
    nominal_p = np.asarray(e.base_load_p, dtype=float) * float(e.task.load_scale)
    nominal_q = np.asarray(e.base_load_q, dtype=float) * float(e.task.load_scale)
    e._scaled_load_p = nominal_p.copy()
    e._scaled_load_q = nominal_q.copy()
    e.net.load["p_mw"] = nominal_p.copy()
    e.net.load["q_mvar"] = nominal_q.copy()
    e._run_pf()
    return e


def expand_blocks(x, horizon: int, block_size: int) -> np.ndarray:
    z = np.asarray(x, dtype=float).reshape(-1, 4)
    sequence = []
    for row in z:
        for _ in range(block_size):
            if len(sequence) < horizon:
                sequence.append(np.clip(row, -1.0, 1.0).copy())
    while len(sequence) < horizon:
        sequence.append(sequence[-1].copy() if sequence else np.zeros(4))
    return np.asarray(sequence[:horizon], dtype=float)


def compress_sequence(sequence, horizon: int, block_size: int) -> np.ndarray:
    sequence = np.asarray(sequence, dtype=float)
    values = []
    for i in range(0, horizon, block_size):
        values.extend(np.clip(sequence[min(i, len(sequence) - 1)], -1.0, 1.0).tolist())
    return np.asarray(values, dtype=float)


def physical_stage_cost(env, info: dict, terms: dict) -> float:
    w = env.w
    value = (
        float(w["cost"]) * float(terms.get("cost", 0.0))
        + float(w["ramp"]) * float(terms.get("ramp", 0.0))
        + float(w["volt"]) * float(terms.get("volt", 0.0))
        + float(w["freq"]) * float(terms.get("freq", 0.0))
        + float(w["deg"]) * float(terms.get("deg", 0.0))
        + 1000.0 * float(info.get("shed_mw", 0.0)) * float(env.dt_h)
    )
    if not bool(info.get("converged", False)):
        value += 1e5
    return float(value)


def local_sequence_objective(base_env, sequence: np.ndarray) -> float:
    e = copy.deepcopy(base_env)
    total = 0.0
    for action in sequence:
        if int(e.t) >= int(e.H):
            break
        _, _, _, info = e.step(action)
        total += physical_stage_cost(e, info, info.get("terms", {}))
        if not bool(info.get("converged", False)):
            break
    total += 0.05 * ((0.50 - float(e.soc_b)) ** 2 + (0.50 - float(e.soc_e)) ** 2)
    return float(total)


def solve_local_mpc(model_env, previous_sequence):
    horizon = int(min(LOCAL_HORIZON, max(1, int(model_env.H) - int(model_env.t))))
    nblocks = int(math.ceil(horizon / LOCAL_BLOCK_SIZE))
    nvar = nblocks * 4
    if previous_sequence is not None and len(previous_sequence):
        shifted = np.vstack([previous_sequence[1:], previous_sequence[-1]]) if len(previous_sequence) > 1 else previous_sequence.copy()
        x0 = compress_sequence(shifted, horizon, LOCAL_BLOCK_SIZE)
    else:
        x0 = compress_sequence(np.tile(reference_action(model_env), (horizon, 1)), horizon, LOCAL_BLOCK_SIZE)
    if len(x0) != nvar:
        x0 = np.zeros(nvar)

    def objective(x):
        return local_sequence_objective(model_env, expand_blocks(x, horizon, LOCAL_BLOCK_SIZE))

    started = time.perf_counter()
    try:
        result = minimize(
            objective, np.clip(x0, -1.0, 1.0), method="Powell",
            bounds=Bounds(-np.ones(nvar), np.ones(nvar)),
            options={"maxiter": LOCAL_POWELL_MAXITER, "xtol": 1e-3, "ftol": 1e-4, "disp": False},
        )
        sequence = expand_blocks(result.x, horizon, LOCAL_BLOCK_SIZE)
        finite = bool(np.isfinite(sequence).all())
        if not finite:
            raise FloatingPointError("nonfinite local MPC solution")
        return {
            "sequence": sequence,
            "action": sequence[0],
            "success": bool(result.success),
            "message": str(result.message),
            "nfev": int(getattr(result, "nfev", -1)),
            "runtime_s": float(time.perf_counter() - started),
            "fallback": False,
        }
    except Exception as exc:
        action = reference_action(model_env)
        return {
            "sequence": np.tile(action, (horizon, 1)),
            "action": action,
            "success": False,
            "message": f"FALLBACK_REFERENCE:{type(exc).__name__}:{exc}",
            "nfev": -1,
            "runtime_s": float(time.perf_counter() - started),
            "fallback": True,
        }


def joint_rollout_objective(base_envs, x) -> tuple[float, float, float, float, bool]:
    envs = [copy.deepcopy(e) for e in base_envs]
    actions = np.asarray(x, dtype=float).reshape(3, 4)
    total = 0.0
    max_sum_abs = 0.0
    max_abs_net = 0.0
    max_excess = 0.0
    ac_ok = True
    for _ in range(JOINT_HORIZON):
        previous = [float(e.prev_p_pcc) for e in envs]
        now = []
        for mg, e in enumerate(envs):
            if int(e.t) >= int(e.H):
                now.append(float(e.prev_p_pcc))
                continue
            _, _, _, info = e.step(actions[mg])
            total += physical_stage_cost(e, info, info.get("terms", {}))
            now.append(float(info.get("p_pcc", 0.0)))
            ac_ok = ac_ok and bool(info.get("converged", False))
        deltas = [abs(now[m] - previous[m]) for m in range(3)]
        sum_abs = float(sum(deltas))
        abs_net = float(abs(sum(now) - sum(previous)))
        excess = max(0.0, sum_abs - AGG_BUDGET_MW)
        total += JOINT_SLACK_PENALTY * excess
        max_sum_abs = max(max_sum_abs, sum_abs)
        max_abs_net = max(max_abs_net, abs_net)
        max_excess = max(max_excess, excess)
        if not ac_ok:
            break
    return float(total), max_sum_abs, max_abs_net, max_excess, ac_ok


def solve_joint_correction(model_envs, local_actions: np.ndarray) -> dict:
    x0 = np.clip(np.asarray(local_actions, dtype=float).reshape(-1), -1.0, 1.0)

    def objective(x):
        return joint_rollout_objective(model_envs, x)[0]

    started = time.perf_counter()
    try:
        result = minimize(
            objective, x0, method="Powell", bounds=Bounds(-np.ones(12), np.ones(12)),
            options={"maxiter": JOINT_POWELL_MAXITER, "maxfev": JOINT_POWELL_MAXFEV,
                     "xtol": 1e-3, "ftol": 1e-4, "disp": False},
        )
        actions = np.asarray(result.x, dtype=float).reshape(3, 4)
        if not np.isfinite(actions).all():
            raise FloatingPointError("nonfinite joint MPC solution")
        _, sum_abs, abs_net, excess, ac_ok = joint_rollout_objective(model_envs, result.x)
        return {
            "actions": actions,
            "success": bool(result.success),
            "message": str(result.message),
            "nfev": int(getattr(result, "nfev", -1)),
            "runtime_s": float(time.perf_counter() - started),
            "predicted_sum_abs_ramp_mw": sum_abs,
            "predicted_abs_net_ramp_mw": abs_net,
            "predicted_excess_mw": excess,
            "predicted_ac_ok": ac_ok,
            "fallback": False,
        }
    except Exception as exc:
        return {
            "actions": np.asarray(local_actions, dtype=float),
            "success": False,
            "message": f"FALLBACK_LOCAL:{type(exc).__name__}:{exc}",
            "nfev": -1,
            "runtime_s": float(time.perf_counter() - started),
            "predicted_sum_abs_ramp_mw": float("nan"),
            "predicted_abs_net_ramp_mw": float("nan"),
            "predicted_excess_mw": float("nan"),
            "predicted_ac_ok": False,
            "fallback": True,
        }


def voltage_metrics(env) -> tuple[int, int, float, float, float]:
    values = np.asarray(env.net.res_bus.vm_pu.values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return 0, 0, float("nan"), float("nan"), float("nan")
    violations = int(np.sum((values < 0.95) | (values > 1.05)))
    return violations, int(len(values)), float(np.min(values)), float(np.max(values)), float(np.max(np.abs(values - 1.0)))


def run_job(job: dict) -> dict:
    started = time.perf_counter()
    method = job["method"]
    seed = job.get("training_seed")
    row = job["case"]
    schedule = job["schedule"]
    envs, ks, shared_h = build_envs(row, schedule)
    actor = get_actor(method, int(seed)) if method in LEARNED else None
    previous_local_sequences = [None, None, None]
    step_rows = []

    totals = {name: 0.0 for name in (
        "return", "operating_cost", "reward_ramp_penalty", "voltage_burden",
        "frequency_proxy_burden", "plan_deviation", "ev_throughput_mwh",
        "bess_throughput_mwh", "ens_mwh",
    )}
    total_bus_obs = total_bus_violations = total_ac = total_actions = 0
    local_successes = local_attempts = local_fallbacks = 0
    joint_successes = joint_attempts = joint_fallbacks = 0
    solver_runtime = []

    for step in range(shared_h):
        if [int(e.t) for e in envs] != [step, step, step]:
            raise RuntimeError(f"Common clock drift at {row['system_case_id']} step {step}")
        decision_started = time.perf_counter()
        solver_meta = {}
        if method in LEARNED:
            actions = np.vstack([actor.act(e._get_obs(), deterministic=True) for e in envs])
        elif method == "AC_MILP_REFERENCE":
            actions = np.vstack([reference_action(e) for e in envs])
        elif method == "NONLINEAR_AC_MPC":
            model_envs = [nominal_prediction_env(e) for e in envs]
            local = []
            for mg, model in enumerate(model_envs):
                result = solve_local_mpc(model, previous_local_sequences[mg])
                previous_local_sequences[mg] = result["sequence"].copy()
                local.append(result)
                local_attempts += 1
                local_successes += int(result["success"])
                local_fallbacks += int(result["fallback"])
                solver_runtime.append(float(result["runtime_s"]))
            local_actions = np.vstack([r["action"] for r in local])
            joint = solve_joint_correction(model_envs, local_actions)
            actions = np.asarray(joint["actions"], dtype=float)
            joint_attempts += 1
            joint_successes += int(joint["success"])
            joint_fallbacks += int(joint["fallback"])
            solver_runtime.append(float(joint["runtime_s"]))
            solver_meta = {
                "mpc_local_success_count": int(sum(r["success"] for r in local)),
                "mpc_local_fallback_count": int(sum(r["fallback"] for r in local)),
                "mpc_local_nfev_sum": int(sum(r["nfev"] for r in local)),
                "mpc_local_runtime_s": float(sum(r["runtime_s"] for r in local)),
                "mpc_joint_success": bool(joint["success"]),
                "mpc_joint_fallback": bool(joint["fallback"]),
                "mpc_joint_nfev": int(joint["nfev"]),
                "mpc_joint_runtime_s": float(joint["runtime_s"]),
                "mpc_predicted_sum_abs_ramp_mw": joint["predicted_sum_abs_ramp_mw"],
                "mpc_predicted_abs_net_ramp_mw": joint["predicted_abs_net_ramp_mw"],
                "mpc_predicted_excess_mw": joint["predicted_excess_mw"],
                "mpc_uses_true_hidden_latents": False,
            }
        else:
            raise ValueError(method)

        actions = np.clip(np.asarray(actions, dtype=float), -1.0, 1.0)
        previous_pcc = [float(e.prev_p_pcc) for e in envs]
        infos = []
        rewards = []
        mg_voltage = []
        for mg, e in enumerate(envs):
            _, reward, _, info = e.step(actions[mg])
            infos.append(info)
            rewards.append(float(reward))
            mg_voltage.append(voltage_metrics(e))
        current_pcc = [float(info.get("p_pcc", 0.0)) for info in infos]
        local_delta = [abs(current_pcc[m] - previous_pcc[m]) for m in range(3)]
        abs_delta_sum = float(abs(sum(current_pcc) - sum(previous_pcc)))
        sum_abs_delta = float(sum(local_delta))
        reconnect_mgs = [m for m, e in enumerate(envs) if step == int(e.reconnect_step)]

        record = {
            "system_case_id": row["system_case_id"],
            "schedule": schedule,
            "method": method,
            "training_seed": "" if seed is None else int(seed),
            "system_step": step,
            "hour_abs": 8.0 + 0.5 * step,
            "shared_horizon_steps": shared_h,
            "bess_energy_multiplier": float(row["bess_energy_multiplier"]),
            "net_load_bias": float(row["net_load_bias"]),
            "sum_pcc_before_mw": float(sum(previous_pcc)),
            "sum_pcc_after_mw": float(sum(current_pcc)),
            "abs_delta_sum_pcc_mw": abs_delta_sum,
            "sum_abs_delta_pcc_mw": sum_abs_delta,
            "conservative_cluster_ramp_excess_mw": max(0.0, sum_abs_delta - AGG_BUDGET_MW),
            "any_reconnect_action": bool(reconnect_mgs),
            "reconnect_mgs": ";".join(str(v) for v in reconnect_mgs),
            "decision_wall_time_s": float(time.perf_counter() - decision_started),
            **solver_meta,
        }
        for mg, (e, action, info, reward, before, after, delta, voltage) in enumerate(
            zip(envs, actions, infos, rewards, previous_pcc, current_pcc, local_delta, mg_voltage)
        ):
            terms = info.get("terms", {})
            vbad, vcount, vmin, vmax, vmaxdev = voltage
            totals["return"] += reward
            totals["operating_cost"] += float(terms.get("cost", 0.0))
            totals["reward_ramp_penalty"] += float(terms.get("ramp", 0.0))
            totals["voltage_burden"] += float(terms.get("volt", 0.0))
            totals["frequency_proxy_burden"] += float(terms.get("freq", 0.0))
            totals["plan_deviation"] += float(terms.get("plan", 0.0))
            totals["ev_throughput_mwh"] += float(terms.get("deg", 0.0))
            totals["bess_throughput_mwh"] += abs(float(info.get("P_B", 0.0))) * float(e.dt_h)
            totals["ens_mwh"] += float(info.get("shed_mw", 0.0)) * float(e.dt_h)
            total_bus_violations += vbad
            total_bus_obs += vcount
            total_ac += int(bool(info.get("converged", False)))
            total_actions += 1
            record.update({
                f"mg{mg}_K_h": ks[mg],
                f"mg{mg}_task_seed": int(row[f"mg{mg}_task_seed"]),
                f"mg{mg}_support_seed": int(row[f"mg{mg}_support_seed"]),
                f"mg{mg}_action_PB": float(action[0]),
                f"mg{mg}_action_QB": float(action[1]),
                f"mg{mg}_action_PE": float(action[2]),
                f"mg{mg}_action_QE": float(action[3]),
                f"mg{mg}_reward": reward,
                f"mg{mg}_pcc_before_mw": before,
                f"mg{mg}_pcc_after_mw": after,
                f"mg{mg}_abs_delta_pcc_mw": delta,
                f"mg{mg}_local_ramp_violation": delta > LOCAL_RAMP_BUDGET_MW + 1e-12,
                f"mg{mg}_connected": bool(info.get("connected", False)),
                f"mg{mg}_ac_converged": bool(info.get("converged", False)),
                f"mg{mg}_soc_b": float(info.get("soc_b", np.nan)),
                f"mg{mg}_soc_e": float(info.get("soc_e", np.nan)),
                f"mg{mg}_P_B_mw": float(info.get("P_B", 0.0)),
                f"mg{mg}_P_E_mw": float(info.get("P_E", 0.0)),
                f"mg{mg}_shed_mw": float(info.get("shed_mw", 0.0)),
                f"mg{mg}_cost_metric": float(terms.get("cost", 0.0)),
                f"mg{mg}_ramp_metric": float(terms.get("ramp", 0.0)),
                f"mg{mg}_volt_metric": float(terms.get("volt", 0.0)),
                f"mg{mg}_freq_metric": float(terms.get("freq", 0.0)),
                f"mg{mg}_plan_metric": float(terms.get("plan", 0.0)),
                f"mg{mg}_deg_metric": float(terms.get("deg", 0.0)),
                f"mg{mg}_voltage_violation_buses": vbad,
                f"mg{mg}_energized_bus_count": vcount,
                f"mg{mg}_vmin_pu": vmin,
                f"mg{mg}_vmax_pu": vmax,
                f"mg{mg}_max_abs_voltage_deviation_pu": vmaxdev,
            })
        record["any_voltage_violation"] = any(v[0] > 0 for v in mg_voltage)
        record["any_ac_nonconvergence"] = any(not bool(info.get("converged", False)) for info in infos)
        step_rows.append(record)

    reconnect_rows = [r for r in step_rows if r["any_reconnect_action"]]
    local_deltas = [r[f"mg{mg}_abs_delta_pcc_mw"] for r in step_rows for mg in range(3)]
    summary = {
        "system_case_id": row["system_case_id"],
        "task_rep": int(row["task_rep"]),
        "bess_energy_multiplier": float(row["bess_energy_multiplier"]),
        "net_load_bias": float(row["net_load_bias"]),
        "schedule": schedule,
        "method": method,
        "training_seed": "" if seed is None else int(seed),
        "zero_update": method in LEARNED,
        "system_steps": shared_h,
        "microgrid_steps": total_actions,
        **totals,
        "return_per_microgrid_step": totals["return"] / max(total_actions, 1),
        "ac_convergence_fraction": total_ac / max(total_actions, 1),
        "voltage_violation_bus_fraction": total_bus_violations / max(total_bus_obs, 1),
        "voltage_violation_step_fraction": float(np.mean([r["any_voltage_violation"] for r in step_rows])),
        "local_ramp_violation_fraction": float(np.mean(np.asarray(local_deltas) > LOCAL_RAMP_BUDGET_MW + 1e-12)),
        "cluster_ramp_violation_fraction": float(np.mean([r["sum_abs_delta_pcc_mw"] > AGG_BUDGET_MW + 1e-12 for r in step_rows])),
        "peak_abs_delta_sum_pcc_mw": max(r["abs_delta_sum_pcc_mw"] for r in step_rows),
        "peak_sum_abs_delta_pcc_mw": max(r["sum_abs_delta_pcc_mw"] for r in step_rows),
        "peak_reconnect_abs_delta_sum_pcc_mw": max(r["abs_delta_sum_pcc_mw"] for r in reconnect_rows),
        "peak_reconnect_sum_abs_delta_pcc_mw": max(r["sum_abs_delta_pcc_mw"] for r in reconnect_rows),
        "reconnect_event_steps": len(reconnect_rows),
        "mpc_local_optimizer_success_fraction": local_successes / max(local_attempts, 1) if method == "NONLINEAR_AC_MPC" else "",
        "mpc_joint_optimizer_success_fraction": joint_successes / max(joint_attempts, 1) if method == "NONLINEAR_AC_MPC" else "",
        "mpc_local_fallback_count": local_fallbacks if method == "NONLINEAR_AC_MPC" else "",
        "mpc_joint_fallback_count": joint_fallbacks if method == "NONLINEAR_AC_MPC" else "",
        "mpc_mean_solver_component_time_s": float(np.mean(solver_runtime)) if solver_runtime else "",
        "mpc_total_solver_component_time_s": float(sum(solver_runtime)) if solver_runtime else "",
        "mpc_hidden_bess_multiplier_or_bias_supplied": False if method == "NONLINEAR_AC_MPC" else "",
        "feasibility_gate_enabled": False,
        "wall_time_s": float(time.perf_counter() - started),
    }
    return {"summary": summary, "steps": step_rows}


def make_jobs(cases: list[dict]) -> list[dict]:
    jobs = []
    for schedule in SCHEDULES:
        for row in cases:
            for method in ("MAML", "SAC"):
                for seed in range(5):
                    jobs.append({"schedule": schedule, "case": row, "method": method, "training_seed": seed})
            jobs.append({"schedule": schedule, "case": row, "method": "AC_MILP_REFERENCE", "training_seed": None})
            jobs.append({"schedule": schedule, "case": row, "method": "NONLINEAR_AC_MPC", "training_seed": None})
    return jobs


def job_identity(job: dict, protocol_sha256: str) -> dict:
    return {
        "protocol_sha256": protocol_sha256,
        "schedule": job["schedule"],
        "method": job["method"],
        "training_seed": job.get("training_seed"),
        "system_case_id": job["case"]["system_case_id"],
        "case": job["case"],
        "evaluator_version": VERSION,
    }


def journal_path(state: Path, identity: dict) -> Path:
    seed = "NA" if identity["training_seed"] is None else str(identity["training_seed"])
    name = f"{identity['schedule']}__{identity['method']}__seed{seed}__{identity['system_case_id']}.json"
    return state / name


def run_jobs(jobs: list[dict], state: Path, project: Path, package_root: Path,
             resolution: Path, protocol_sha256: str, workers: int) -> tuple[list[dict], list[dict]]:
    pending = []
    completed = []
    for job in jobs:
        identity = job_identity(job, protocol_sha256)
        path = journal_path(state, identity)
        if path.is_file():
            saved = json.loads(path.read_text(encoding="utf-8"))
            if saved.get("identity") != identity or saved.get("identity_sha256") != canonical_hash(identity):
                raise RuntimeError(f"Journal identity mismatch: {path}")
            completed.append(saved)
        else:
            pending.append((job, identity, path))

    failures = []
    if pending:
        print(f"Executing {len(pending)} pending jobs with {workers} worker(s); {len(completed)} already complete.", flush=True)
        with ProcessPoolExecutor(
            max_workers=max(1, int(workers)),
            initializer=worker_init,
            initargs=(str(project), str(package_root), str(resolution)),
        ) as executor:
            future_map = {executor.submit(run_job, job): (job, identity, path) for job, identity, path in pending}
            for index, future in enumerate(as_completed(future_map), start=1):
                job, identity, path = future_map[future]
                try:
                    result = future.result()
                    saved = {"identity": identity, "identity_sha256": canonical_hash(identity), "result": result}
                    atomic_json(path, saved)
                    completed.append(saved)
                    print(f"[{index}/{len(pending)}] COMPLETE {path.name}", flush=True)
                except Exception as exc:
                    failure = {
                        "schedule": job["schedule"], "method": job["method"],
                        "training_seed": job.get("training_seed"),
                        "system_case_id": job["case"]["system_case_id"],
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                    failures.append(failure)
                    print(f"[{index}/{len(pending)}] FAILED {failure}", flush=True)
    return completed, failures


def compile_state(state: Path, all_jobs: list[dict], protocol_sha256: str, out: Path) -> tuple[int, int]:
    summaries = []
    steps = []
    journal_rows = []
    for job in all_jobs:
        identity = job_identity(job, protocol_sha256)
        path = journal_path(state, identity)
        if not path.is_file():
            continue
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved.get("identity") != identity or saved.get("identity_sha256") != canonical_hash(identity):
            raise RuntimeError(f"Journal identity mismatch during compile: {path}")
        summaries.append(saved["result"]["summary"])
        steps.extend(saved["result"]["steps"])
        journal_rows.append({"journal": path.name, "bytes": path.stat().st_size, "sha256": sha(path),
                             "identity_sha256": saved["identity_sha256"]})
    summaries.sort(key=lambda r: (r["schedule"], r["method"], str(r["training_seed"]), r["system_case_id"]))
    steps.sort(key=lambda r: (r["schedule"], r["method"], str(r["training_seed"]), r["system_case_id"], int(r["system_step"])))
    write_csv(out / "R10B_RAW_SYSTEM_EPISODES.csv", summaries)
    write_csv(out / "R10B_RAW_SYSTEM_STEPS.csv", steps)
    write_csv(out / "R10B_JOURNAL_INVENTORY.csv", journal_rows)
    return len(summaries), len(steps)


def main() -> int:
    multiprocessing.freeze_support()
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", required=True)
    parser.add_argument("--package-root", required=True)
    parser.add_argument("--crosswalk", required=True)
    parser.add_argument("--checkpoint-resolution", required=True)
    parser.add_argument("--protocol", required=True)
    parser.add_argument("--state", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--phase", choices=("all", "fast", "mpc"), default="all")
    args = parser.parse_args()

    project = Path(args.project).resolve()
    package_root = Path(args.package_root).resolve()
    state = Path(args.state).resolve()
    out = Path(args.out).resolve()
    state.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    cases = read_csv(Path(args.crosswalk))
    if len(cases) != 40:
        raise RuntimeError(f"Expected 40 frozen system cases, found {len(cases)}")
    all_jobs = make_jobs(cases)
    protocol_sha256 = sha(Path(args.protocol))
    if len(all_jobs) != EXPECTED_SYSTEM_ROWS:
        raise RuntimeError(f"Internal job-count defect: {len(all_jobs)}")
    if args.phase == "fast":
        selected_jobs = [j for j in all_jobs if j["method"] != "NONLINEAR_AC_MPC"]
    elif args.phase == "mpc":
        selected_jobs = [j for j in all_jobs if j["method"] == "NONLINEAR_AC_MPC"]
    else:
        selected_jobs = all_jobs

    print(VERSION, flush=True)
    print(f"Frozen R10B jobs: selected={len(selected_jobs)}, full={len(all_jobs)}, phase={args.phase}", flush=True)
    print("No training, adaptation, fine-tuning, checkpoint selection, or outcome-dependent changes.", flush=True)
    completed, failures = run_jobs(
        selected_jobs, state, project, package_root, Path(args.checkpoint_resolution),
        protocol_sha256, max(1, args.workers),
    )
    system_rows, step_rows = compile_state(state, all_jobs, protocol_sha256, out)
    if failures:
        write_csv(out / "R10B_JOB_FAILURES.csv", failures)
    progress = {
        "evaluator_version": VERSION,
        "phase": args.phase,
        "selected_jobs": len(selected_jobs),
        "selected_jobs_completed_or_resumed": len(completed),
        "failures_this_invocation": len(failures),
        "full_expected_system_rows": EXPECTED_SYSTEM_ROWS,
        "compiled_system_rows": system_rows,
        "full_expected_system_step_rows": EXPECTED_SYSTEM_STEP_ROWS,
        "compiled_system_step_rows": step_rows,
        "state_directory": str(state),
        "complete": system_rows == EXPECTED_SYSTEM_ROWS and step_rows == EXPECTED_SYSTEM_STEP_ROWS and not failures,
    }
    write_json(out / "R10B_EVALUATION_PROGRESS.json", progress)
    print(json.dumps(progress, indent=2, sort_keys=True), flush=True)
    return 0 if progress["complete"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
