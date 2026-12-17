"""V4: train corrected fixed-budget FOMAML-SAC on K={4,12}.

Checkpoint selection uses only fixed K={4,12} source-duration validation tasks.
The held-out K=8 duration is not used for gradient training or checkpoint selection.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import List

import numpy as np

from mg_resync_env_pandapower import MicrogridResyncEnv
from heldout_tasks_v4 import DurationFilteredEnv, make_source_validation_tasks, task_to_dict

# --- V9 addition: optional urgency-signal ablation -------------------------- #
import sys as _sys
_V9_ABLATE_TAU = "--ablate_tau" in _sys.argv
if _V9_ABLATE_TAU:
    _sys.argv = [_a for _a in _sys.argv if _a != "--ablate_tau"]
from tau_ablation_v5 import set_ablation as _set_ablation
_set_ablation(_V9_ABLATE_TAU)
# ---------------------------------------------------------------------------- #
from source_validation_v4 import tasks_sha256, validate_fixed_adaptation
from maml_sac_fomaml_v3 import MAMLSACFOMAMLV3


def parse_ints(text: str) -> List[int]:
    return [int(value.strip()) for value in text.split(",") if value.strip()]


def write_rows(path: Path, rows: List[dict]) -> None:
    if not rows:
        return
    keys = []
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def numeric_present(row: dict, key: str) -> bool:
    value = row.get(key, "")
    if value in (None, ""):
        return False
    try:
        return np.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project_dir", default=".")
    parser.add_argument("--out_dir", default="./heldout_v4/meta_seed0")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--iterations", type=int, default=300)
    parser.add_argument("--meta_batch", type=int, default=4)
    parser.add_argument("--inner_steps", type=int, default=5)
    parser.add_argument("--actor_inner_lr", type=float, default=1e-4)
    parser.add_argument("--critic_inner_lr", type=float, default=3e-4)
    parser.add_argument("--alpha_inner_lr", type=float, default=3e-4)
    parser.add_argument("--meta_lr", type=float, default=1e-3)
    parser.add_argument("--support_transitions_per_step", type=int, default=32)
    parser.add_argument("--support_updates_per_step", type=int, default=1)
    parser.add_argument("--query_transitions", type=int, default=64)
    parser.add_argument("--train_durations", default="4,8,12")
    parser.add_argument("--heldout_duration", type=int, default=16)
    parser.add_argument("--validation_tasks_per_duration", type=int, default=12)
    parser.add_argument("--validation_task_seed", type=int, default=84012)
    parser.add_argument("--validation_every_iterations", type=int, default=25)
    parser.add_argument("--validation_every_transitions", type=int, default=22400)
    parser.add_argument("--validation_steps", type=int, default=5)
    parser.add_argument("--validation_support_seed_base", type=int, default=910000)
    parser.add_argument("--save_every_iterations", type=int, default=10)
    parser.add_argument("--dt_minutes", type=int, default=30)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    root = Path(args.project_dir).resolve()
    out = Path(args.out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    snapshot_dir = out / "periodic_checkpoints"
    snapshot_dir.mkdir(parents=True, exist_ok=True)

    train_durations = parse_ints(args.train_durations)
    if args.heldout_duration in train_durations:
        raise ValueError("heldout_duration must not appear in train_durations")
    if sorted(train_durations) != [4, 8, 12]:
        raise ValueError("V9 precommitment requires train_durations=4,8,12")
    if args.heldout_duration not in (16, 20):
        raise ValueError("V9 requires heldout_duration in {16, 20} (extrapolation target)")

    transitions_per_iteration = args.meta_batch * (
        args.inner_steps * args.support_transitions_per_step + args.query_transitions
    )
    derived_validation_cadence = args.validation_every_iterations * transitions_per_iteration
    if derived_validation_cadence != args.validation_every_transitions:
        raise ValueError(
            "Validation-cadence mismatch: "
            f"{args.validation_every_iterations} iterations x {transitions_per_iteration} "
            f"transitions/iteration = {derived_validation_cadence}, not "
            f"{args.validation_every_transitions}"
        )
    total_transitions = args.iterations * transitions_per_iteration
    if total_transitions % args.validation_every_transitions != 0:
        raise ValueError("Total transition budget must be divisible by validation cadence")
    expected_validation_count = total_transitions // args.validation_every_transitions
    expected_validation_transitions = [
        args.validation_every_transitions * index
        for index in range(1, expected_validation_count + 1)
    ]

    source_validation_tasks = make_source_validation_tasks(
        n_per_duration=args.validation_tasks_per_duration,
        durations=train_durations,
        seed=args.validation_task_seed,
    )
    source_task_hash = tasks_sha256(source_validation_tasks)
    validation_tasks_path = out / "source_validation_tasks.json"
    validation_tasks_path.write_text(
        json.dumps([task_to_dict(task) for task in source_validation_tasks], indent=2),
        encoding="utf-8",
    )

    config = vars(args).copy()
    config.update({
        "resolved_project_dir": str(root),
        "resolved_out_dir": str(out),
        "transitions_per_iteration": transitions_per_iteration,
        "total_training_transitions": total_transitions,
        "derived_validation_every_transitions": derived_validation_cadence,
        "expected_validation_count": expected_validation_count,
        "expected_validation_transitions": expected_validation_transitions,
        "source_validation_task_count": len(source_validation_tasks),
        "source_validation_task_hash_sha256": source_task_hash,
        "fixed_support_budget": True,
        "fixed_query_budget": True,
        "support_query_separation": True,
        "periodic_checkpoint_retention": True,
        "checkpoint_selection_durations": train_durations,
        "checkpoint_selection_rule": "maximum mean 5-update adapted return on fixed K={4,12} source-validation tasks",
        "checkpoint_tie_break": "earliest checkpoint",
        "heldout_K8_used_for_checkpoint_selection": False,
        "seed_selection": False,
    })
    (out / "meta_training_config.json").write_text(
        json.dumps(config, indent=2), encoding="utf-8"
    )

    base_env = MicrogridResyncEnv(
        dt_minutes=args.dt_minutes,
        seed=args.seed,
        milp_ref_dir=str(root / "milp_refs"),
        feasibility_gate=False,
    )
    train_env = DurationFilteredEnv(base_env, train_durations)
    validation_env = MicrogridResyncEnv(
        dt_minutes=args.dt_minutes,
        seed=90_000,
        milp_ref_dir=str(root / "milp_refs"),
        feasibility_gate=False,
    )

    agent = MAMLSACFOMAMLV3(
        meta_batch=args.meta_batch,
        inner_steps=args.inner_steps,
        actor_inner_lr=args.actor_inner_lr,
        critic_inner_lr=args.critic_inner_lr,
        alpha_inner_lr=args.alpha_inner_lr,
        meta_lr=args.meta_lr,
        adapt_mode="actor_critic",
        adapt_alpha=True,
        min_buffer=16,
        batch_size=64,
        seed=args.seed,
    )

    stem = f"fomaml_k{'-'.join(map(str, train_durations))}_s{args.seed}"
    latest_path = out / f"{stem}_latest.pt"
    best_path = out / f"{stem}_best_sourceval.pt"
    final_path = out / f"{stem}_final.pt"
    log_path = out / "meta_training_log.csv"
    manifest_path = out / "checkpoint_manifest.csv"
    rows: List[dict] = []
    manifest_rows: List[dict] = []
    start_iteration = 1
    best_score = -np.inf
    best_iteration = None

    if args.resume and latest_path.exists():
        checkpoint, completed_iteration = agent.load_training_state(str(latest_path))
        start_iteration = completed_iteration + 1
        extra = checkpoint.get("extra", {})
        best_score = float(extra.get("best_source_validation_adapted_return", -np.inf))
        best_iteration = extra.get("best_iteration")
        env_state = extra.get("environment_rng_state")
        if env_state is not None:
            base_env.rng.bit_generator.state = env_state
        if log_path.exists():
            with log_path.open("r", newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
        if manifest_path.exists():
            with manifest_path.open("r", newline="", encoding="utf-8") as handle:
                manifest_rows = list(csv.DictReader(handle))
        print(f"Resuming from iteration {completed_iteration}; next={start_iteration}")

    for iteration in range(start_iteration, args.iterations + 1):
        metrics = agent.meta_update_fixed(
            train_env,
            support_transitions_per_step=args.support_transitions_per_step,
            support_updates_per_step=args.support_updates_per_step,
            query_transitions=args.query_transitions,
            iteration=iteration,
        )
        cumulative_transitions = iteration * transitions_per_iteration
        row = {
            "iteration": iteration,
            **metrics,
            "environment_transitions_this_iteration": transitions_per_iteration,
            "environment_transitions_cumulative": cumulative_transitions,
        }

        should_validate = cumulative_transitions in expected_validation_transitions
        if should_validate:
            validation_metrics = validate_fixed_adaptation(
                agent,
                validation_env,
                source_validation_tasks,
                adaptation_steps=args.validation_steps,
                support_transitions_per_step=args.support_transitions_per_step,
                updates_per_step=args.support_updates_per_step,
                seed_base=args.validation_support_seed_base,
            )
            row.update(validation_metrics)
            score = validation_metrics["validation_adapted_return_mean"]
            snapshot_name = (
                f"{stem}_iter{iteration:04d}_trans{cumulative_transitions:07d}.pt"
            )
            snapshot_path = snapshot_dir / snapshot_name
            snapshot_extra = {
                "iteration": iteration,
                "environment_transitions": cumulative_transitions,
                "source_validation": validation_metrics,
                "source_validation_task_hash_sha256": source_task_hash,
                "checkpoint_selection_durations": train_durations,
                "heldout_duration": args.heldout_duration,
                "heldout_used_for_checkpoint_selection": False,
            }
            agent.save_model(str(snapshot_path), extra=snapshot_extra)

            new_best = bool(np.isfinite(score) and score > best_score)
            if new_best:
                best_score = float(score)
                best_iteration = int(iteration)
                agent.save_model(
                    str(best_path),
                    extra={
                        **snapshot_extra,
                        "best_source_validation_adapted_return": best_score,
                        "selection_rule": config["checkpoint_selection_rule"],
                    },
                )
                print(f"  saved source-validation best -> {best_path.name}")

            manifest_rows.append({
                "method": "FOMAML-SAC",
                "training_seed": args.seed,
                "iteration": iteration,
                "environment_transitions": cumulative_transitions,
                "checkpoint": str(snapshot_path.relative_to(out)),
                "selection_score_adapted_return_mean": float(score),
                "validation_zero_return_mean": validation_metrics["validation_zero_return_mean"],
                "validation_gain_mean": validation_metrics["validation_gain_mean"],
                "validation_gain_median": validation_metrics["validation_gain_median"],
                "validation_positive_fraction": validation_metrics["validation_positive_fraction"],
                "new_best_at_checkpoint": new_best,
                "source_validation_task_hash_sha256": source_task_hash,
            })
            write_rows(manifest_path, manifest_rows)

        rows.append(row)
        write_rows(log_path, rows)

        if (
            iteration % args.save_every_iterations == 0
            or iteration == args.iterations
        ):
            extra = {
                "best_source_validation_adapted_return": best_score,
                "best_iteration": best_iteration,
                "environment_rng_state": base_env.rng.bit_generator.state,
                "train_durations": train_durations,
                "heldout_duration": args.heldout_duration,
                "transitions_per_iteration": transitions_per_iteration,
                "source_validation_task_hash_sha256": source_task_hash,
            }
            agent.save_training_state(str(latest_path), iteration=iteration, extra=extra)
            print(
                f"iter={iteration:4d} transitions={cumulative_transitions:7d} "
                f"support_r/t={metrics['support_reward_per_transition']:+.5f} "
                f"query_r/t={metrics['query_reward_per_transition']:+.5f} "
                f"K4={int(metrics['duration_4_count'])} "
                f"K12={int(metrics['duration_12_count'])}"
            )

    agent.save_model(
        str(final_path),
        extra={
            "iteration": args.iterations,
            "environment_transitions": total_transitions,
            "best_source_validation_adapted_return": best_score,
            "best_iteration": best_iteration,
            "train_durations": train_durations,
            "heldout_duration": args.heldout_duration,
            "source_validation_task_hash_sha256": source_task_hash,
        },
    )

    actual_validation_transitions = [
        int(float(row["environment_transitions_cumulative"]))
        for row in rows
        if numeric_present(row, "validation_adapted_return_mean")
    ]
    snapshot_files = sorted(snapshot_dir.glob(f"{stem}_iter*_trans*.pt"))
    duration_8_count = sum(float(row.get("duration_8_count", 0.0) or 0.0) for row in rows)
    audit = [
        "HELD-OUT DURATION FOMAML TRAINING AUDIT V4",
        f"seed={args.seed}",
        f"train_durations={train_durations}",
        f"heldout_duration={args.heldout_duration}",
        f"heldout_seen_during_gradient_training={duration_8_count > 0}",
        "heldout_used_for_checkpoint_selection=False",
        f"iterations_requested={args.iterations}",
        f"iterations_logged={len(rows)}",
        f"transitions_per_iteration={transitions_per_iteration}",
        f"total_training_transitions={total_transitions}",
        f"validation_every_iterations={args.validation_every_iterations}",
        f"validation_every_transitions_declared={args.validation_every_transitions}",
        f"validation_every_transitions_derived={derived_validation_cadence}",
        f"validation_cadence_match={derived_validation_cadence == args.validation_every_transitions}",
        f"expected_validation_count={expected_validation_count}",
        f"actual_validation_count={len(actual_validation_transitions)}",
        f"validation_transition_schedule_match={actual_validation_transitions == expected_validation_transitions}",
        f"source_validation_tasks={len(source_validation_tasks)}",
        f"source_validation_task_hash_sha256={source_task_hash}",
        f"periodic_checkpoint_count={len(snapshot_files)}",
        f"periodic_checkpoint_count_pass={len(snapshot_files) == expected_validation_count}",
        f"best_iteration={best_iteration}",
        f"best_checkpoint_exists={best_path.exists()}",
        f"final_checkpoint_exists={final_path.exists()}",
        "selection_rule=maximum mean 5-update adapted return on fixed K={4,12} source-validation tasks",
        "seed_selection=False",
    ]
    complete = (
        best_path.exists()
        and final_path.exists()
        and duration_8_count == 0
        and actual_validation_transitions == expected_validation_transitions
        and len(snapshot_files) == expected_validation_count
    )
    audit.append("status=COMPLETE" if complete else "status=CHECK")
    (out / "meta_training_audit.txt").write_text("\n".join(audit) + "\n", encoding="utf-8")
    print(f"Completed V4 FOMAML seed {args.seed}. Outputs: {out}")


if __name__ == "__main__":
    main()
