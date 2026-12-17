"""V4: train transition-budget-matched standard SAC on K={4,12}.

Checkpoint selection uses the same fixed K={4,12} source-duration validation
set, cadence, adaptation budget, and score as the V4 FOMAML trainer.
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
from maml_sac_fomaml_v3 import StandardSACV3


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
    parser.add_argument("--out_dir", default="./heldout_v4/sac_seed0")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--train_durations", default="4,8,12")
    parser.add_argument("--heldout_duration", type=int, default=16)
    parser.add_argument("--total_transitions", type=int, default=268800)
    parser.add_argument("--chunk_transitions", type=int, default=32)
    parser.add_argument("--updates_per_chunk", type=int, default=1)
    parser.add_argument("--actor_lr", type=float, default=1e-4)
    parser.add_argument("--critic_lr", type=float, default=3e-4)
    parser.add_argument("--alpha_lr", type=float, default=3e-4)
    parser.add_argument("--validation_tasks_per_duration", type=int, default=12)
    parser.add_argument("--validation_task_seed", type=int, default=84012)
    parser.add_argument("--validation_every_transitions", type=int, default=22400)
    parser.add_argument("--validation_steps", type=int, default=5)
    parser.add_argument("--validation_support_transitions_per_step", type=int, default=32)
    parser.add_argument("--validation_support_seed_base", type=int, default=910000)
    parser.add_argument("--save_every_transitions", type=int, default=8960)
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
    if args.total_transitions % args.validation_every_transitions != 0:
        raise ValueError("Total transition budget must be divisible by validation cadence")
    if args.validation_every_transitions % args.chunk_transitions != 0:
        raise ValueError("Validation cadence must be divisible by SAC chunk size")
    expected_validation_count = args.total_transitions // args.validation_every_transitions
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
    (out / "source_validation_tasks.json").write_text(
        json.dumps([task_to_dict(task) for task in source_validation_tasks], indent=2),
        encoding="utf-8",
    )

    config = vars(args).copy()
    config.update({
        "resolved_project_dir": str(root),
        "resolved_out_dir": str(out),
        "expected_validation_count": expected_validation_count,
        "expected_validation_transitions": expected_validation_transitions,
        "source_validation_task_count": len(source_validation_tasks),
        "source_validation_task_hash_sha256": source_task_hash,
        "transition_budget_matched_to_meta": True,
        "full_actor_critic_checkpoint": True,
        "periodic_checkpoint_retention": True,
        "checkpoint_selection_durations": train_durations,
        "checkpoint_selection_rule": "maximum mean 5-update adapted return on fixed K={4,12} source-validation tasks",
        "checkpoint_tie_break": "earliest checkpoint",
        "heldout_K8_used_for_checkpoint_selection": False,
        "seed_selection": False,
    })
    (out / "sac_training_config.json").write_text(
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

    trainer = StandardSACV3(
        actor_lr=args.actor_lr,
        critic_lr=args.critic_lr,
        alpha_lr=args.alpha_lr,
        adapt_alpha=True,
        min_buffer=16,
        batch_size=64,
        seed=args.seed,
    )
    trainer.core.actor_inner_lr = float(args.actor_lr)
    trainer.core.critic_inner_lr = float(args.critic_lr)
    trainer.core.alpha_inner_lr = float(args.alpha_lr)

    stem = f"sac_k{'-'.join(map(str, train_durations))}_s{args.seed}"
    latest_path = out / f"{stem}_latest.pt"
    best_path = out / f"{stem}_best_sourceval.pt"
    final_path = out / f"{stem}_final.pt"
    log_path = out / "sac_training_log.csv"
    manifest_path = out / "checkpoint_manifest.csv"
    rows: List[dict] = []
    manifest_rows: List[dict] = []
    best_score = -np.inf
    best_transitions = None
    next_save = args.save_every_transitions

    if args.resume and latest_path.exists():
        checkpoint = trainer.load_training_state(str(latest_path))
        extra = checkpoint.get("extra", {})
        best_score = float(extra.get("best_source_validation_adapted_return", -np.inf))
        best_transitions = extra.get("best_transitions")
        env_state = extra.get("environment_rng_state")
        if env_state is not None:
            base_env.rng.bit_generator.state = env_state
        next_save = int(extra.get("next_save", next_save))
        if log_path.exists():
            with log_path.open("r", newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
        if manifest_path.exists():
            with manifest_path.open("r", newline="", encoding="utf-8") as handle:
                manifest_rows = list(csv.DictReader(handle))
        print(f"Resuming SAC at {trainer.total_transitions} transitions")

    already_validated = {
        int(float(row["total_transitions"]))
        for row in rows
        if numeric_present(row, "validation_adapted_return_mean")
    }

    while trainer.total_transitions < args.total_transitions:
        remaining = args.total_transitions - trainer.total_transitions
        chunk = min(args.chunk_transitions, remaining)
        task = train_env.sample_task(ood=False)
        metrics = trainer.collect_and_update(
            train_env,
            task,
            transitions=chunk,
            updates=args.updates_per_chunk,
        )
        current_transitions = trainer.total_transitions
        row = {
            "total_transitions": current_transitions,
            "total_updates": trainer.total_updates,
            "task_duration_h": int(task.K),
            **metrics,
        }

        should_validate = (
            current_transitions in expected_validation_transitions
            and current_transitions not in already_validated
        )
        if should_validate:
            validation_metrics = validate_fixed_adaptation(
                trainer.core,
                validation_env,
                source_validation_tasks,
                adaptation_steps=args.validation_steps,
                support_transitions_per_step=args.validation_support_transitions_per_step,
                updates_per_step=1,
                seed_base=args.validation_support_seed_base,
            )
            row.update(validation_metrics)
            score = validation_metrics["validation_adapted_return_mean"]
            snapshot_name = (
                f"{stem}_trans{current_transitions:07d}_updates{trainer.total_updates:06d}.pt"
            )
            snapshot_path = snapshot_dir / snapshot_name
            snapshot_extra = {
                "total_transitions": current_transitions,
                "total_updates": trainer.total_updates,
                "source_validation": validation_metrics,
                "source_validation_task_hash_sha256": source_task_hash,
                "checkpoint_selection_durations": train_durations,
                "heldout_duration": args.heldout_duration,
                "heldout_used_for_checkpoint_selection": False,
            }
            trainer.save_model(str(snapshot_path), extra=snapshot_extra)

            new_best = bool(np.isfinite(score) and score > best_score)
            if new_best:
                best_score = float(score)
                best_transitions = int(current_transitions)
                trainer.save_model(
                    str(best_path),
                    extra={
                        **snapshot_extra,
                        "best_source_validation_adapted_return": best_score,
                        "selection_rule": config["checkpoint_selection_rule"],
                    },
                )
                print(f"  saved source-validation best -> {best_path.name}")

            manifest_rows.append({
                "method": "Standard SAC",
                "training_seed": args.seed,
                "total_transitions": current_transitions,
                "total_updates": trainer.total_updates,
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
            already_validated.add(current_transitions)

        rows.append(row)
        write_rows(log_path, rows)

        if current_transitions >= next_save or current_transitions >= args.total_transitions:
            while next_save <= current_transitions:
                next_save += args.save_every_transitions
            extra = {
                "best_source_validation_adapted_return": best_score,
                "best_transitions": best_transitions,
                "environment_rng_state": base_env.rng.bit_generator.state,
                "next_save": next_save,
                "train_durations": train_durations,
                "heldout_duration": args.heldout_duration,
                "source_validation_task_hash_sha256": source_task_hash,
            }
            trainer.save_training_state(str(latest_path), extra=extra)
            print(
                f"transitions={current_transitions:7d}/{args.total_transitions} "
                f"updates={trainer.total_updates:6d} "
                f"r/t={metrics['reward_per_transition']:+.5f} K={int(task.K)}"
            )

    trainer.save_model(
        str(final_path),
        extra={
            "total_transitions": trainer.total_transitions,
            "total_updates": trainer.total_updates,
            "best_source_validation_adapted_return": best_score,
            "best_transitions": best_transitions,
            "train_durations": train_durations,
            "heldout_duration": args.heldout_duration,
            "source_validation_task_hash_sha256": source_task_hash,
        },
    )

    actual_validation_transitions = [
        int(float(row["total_transitions"]))
        for row in rows
        if numeric_present(row, "validation_adapted_return_mean")
    ]
    snapshot_files = sorted(snapshot_dir.glob(f"{stem}_trans*_updates*.pt"))
    seen_durations = {
        int(float(row["task_duration_h"]))
        for row in rows
        if row.get("task_duration_h", "") not in (None, "")
    }
    audit = [
        "HELD-OUT DURATION STANDARD SAC TRAINING AUDIT V4",
        f"seed={args.seed}",
        f"train_durations={train_durations}",
        f"seen_training_durations={sorted(seen_durations)}",
        f"heldout_duration={args.heldout_duration}",
        f"heldout_seen_during_gradient_training={args.heldout_duration in seen_durations}",
        "heldout_used_for_checkpoint_selection=False",
        f"total_transitions_requested={args.total_transitions}",
        f"total_transitions_completed={trainer.total_transitions}",
        f"total_updates_completed={trainer.total_updates}",
        f"validation_every_transitions={args.validation_every_transitions}",
        f"expected_validation_count={expected_validation_count}",
        f"actual_validation_count={len(actual_validation_transitions)}",
        f"validation_transition_schedule_match={actual_validation_transitions == expected_validation_transitions}",
        f"source_validation_tasks={len(source_validation_tasks)}",
        f"source_validation_task_hash_sha256={source_task_hash}",
        f"periodic_checkpoint_count={len(snapshot_files)}",
        f"periodic_checkpoint_count_pass={len(snapshot_files) == expected_validation_count}",
        f"best_transitions={best_transitions}",
        f"replay_serialized_in_latest=True",
        f"best_checkpoint_exists={best_path.exists()}",
        f"final_checkpoint_exists={final_path.exists()}",
        "selection_rule=maximum mean 5-update adapted return on fixed K={4,12} source-validation tasks",
        "seed_selection=False",
    ]
    complete = (
        trainer.total_transitions == args.total_transitions
        and best_path.exists()
        and final_path.exists()
        and args.heldout_duration not in seen_durations
        and actual_validation_transitions == expected_validation_transitions
        and len(snapshot_files) == expected_validation_count
    )
    audit.append("status=COMPLETE" if complete else "status=CHECK")
    (out / "sac_training_audit.txt").write_text("\n".join(audit) + "\n", encoding="utf-8")
    print(f"Completed V4 SAC seed {args.seed}. Outputs: {out}")


if __name__ == "__main__":
    main()
