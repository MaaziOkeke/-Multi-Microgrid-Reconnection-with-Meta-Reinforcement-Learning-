"""
maml_sac_fomaml_v3.py
======================
Corrected fixed-budget first-order MAML-SAC implementation for the held-out
islanding-duration experiment.

The module preserves the manuscript actor/critic architecture (13 observation
features, 4 actions, 3 critic-only privileged features) while enforcing the
protocol needed for a defensible fast-adaptation study:

* exact and duration-independent support-transition budget per inner step;
* exact query-transition budget for each task in the outer update;
* strict support/query replay separation;
* post-adaptation query gradients transferred to the shared initialization;
* task-local entropy temperature;
* critic-target synchronization on legacy and new checkpoint loads;
* full optimizer/RNG state in resumable training checkpoints.
"""
from __future__ import annotations

import copy
import os
import random
from collections import deque
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

OBS_DIM = 13
ACT_DIM = 4
PRIV_DIM = 3
HIDDEN = 256
GAMMA = 0.99
TAU = 0.005
META_LR = 1e-3
DEFAULT_ACTOR_INNER_LR = 1e-4
DEFAULT_CRITIC_INNER_LR = 3e-4
BATCH_SIZE = 64
BUFFER_CAP = 20_000
TARGET_ENTROPY = -float(ACT_DIM)
LOG_STD_MIN, LOG_STD_MAX = -20.0, 2.0
DEVICE = torch.device("cpu")


class Actor(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(OBS_DIM, HIDDEN), nn.ReLU(),
            nn.Linear(HIDDEN, HIDDEN), nn.ReLU(),
        )
        self.mu = nn.Linear(HIDDEN, ACT_DIM)
        self.log_std = nn.Linear(HIDDEN, ACT_DIM)

    def forward(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.net(obs)
        return self.mu(h), torch.clamp(self.log_std(h), LOG_STD_MIN, LOG_STD_MAX)

    def sample(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        mu, log_std = self.forward(obs)
        normal = torch.distributions.Normal(mu, log_std.exp())
        pre_tanh = normal.rsample()
        action = torch.tanh(pre_tanh)
        log_prob = normal.log_prob(pre_tanh) - torch.log(1.0 - action.pow(2) + 1e-6)
        return action, log_prob.sum(-1, keepdim=True)

    @torch.no_grad()
    def act(self, obs_np: np.ndarray, deterministic: bool = False) -> np.ndarray:
        obs = torch.as_tensor(obs_np, dtype=torch.float32, device=DEVICE).unsqueeze(0)
        if deterministic:
            mu, _ = self.forward(obs)
            return torch.tanh(mu).squeeze(0).cpu().numpy()
        action, _ = self.sample(obs)
        return action.squeeze(0).cpu().numpy()


class Critic(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        in_dim = OBS_DIM + ACT_DIM + PRIV_DIM

        def make_q() -> nn.Sequential:
            return nn.Sequential(
                nn.Linear(in_dim, HIDDEN), nn.ReLU(),
                nn.Linear(HIDDEN, HIDDEN), nn.ReLU(),
                nn.Linear(HIDDEN, 1),
            )

        self.q1 = make_q()
        self.q2 = make_q()

    def forward(
        self, obs: torch.Tensor, action: torch.Tensor, priv: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        x = torch.cat([obs, action, priv], dim=-1)
        return self.q1(x), self.q2(x)


class ReplayBuffer:
    def __init__(self, cap: int = BUFFER_CAP, seed: Optional[int] = None) -> None:
        self.buf = deque(maxlen=int(cap))
        self.rng = np.random.default_rng(seed)

    def push(self, obs, action, reward, obs2, done, priv, priv2) -> None:
        self.buf.append((obs, action, reward, obs2, done, priv, priv2))

    def sample(self, n: int):
        if not self.buf:
            raise RuntimeError("Cannot sample an empty replay buffer")
        n = min(int(n), len(self.buf))
        idx = self.rng.integers(0, len(self.buf), size=n)
        items = [self.buf[int(i)] for i in idx]
        obs, action, reward, obs2, done, priv, priv2 = zip(*items)

        def tensor(values):
            return torch.as_tensor(np.asarray(values), dtype=torch.float32, device=DEVICE)

        return (
            tensor(obs), tensor(action), tensor(reward).unsqueeze(-1), tensor(obs2),
            tensor(done).unsqueeze(-1), tensor(priv), tensor(priv2),
        )

    def state_dict(self) -> Dict:
        return {
            "capacity": int(self.buf.maxlen or BUFFER_CAP),
            "items": list(self.buf),
            "rng_state": self.rng.bit_generator.state,
        }

    def load_state_dict(self, state: Dict) -> None:
        capacity = int(state.get("capacity", BUFFER_CAP))
        self.buf = deque(state.get("items", []), maxlen=capacity)
        rng_state = state.get("rng_state")
        if rng_state is not None:
            self.rng.bit_generator.state = rng_state

    def __len__(self) -> int:
        return len(self.buf)


@dataclass
class AdaptedState:
    actor: Actor
    critic: Critic
    critic_target: Critic
    log_alpha: torch.Tensor
    support_buffer: ReplayBuffer
    support_reward_sum: float = 0.0
    support_transitions: int = 0
    optimizer_updates: int = 0

    @property
    def alpha(self) -> torch.Tensor:
        return self.log_alpha.exp()


@dataclass
class TransitionCollection:
    transitions: int
    reward_sum: float
    completed_episodes: int


class MAMLSACFOMAMLV3:
    def __init__(
        self,
        meta_batch: int = 4,
        inner_steps: int = 5,
        actor_inner_lr: float = DEFAULT_ACTOR_INNER_LR,
        critic_inner_lr: float = DEFAULT_CRITIC_INNER_LR,
        alpha_inner_lr: float = DEFAULT_CRITIC_INNER_LR,
        meta_lr: float = META_LR,
        adapt_mode: str = "actor_critic",
        adapt_alpha: bool = False,
        use_privileged: bool = True,
        min_buffer: int = 16,
        batch_size: int = BATCH_SIZE,
        seed: int = 0,
    ) -> None:
        if adapt_mode not in {"actor_only", "actor_critic"}:
            raise ValueError("adapt_mode must be actor_only or actor_critic")
        self.meta_batch = int(meta_batch)
        self.inner_steps = int(inner_steps)
        self.actor_inner_lr = float(actor_inner_lr)
        self.critic_inner_lr = float(critic_inner_lr)
        self.alpha_inner_lr = float(alpha_inner_lr)
        self.adapt_mode = adapt_mode
        self.adapt_alpha = bool(adapt_alpha)
        self.use_privileged = bool(use_privileged)
        self.min_buffer = int(min_buffer)
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self._buffer_counter = 0

        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        random.seed(self.seed)

        self.actor = Actor().to(DEVICE)
        self.critic = Critic().to(DEVICE)
        self.critic_target = copy.deepcopy(self.critic).to(DEVICE)
        self._freeze_target(self.critic_target)
        self.log_alpha = torch.tensor(
            np.log(0.2), dtype=torch.float32, device=DEVICE, requires_grad=True
        )

        self.meta_actor_opt = torch.optim.Adam(self.actor.parameters(), lr=float(meta_lr))
        self.meta_critic_opt = torch.optim.Adam(self.critic.parameters(), lr=float(meta_lr))
        self.meta_alpha_opt = torch.optim.Adam([self.log_alpha], lr=float(meta_lr))

    @staticmethod
    def _freeze_target(target: Critic) -> None:
        for parameter in target.parameters():
            parameter.requires_grad_(False)

    @staticmethod
    def _soft_update(source: Critic, target: Critic) -> None:
        with torch.no_grad():
            for parameter, target_parameter in zip(source.parameters(), target.parameters()):
                target_parameter.mul_(1.0 - TAU).add_(TAU * parameter)

    @property
    def alpha(self) -> torch.Tensor:
        return self.log_alpha.exp()

    def _new_buffer(self, explicit_seed: Optional[int] = None) -> ReplayBuffer:
        if explicit_seed is None:
            self._buffer_counter += 1
            explicit_seed = self.seed + 10_000 * self._buffer_counter
        return ReplayBuffer(seed=int(explicit_seed))

    def _clone_state(self, buffer_seed: Optional[int] = None) -> AdaptedState:
        actor = copy.deepcopy(self.actor)
        critic = copy.deepcopy(self.critic)
        critic_target = copy.deepcopy(self.critic_target)
        self._freeze_target(critic_target)
        log_alpha = self.log_alpha.detach().clone().requires_grad_(True)
        return AdaptedState(
            actor=actor,
            critic=critic,
            critic_target=critic_target,
            log_alpha=log_alpha,
            support_buffer=self._new_buffer(buffer_seed),
        )

    def _sample_batch(self, buffer: ReplayBuffer):
        obs, action, reward, obs2, done, priv, priv2 = buffer.sample(self.batch_size)
        if not self.use_privileged:
            priv = torch.zeros_like(priv)
            priv2 = torch.zeros_like(priv2)
        return obs, action, reward, obs2, done, priv, priv2

    def _critic_loss(
        self,
        actor: Actor,
        critic: Critic,
        critic_target: Critic,
        log_alpha: torch.Tensor,
        buffer: ReplayBuffer,
    ) -> torch.Tensor:
        obs, action, reward, obs2, done, priv, priv2 = self._sample_batch(buffer)
        with torch.no_grad():
            action2, log_prob2 = actor.sample(obs2)
            q1_target, q2_target = critic_target(obs2, action2, priv2)
            target = reward + GAMMA * (1.0 - done) * (
                torch.min(q1_target, q2_target) - log_alpha.exp() * log_prob2
            )
        q1, q2 = critic(obs, action, priv)
        return F.mse_loss(q1, target) + F.mse_loss(q2, target)

    def _actor_and_alpha_losses(
        self,
        actor: Actor,
        critic: Critic,
        log_alpha: torch.Tensor,
        buffer: ReplayBuffer,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        obs, _, _, _, _, priv, _ = self._sample_batch(buffer)
        action, log_prob = actor.sample(obs)
        q1, q2 = critic(obs, action, priv)
        actor_loss = (log_alpha.exp().detach() * log_prob - torch.min(q1, q2)).mean()
        alpha_loss = -(log_alpha * (log_prob + TARGET_ENTROPY).detach()).mean()
        return actor_loss, alpha_loss

    def collect_fixed_transitions(
        self,
        env,
        actor: Actor,
        task,
        buffer: ReplayBuffer,
        n_transitions: int,
        deterministic: bool = False,
    ) -> TransitionCollection:
        """Collect exactly n_transitions, resetting the same task when needed."""
        requested = int(n_transitions)
        if requested <= 0:
            return TransitionCollection(0, 0.0, 0)
        collected = 0
        reward_sum = 0.0
        completed_episodes = 0
        while collected < requested:
            obs = env.reset(task)
            priv = env._privileged()
            done = False
            while not done and collected < requested:
                action = actor.act(obs, deterministic=deterministic)
                obs2, reward, done, info = env.step(action)
                priv2 = info["privileged"]
                buffer.push(obs, action, reward, obs2, float(done), priv, priv2)
                obs, priv = obs2, priv2
                collected += 1
                reward_sum += float(reward)
            if done:
                completed_episodes += 1
        return TransitionCollection(collected, reward_sum, completed_episodes)

    def deterministic_episode(self, env, actor: Actor, task) -> Dict[str, float]:
        obs = env.reset(task)
        done = False
        result = {
            "return": 0.0,
            "volt": 0.0,
            "ramp": 0.0,
            "cost": 0.0,
            "freq": 0.0,
            "plan": 0.0,
            "ens_mwh": 0.0,
            "converged_steps": 0.0,
            "steps": 0.0,
        }
        while not done:
            action = actor.act(obs, deterministic=True)
            obs, reward, done, info = env.step(action)
            terms = info.get("terms", {})
            result["return"] += float(reward)
            for key in ("volt", "ramp", "cost", "freq", "plan"):
                result[key] += float(terms.get(key, 0.0))
            result["ens_mwh"] += float(info.get("shed_mw", 0.0)) * float(env.dt_h)
            result["converged_steps"] += float(bool(info.get("converged", True)))
            result["steps"] += 1.0
        result["conv_frac"] = result["converged_steps"] / max(result["steps"], 1.0)
        return result

    def _inner_update(
        self,
        state: AdaptedState,
        actor_opt: torch.optim.Optimizer,
        critic_opt: torch.optim.Optimizer,
        alpha_opt: Optional[torch.optim.Optimizer],
    ) -> bool:
        if len(state.support_buffer) < self.min_buffer:
            return False
        if self.adapt_mode == "actor_critic":
            critic_loss = self._critic_loss(
                state.actor, state.critic, state.critic_target,
                state.log_alpha, state.support_buffer,
            )
            critic_opt.zero_grad(set_to_none=True)
            critic_loss.backward()
            critic_opt.step()
            self._soft_update(state.critic, state.critic_target)

        actor_loss, alpha_loss = self._actor_and_alpha_losses(
            state.actor, state.critic, state.log_alpha, state.support_buffer
        )
        actor_opt.zero_grad(set_to_none=True)
        actor_loss.backward()
        actor_opt.step()

        if self.adapt_alpha and alpha_opt is not None:
            alpha_opt.zero_grad(set_to_none=True)
            alpha_loss.backward()
            alpha_opt.step()
        state.optimizer_updates += 1
        return True

    def adapt_fixed(
        self,
        env,
        task,
        inner_steps: Optional[int] = None,
        support_transitions_per_step: int = 32,
        updates_per_step: int = 1,
        support_seed: Optional[int] = None,
    ) -> AdaptedState:
        steps = self.inner_steps if inner_steps is None else int(inner_steps)
        if support_seed is not None:
            torch.manual_seed(int(support_seed))
            np.random.seed(int(support_seed))
            random.seed(int(support_seed))
        state = self._clone_state(
            None if support_seed is None else int(support_seed) + 17
        )
        actor_opt = torch.optim.Adam(state.actor.parameters(), lr=self.actor_inner_lr)
        critic_opt = torch.optim.Adam(state.critic.parameters(), lr=self.critic_inner_lr)
        alpha_opt = (
            torch.optim.Adam([state.log_alpha], lr=self.alpha_inner_lr)
            if self.adapt_alpha else None
        )
        for _ in range(steps):
            collected = self.collect_fixed_transitions(
                env, state.actor, task, state.support_buffer,
                n_transitions=int(support_transitions_per_step),
                deterministic=False,
            )
            state.support_transitions += collected.transitions
            state.support_reward_sum += collected.reward_sum
            for _ in range(int(updates_per_step)):
                self._inner_update(state, actor_opt, critic_opt, alpha_opt)
        return state

    @staticmethod
    def _accumulate_first_order_grads(
        meta_params: Iterable[torch.nn.Parameter],
        grads: Sequence[Optional[torch.Tensor]],
        scale: float,
    ) -> None:
        for meta_parameter, grad in zip(meta_params, grads):
            if grad is None:
                continue
            detached = grad.detach() * float(scale)
            if meta_parameter.grad is None:
                meta_parameter.grad = detached.clone()
            else:
                meta_parameter.grad.add_(detached)

    def meta_update_fixed(
        self,
        env,
        support_transitions_per_step: int = 32,
        support_updates_per_step: int = 1,
        query_transitions: int = 64,
        iteration: int = 0,
    ) -> Dict[str, float]:
        """One corrected FOMAML update with equal data budgets for every K."""
        self.meta_actor_opt.zero_grad(set_to_none=True)
        self.meta_critic_opt.zero_grad(set_to_none=True)
        self.meta_alpha_opt.zero_grad(set_to_none=True)

        support_rewards: List[float] = []
        query_rewards: List[float] = []
        support_counts: List[int] = []
        query_counts: List[int] = []
        applied_updates: List[int] = []
        task_durations: List[int] = []
        scale = 1.0 / float(self.meta_batch)
        tasks_used = 0

        for task_index in range(self.meta_batch):
            task = env.sample_task(ood=False)
            task_durations.append(int(task.K))
            support_seed = self.seed * 10_000_000 + int(iteration) * 10_000 + task_index * 101 + 7
            state = self.adapt_fixed(
                env,
                task,
                inner_steps=self.inner_steps,
                support_transitions_per_step=support_transitions_per_step,
                updates_per_step=support_updates_per_step,
                support_seed=support_seed,
            )
            support_rewards.append(state.support_reward_sum)
            support_counts.append(state.support_transitions)
            applied_updates.append(state.optimizer_updates)

            query_buffer = self._new_buffer(support_seed + 53)
            query_collection = self.collect_fixed_transitions(
                env,
                state.actor,
                task,
                query_buffer,
                n_transitions=int(query_transitions),
                deterministic=False,
            )
            query_rewards.append(query_collection.reward_sum)
            query_counts.append(query_collection.transitions)
            if len(query_buffer) < self.min_buffer:
                continue

            critic_loss = self._critic_loss(
                state.actor, state.critic, state.critic_target,
                state.log_alpha, query_buffer,
            )
            actor_loss, alpha_loss = self._actor_and_alpha_losses(
                state.actor, state.critic, state.log_alpha, query_buffer
            )
            critic_grads = torch.autograd.grad(
                critic_loss,
                tuple(state.critic.parameters()),
                retain_graph=True,
                allow_unused=True,
            )
            actor_grads = torch.autograd.grad(
                actor_loss,
                tuple(state.actor.parameters()),
                retain_graph=self.adapt_alpha,
                allow_unused=True,
            )
            self._accumulate_first_order_grads(self.critic.parameters(), critic_grads, scale)
            self._accumulate_first_order_grads(self.actor.parameters(), actor_grads, scale)

            if self.adapt_alpha:
                alpha_grad = torch.autograd.grad(
                    alpha_loss, state.log_alpha, allow_unused=True
                )[0]
                if alpha_grad is not None:
                    detached = alpha_grad.detach() * scale
                    if self.log_alpha.grad is None:
                        self.log_alpha.grad = detached.clone()
                    else:
                        self.log_alpha.grad.add_(detached)
            tasks_used += 1

        if tasks_used == 0:
            raise RuntimeError("No meta-task produced enough query data for an outer update")
        self.meta_actor_opt.step()
        self.meta_critic_opt.step()
        if self.adapt_alpha and self.log_alpha.grad is not None:
            self.meta_alpha_opt.step()
        self._soft_update(self.critic, self.critic_target)

        return {
            "support_reward_per_transition": float(np.sum(support_rewards) / max(np.sum(support_counts), 1)),
            "query_reward_per_transition": float(np.sum(query_rewards) / max(np.sum(query_counts), 1)),
            "support_transitions_mean": float(np.mean(support_counts)),
            "query_transitions_mean": float(np.mean(query_counts)),
            "inner_updates_mean": float(np.mean(applied_updates)),
            "tasks_used": float(tasks_used),
            "duration_4_count": float(sum(k == 4 for k in task_durations)),
            "duration_8_count": float(sum(k == 8 for k in task_durations)),
            "duration_12_count": float(sum(k == 12 for k in task_durations)),
        }

    def model_payload(self, extra: Optional[Dict] = None) -> Dict:
        payload = {
            "format_version": 3,
            "algorithm": "FOMAML-SAC-fixed-budget",
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "critic_target": self.critic_target.state_dict(),
            "log_alpha": self.log_alpha.detach().cpu(),
            "config": {
                "meta_batch": self.meta_batch,
                "inner_steps": self.inner_steps,
                "actor_inner_lr": self.actor_inner_lr,
                "critic_inner_lr": self.critic_inner_lr,
                "alpha_inner_lr": self.alpha_inner_lr,
                "adapt_mode": self.adapt_mode,
                "adapt_alpha": self.adapt_alpha,
                "use_privileged": self.use_privileged,
                "min_buffer": self.min_buffer,
                "batch_size": self.batch_size,
                "seed": self.seed,
            },
        }
        if extra is not None:
            payload["extra"] = extra
        return payload

    def save_model(self, path: str, extra: Optional[Dict] = None) -> None:
        directory = os.path.dirname(path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        torch.save(self.model_payload(extra), path)

    def save_training_state(
        self,
        path: str,
        iteration: int,
        extra: Optional[Dict] = None,
    ) -> None:
        payload = self.model_payload(extra)
        payload.update({
            "training_iteration": int(iteration),
            "meta_actor_opt": self.meta_actor_opt.state_dict(),
            "meta_critic_opt": self.meta_critic_opt.state_dict(),
            "meta_alpha_opt": self.meta_alpha_opt.state_dict(),
            "torch_rng_state": torch.get_rng_state(),
            "numpy_rng_state": np.random.get_state(),
            "python_rng_state": random.getstate(),
            "buffer_counter": int(self._buffer_counter),
        })
        directory = os.path.dirname(path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        torch.save(payload, path)

    def load_model(self, path: str, strict: bool = True) -> Dict:
        checkpoint = torch.load(path, map_location=DEVICE, weights_only=False)
        self.actor.load_state_dict(checkpoint["actor"], strict=strict)
        self.critic.load_state_dict(checkpoint["critic"], strict=strict)
        if "critic_target" in checkpoint:
            self.critic_target.load_state_dict(checkpoint["critic_target"], strict=strict)
        else:
            self.critic_target.load_state_dict(self.critic.state_dict(), strict=True)
        self._freeze_target(self.critic_target)
        with torch.no_grad():
            self.log_alpha.copy_(
                torch.as_tensor(checkpoint.get("log_alpha", np.log(0.2)), dtype=torch.float32)
            )
        return checkpoint

    def load_training_state(self, path: str, strict: bool = True) -> Tuple[Dict, int]:
        checkpoint = self.load_model(path, strict=strict)
        if "meta_actor_opt" in checkpoint:
            self.meta_actor_opt.load_state_dict(checkpoint["meta_actor_opt"])
        if "meta_critic_opt" in checkpoint:
            self.meta_critic_opt.load_state_dict(checkpoint["meta_critic_opt"])
        if "meta_alpha_opt" in checkpoint:
            self.meta_alpha_opt.load_state_dict(checkpoint["meta_alpha_opt"])
        if "torch_rng_state" in checkpoint:
            torch.set_rng_state(checkpoint["torch_rng_state"])
        if "numpy_rng_state" in checkpoint:
            np.random.set_state(checkpoint["numpy_rng_state"])
        if "python_rng_state" in checkpoint:
            random.setstate(checkpoint["python_rng_state"])
        self._buffer_counter = int(checkpoint.get("buffer_counter", self._buffer_counter))
        return checkpoint, int(checkpoint.get("training_iteration", 0))


class StandardSACV3:
    """Standard SAC with the same networks and full resumable checkpoint state."""

    def __init__(
        self,
        actor_lr: float = DEFAULT_ACTOR_INNER_LR,
        critic_lr: float = DEFAULT_CRITIC_INNER_LR,
        alpha_lr: float = DEFAULT_CRITIC_INNER_LR,
        adapt_alpha: bool = False,
        use_privileged: bool = True,
        min_buffer: int = 16,
        batch_size: int = BATCH_SIZE,
        buffer_capacity: int = BUFFER_CAP,
        seed: int = 0,
    ) -> None:
        self.seed = int(seed)
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        random.seed(self.seed)
        self.core = MAMLSACFOMAMLV3(
            meta_batch=1,
            inner_steps=1,
            actor_inner_lr=actor_lr,
            critic_inner_lr=critic_lr,
            alpha_inner_lr=alpha_lr,
            adapt_mode="actor_critic",
            adapt_alpha=adapt_alpha,
            use_privileged=use_privileged,
            min_buffer=min_buffer,
            batch_size=batch_size,
            seed=seed,
        )
        self.actor = self.core.actor
        self.critic = self.core.critic
        self.critic_target = self.core.critic_target
        self.log_alpha = self.core.log_alpha
        self.adapt_alpha = bool(adapt_alpha)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=float(actor_lr))
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=float(critic_lr))
        self.alpha_opt = (
            torch.optim.Adam([self.log_alpha], lr=float(alpha_lr)) if adapt_alpha else None
        )
        self.buffer = ReplayBuffer(cap=int(buffer_capacity), seed=self.seed + 313)
        self.total_transitions = 0
        self.total_updates = 0

    def collect_and_update(
        self,
        env,
        task,
        transitions: int,
        updates: int,
    ) -> Dict[str, float]:
        collection = self.core.collect_fixed_transitions(
            env, self.actor, task, self.buffer, int(transitions), deterministic=False
        )
        self.total_transitions += collection.transitions
        applied = 0
        state = AdaptedState(
            actor=self.actor,
            critic=self.critic,
            critic_target=self.critic_target,
            log_alpha=self.log_alpha,
            support_buffer=self.buffer,
        )
        for _ in range(int(updates)):
            if self.core._inner_update(
                state, self.actor_opt, self.critic_opt, self.alpha_opt
            ):
                applied += 1
        self.total_updates += applied
        return {
            "reward_per_transition": collection.reward_sum / max(collection.transitions, 1),
            "transitions": float(collection.transitions),
            "updates": float(applied),
            "buffer_size": float(len(self.buffer)),
        }

    def save_model(self, path: str, extra: Optional[Dict] = None) -> None:
        payload = self.core.model_payload(extra)
        payload["algorithm"] = "Standard-SAC-fixed-budget"
        directory = os.path.dirname(path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        torch.save(payload, path)

    def save_training_state(self, path: str, extra: Optional[Dict] = None) -> None:
        payload = self.core.model_payload(extra)
        payload.update({
            "algorithm": "Standard-SAC-fixed-budget",
            "actor_opt": self.actor_opt.state_dict(),
            "critic_opt": self.critic_opt.state_dict(),
            "alpha_opt": self.alpha_opt.state_dict() if self.alpha_opt is not None else None,
            "total_transitions": int(self.total_transitions),
            "total_updates": int(self.total_updates),
            "torch_rng_state": torch.get_rng_state(),
            "numpy_rng_state": np.random.get_state(),
            "python_rng_state": random.getstate(),
            "replay": self.buffer.state_dict(),
            "replay_serialized": True,
        })
        directory = os.path.dirname(path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        torch.save(payload, path)

    def load_training_state(self, path: str, strict: bool = True) -> Dict:
        checkpoint = self.core.load_model(path, strict=strict)
        if "actor_opt" in checkpoint:
            self.actor_opt.load_state_dict(checkpoint["actor_opt"])
        if "critic_opt" in checkpoint:
            self.critic_opt.load_state_dict(checkpoint["critic_opt"])
        if self.alpha_opt is not None and checkpoint.get("alpha_opt") is not None:
            self.alpha_opt.load_state_dict(checkpoint["alpha_opt"])
        self.total_transitions = int(checkpoint.get("total_transitions", 0))
        self.total_updates = int(checkpoint.get("total_updates", 0))
        if "replay" in checkpoint:
            self.buffer.load_state_dict(checkpoint["replay"])
        if "torch_rng_state" in checkpoint:
            torch.set_rng_state(checkpoint["torch_rng_state"])
        if "numpy_rng_state" in checkpoint:
            np.random.set_state(checkpoint["numpy_rng_state"])
        if "python_rng_state" in checkpoint:
            random.setstate(checkpoint["python_rng_state"])
        return checkpoint
