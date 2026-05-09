"""Hybrid MCTS + Double DQN trainer for PvZ-RL.

Combines Monte Carlo Tree Search planning with Double DQN learning:

Training Loop (AlphaZero-inspired):
    1. Self-play: Use MCTS (guided by policy-value network) to generate episodes.
       At each step, MCTS produces an improved policy π_MCTS from visit counts.
    2. Store transitions in replay buffer with MCTS-enhanced targets.
    3. Train DDQN online network:
       - Q-learning loss using MCTS value as auxiliary target
       - Policy distillation loss: cross-entropy with MCTS policy
    4. Periodically sync target network (Double DQN).
    5. Evaluate and checkpoint.

The MCTS acts as a "policy improvement operator": it uses the current
network to look ahead and produce better action selections, which then
serve as training signal to improve the network itself.

References:
    Silver et al. (2017) - AlphaGo Zero
    Silver et al. (2018) - AlphaZero
    van Hasselt et al. (2016) - Double DQN
"""

from __future__ import annotations

import os
import time
import json
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from pvz_rl.sim.env import PvZSimEnv
from pvz_rl.sim.constants import NUM_PLANT_TYPES, ROWS, COLS
from pvz_rl.agents.wrappers import FlattenDictObs
from pvz_rl.rewards.reward_shaping import RewardShaperWrapper, RewardConfig, RewardScheme

from .networks import PvZDualNet, DuelingDDQN, FactoredDDQN
from .mcts import MCTS
from .simulator_wrapper import SimulatorWrapper
from .replay_buffer import ReplayBuffer, PrioritizedReplayBuffer, Transition


class HybridMCTSDDQNTrainer:
    """Hybrid MCTS + DDQN training pipeline.

    Args:
        difficulty: Game difficulty (1-10).
        reward_scheme: Reward shaping variant to use.
        reward_kwargs: Extra reward config overrides.
        hidden_dim: Hidden dim for networks.
        num_res_blocks: Residual blocks for policy-value net.
        q_arch: Q-network architecture ("factored" or "dueling").
        num_simulations: MCTS simulations per move.
        c_puct: MCTS exploration constant.
        temperature: MCTS temperature for action selection.
        temperature_decay: Decay temperature over training.
        lr: Learning rate for optimizer.
        gamma: Discount factor.
        batch_size: Training batch size.
        buffer_size: Replay buffer capacity.
        target_update_freq: Steps between target network syncs.
        epsilon_start: Initial exploration rate.
        epsilon_end: Final exploration rate.
        epsilon_decay_steps: Steps to decay epsilon.
        mcts_policy_weight: Weight for MCTS policy distillation loss.
        eval_freq: Evaluate every N episodes.
        eval_episodes: Number of eval episodes.
        checkpoint_dir: Where to save checkpoints.
        log_dir: TensorBoard log directory.
        seed: Random seed.
        device: 'cpu' or 'cuda'.
    """

    def __init__(
        self,
        difficulty: int = 1,
        reward_scheme: str = "wave_bonus",
        reward_kwargs: Optional[dict] = None,
        hidden_dim: int = 256,
        num_res_blocks: int = 4,
        q_arch: str = "factored",
        num_simulations: int = 15,
        c_puct: float = 50.0,
        temperature: float = 1.0,
        temperature_decay: float = 0.995,
        lr: float = 1e-4,
        gamma: float = 0.99,
        batch_size: int = 256,
        buffer_size: int = 100_000,
        target_update_freq: int = 1000,
        epsilon_start: float = 0.9,
        epsilon_end: float = 0.05,
        epsilon_decay_steps: int = 200_000,
        mcts_policy_weight: float = 1.0,
        eval_freq: int = 50,
        eval_episodes: int = 10,
        checkpoint_dir: str = "checkpoints/mcts_ddqn",
        log_dir: str = "runs/mcts_ddqn",
        seed: int = 42,
        device: str = "cpu",
    ):
        self.difficulty = difficulty
        self.reward_scheme = reward_scheme
        self.reward_kwargs = reward_kwargs or {}
        self.hidden_dim = hidden_dim
        self.q_arch = q_arch.lower()
        self.num_simulations = num_simulations
        self.c_puct = c_puct
        self.temperature = temperature
        self.temperature_decay = temperature_decay
        self.lr = lr
        self.gamma = gamma
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq
        self.epsilon_start = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay_steps = epsilon_decay_steps
        self.mcts_policy_weight = mcts_policy_weight
        self.eval_freq = eval_freq
        self.eval_episodes = eval_episodes
        self.checkpoint_dir = checkpoint_dir
        self.log_dir = log_dir
        self.seed = seed
        self.device = device

        # Persistent environment
        self.env, self.base_env = self._make_env()

        # Dimensions
        self.obs_dim = int(self.env.observation_space.shape[0])
        self.action_dim = int(self.env.action_space.n)

        # Networks
        self.policy_value_net = PvZDualNet(
            obs_dim=self.obs_dim,
            action_dim=self.action_dim,
            hidden_dim=hidden_dim,
            num_res_blocks=num_res_blocks,
        )

        if self.q_arch == "factored":
            self.online_q_net = FactoredDDQN(
                obs_dim=self.obs_dim,
                n_plants=NUM_PLANT_TYPES,
                n_cells=ROWS * COLS,
                hidden_dim=hidden_dim,
            )
            self.target_q_net = FactoredDDQN(
                obs_dim=self.obs_dim,
                n_plants=NUM_PLANT_TYPES,
                n_cells=ROWS * COLS,
                hidden_dim=hidden_dim,
            )
        else:
            self.online_q_net = DuelingDDQN(
                obs_dim=self.obs_dim,
                action_dim=self.action_dim,
                hidden_dim=hidden_dim,
            )
            self.target_q_net = DuelingDDQN(
                obs_dim=self.obs_dim,
                action_dim=self.action_dim,
                hidden_dim=hidden_dim,
            )

        self.target_q_net.load_state_dict(self.online_q_net.state_dict())

        # Optimizers
        self.pv_optimizer = optim.Adam(self.policy_value_net.parameters(), lr=lr)
        self.q_optimizer = optim.Adam(self.online_q_net.parameters(), lr=lr)

        # Replay buffer
        self.replay_buffer = PrioritizedReplayBuffer(capacity=buffer_size, seed=seed)

        self.mcts = MCTS(
            network=self.policy_value_net,
            num_simulations=num_simulations,
            c_puct=c_puct,
            temperature=temperature,
        )

        # Logging
        self.total_steps = 0
        self.total_episodes = 0
        self.training_log: list[dict] = []
        self.eval_log: list[dict] = []

        # Create dirs
        os.makedirs(checkpoint_dir, exist_ok=True)
        os.makedirs(log_dir, exist_ok=True)

        # Set seeds
        np.random.seed(seed)
        torch.manual_seed(seed)

    def _make_env(self, render_mode=None) -> tuple:
        """Create environment with reward shaping."""
        base_env = PvZSimEnv(
            difficulty=self.difficulty,
            render_mode=render_mode,
            reward_shaping=False,
        )
        config = RewardConfig(
            scheme=RewardScheme(self.reward_scheme),
            **self.reward_kwargs,
        )
        env = RewardShaperWrapper(base_env, config)
        flat_env = FlattenDictObs(env)
        return flat_env, base_env

    def _get_epsilon(self) -> float:
        """Compute current epsilon for exploration."""
        progress = min(1.0, self.total_steps / max(self.epsilon_decay_steps, 1))
        return self.epsilon_start + (self.epsilon_end - self.epsilon_start) * progress

    def train(self, num_episodes: int = 5000, max_steps_per_episode: int = 3000):
        """Main training loop."""
        print("=" * 70)
        print("  HYBRID MCTS + DDQN TRAINING")
        print("=" * 70)
        print(f"  Episodes:       {num_episodes}")
        print(f"  MCTS sims:      {self.num_simulations}")
        print(f"  Reward scheme:  {self.reward_scheme}")
        print(f"  Difficulty:     {self.difficulty}")
        print(f"  Q-arch:         {self.q_arch}")
        print(f"  obs_dim:        {self.obs_dim}")
        print(f"  action_dim:     {self.action_dim}")
        print(f"  Device:         {self.device}")
        print("=" * 70)
        print()

        best_avg_kills = 0.0

        for episode in range(num_episodes):
            ep_start = time.time()

            episode_data = self._self_play_episode(max_steps_per_episode)

            train_metrics = {}
            if self.replay_buffer.is_ready:
                # More updates per episode proportional to episode length
                n_updates = max(2, episode_data["length"] // 50)
                for _ in range(n_updates):
                    train_metrics = self._train_step()

            if self.total_steps % self.target_update_freq == 0:
                self.target_q_net.load_state_dict(self.online_q_net.state_dict())

            self.mcts.temperature = max(0.1, self.mcts.temperature * self.temperature_decay)

            ep_time = time.time() - ep_start
            self.total_episodes += 1

            # Compute MCTS buffer coverage for diagnostics
            mcts_ratio = sum(
                1 for t in self.replay_buffer.buffer
                if t.mcts_policy is not None
            ) / max(len(self.replay_buffer.buffer), 1)

            log_entry = {
                "episode":        self.total_episodes,
                "total_steps":    self.total_steps,
                "reward":         episode_data["total_reward"],
                "length":         episode_data["length"],
                "victory":        episode_data["victory"],
                "zombies_killed": episode_data["zombies_killed"],
                "epsilon":        self._get_epsilon(),
                "temperature":    self.mcts.temperature,
                "mcts_ratio":     round(mcts_ratio, 3),
                "time":           ep_time,
                **train_metrics,
            }
            self.training_log.append(log_entry)

            recent    = self.training_log[-10:]
            avg_r     = np.mean([e["reward"] for e in recent])
            win_rate  = np.mean([e["victory"] for e in recent])
            avg_kills = np.mean([e["zombies_killed"] for e in recent])
            avg_mcts  = np.mean([e.get("mcts_ratio", 0) for e in recent])

            print(
                f"Ep {self.total_episodes:>5d} | "
                f"Steps {self.total_steps:>8d} | "
                f"R {avg_r:>8.1f} | "
                f"WR {win_rate:>5.1%} | "
                f"K {avg_kills:>5.1f} | "
                f"eps {self._get_epsilon():.3f} | "
                f"MCTS {avg_mcts:.2f} | "
                f"ploss {train_metrics.get('policy_loss', 0):.3f} | "
                f"{ep_time:.0f}s"
            )

            if (episode + 1) % self.eval_freq == 0:
                eval_result = self._evaluate()
                self.eval_log.append(eval_result)
                print(f"\n  [EVAL] Avg Kills: {eval_result['avg_kills']:.1f} | "
                      f"Avg Reward: {eval_result['avg_reward']:.1f} | "
                      f"Avg Length: {eval_result['avg_length']:.0f}\n")
                if eval_result["avg_kills"] > best_avg_kills:
                    best_avg_kills = eval_result["avg_kills"]
                    self._save_checkpoint("best")

            if self.total_episodes % 10 == 0:
                self._save_checkpoint(f"ep{self.total_episodes}")
                self._save_logs()

        self._save_checkpoint("final")
        self._save_logs()
        print(f"\nTraining complete! Best avg kills: {best_avg_kills:.1f}")

    def _self_play_episode(self, max_steps: int) -> dict:
        """Run one self-play episode.

        FIXED MCTS+DDQN cooperation:
        - MCTS runs every other step (not every 3rd) for more policy data
        - Epsilon controls MCTS-vs-Q-net (not MCTS-vs-random)
        - All MCTS steps store mcts_policy for policy distillation
        """
        obs, info = self.env.reset(seed=self.seed + self.total_episodes)
        total_reward = 0.0
        transitions  = []
        done         = False
        step         = 0

        while not done and step < max_steps:
            action_mask = self.base_env.get_action_mask()
            epsilon     = self._get_epsilon()

            # Run MCTS every other step after short warmup
            use_mcts = (
                self.total_steps > 1000
                and self.num_simulations > 0
                and (step % 2 == 0)
            )

            if use_mcts:
                mcts_policy, mcts_value = self.mcts.search(self.base_env.engine)

                # Epsilon controls MCTS vs Q-net (not MCTS vs random)
                # High epsilon (early) → use Q-net but store MCTS as label
                # Low epsilon (later)  → act from MCTS policy
                if epsilon > 0.5:
                    action = self.online_q_net.predict_action(obs, action_mask, epsilon)
                else:
                    if self.mcts.temperature < 0.1:
                        action = int(np.argmax(mcts_policy))
                    else:
                        valid_mcts = mcts_policy * action_mask
                        total = valid_mcts.sum()
                        if total > 0:
                            valid_mcts /= total
                            action = int(np.random.choice(len(valid_mcts), p=valid_mcts))
                        else:
                            action = self.online_q_net.predict_action(obs, action_mask, 0.1)
            else:
                action      = self.online_q_net.predict_action(obs, action_mask, epsilon)
                mcts_policy = None
                mcts_value  = None

            next_obs, reward, terminated, truncated, info = self.env.step(action)
            done          = terminated or truncated
            total_reward += reward

            transitions.append(Transition(
                obs=obs.copy(),
                action=action,
                reward=reward,
                next_obs=next_obs.copy(),
                done=done,
                action_mask=action_mask.copy(),
                mcts_policy=mcts_policy,
                mcts_value=mcts_value,
                next_action_mask=self.base_env.get_action_mask().copy(),
            ))
            obs = next_obs
            step += 1
            self.total_steps += 1

        self.replay_buffer.push_many(transitions)
        return {
            "total_reward":   total_reward,
            "length":         step,
            "victory":        info.get("victory", False),
            "zombies_killed": info.get("zombies_killed", 0),
        }

    def _train_step(self) -> dict:
        """Perform one training step on a batch from the replay buffer."""
        self.policy_value_net.train()
        self.online_q_net.train()

        batch = self.replay_buffer.sample_numpy(self.batch_size)

        obs_t      = torch.FloatTensor(batch["obs"]).to(self.device)
        actions_t  = torch.LongTensor(batch["actions"]).to(self.device)
        rewards_t  = torch.FloatTensor(batch["rewards"]).to(self.device)
        next_obs_t = torch.FloatTensor(batch["next_obs"]).to(self.device)
        dones_t    = torch.FloatTensor(batch["dones"]).to(self.device)
        masks_t    = torch.BoolTensor(batch["action_masks"]).to(self.device)

        next_masks_t = None
        if "next_action_masks" in batch:
            next_masks_t = torch.BoolTensor(batch["next_action_masks"]).to(self.device)

        weights = torch.ones(len(obs_t), device=self.device)
        if "weights" in batch:
            weights = torch.FloatTensor(batch["weights"]).to(self.device)

        # ── DDQN Loss ────────────────────────────────────────────────
        current_q = self.online_q_net(obs_t, masks_t)
        current_q_values = current_q.gather(1, actions_t.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            next_q_online  = self.online_q_net(next_obs_t, next_masks_t)
            next_actions   = next_q_online.argmax(dim=1)
            next_q_target  = self.target_q_net(next_obs_t, next_masks_t)
            next_q_values  = next_q_target.gather(1, next_actions.unsqueeze(1)).squeeze(1)
            target_q       = rewards_t + self.gamma * next_q_values * (1.0 - dones_t)

        td_errors = (target_q - current_q_values).detach()
        q_loss    = (weights * F.smooth_l1_loss(
            current_q_values, target_q, reduction="none"
        )).mean()

        self.q_optimizer.zero_grad()
        q_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.online_q_net.parameters(), 10.0)
        self.q_optimizer.step()

        if "indices" in batch:
            self.replay_buffer.update_priorities(
                batch["indices"], td_errors.cpu().numpy()
            )

        # ── Policy-Value Loss (MCTS coupling) ────────────────────────
        policy_loss_val = 0.0
        value_loss_val  = 0.0

        if "mcts_policies" in batch and "mcts_mask" in batch:
            mcts_policies_t = torch.FloatTensor(batch["mcts_policies"]).to(self.device)
            mcts_mask_t     = torch.BoolTensor(batch["mcts_mask"]).to(self.device)

            # Require at least 4 real MCTS samples to train policy net
            if mcts_mask_t.sum() >= 4:
                logits, values = self.policy_value_net(obs_t, masks_t)
                log_probs      = F.log_softmax(logits, dim=1)

                # Policy loss: only on confirmed MCTS transitions
                real_policies = mcts_policies_t[mcts_mask_t]
                real_logprobs = log_probs[mcts_mask_t]
                policy_loss   = -(real_policies * real_logprobs).sum(dim=1).mean()

                # Dynamic normalization: win=20000, typical ep ~5000-30000
                # Scale dynamically so value head learns meaningful gradients
                with torch.no_grad():
                    reward_scale  = max(abs(rewards_t).max().item(), 500.0) * 3.0
                    value_targets = torch.clamp(
                        target_q.unsqueeze(1) / reward_scale, -1.0, 1.0
                    )
                value_loss = F.smooth_l1_loss(values, value_targets)

                pv_loss = self.mcts_policy_weight * policy_loss + value_loss
                self.pv_optimizer.zero_grad()
                pv_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.policy_value_net.parameters(), 10.0)
                self.pv_optimizer.step()

                policy_loss_val = policy_loss.item()
                value_loss_val  = value_loss.item()

        return {
            "q_loss":      q_loss.item(),
            "policy_loss": policy_loss_val,
            "value_loss":  value_loss_val,
        }

    def _evaluate(self) -> dict:
        """Evaluate agent performance. Primary metrics: avg_kills and avg_reward.

        For a survival/score-based game, kills and cumulative reward
        are far more informative than binary win/loss.
        """
        rewards = []
        total_kills = 0
        total_length = 0

        for ep in range(self.eval_episodes):
            obs, info = self.env.reset(seed=self.seed + 100000 + ep)
            total_reward = 0.0
            done = False
            ep_length = 0

            while not done:
                mask = self.base_env.get_action_mask()
                action = self.online_q_net.predict_action(obs, mask, epsilon=0.0)
                obs, reward, terminated, truncated, info = self.env.step(action)
                done = terminated or truncated
                total_reward += reward
                ep_length += 1

            rewards.append(total_reward)
            total_kills += info.get("zombies_killed", 0)
            total_length += ep_length

        return {
            "episode":      self.total_episodes,
            "total_steps":  self.total_steps,
            "avg_reward":   float(np.mean(rewards)),
            "std_reward":   float(np.std(rewards)),
            "avg_kills":    total_kills / self.eval_episodes,
            "avg_length":   total_length / self.eval_episodes,
        }

    def _save_checkpoint(self, name: str):
        """Save model checkpoints."""
        path = Path(self.checkpoint_dir)

        torch.save(
            self.online_q_net.state_dict(),
            path / f"ddqn_online_{name}.pt",
        )
        torch.save(
            self.target_q_net.state_dict(),
            path / f"ddqn_target_{name}.pt",
        )
        torch.save(
            self.policy_value_net.state_dict(),
            path / f"policy_value_{name}.pt",
        )

        # Save optimizer states
        torch.save(
            {
                "q_optimizer": self.q_optimizer.state_dict(),
                "pv_optimizer": self.pv_optimizer.state_dict(),
                "total_steps": self.total_steps,
                "total_episodes": self.total_episodes,
                "temperature": self.mcts.temperature,
            },
            path / f"training_state_{name}.pt",
        )

    def _save_logs(self):
        """Save training logs to JSON."""
        path = Path(self.log_dir)

        with open(path / "training_log.json", "w") as f:
            json.dump(self.training_log, f, indent=2, default=str)

        with open(path / "eval_log.json", "w") as f:
            json.dump(self.eval_log, f, indent=2, default=str)

    def load_checkpoint(self, name: str):
        """Load model from checkpoint."""
        path = Path(self.checkpoint_dir)

        self.online_q_net.load_state_dict(
            torch.load(path / f"ddqn_online_{name}.pt", map_location="cpu")
        )
        self.target_q_net.load_state_dict(
            torch.load(path / f"ddqn_target_{name}.pt", map_location="cpu")
        )
        self.policy_value_net.load_state_dict(
            torch.load(path / f"policy_value_{name}.pt", map_location="cpu")
        )

        state = torch.load(path / f"training_state_{name}.pt", map_location="cpu")
        self.q_optimizer.load_state_dict(state["q_optimizer"])
        self.pv_optimizer.load_state_dict(state["pv_optimizer"])
        self.total_steps = state["total_steps"]
        self.total_episodes = state["total_episodes"]
        self.mcts.temperature = state["temperature"]
