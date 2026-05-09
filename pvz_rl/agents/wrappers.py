"""Observation wrappers to flatten the dict obs into a flat vector or image.

Stable-Baselines3 works best with either:
  - A flat Box observation (for MLP policies)
  - An image Box observation (for CNN policies)

These wrappers convert the PvZSim dict obs into those formats.
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from pvz_rl.sim.constants import COLS, ROWS, PlantType


_SHOOTER_VALUES = {
    int(PlantType.PEASHOOTER),
    int(PlantType.SNOWPEA),
    int(PlantType.CHERRYBOMB),
    int(PlantType.REPEATER),
}


class FlattenDictObs(gym.ObservationWrapper):
    """Flatten the PvZSim dict observation into a single 1-D float32 vector."""

    def __init__(self, env: gym.Env):
        super().__init__(env)
        # Calculate total size by sampling
        sample = env.observation_space.sample()
        self._keys = sorted(sample.keys())
        total = sum(np.prod(sample[k].shape) for k in self._keys)
        self._row_feature_dim = ROWS * 3
        self.observation_space = spaces.Box(
            -np.inf, np.inf, shape=(int(total + self._row_feature_dim),), dtype=np.float32
        )

    def observation(self, obs: dict) -> np.ndarray:
        parts = [obs[k].flatten().astype(np.float32) for k in self._keys]
        row_features = self._row_threat_features(obs)
        return np.concatenate([*parts, row_features])

    def _row_threat_features(self, obs: dict) -> np.ndarray:
        grid = obs.get("grid")
        zombie_map = obs.get("zombie_map")
        if grid is None or zombie_map is None:
            return np.zeros(self._row_feature_dim, dtype=np.float32)

        zombie_cells = zombie_map > 0
        row_zombie_count = zombie_cells.sum(axis=1).astype(np.float32)
        row_zombie_count = row_zombie_count / float(max(COLS, 1))

        shooter_mask = np.isin(grid, list(_SHOOTER_VALUES))
        row_shooter = shooter_mask.any(axis=1).astype(np.float32)

        closest = np.full((ROWS,), float(max(COLS - 1, 1)), dtype=np.float32)
        for r in range(ROWS):
            cols = np.where(zombie_cells[r])[0]
            if cols.size > 0:
                closest[r] = float(cols.min())
        row_closest_norm = closest / float(max(COLS - 1, 1))

        return np.concatenate([row_zombie_count, row_shooter, row_closest_norm]).astype(np.float32)


class ActionMaskWrapper(gym.Wrapper):
    """Adds action masking support for the PvZSim environment.

    Invalid actions (can't afford, cell occupied, on cooldown) are masked.
    During training with MaskablePPO from sb3-contrib, the policy respects
    these masks.
    """

    def __init__(self, env: gym.Env):
        super().__init__(env)
        # The underlying env must have get_action_mask()
        assert hasattr(env.unwrapped, "get_action_mask"), (
            "ActionMaskWrapper requires the env to have get_action_mask()"
        )

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        info["action_mask"] = self.env.unwrapped.get_action_mask()
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        if not (terminated or truncated):
            info["action_mask"] = self.env.unwrapped.get_action_mask()
        return obs, reward, terminated, truncated, info

    def action_masks(self) -> np.ndarray:
        """Compatibility method for sb3-contrib MaskablePPO."""
        return self.env.unwrapped.get_action_mask()
