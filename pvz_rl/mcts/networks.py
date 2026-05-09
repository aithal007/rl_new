"""Dual-head Policy+Value network for MCTS-guided RL.

Architecture (AlphaZero-style):
    Input:   Flattened PvZ observation vector (144 dims)
    Encoder: MLP backbone with residual blocks
    Policy:  Logits over action space (316 actions) with action masking
    Value:   Scalar estimate V(s) ∈ [-1, 1]

Also includes a DDQN network for the hybrid MCTS+DDQN approach:
    DuelingDDQN with separate advantage and value streams.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Optional


class ResidualBlock(nn.Module):
    """Simple residual MLP block: x + MLP(x)."""

    def __init__(self, dim: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.silu(x + self.net(x))


class PvZDualNet(nn.Module):
    """Dual-head network outputting policy logits and state value.

    Used by MCTS to:
      - Provide prior probabilities P(s, a) for tree expansion
      - Evaluate leaf nodes with V(s)

    Args:
        obs_dim:   Observation vector size (default: 144 for PvZSim)
        action_dim: Number of discrete actions (default: 316)
        hidden_dim: Hidden layer width (default: 256)
        num_res_blocks: Number of residual blocks (default: 4)
    """

    def __init__(
        self,
        obs_dim: int = 159,      # 144 base + 15 row features — MUST match env
        action_dim: int = 316,
        hidden_dim: int = 256,
        num_res_blocks: int = 4,
    ):
        super().__init__()
        self.obs_dim = obs_dim
        self.action_dim = action_dim

        # Shared encoder backbone
        self.encoder = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )

        # Residual blocks
        self.res_blocks = nn.Sequential(
            *[ResidualBlock(hidden_dim) for _ in range(num_res_blocks)]
        )

        # Policy head: outputs log-probabilities over actions
        self.policy_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, action_dim),
        )

        # Value head: outputs scalar V(s) bounded to [-1, 1]
        self.value_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 1),
            nn.Tanh(),
        )

        nn.init.uniform_(self.value_head[-2].weight, -0.01, 0.01)
        nn.init.zeros_(self.value_head[-2].bias)

    def forward(
        self, obs: torch.Tensor, action_mask: Optional[torch.Tensor] = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass.

        Args:
            obs: (batch, obs_dim) observation tensor
            action_mask: (batch, action_dim) boolean mask (True=valid)

        Returns:
            policy_logits: (batch, action_dim) masked logits
            value: (batch, 1) state value
        """
        x = self.encoder(obs)
        x = self.res_blocks(x)

        # Policy
        logits = self.policy_head(x)
        if action_mask is not None:
            # Set invalid action logits to very large negative
            logits = logits.masked_fill(~action_mask, -1e8)

        # Value
        value = self.value_head(x)

        return logits, value

    def predict(
        self,
        obs_np: np.ndarray,
        action_mask_np: Optional[np.ndarray] = None,
    ) -> tuple[np.ndarray, float]:
        """Predict policy probabilities and value from numpy arrays.

        Args:
            obs_np: (obs_dim,) numpy observation
            action_mask_np: (action_dim,) boolean mask

        Returns:
            policy_probs: (action_dim,) probability distribution
            value: scalar float
        """
        self.eval()
        with torch.no_grad():
            obs_t = torch.FloatTensor(obs_np).unsqueeze(0)
            mask_t = None
            if action_mask_np is not None:
                mask_t = torch.BoolTensor(action_mask_np).unsqueeze(0)

            logits, value = self(obs_t, mask_t)
            probs = F.softmax(logits, dim=-1).squeeze(0).numpy()
            val = value.item()

        return probs, val


class DuelingDDQN(nn.Module):
    """Dueling Double DQN network.

    Decomposes Q(s,a) = V(s) + A(s,a) - mean(A(s,·))

    Used as the Q-network in the hybrid MCTS+DDQN approach.
    The MCTS value estimates help train better Q-values.

    Args:
        obs_dim:    Observation vector size
        action_dim: Number of discrete actions
        hidden_dim: Hidden layer width
        num_layers: Number of hidden layers
    """

    def __init__(
        self,
        obs_dim: int = 159,
        action_dim: int = 316,
        hidden_dim: int = 256,
        num_layers: int = 3,
    ):
        super().__init__()
        self.obs_dim = obs_dim
        self.action_dim = action_dim

        # Shared feature encoder
        layers = [nn.Linear(obs_dim, hidden_dim), nn.SiLU()]
        for _ in range(num_layers - 1):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.SiLU()])
        self.features = nn.Sequential(*layers)

        # Value stream: V(s)
        self.value_stream = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

        # Advantage stream: A(s, a)
        self.advantage_stream = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, action_dim),
        )

    def forward(
        self, obs: torch.Tensor, action_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Compute Q-values.

        Args:
            obs: (batch, obs_dim)
            action_mask: (batch, action_dim) boolean, True=valid

        Returns:
            q_values: (batch, action_dim)
        """
        features = self.features(obs)
        value = self.value_stream(features)
        advantage = self.advantage_stream(features)

        # Dueling: Q = V + (A - mean(A))
        q = value + advantage - advantage.mean(dim=-1, keepdim=True)

        if action_mask is not None:
            q = q.masked_fill(~action_mask, -1e8)

        return q

    def predict_action(
        self,
        obs_np: np.ndarray,
        action_mask_np: Optional[np.ndarray] = None,
        epsilon: float = 0.0,
    ) -> int:
        """Select action using ε-greedy policy.

        Args:
            obs_np: observation vector
            action_mask_np: boolean action mask
            epsilon: exploration rate

        Returns:
            Selected action index
        """
        if np.random.random() < epsilon:
            # Random valid action
            if action_mask_np is not None:
                valid = np.where(action_mask_np)[0]
                return int(np.random.choice(valid))
            return int(np.random.randint(self.action_dim))

        self.eval()
        device = next(self.parameters()).device
        with torch.no_grad():
            if isinstance(obs_np, torch.Tensor):
                obs_t = obs_np
                if obs_t.dim() == 1:
                    obs_t = obs_t.unsqueeze(0)
                obs_t = obs_t.to(device)
            else:
                obs_t = torch.FloatTensor(obs_np).unsqueeze(0).to(device)

            mask_t = None
            if action_mask_np is not None:
                if isinstance(action_mask_np, torch.Tensor):
                    mask_t = action_mask_np
                    if mask_t.dim() == 1:
                        mask_t = mask_t.unsqueeze(0)
                    mask_t = mask_t.to(device).bool()
                else:
                    mask_t = torch.BoolTensor(action_mask_np).unsqueeze(0).to(device)
            q = self(obs_t, mask_t)
            return int(q.argmax(dim=-1).item())


class FactoredDDQN(nn.Module):
    """Factored DDQN with separate plant and cell advantage heads.

    Q(s, plant, cell) = V(s) + A_plant(s, plant) + A_cell(s, cell)
    Outputs are flattened to match the discrete action space:
      [noop] + [plant_0 cell_0 .. plant_0 cell_N .. plant_P cell_N]
    """

    def __init__(
        self,
        obs_dim: int = 159,
        n_plants: int = 7,
        n_cells: int = 45,
        hidden_dim: int = 256,
        num_layers: int = 3,
    ):
        super().__init__()
        self.obs_dim = obs_dim
        self.n_plants = n_plants
        self.n_cells = n_cells
        self.action_dim = 1 + n_plants * n_cells

        layers = [nn.Linear(obs_dim, hidden_dim), nn.SiLU()]
        for _ in range(num_layers - 1):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.SiLU()])
        self.features = nn.Sequential(*layers)

        self.value_head = nn.Linear(hidden_dim, 1)
        self.plant_adv_head = nn.Linear(hidden_dim, n_plants)
        self.cell_adv_head = nn.Linear(hidden_dim, n_cells)
        self.noop_head = nn.Linear(hidden_dim, 1)

    def forward(
        self, obs: torch.Tensor, action_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        features = self.features(obs)
        value = self.value_head(features)

        a_plant = self.plant_adv_head(features)
        a_cell = self.cell_adv_head(features)
        a_noop = self.noop_head(features)

        q_place = value.unsqueeze(2) + a_plant.unsqueeze(2) + a_cell.unsqueeze(1)
        q_place = q_place - q_place.mean(dim=(1, 2), keepdim=True)

        q_noop = value + a_noop
        q_flat = torch.cat([q_noop, q_place.reshape(obs.shape[0], -1)], dim=1)

        if action_mask is not None:
            q_flat = q_flat.masked_fill(~action_mask, -1e8)

        return q_flat

    def predict_action(
        self,
        obs_np: np.ndarray,
        action_mask_np: Optional[np.ndarray] = None,
        epsilon: float = 0.0,
    ) -> int:
        if np.random.random() < epsilon:
            if action_mask_np is not None:
                valid = np.where(action_mask_np)[0]
                return int(np.random.choice(valid))
            return int(np.random.randint(self.action_dim))

        self.eval()
        device = next(self.parameters()).device
        with torch.no_grad():
            if isinstance(obs_np, torch.Tensor):
                obs_t = obs_np
                if obs_t.dim() == 1:
                    obs_t = obs_t.unsqueeze(0)
                obs_t = obs_t.to(device)
            else:
                obs_t = torch.FloatTensor(obs_np).unsqueeze(0).to(device)

            mask_t = None
            if action_mask_np is not None:
                if isinstance(action_mask_np, torch.Tensor):
                    mask_t = action_mask_np
                    if mask_t.dim() == 1:
                        mask_t = mask_t.unsqueeze(0)
                    mask_t = mask_t.to(device).bool()
                else:
                    mask_t = torch.BoolTensor(action_mask_np).unsqueeze(0).to(device)
            q = self(obs_t, mask_t)
            return int(q.argmax(dim=-1).item())
