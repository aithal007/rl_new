from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))


def main() -> int:
    try:
        import cv2
    except Exception:
        print("opencv-python is required to record video.")
        return 1

    try:
        import torch
    except Exception:
        print("torch is required to load the DDQN checkpoint.")
        return 1

    from pvz_rl.sim.env import PvZSimEnv
    from pvz_rl.sim.constants import NUM_PLANT_TYPES, ROWS, COLS
    from pvz_rl.agents.wrappers import FlattenDictObs
    from pvz_rl.mcts.networks import DuelingDDQN, FactoredDDQN
    import glob
    import yaml

    def _load_config() -> dict:
        cfg_path = os.path.join(_ROOT, "configs", "train_mcts_hf.yaml")
        if not os.path.exists(cfg_path):
            return {}
        try:
            with open(cfg_path, "r", encoding="utf-8") as f:
                return yaml.safe_load(f) or {}
        except OSError:
            return {}

    parser = argparse.ArgumentParser(description="Record a DDQN gameplay video")
    parser.add_argument("--episode", type=int, default=None, help="Episode checkpoint to load (e.g., 15)")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to checkpoint file")
    parser.add_argument("--out", type=str, default=None, help="Output mp4 path")
    args = parser.parse_args()

    # Find checkpoint
    checkpoint_dir = os.path.join(_ROOT, "checkpoints", "mcts_ddqn_hf")
    checkpoint = None
    if args.checkpoint:
        checkpoint = args.checkpoint
    elif args.episode is not None:
        checkpoint = os.path.join(checkpoint_dir, f"ddqn_online_ep{args.episode}.pt")
    else:
        checkpoints = glob.glob(os.path.join(checkpoint_dir, "ddqn_online_ep*.pt"))
        if not checkpoints:
            print(f"No checkpoints found in {checkpoint_dir}")
            return 1
        checkpoint = max(checkpoints, key=os.path.getctime)

    if not os.path.exists(checkpoint):
        print(f"Checkpoint not found: {checkpoint}")
        return 1
    print(f"Loading checkpoint: {os.path.basename(checkpoint)}")

    out_dir = os.path.join(_ROOT, "runs", "mcts_ddqn_hf")
    os.makedirs(out_dir, exist_ok=True)
    out_path = args.out or os.path.join(out_dir, "latest.mp4")

    cfg = _load_config()
    difficulty = int(cfg.get("difficulty", 1))
    env = PvZSimEnv(difficulty=difficulty, render_mode="rgb_array", reward_shaping=False)
    env = FlattenDictObs(env)

    obs, _ = env.reset(seed=42)
    obs_dim = int(obs.shape[0])
    action_dim = env.action_space.n

    hidden_dim = int(cfg.get("hidden_dim", 256))
    q_arch = str(cfg.get("q_arch", "factored"))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if q_arch == "factored":
        model = FactoredDDQN(
            obs_dim=obs_dim,
            n_plants=NUM_PLANT_TYPES,
            n_cells=ROWS * COLS,
            hidden_dim=hidden_dim,
        )
    else:
        model = DuelingDDQN(obs_dim=obs_dim, action_dim=action_dim, hidden_dim=hidden_dim)
    state = torch.load(checkpoint, map_location=device)
    model.load_state_dict(state)
    model.to(device)
    model.eval()

    writer = None
    fps = 30
    done = False
    step = 0
    max_steps = 3000
    while not done and step < max_steps:
        mask = env.unwrapped.get_action_mask()
        # Convert obs to tensor and move to same device as model
        obs_tensor = torch.from_numpy(obs).float().to(device)
        action = model.predict_action(obs_tensor, mask, epsilon=0.0)
        obs, _, terminated, truncated, _ = env.step(action)
        done = terminated or truncated

        frame = env.render()
        if frame is not None:
            if writer is None:
                h, w = frame.shape[:2]
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(out_path, fourcc, fps, (w, h))
            writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))

        step += 1

    if writer:
        writer.release()
        print(f"Video saved to {out_path}")
    else:
        print("No frames rendered. Video not created.")
    env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
