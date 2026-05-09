from __future__ import annotations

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
    from pvz_rl.agents.wrappers import FlattenDictObs
    from pvz_rl.mcts.networks import DuelingDDQN
    import glob

    # Find latest checkpoint
    checkpoint_dir = os.path.join(_ROOT, "checkpoints", "mcts_ddqn_hf")
    checkpoints = glob.glob(os.path.join(checkpoint_dir, "ddqn_online_ep*.pt"))
    if not checkpoints:
        print(f"No checkpoints found in {checkpoint_dir}")
        return 1
    checkpoint = max(checkpoints, key=os.path.getctime)
    print(f"Loading checkpoint: {os.path.basename(checkpoint)}")

    out_dir = os.path.join(_ROOT, "runs", "mcts_ddqn_hf")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "latest.mp4")

    env = PvZSimEnv(difficulty=3, render_mode="rgb_array", reward_shaping=False)
    env = FlattenDictObs(env)

    obs, _ = env.reset(seed=42)
    obs_dim = int(obs.shape[0])
    action_dim = env.action_space.n

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = DuelingDDQN(obs_dim=obs_dim, action_dim=action_dim)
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
