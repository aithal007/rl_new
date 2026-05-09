from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from typing import Any

import gradio as gr
import yaml

ROOT = os.path.dirname(os.path.abspath(__file__))
LOG_DIR = os.path.join(ROOT, "runs", "mcts_ddqn_hf")
LOG_FILE = os.path.join(LOG_DIR, "console_output_live.txt")
CHECKPOINT_DIR = os.path.join(ROOT, "checkpoints", "mcts_ddqn_hf")
VIDEO_PATH = os.path.join(LOG_DIR, "latest.mp4")
CONFIG_PATH = os.path.join(ROOT, "configs", "train_mcts_hf.yaml")
TRAIN_CMD = [
    sys.executable,
    "scripts/train_mcts.py",
    "--config",
    "configs/train_mcts_hf.yaml",
]

TRAIN_PROCESS: subprocess.Popen | None = None
READER_THREAD: threading.Thread | None = None
LOG_BUFFER: list[str] = []
LOG_LOCK = threading.Lock()
HAS_TIMER = hasattr(gr, "Timer")


def _ensure_dirs() -> None:
    os.makedirs(LOG_DIR, exist_ok=True)


def _tail_file(path: str, max_lines: int = 200) -> list[str]:
    if not os.path.exists(path):
        return []
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            lines = f.readlines()
        return [line.rstrip("\n") for line in lines[-max_lines:]]
    except OSError:
        return []


def _reader(proc: subprocess.Popen) -> None:
    global LOG_BUFFER
    _ensure_dirs()
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        assert proc.stdout is not None
        for line in proc.stdout:
            line = line.rstrip("\n")
            with LOG_LOCK:
                LOG_BUFFER.append(line)
                if len(LOG_BUFFER) > 2000:
                    LOG_BUFFER = LOG_BUFFER[-1000:]
            f.write(line + "\n")
            f.flush()


def start_training() -> str:
    global TRAIN_PROCESS, READER_THREAD, LOG_BUFFER
    if TRAIN_PROCESS and TRAIN_PROCESS.poll() is None:
        return "Status: training already running."

    _ensure_dirs()
    LOG_BUFFER = []

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"

    TRAIN_PROCESS = subprocess.Popen(
        TRAIN_CMD,
        cwd=ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=env,
    )

    READER_THREAD = threading.Thread(target=_reader, args=(TRAIN_PROCESS,), daemon=True)
    READER_THREAD.start()

    return "Status: training started."


def stop_training() -> str:
    global TRAIN_PROCESS
    if not TRAIN_PROCESS or TRAIN_PROCESS.poll() is not None:
        return "Status: no training process running."
    TRAIN_PROCESS.terminate()
    return "Status: stopping training..."


def clear_logs() -> str:
    global LOG_BUFFER
    with LOG_LOCK:
        LOG_BUFFER = []
    if os.path.exists(LOG_FILE):
        try:
            os.remove(LOG_FILE)
        except OSError:
            pass
    return "Status: logs cleared."


def get_status() -> str:
    if TRAIN_PROCESS and TRAIN_PROCESS.poll() is None:
        return "Status: running"
    if TRAIN_PROCESS and TRAIN_PROCESS.poll() is not None:
        return f"Status: stopped (exit {TRAIN_PROCESS.poll()})"
    return "Status: idle"


def get_logs() -> str:
    with LOG_LOCK:
        if LOG_BUFFER:
            return "\n".join(LOG_BUFFER[-200:])
    tail = _tail_file(LOG_FILE, max_lines=200)
    return "\n".join(tail) if tail else "No logs yet."


def _load_json(path: str) -> list[dict[str, Any]]:
    if not os.path.exists(path):
        return []
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return []


def latest_metrics() -> dict[str, Any]:
    train_path = os.path.join(LOG_DIR, "training_log.json")
    eval_path = os.path.join(LOG_DIR, "eval_log.json")

    train_log = _load_json(train_path)
    eval_log = _load_json(eval_path)

    return {
        "train_latest": train_log[-1] if train_log else None,
        "eval_latest": eval_log[-1] if eval_log else None,
        "paths": {
            "train_log": train_path,
            "eval_log": eval_path,
        },
    }


def _load_config() -> dict[str, Any]:
    if not os.path.exists(CONFIG_PATH):
        return {}
    try:
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    except OSError:
        return {}


def _find_latest_checkpoint() -> str | None:
    if not os.path.isdir(CHECKPOINT_DIR):
        return None
    final_path = os.path.join(CHECKPOINT_DIR, "ddqn_online_final.pt")
    if os.path.exists(final_path):
        return final_path
    candidates = []
    for name in os.listdir(CHECKPOINT_DIR):
        if name.startswith("ddqn_online_ep") and name.endswith(".pt"):
            full = os.path.join(CHECKPOINT_DIR, name)
            candidates.append(full)
    if not candidates:
        return None
    candidates.sort(key=lambda p: os.path.getmtime(p), reverse=True)
    return candidates[0]


def record_video() -> tuple[str, str | None]:
    try:
        import cv2
    except Exception as e:
        return f"Status: opencv-python failed to import: {str(e)}", None

    try:
        import torch
    except Exception as e:
        return f"Status: torch failed to import: {str(e)}", None

    try:
        from pvz_rl.sim.env import PvZSimEnv
        from pvz_rl.sim.constants import NUM_PLANT_TYPES, ROWS, COLS
        from pvz_rl.agents.wrappers import FlattenDictObs
        from pvz_rl.mcts.networks import DuelingDDQN, FactoredDDQN
    except Exception as e:
        return f"Status: pvz_rl import failed: {str(e)}", None

    try:
        _ensure_dirs()
        cfg = _load_config()
        difficulty = int(cfg.get("difficulty", 1))
        hidden_dim = int(cfg.get("hidden_dim", 256))
        q_arch = str(cfg.get("q_arch", "factored"))
        max_steps = int(cfg.get("max_steps_per_episode", 3000))
        fps = 30

        ckpt = _find_latest_checkpoint()
        if not ckpt:
            return "Status: no DDQN checkpoint found.", None

        device = "cuda" if torch.cuda.is_available() else "cpu"
        env = PvZSimEnv(difficulty=difficulty, render_mode="rgb_array", reward_shaping=False)
        env = FlattenDictObs(env)

        obs, _ = env.reset()
        obs_dim = int(obs.shape[0])
        action_dim = env.action_space.n

        if q_arch == "factored":
            model = FactoredDDQN(
                obs_dim=obs_dim,
                n_plants=NUM_PLANT_TYPES,
                n_cells=ROWS * COLS,
                hidden_dim=hidden_dim,
            )
        else:
            model = DuelingDDQN(obs_dim=obs_dim, action_dim=action_dim, hidden_dim=hidden_dim)
        state = torch.load(ckpt, map_location=device)
        model.load_state_dict(state)
        model.to(device)
        model.eval()

        writer = None
        obs, _ = env.reset(seed=42)
        done = False
        step = 0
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
                    writer = cv2.VideoWriter(VIDEO_PATH, fourcc, fps, (w, h))
                writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))

            step += 1

        if writer:
            writer.release()
        env.close()

        if os.path.exists(VIDEO_PATH):
            return f"Status: video saved ({os.path.basename(ckpt)})", VIDEO_PATH
        return "Status: video not created.", None
    except Exception as e:
        import traceback
        return f"Status: recording failed - {str(e)}\n{traceback.format_exc()}", None


with gr.Blocks(title="PvZ RL Training") as demo:
    gr.Markdown("# PvZ RL Training (MCTS + DDQN)")

    with gr.Row():
        start_btn = gr.Button("Start Training", variant="primary")
        stop_btn = gr.Button("Stop Training")
        clear_btn = gr.Button("Clear Logs")
        refresh_btn = gr.Button("Refresh")
        record_btn = gr.Button("Record Video")

    status = gr.Markdown("Status: idle")
    logs = gr.Textbox(label="Live Logs", lines=20, interactive=False)
    metrics = gr.JSON(label="Latest Metrics")
    video_status = gr.Markdown("Status: no video")
    video = gr.Video(label="Latest Video", interactive=False)

    start_btn.click(start_training, outputs=status)
    stop_btn.click(stop_training, outputs=status)
    clear_btn.click(clear_logs, outputs=status)
    refresh_btn.click(get_status, outputs=status)
    refresh_btn.click(get_logs, outputs=logs)
    refresh_btn.click(latest_metrics, outputs=metrics)
    record_btn.click(record_video, outputs=[video_status, video])

    if HAS_TIMER:
        status_timer = gr.Timer(2.0)
        logs_timer = gr.Timer(1.0)
        metrics_timer = gr.Timer(5.0)
        status_timer.tick(get_status, outputs=status)
        logs_timer.tick(get_logs, outputs=logs)
        metrics_timer.tick(latest_metrics, outputs=metrics)
    else:
        demo.load(get_status, outputs=status)
        demo.load(get_logs, outputs=logs)
        demo.load(latest_metrics, outputs=metrics)


demo.queue(default_concurrency_limit=1).launch(ssr_mode=False)
