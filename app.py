from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from typing import Any

import gradio as gr

ROOT = os.path.dirname(os.path.abspath(__file__))
LOG_DIR = os.path.join(ROOT, "runs", "mcts_ddqn_hf")
LOG_FILE = os.path.join(LOG_DIR, "console_output_live.txt")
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


with gr.Blocks(title="PvZ RL Training") as demo:
    gr.Markdown("# PvZ RL Training (MCTS + DDQN)")

    with gr.Row():
        start_btn = gr.Button("Start Training", variant="primary")
        stop_btn = gr.Button("Stop Training")
        clear_btn = gr.Button("Clear Logs")
        refresh_btn = gr.Button("Refresh")

    status = gr.Markdown("Status: idle")
    logs = gr.Textbox(label="Live Logs", lines=20, interactive=False)
    metrics = gr.JSON(label="Latest Metrics")

    start_btn.click(start_training, outputs=status)
    stop_btn.click(stop_training, outputs=status)
    clear_btn.click(clear_logs, outputs=status)
    refresh_btn.click(get_status, outputs=status)
    refresh_btn.click(get_logs, outputs=logs)
    refresh_btn.click(latest_metrics, outputs=metrics)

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


demo.queue(default_concurrency_limit=1).launch()
