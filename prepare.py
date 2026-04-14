from __future__ import annotations

import contextlib
import csv
import os
import socket
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import gymnasium as gym
import imageio.v2 as imageio
import numpy as np
from gymnasium import spaces

# --------------------------
# Fixed project constants
# --------------------------
ROOT = Path(__file__).resolve().parent
JAR_NAME = "TetrisTCPserver_v0.6.jar"
JAR_PATH = ROOT / JAR_NAME
HOST = "127.0.0.1"
PORT = 10612

DEFAULT_RESULTS_TSV = ROOT / "results.tsv"
DEFAULT_RUNS_DIR = ROOT / "runs"


@dataclass(frozen=True)
class EvalStats:
    mean_reward: float
    mean_lines_removed: float
    total_lines_removed: int
    max_lines_removed: int
    mean_lifetime: float
    episodes: int


def ensure_jar_exists() -> None:
    if not JAR_PATH.exists():
        raise FileNotFoundError(
            f"Missing {JAR_NAME}. Put it at {JAR_PATH} before training."
        )


def _wait_for_port(host: str, port: int, timeout_s: float = 10.0) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        with contextlib.closing(socket.socket(socket.AF_INET, socket.SOCK_STREAM)) as s:
            if s.connect_ex((host, port)) == 0:
                return
        time.sleep(0.1)
    raise TimeoutError(f"Tetris server did not open {host}:{port} within {timeout_s}s")


def launch_tetris_server() -> subprocess.Popen:
    ensure_jar_exists()
    proc = subprocess.Popen(
        ["java", "-jar", str(JAR_PATH)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    _wait_for_port(HOST, PORT)
    return proc


def stop_tetris_server(proc: subprocess.Popen | None) -> None:
    if proc is None:
        return
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    chunks = []
    left = n
    while left > 0:
        chunk = sock.recv(left)
        if not chunk:
            raise ConnectionError("Socket closed while receiving data from Tetris server")
        chunks.append(chunk)
        left -= len(chunk)
    return b"".join(chunks)


class TetrisEnv(gym.Env):
    metadata = {"render_modes": ["human"], "render_fps": 20}

    N_DISCRETE_ACTIONS = 5
    IMG_HEIGHT = 200
    IMG_WIDTH = 100
    IMG_CHANNELS = 3

    def __init__(self, host_ip: str = HOST, host_port: int = PORT):
        super().__init__()
        self.action_space = spaces.Discrete(self.N_DISCRETE_ACTIONS)
        self.observation_space = spaces.Box(
            low=0,
            high=255,
            shape=(self.IMG_HEIGHT, self.IMG_WIDTH, self.IMG_CHANNELS),
            dtype=np.uint8,
        )
        self.server_ip = host_ip
        self.server_port = host_port

        self.client_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.client_sock.connect((self.server_ip, self.server_port))
        self.lines_removed = 0
        self.holes = 0
        self.height = 0
        self.lifetime = 0
        self.observation = np.zeros(self.observation_space.shape, dtype=np.uint8)

    def step(self, action: int):
        raise NotImplementedError("Override step() in a subclass (see train.py TrainTetrisEnv).")

    def reset(self, seed: int | None = None, options: dict[str, Any] | None = None):
        super().reset(seed=seed)
        self.client_sock.sendall(b"start\n")
        terminated, lines, height, holes, observation = self.get_tetris_server_response()
        _ = terminated, lines, height

        self.observation = observation
        self.lines_removed = 0
        self.holes = 0
        self.height = 0
        self.lifetime = 0

        info: dict[str, Any] = {}
        return observation, info

    def render(self):
        return None

    def close(self):
        with contextlib.suppress(Exception):
            self.client_sock.close()

    def get_tetris_server_response(self):
        is_game_over = _recv_exact(self.client_sock, 1) == b"\x01"
        removed_lines = int.from_bytes(_recv_exact(self.client_sock, 4), "big")
        height = int.from_bytes(_recv_exact(self.client_sock, 4), "big")
        holes = int.from_bytes(_recv_exact(self.client_sock, 4), "big")
        img_size = int.from_bytes(_recv_exact(self.client_sock, 4), "big")
        img_png = _recv_exact(self.client_sock, img_size)

        nparr = np.frombuffer(img_png, np.uint8)
        np_image = cv2.imdecode(nparr, -1)
        if np_image is None:
            np_image = np.zeros(self.observation_space.shape, dtype=np.uint8)

        return is_game_over, removed_lines, height, holes, np_image


def evaluate_model(model: Any, episodes: int = 5, deterministic: bool = True, env_fn=None) -> EvalStats:
    rewards = []
    lines_removed = []
    lifetimes = []

    env = env_fn() if env_fn is not None else TetrisEnv()
    try:
        for _ in range(episodes):
            obs, _ = env.reset()
            done = False
            total_reward = 0.0
            last_info = {"removed_lines": 0, "lifetime": 0}
            while not done:
                action, _ = model.predict(obs, deterministic=deterministic)
                obs, reward, terminated, truncated, info = env.step(int(action))
                done = terminated or truncated
                total_reward += float(reward)
                last_info = info

            rewards.append(total_reward)
            lines_removed.append(int(last_info.get("removed_lines", 0)))
            lifetimes.append(float(last_info.get("lifetime", 0)))
    finally:
        env.close()

    return EvalStats(
        mean_reward=float(np.mean(rewards)) if rewards else 0.0,
        mean_lines_removed=float(np.mean(lines_removed)) if lines_removed else 0.0,
        total_lines_removed=int(np.sum(lines_removed)) if lines_removed else 0,
        max_lines_removed=int(np.max(lines_removed)) if lines_removed else 0,
        mean_lifetime=float(np.mean(lifetimes)) if lifetimes else 0.0,
        episodes=episodes,
    )


def generate_eval_gif(
    model: Any,
    env_fn,
    gif_path: Path,
    max_steps: int = 3000,
    fps: int = 12,
    deterministic: bool = True,
) -> tuple[int, int]:
    frames = []
    env = env_fn()
    try:
        obs, _ = env.reset()
        done = False
        steps = 0
        last_lines = 0

        while not done and steps < max_steps:
            frame = obs
            if frame is not None and frame.ndim == 3 and frame.shape[2] == 3:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame)

            action, _ = model.predict(obs, deterministic=deterministic)
            obs, reward, terminated, truncated, info = env.step(int(action))
            _ = reward
            done = terminated or truncated
            steps += 1
            last_lines = int(info.get("removed_lines", last_lines))
    finally:
        env.close()

    if frames:
        imageio.mimsave(gif_path, frames, duration=1.0 / max(fps, 1), loop=0)
    return steps, last_lines


def append_result(
    *,
    run_id: str,
    algo: str,
    train_seconds: float,
    mean_reward: float,
    lines_removed: int,
    mean_lines_removed: float,
    max_lines_removed: int,
    mean_lifetime: float,
    notes: str = "",
    path: Path = DEFAULT_RESULTS_TSV,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()

    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, delimiter="\t")
        if not exists:
            writer.writerow(
                [
                    "run_id",
                    "algo",
                    "train_seconds",
                    "lines_removed",
                    "mean_lines_removed",
                    "max_lines_removed",
                    "mean_reward",
                    "mean_lifetime",
                    "notes",
                ]
            )
        writer.writerow(
            [
                run_id,
                algo,
                f"{train_seconds:.2f}",
                lines_removed,
                f"{mean_lines_removed:.2f}",
                max_lines_removed,
                f"{mean_reward:.2f}",
                f"{mean_lifetime:.2f}",
                notes,
            ]
        )


def make_run_dir(run_id: str) -> Path:
    run_dir = DEFAULT_RUNS_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def get_env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None:
        return default
    return int(value)
