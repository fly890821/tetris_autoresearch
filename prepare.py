from __future__ import annotations

import contextlib
import csv
import glob
import os
import shutil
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
class VecReplayStats:
    mean_reward: float
    mean_lines_removed: float
    mean_lifetime: float
    episodes_finished: int
    best_reward: float
    best_game_id: int
    best_ep_id: int
    best_lines_removed: int
    best_lifetime: int
    best_replay_path: str
    gif_path: str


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


def evaluate_vecenv_and_save_best_gif(
    model: Any,
    vec_env: Any,
    run_dir: Path,
    test_steps: int = 1000,
    log_every: int = 50,
    gif_fps: int = 12,
) -> VecReplayStats:
    obs = vec_env.reset()
    n_env = int(obs.shape[0])

    replay_folder = Path(run_dir) / "replay"
    if replay_folder.exists():
        shutil.rmtree(replay_folder)
    replay_folder.mkdir(parents=True, exist_ok=True)

    ep_id = np.zeros(n_env, dtype=int)
    ep_steps = np.zeros(n_env, dtype=int)
    cum_reward = np.zeros(n_env, dtype=float)

    finished_rewards = []
    finished_lines = []
    finished_lifetimes = []

    max_reward = -1e18
    max_game_id = 0
    max_ep_id = 0
    max_rm_lines = 0
    max_lifetime = 0

    for step in range(test_steps):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, done, info = vec_env.step(action)

        if log_every > 0 and step % log_every == 0:
            print(f"Step {step}")
            print("Action: ", action)
            print("reward=", reward, " done=", done)

        for env_id in range(n_env):
            cum_reward[env_id] += float(reward[env_id])
            folder = replay_folder / str(env_id) / str(ep_id[env_id])
            folder.mkdir(parents=True, exist_ok=True)
            fname = folder / f"{ep_steps[env_id]:06d}.png"
            cv2.imwrite(str(fname), obs[env_id])
            ep_steps[env_id] += 1

            if bool(done[env_id]):
                ep_reward = float(cum_reward[env_id])
                ep_lines = int(info[env_id].get("removed_lines", 0))
                ep_lifetime = int(info[env_id].get("lifetime", 0))
                finished_rewards.append(ep_reward)
                finished_lines.append(ep_lines)
                finished_lifetimes.append(ep_lifetime)

                if ep_reward > max_reward:
                    max_reward = ep_reward
                    max_game_id = env_id
                    max_ep_id = int(ep_id[env_id])
                    max_rm_lines = ep_lines
                    max_lifetime = ep_lifetime

                ep_id[env_id] += 1
                cum_reward[env_id] = 0.0
                ep_steps[env_id] = 0

    best_replay_path = replay_folder / str(max_game_id) / str(max_ep_id)
    gif_path = Path(run_dir) / "replay.gif"
    png_files = sorted(glob.glob(str(best_replay_path / "*.png")))
    if png_files:
        images = [imageio.imread(p) for p in png_files]
        imageio.mimsave(gif_path, images, duration=1.0 / max(gif_fps, 1), loop=0)

    print("After playing", n_env, "envs for", test_steps, "steps:")
    print(" Max reward=", max_reward, " Best video:", best_replay_path)
    print(" Removed lines=", max_rm_lines, " lifetime=", max_lifetime)
    if png_files:
        print(" GIF saved at", gif_path)

    return VecReplayStats(
        mean_reward=float(np.mean(finished_rewards)) if finished_rewards else 0.0,
        mean_lines_removed=float(np.mean(finished_lines)) if finished_lines else 0.0,
        mean_lifetime=float(np.mean(finished_lifetimes)) if finished_lifetimes else 0.0,
        episodes_finished=len(finished_rewards),
        best_reward=float(max_reward) if finished_rewards else 0.0,
        best_game_id=int(max_game_id),
        best_ep_id=int(max_ep_id),
        best_lines_removed=int(max_rm_lines),
        best_lifetime=int(max_lifetime),
        best_replay_path=str(best_replay_path),
        gif_path=str(gif_path),
    )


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
