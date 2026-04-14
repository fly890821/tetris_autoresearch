from __future__ import annotations

import time
from datetime import datetime
from pathlib import Path

from stable_baselines3 import A2C, DQN, PPO
from stable_baselines3.common.env_util import make_vec_env

from prepare import (
    TetrisEnv,
    append_result,
    evaluate_model,
    get_env_int,
    launch_tetris_server,
    make_run_dir,
    stop_tetris_server,
)

# =========================================================
# Agent-editable area (autoresearch-style)
# =========================================================
ALGO = "A2C"  # A2C | PPO | DQN
POLICY = "CnnPolicy"
N_ENVS = get_env_int("N_ENVS", 30)
TOTAL_TIMESTEPS = get_env_int("TOTAL_TIMESTEPS", 4_000_000)
EVAL_EPISODES = get_env_int("EVAL_EPISODES", 1)
SEED = get_env_int("SEED", 42)

# Common defaults (agent can tune)
A2C_KWARGS = dict(verbose=1, seed=SEED)
PPO_KWARGS = dict(verbose=1, seed=SEED, n_steps=512, batch_size=256)
DQN_KWARGS = dict(verbose=1, seed=SEED, buffer_size=100_000, learning_starts=5_000)


class TrainTetrisEnv(TetrisEnv):
    # Edit this entire step() to change env dynamics/reward logic.
    def step(self, action: int):
        if action == 0:
            self.client_sock.sendall(b"move -1\n")
        elif action == 1:
            self.client_sock.sendall(b"move 1\n")
        elif action == 2:
            self.client_sock.sendall(b"rotate 0\n")
        elif action == 3:
            self.client_sock.sendall(b"rotate 1\n")
        elif action == 4:
            self.client_sock.sendall(b"drop\n")

        terminated, lines, height, holes, observation = self.get_tetris_server_response()
        self.observation = observation

        reward = 0.0
        if action == 4:
            reward += 5.0
        if height > self.height:
            reward -= float(height - self.height) * 5.0
        if holes < self.holes:
            reward += float(self.holes - holes) * 10.0
        if lines > self.lines_removed:
            reward += float(lines - self.lines_removed) * 1000.0
            self.lines_removed = lines

        self.holes = holes
        self.height = height
        self.lifetime += 1

        truncated = False
        info = {"removed_lines": self.lines_removed, "lifetime": self.lifetime}
        return observation, reward, terminated, truncated, info


def make_train_env():
    return TrainTetrisEnv()
# =========================================================


def build_model(vec_env):
    algo = ALGO.upper()
    if algo == "A2C":
        return A2C(POLICY, vec_env, **A2C_KWARGS)
    if algo == "PPO":
        return PPO(POLICY, vec_env, **PPO_KWARGS)
    if algo == "DQN":
        if N_ENVS != 1:
            raise ValueError("DQN requires N_ENVS=1 in this setup")
        return DQN(POLICY, vec_env, **DQN_KWARGS)
    raise ValueError(f"Unsupported ALGO={ALGO}")


def main() -> None:
    run_id = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = make_run_dir(run_id)

    print(f"[run] run_id={run_id}")
    print(f"[run] algo={ALGO}, n_envs={N_ENVS}, total_timesteps={TOTAL_TIMESTEPS}")

    server_proc = launch_tetris_server()
    vec_env = None
    model = None

    try:
        vec_env = make_vec_env(make_train_env, n_envs=N_ENVS)
        model = build_model(vec_env)

        t0 = time.time()
        model.learn(total_timesteps=TOTAL_TIMESTEPS, progress_bar=False)
        train_seconds = time.time() - t0

        ckpt = Path(run_dir) / "model.zip"
        model.save(str(ckpt))

        stats = evaluate_model(
            model,
            episodes=EVAL_EPISODES,
            deterministic=True,
            env_fn=make_train_env,
        )
        append_result(
            run_id=run_id,
            algo=ALGO,
            train_seconds=train_seconds,
            lines_removed=stats.total_lines_removed,
            mean_lines_removed=stats.mean_lines_removed,
            max_lines_removed=stats.max_lines_removed,
            mean_reward=stats.mean_reward,
            mean_lifetime=stats.mean_lifetime,
            notes=f"policy={POLICY}; n_envs={N_ENVS}",
        )

        print("[done] checkpoint:", ckpt)
        print(
            "[done] eval:",
            f"lines_removed={stats.total_lines_removed},",
            f"mean_lines_removed={stats.mean_lines_removed:.2f},",
            f"max_lines_removed={stats.max_lines_removed},",
            f"mean_reward={stats.mean_reward:.2f},",
            f"mean_lifetime={stats.mean_lifetime:.2f}",
        )
    finally:
        if vec_env is not None:
            vec_env.close()
        stop_tetris_server(server_proc)


if __name__ == "__main__":
    main()
