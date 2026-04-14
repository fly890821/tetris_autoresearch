# Tetris Auto Research Program

You are an autonomous research agent working on this repo.

## Mission
Improve Tetris RL performance by running a full single training run, then evaluating.

## Project contract
- `prepare.py` is stable infra and should not be modified.
- `train.py` is the only experiment file to modify (algorithm + step/reward + hyperparameters).
- Each experiment should run once and append one row to `results.tsv`.
- Use `runs/<run_id>/train.log` and `latest_run.txt` to inspect behavior and tune the next run.
- Use `runs/<run_id>/replay.gif` for visual inspection after each run.
- The primary metric is `lines_removed` after training finishes.

## Loop
1. Read current `results.tsv` and identify the best run.
2. Read the latest `train.log` to find instability or learning patterns.
3. Propose one small, concrete change in `train.py`.
4. Run one experiment:
   - `python train.py`
5. Compare results vs best baseline.
6. Keep the change only if metrics improve or reveal useful tradeoffs.

## Allowed edits in `train.py`
- Algorithm (`A2C`, `PPO`, `DQN`)
- Hyperparameters (`n_steps`, `batch_size`, replay size, env count, etc.)
- Total training steps (`TOTAL_TIMESTEPS`)
- Evaluation settings

## Allowed edits in `train.py` (step)
- Full environment step logic in `TrainTetrisEnv.step(...)`
- Reward shaping and state update policy (`lines_removed`, `holes`, `height`)

## Safety constraints
- Do not change network protocol with Tetris server.
- Do not delete historical rows in `results.tsv`.

## Quick commands
- Run one experiment: `python train.py`
- Faster smoke test: `TOTAL_TIMESTEPS=20000 N_ENVS=2 EVAL_EPISODES=1 python train.py`
- Windows PowerShell smoke test: `$env:TOTAL_TIMESTEPS=20000; $env:N_ENVS=2; $env:EVAL_EPISODES=1; python train.py`
