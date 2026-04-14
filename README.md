# tetris-autoresearch

This project is refactored into an autoresearch-style layout inspired by
`karpathy/autoresearch`, adapted for Tetris RL with a TCP Java game server.

## Structure
- `prepare.py` - stable infrastructure utilities (env, server lifecycle, evaluation, result logging)
- `train.py` - single editable experiment file (algorithm + `env.step()` logic + hyperparameters + training loop)
- `program.md` - instructions for autonomous research agents
- `results.tsv` - experiment history table
- `latest_run.txt` - pointer to latest run id and log path
- `runs/<run_id>/train.log` - per-run training/evaluation log
- `runs/<run_id>/model.zip` - saved checkpoints
- `runs/<run_id>/replay.gif` - deterministic evaluation replay after training

## Requirements
- Python 3.10+
- Java runtime (for `TetrisTCPserver_v0.6.jar`)
- `TetrisTCPserver_v0.6.jar` in project root

## Install
Linux/macOS:
```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

Windows (PowerShell):
```powershell
py -3 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e .
```

Or with `uv` (all platforms):
```bash
uv sync
```

## Run one experiment
```bash
python train.py
```

## Quick smoke test
```bash
TOTAL_TIMESTEPS=20000 N_ENVS=2 TEST_STEPS=200 python train.py
```

Windows PowerShell smoke test:
```powershell
$env:TOTAL_TIMESTEPS=20000; $env:N_ENVS=2; $env:TEST_STEPS=200; python train.py
```

## Notes
- Keep `prepare.py` stable and focus changes in `train.py`.
- Training runs once for `TOTAL_TIMESTEPS`, then evaluation starts.
- Primary evaluation metric in `results.tsv` is `lines_removed` (how many lines are cleared after each training run).
- Each run writes full logs to `runs/<run_id>/train.log` for future tuning decisions.
- After evaluation, a replay GIF is generated at `runs/<run_id>/replay.gif`.
- Vectorized test controls: `TEST_STEPS` (default `1000`), `TEST_LOG_EVERY` (default `50`).
- GIF control: `GIF_FPS` (default `12`).
