# tetris-autoresearch

This project is refactored into an autoresearch-style layout inspired by
`karpathy/autoresearch`, adapted for Tetris RL with a TCP Java game server.

## Structure
- `prepare.py` - stable infrastructure utilities (env, server lifecycle, evaluation, result logging)
- `train.py` - single editable experiment file (algorithm + `env.step()` logic + hyperparameters + training loop)
- `program.md` - instructions for autonomous research agents
- `results.tsv` - experiment history table
- `runs/<run_id>/model.zip` - saved checkpoints

## Requirements
- Python 3.10+
- Java runtime (for `TetrisTCPserver_v0.6.jar`)
- `TetrisTCPserver_v0.6.jar` in project root

## Install
```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

Or with `uv`:
```bash
uv sync
```

## Run one experiment
```bash
python train.py
```

## Quick smoke test
```bash
TOTAL_TIMESTEPS=20000 N_ENVS=2 EVAL_EPISODES=1 python train.py
```

## Notes
- Keep `prepare.py` stable and focus changes in `train.py`.
- Training runs once for `TOTAL_TIMESTEPS`, then evaluation starts.
- Primary evaluation metric in `results.tsv` is `lines_removed` (how many lines are cleared after each training run).
