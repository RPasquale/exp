# Experiments

Self-contained experiments for Tiny Shakespeare Transformer with Muon optimizer, GRPO (policy gradient), Bayesian optimization, and mixture-of-experts routing.

## Layout
- `attn_tinyshakespeare/`
  - `model.py`: Transformer model
  - `data.py`: data loading and batching
  - `train.py`: training loop (CE + optional GRPO)
  - `grpo_trainer.py`: GRPO for LM
  - `reward_metrics.py`: task-specific rewards (BLEU, ROUGE-L, etc.)
  - `policy_router.py`: distribution-based routing
  - `mixture_training.py`: mixture of GRPO experts
  - `bo.py`: TinyGP + EI + acq optimizer
  - `sweep.py`: BO over lr, dropout
  - `mixture_sweep.py`: BO over mixture configs
  - `viz.py`: plotting
  - `logging_utils.py`: unified logging
  - `ablation_runner.py`: runs ablations and sweeps
  - `optim_utils.py`: Muon/AdamW grouping
- `pyproject.toml`: local env dependencies for uv

## Run

All commands should be run from the `/Users/robbiepasquale/dev/exp/experiments/` directory:

### Setup
```bash
cd /Users/robbiepasquale/dev/exp/experiments
```

### Install dependencies
```bash
uv run python -c "import torch; print('Environment OK')"
```

### Train single run (using main script)
```bash
uv run python ../neural_network.py --max_steps 500 --eval_interval 100
```

### Train with GRPO
```bash
uv run python ../neural_network.py --use_grpo --grpo_weight 0.3 --max_steps 500
```

### Run all ablations + Bayesian sweeps
```bash
uv run python attn_tinyshakespeare/ablation_runner.py
```

This will:
1. Run single-metric experiments for each metric (BLEU, ROUGE, perplexity, length, diversity)
2. Run Bayesian optimization sweeps for each metric to find best hyperparameters
3. Save logs and results to `attn_tinyshakespeare/ablations/{metric_name}/`

### Validate setup
```bash
uv run python attn_tinyshakespeare/validate_setup.py
```

### Individual metric experiments
You can modify `ablation_runner.py` to run specific metrics or adjust hyperparameters.

## Logging

All experiments create detailed logs:
- Console output: real-time progress
- File logs: `{output_dir}/run.log` - complete experiment history
- Plots: `{output_dir}/plots/loss.png` - training curves

## Organization

- All code is self-contained in `attn_tinyshakespeare/`
- No external dependencies beyond `pyproject.toml`
- All imports use relative imports or local package structure
- Duplicate files removed, single source of truth for each component


