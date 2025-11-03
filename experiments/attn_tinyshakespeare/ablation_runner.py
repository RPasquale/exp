import os
import sys
from typing import List

# Add experiments directory to path for imports when run as script
if __name__ == "__main__":
    exp_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if exp_dir not in sys.path:
        sys.path.insert(0, exp_dir)

# Use relative imports when possible, fallback to absolute
try:
    from .train import train_run, get_device
    from .sweep import run_sweep
    from .logging_utils import setup_logger
except ImportError:
    from attn_tinyshakespeare.train import train_run, get_device
    from attn_tinyshakespeare.sweep import run_sweep
    from attn_tinyshakespeare.logging_utils import setup_logger


def run_single_metric(out_dir: str, metric_name: str, max_steps: int = 500):
    logger = setup_logger(f"ablation:{metric_name}", os.path.join(out_dir, metric_name))
    logger.info(f"Running single-metric experiment: {metric_name}")
    
    block_size = int(os.environ.get("TS_BLOCK_SIZE", 128))
    embed_dim = int(os.environ.get("TS_EMBED_DIM", 192))
    depth = int(os.environ.get("TS_DEPTH", 4))
    num_heads = int(os.environ.get("TS_NUM_HEADS", 4))
    batch_size = int(os.environ.get("TS_BATCH_SIZE", 16))
    grpo_group_M = int(os.environ.get("TS_GRPO_M", 1))
    grpo_gen_len = os.environ.get("TS_GRPO_GENLEN")
    grpo_gen_len_val = int(grpo_gen_len) if grpo_gen_len is not None else 64
    
    # Pass the metric name to use the actual metric as reward
    result = train_run(
        output_dir=os.path.join(out_dir, metric_name),
        block_size=block_size,
        embed_dim=embed_dim,
        depth=depth,
        num_heads=num_heads,
        batch_size=batch_size,
        max_steps=max_steps,
        eval_interval=100,
        use_grpo=True,
        grpo_weight=0.3,
        grpo_interval=5,
        grpo_group_M=grpo_group_M,
        grpo_beta_kl=0.05,
        grpo_generation_length=grpo_gen_len_val,
        grpo_metrics=[metric_name],  # Use actual metric (bleu, rouge, perplexity, etc.)
    )
    logger.info(f"Done: best_val={result['best_val']:.4f}")
    return result


def run_sweep_for_metric(out_dir: str, metric_name: str):
    logger = setup_logger(f"sweep:{metric_name}", os.path.join(out_dir, metric_name))
    logger.info(f"Running sweep for metric: {metric_name}")
    base_cfg = {
        "block_size": int(os.environ.get("TS_BLOCK_SIZE", 128)),
        "embed_dim": int(os.environ.get("TS_EMBED_DIM", 192)),
        "depth": int(os.environ.get("TS_DEPTH", 4)),
        "num_heads": int(os.environ.get("TS_NUM_HEADS", 4)),
        "batch_size": int(os.environ.get("TS_BATCH_SIZE", 16)),
        "max_steps": 400,
        "eval_interval": 100,
    }
    best_params, best_obj = run_sweep(os.path.join(out_dir, metric_name, "sweep"), base_cfg, n_init=4, n_iter=6)
    logger.info(f"Sweep best: params={best_params}, val_loss={best_obj:.4f}")
    return best_params, best_obj


def run_all(out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    logger = setup_logger("ablation", out_dir)
    metrics = ["bleu", "rouge", "perplexity", "length", "diversity"]
    logger.info(f"Starting ablations over metrics: {metrics}")
    
    # Single-metric runs
    for m in metrics:
        run_single_metric(out_dir, m)
        run_sweep_for_metric(out_dir, m)
    
    logger.info("Ablations complete.")


if __name__ == "__main__":
    run_all("/Users/robbiepasquale/dev/exp/experiments/attn_tinyshakespeare/ablations")
