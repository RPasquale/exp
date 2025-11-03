import os
from typing import List, Tuple

try:
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False


def plot_training_log(log: List[Tuple[int, float, float]], out_path: str):
    if not log:
        return
    if not HAS_MATPLOTLIB:
        print(f"Warning: matplotlib not available, skipping plot save to {out_path}")
        return
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    steps = [s for s, _, _ in log]
    train_losses = [tl for _, tl, _ in log]
    val_losses = [vl for _, _, vl in log]
    plt.figure(figsize=(8, 5))
    plt.plot(steps, train_losses, label="train loss")
    plt.plot(steps, val_losses, label="val loss")
    plt.xlabel("step")
    plt.ylabel("loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


