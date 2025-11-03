import os
from typing import Tuple

import torch


def load_tiny_shakespeare(data_dir: str) -> Tuple[str, str]:
    print(f"[Data] Loading Tiny Shakespeare dataset...")
    os.makedirs(data_dir, exist_ok=True)
    txt_path = os.path.join(data_dir, "tiny_shakespeare.txt")
    if not os.path.exists(txt_path):
        print(f"[Data] Downloading dataset...")
        try:
            # Try HuggingFace datasets (optional dependency)
            from datasets import load_dataset  # type: ignore
            ds = load_dataset("tiny_shakespeare")  # community dataset name
            text = "\n".join(ds["train"]["text"])  # type: ignore
            print(f"[Data] Loaded from HuggingFace datasets")
        except Exception:
            # Fallback to Karpathy's raw URL
            print(f"[Data] Using Karpathy's raw URL")
            import urllib.request
            url = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
            with urllib.request.urlopen(url) as r:  # nosec - public text
                text = r.read().decode("utf-8")
        with open(txt_path, "w", encoding="utf-8") as f:
            f.write(text)
        print(f"[Data] Saved to {txt_path}")
    else:
        print(f"[Data] Loading from cache: {txt_path}")
        with open(txt_path, "r", encoding="utf-8") as f:
            text = f.read()
    # split deterministic 90/5/5
    n = len(text)
    n_train = int(0.9 * n)
    n_val = int(0.05 * n)
    train_text = text[:n_train]
    val_text = text[n_train:n_train + n_val]
    test_text = text[n_train + n_val:]
    print(f"[Data] Dataset loaded: {n:,} chars -> train={len(train_text):,}, val={len(val_text):,}, test={len(test_text):,}")
    return train_text + val_text, test_text  # keep train+val contiguous for shard simplicity


class CharTokenizer:
    def __init__(self, text: str):
        chars = sorted(list(set(text)))
        self.stoi = {ch: i for i, ch in enumerate(chars)}
        self.itos = {i: ch for ch, i in self.stoi.items()}
        self.vocab_size = len(chars)

    def encode(self, s: str) -> torch.Tensor:
        idxs = [self.stoi[c] for c in s]
        return torch.tensor(idxs, dtype=torch.long)

    def decode(self, t: torch.Tensor) -> str:
        return "".join([self.itos[int(i)] for i in t])


def make_splits(encoded: torch.Tensor, block_size: int, split_ratio=(0.95, 0.05)):
    n = encoded.size(0)
    n_train = int(split_ratio[0] * n)
    train_ids = encoded[:n_train]
    val_ids = encoded[n_train:]
    def get_batch(data_ids: torch.Tensor, batch_size: int, device: torch.device):
        ix = torch.randint(0, data_ids.size(0) - block_size - 1, (batch_size,))
        x = torch.stack([data_ids[i:i + block_size] for i in ix])
        y = torch.stack([data_ids[i + 1:i + 1 + block_size] for i in ix])
        return x.to(device), y.to(device)
    return train_ids, val_ids, get_batch


