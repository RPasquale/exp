"""
Data Loading and Multi-Tokenization

Supports:
- Character-level tokenization
- Subword-level tokenization (BPE)
- Word-level tokenization

All three levels are used simultaneously during training for richer representations.
"""

import os
import re
from typing import Dict, List, Optional, Tuple, Union

import torch

try:
    import tiktoken
    TIKTOKEN_AVAILABLE = True
except ImportError:
    tiktoken = None
    TIKTOKEN_AVAILABLE = False


def load_tiny_shakespeare(data_dir: str) -> Tuple[str, str]:
    """Load Tiny Shakespeare dataset."""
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
    """Character-level tokenizer."""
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


class SubwordTokenizer:
    """
    Subword tokenizer using tiktoken (GPT-2 style BPE).
    Uses GPT-2's tokenizer by default, but can use other models.
    """
    def __init__(self, model: str = "gpt2"):
        """
        Args:
            model: tiktoken encoding model name
                - "gpt2": GPT-2 tokenizer (50,257 tokens)
                - "cl100k_base": GPT-4/Claude tokenizer (100,256 tokens)
                - "p50k_base": Codex tokenizer (50,257 tokens)
        """
        if not TIKTOKEN_AVAILABLE:
            raise ImportError(
                "tiktoken is required for subword tokenization. "
                "Install with: pip install tiktoken"
            )
        
        self.model = model
        self.encoding = tiktoken.get_encoding(model)
        self.vocab_size = self.encoding.n_vocab
        
        # For compatibility with CharTokenizer interface
        self.stoi = None  # Not used for subword
        self.itos = None  # Not used for subword
    
    def encode(self, text: Union[str, torch.Tensor]) -> torch.Tensor:
        """Encode text to token IDs."""
        if isinstance(text, torch.Tensor):
            text = self.decode(text)
        
        token_ids = self.encoding.encode(text, allowed_special="all")
        return torch.tensor(token_ids, dtype=torch.long)
    
    def decode(self, token_ids: torch.Tensor) -> str:
        """Decode token IDs back to text."""
        if isinstance(token_ids, torch.Tensor):
            ids = token_ids.tolist()
        else:
            ids = token_ids
        
        ids = [i for i in ids if i < self.vocab_size]
        return self.encoding.decode(ids)


class WordTokenizer:
    """Word-level tokenizer (whitespace + punctuation splitting)."""
    
    def __init__(self, text: str):
        # Split on whitespace and punctuation, keeping both
        words = re.findall(r'\S+', text)  # Non-whitespace sequences
        unique_words = sorted(list(set(words)))
        
        self.stoi = {word: i for i, word in enumerate(unique_words)}
        self.itos = {i: word for word, i in self.stoi.items()}
        self.vocab_size = len(unique_words)
    
    def encode(self, text: str) -> torch.Tensor:
        """Encode text to word token IDs."""
        words = re.findall(r'\S+', text)
        idxs = [self.stoi.get(word, 0) for word in words]  # Use 0 for unknown
        return torch.tensor(idxs, dtype=torch.long)
    
    def decode(self, token_ids: torch.Tensor) -> str:
        """Decode word token IDs back to text."""
        words = [self.itos.get(int(i), "<UNK>") for i in token_ids]
        return " ".join(words)


class MultiTokenizer:
    """
    Multi-level tokenizer that provides character, subword, and word tokenizations.
    
    All tokenizations operate on the same text, providing different granularities.
    """
    
    def __init__(
        self,
        text: str,
        use_char: bool = True,
        use_subword: bool = True,
        use_word: bool = True,
        subword_model: str = "gpt2",
    ):
        """
        Args:
            text: Training text for building vocabularies
            use_char: Enable character-level tokenization
            use_subword: Enable subword-level tokenization (BPE)
            use_word: Enable word-level tokenization
            subword_model: tiktoken model name
        """
        self.use_char = use_char
        self.use_subword = use_subword
        self.use_word = use_word
        
        # Initialize tokenizers
        self.char_tokenizer = None
        self.subword_tokenizer = None
        self.word_tokenizer = None
        
        if use_char:
            self.char_tokenizer = CharTokenizer(text)
            print(f"[MultiTokenizer] Character vocab size: {self.char_tokenizer.vocab_size}")
        
        if use_subword:
            if not TIKTOKEN_AVAILABLE:
                print("[MultiTokenizer] WARNING: tiktoken not available, disabling subword tokenization")
                self.use_subword = False
            else:
                self.subword_tokenizer = SubwordTokenizer(model=subword_model)
                print(f"[MultiTokenizer] Subword vocab size: {self.subword_tokenizer.vocab_size}")
        
        if use_word:
            self.word_tokenizer = WordTokenizer(text)
            print(f"[MultiTokenizer] Word vocab size: {self.word_tokenizer.vocab_size}")
        
        # Combined vocab size (sum of all levels)
        self.vocab_size = sum([
            self.char_tokenizer.vocab_size if self.char_tokenizer else 0,
            self.subword_tokenizer.vocab_size if self.subword_tokenizer else 0,
            self.word_tokenizer.vocab_size if self.word_tokenizer else 0,
        ])
        
        # Individual vocab sizes for model initialization
        self.char_vocab_size = self.char_tokenizer.vocab_size if self.char_tokenizer else 0
        self.subword_vocab_size = self.subword_tokenizer.vocab_size if self.subword_tokenizer else 0
        self.word_vocab_size = self.word_tokenizer.vocab_size if self.word_tokenizer else 0
    
    def encode_all(self, text: str) -> Dict[str, torch.Tensor]:
        """
        Encode text at all enabled tokenization levels.
        
        Returns:
            Dict with keys: 'char', 'subword', 'word' (only enabled ones)
        """
        result = {}
        
        if self.use_char and self.char_tokenizer:
            result['char'] = self.char_tokenizer.encode(text)
        
        if self.use_subword and self.subword_tokenizer:
            result['subword'] = self.subword_tokenizer.encode(text)
        
        if self.use_word and self.word_tokenizer:
            result['word'] = self.word_tokenizer.encode(text)
        
        return result
    
    def decode_all(self, tokenizations: Dict[str, torch.Tensor]) -> Dict[str, str]:
        """
        Decode all tokenization levels back to text.
        
        Args:
            tokenizations: Dict with 'char', 'subword', 'word' keys
        
        Returns:
            Dict of decoded strings
        """
        result = {}
        
        if 'char' in tokenizations and self.char_tokenizer:
            result['char'] = self.char_tokenizer.decode(tokenizations['char'])
        
        if 'subword' in tokenizations and self.subword_tokenizer:
            result['subword'] = self.subword_tokenizer.decode(tokenizations['subword'])
        
        if 'word' in tokenizations and self.word_tokenizer:
            result['word'] = self.word_tokenizer.decode(tokenizations['word'])
        
        return result


def make_multi_splits(
    encoded_dict: Dict[str, torch.Tensor],
    block_size: int,
    split_ratio=(0.95, 0.05)
) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor], callable]:
    """
    Create train/val splits for multi-tokenization data.
    
    Args:
        encoded_dict: Dict of encoded sequences per tokenization level
        block_size: Context window size
        split_ratio: (train, val) ratio
    
    Returns:
        (train_dict, val_dict, get_batch)
    """
    train_dict = {}
    val_dict = {}
    
    for level, encoded in encoded_dict.items():
        n = encoded.size(0)
        n_train = int(split_ratio[0] * n)
        train_dict[level] = encoded[:n_train]
        val_dict[level] = encoded[n_train:]
    
    def get_batch(data_dict: Dict[str, torch.Tensor], batch_size: int, device: torch.device):
        """
        Get batch for all tokenization levels.
        
        Returns:
            (x_dict, y_dict) where each dict has 'char', 'subword', 'word' keys
        """
        x_dict = {}
        y_dict = {}
        
        # Sample random starting positions (use first available level for consistency)
        first_level = list(data_dict.keys())[0]
        n = data_dict[first_level].size(0)
        ix = torch.randint(0, n - block_size - 1, (batch_size,))
        
        for level, data_ids in data_dict.items():
            x = torch.stack([data_ids[i:i + block_size] for i in ix])
            y = torch.stack([data_ids[i + 1:i + 1 + block_size] for i in ix])
            x_dict[level] = x.to(device)
            y_dict[level] = y.to(device)
        
        return x_dict, y_dict
    
    return train_dict, val_dict, get_batch

