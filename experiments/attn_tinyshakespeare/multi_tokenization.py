"""
Multi-Tokenization: Training on Multiple Tokenization Levels Simultaneously

Supports:
- Character-level tokenization
- Subword-level tokenization (BPE)
- Word-level tokenization

All three levels are used simultaneously during training for richer representations.
"""

import re
from typing import Dict, List, Optional, Tuple, Union

import torch

try:
    import tiktoken
    TIKTOKEN_AVAILABLE = True
except ImportError:
    tiktoken = None
    TIKTOKEN_AVAILABLE = False


class WordTokenizer:
    """
    Word-level tokenizer (whitespace + punctuation splitting).
    """
    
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


# Import CharTokenizer and SubwordTokenizer from data.py
from .data import CharTokenizer, SubwordTokenizer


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

