"""
Demo script showing character-level language modeling in action.
"""

import torch
from .data import load_tiny_shakespeare, CharTokenizer

def demo_char_level():
    print("=" * 70)
    print("CHARACTER-LEVEL LANGUAGE MODELING DEMO")
    print("=" * 70)
    
    # Load data
    data_dir = "/Users/robbiepasquale/dev/exp/experiments/attn_tinyshakespeare/run/data"
    text_all, text_test = load_tiny_shakespeare(data_dir)
    tokenizer = CharTokenizer(text_all + text_test)
    
    print(f"\n📊 Vocabulary Statistics:")
    print(f"   Total unique characters: {tokenizer.vocab_size}")
    print(f"   Characters: {''.join(sorted(tokenizer.stoi.keys()))}")
    
    # Show example encoding
    sample_text = "First Citizen:\nBefore we proceed any further, hear me speak."
    print(f"\n📝 Example Text:")
    print(f"   '{sample_text}'")
    
    encoded = tokenizer.encode(sample_text)
    print(f"\n🔢 Encoded as Token IDs:")
    print(f"   {encoded.tolist()[:30]}... (showing first 30)")
    
    # Show character-by-character prediction task
    print(f"\n🎯 What the Model Learns:")
    print(f"   The model learns to predict the NEXT character given previous characters:")
    print()
    
    for i in range(min(20, len(sample_text) - 1)):
        context = sample_text[:i+1]
        next_char = sample_text[i+1]
        context_tokens = tokenizer.encode(context)
        next_token = tokenizer.stoi[next_char]
        
        print(f"   Context: '{context[-15:]:>15}' → Predict: '{next_char}' (token {next_token:>2})")
    
    # Show what good generation looks like
    print(f"\n✨ When Trained, the Model Can Generate:")
    print(f"   - Character by character (autoregressively)")
    print(f"   - Maintaining Shakespearean style")
    print(f"   - Proper punctuation, capitalization, and line breaks")
    print(f"   - All from just 65 characters!")
    
    # Show advantages
    print(f"\n💡 Advantages of Character-Level Models:")
    print(f"   ✅ Small vocabulary (65 vs 50k+ for word-level)")
    print(f"   ✅ Can generate ANY word (no out-of-vocabulary issues)")
    print(f"   ✅ Handles typos, rare words, and made-up words")
    print(f"   ✅ Learns spelling, punctuation, and formatting")
    print(f"   ✅ Can generate code, poetry, or any text format")
    
    print(f"\n📈 Training Process:")
    print(f"   - Input:  'First Citizen:\nBefore we proceed'")
    print(f"   - Target: 'irst Citizen:\nBefore we proceed '")
    print(f"   - Model predicts probabilities over 65 characters")
    print(f"   - Loss: Cross-entropy between predicted and actual next character")
    
    print("\n" + "=" * 70)

if __name__ == "__main__":
    demo_char_level()

