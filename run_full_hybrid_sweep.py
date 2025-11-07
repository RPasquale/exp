#!/usr/bin/env python3
"""
Run full hybrid BO+MCTS sweep for BOTH character-level and subword tokenization.
Both searches optimize the SAME KDA:MLA ratio space, allowing comparison.
"""

import os
import argparse
from typing import Dict, Tuple

from experiments.attn_tinyshakespeare.kimi_hybrid_sweep import run_hybrid_sweep


def main():
    parser = argparse.ArgumentParser(description="Full Hybrid BO+MCTS Sweep - Both Tokenizations")
    parser.add_argument("--out", type=str, default="/Users/robbiepasquale/dev/exp/experiments/attn_tinyshakespeare/run",
                       help="Output directory")
    parser.add_argument("--wandb_project", type=str, default="kimi-full-hybrid-sweep",
                       help="Base WandB project name")
    parser.add_argument("--n_iterations", type=int, default=50,
                       help="Number of hybrid search iterations per tokenization")
    parser.add_argument("--kda_ratios", type=int, nargs="+", default=[1, 2, 3, 4, 5, 6],
                       help="KDA:MLA ratios to explore (SAME for both tokenizations)")
    parser.add_argument("--bo_init_per_ratio", type=int, default=3,
                       help="Initial BO trials per KDA ratio")
    parser.add_argument("--max_steps", type=int, default=10000,
                       help="Maximum training steps per trial")
    parser.add_argument("--eval_interval", type=int, default=100,
                       help="Evaluation interval")
    parser.add_argument("--early_stopping_patience", type=int, default=50,
                       help="Early stopping patience")
    parser.add_argument("--grpo_weight", type=float, default=0.3,
                       help="GRPO loss weight")
    parser.add_argument("--grpo_interval", type=int, default=30,
                       help="GRPO update interval")
    parser.add_argument("--grpo_metrics", type=str, nargs="+",
                       default=["perplexity", "diversity", "length"],
                       help="GRPO metrics")
    parser.add_argument("--subword_model", type=str, default="gpt2",
                       choices=["gpt2", "cl100k_base", "p50k_base"],
                       help="Subword tokenizer model")
    parser.add_argument("--skip_char", action="store_true",
                       help="Skip character-level tokenization")
    parser.add_argument("--skip_subword", action="store_true",
                       help="Skip subword tokenization")
    
    args = parser.parse_args()
    
    print(f"\n{'='*60}")
    print(f"Full Hybrid BO+MCTS Sweep - Both Tokenizations")
    print(f"Both searches explore the SAME KDA:MLA ratio space")
    print(f"{'='*60}")
    print(f"Output: {args.out}")
    print(f"Base WandB Project: {args.wandb_project}")
    print(f"Iterations per tokenization: {args.n_iterations}")
    print(f"KDA:MLA ratios (SAME for both): {args.kda_ratios}")
    print(f"BO init per ratio: {args.bo_init_per_ratio}")
    print(f"Subword model: {args.subword_model}")
    print(f"{'='*60}\n")
    
    os.makedirs(args.out, exist_ok=True)
    
    results = {}
    
    # Run character-level tokenization search
    if not args.skip_char:
        print(f"\n{'='*60}")
        print(f"PHASE 1: Character-Level Tokenization Search")
        print(f"{'='*60}\n")
        
        char_config, char_loss = run_hybrid_sweep(
            output_dir=os.path.join(args.out, "char_level"),
            base_config=None,
            n_iterations=args.n_iterations,
            kda_ratio_options=tuple(args.kda_ratios),
            bo_init_per_ratio=args.bo_init_per_ratio,
            max_steps=args.max_steps,
            eval_interval=args.eval_interval,
            use_grpo=True,
            grpo_weight=args.grpo_weight,
            grpo_interval=args.grpo_interval,
            grpo_metrics=args.grpo_metrics,
            early_stopping_patience=args.early_stopping_patience,
            wandb_project=f"{args.wandb_project}-char",
            use_subword_tokenization=False,
        )
        
        results['char'] = {
            'config': char_config,
            'loss': char_loss,
            'tokenization': 'character-level',
            'vocab_size': 65,
        }
        
        print(f"\n[Char] Best validation loss: {char_loss:.4f}")
        print(f"[Char] Best KDA:MLA ratio: {char_config.get('kda_ratio', 'N/A')}:1")
    
    # Run subword tokenization search
    if not args.skip_subword:
        print(f"\n{'='*60}")
        print(f"PHASE 2: Subword Tokenization Search ({args.subword_model})")
        print(f"{'='*60}\n")
        
        subword_config, subword_loss = run_hybrid_sweep(
            output_dir=os.path.join(args.out, "subword"),
            base_config=None,
            n_iterations=args.n_iterations,
            kda_ratio_options=tuple(args.kda_ratios),  # SAME ratios
            bo_init_per_ratio=args.bo_init_per_ratio,
            max_steps=args.max_steps,
            eval_interval=args.eval_interval,
            use_grpo=True,
            grpo_weight=args.grpo_weight,
            grpo_interval=args.grpo_interval,
            grpo_metrics=args.grpo_metrics,
            early_stopping_patience=args.early_stopping_patience,
            wandb_project=f"{args.wandb_project}-subword",
            use_subword_tokenization=True,
            subword_model=args.subword_model,
        )
        
        vocab_size_map = {"gpt2": 50257, "cl100k_base": 100256, "p50k_base": 50257}
        results['subword'] = {
            'config': subword_config,
            'loss': subword_loss,
            'tokenization': f'subword-{args.subword_model}',
            'vocab_size': vocab_size_map.get(args.subword_model, 50257),
        }
        
        print(f"\n[Subword] Best validation loss: {subword_loss:.4f}")
        print(f"[Subword] Best KDA:MLA ratio: {subword_config.get('kda_ratio', 'N/A')}:1")
    
    # Compare results
    print(f"\n{'='*60}")
    print(f"COMPARISON: Both Tokenizations")
    print(f"{'='*60}\n")
    
    if not args.skip_char and not args.skip_subword:
        print(f"Character-level tokenization:")
        print(f"  Best loss: {results['char']['loss']:.4f}")
        print(f"  Best KDA:MLA ratio: {results['char']['config'].get('kda_ratio', 'N/A')}:1")
        print(f"  Vocab size: {results['char']['vocab_size']}")
        print(f"  Best config: lr={results['char']['config'].get('lr', 0):.2e}, "
              f"embed={results['char']['config'].get('embed_dim', 0)}, "
              f"depth={results['char']['config'].get('depth', 0)}")
        
        print(f"\nSubword tokenization ({args.subword_model}):")
        print(f"  Best loss: {results['subword']['loss']:.4f}")
        print(f"  Best KDA:MLA ratio: {results['subword']['config'].get('kda_ratio', 'N/A')}:1")
        print(f"  Vocab size: {results['subword']['vocab_size']}")
        print(f"  Best config: lr={results['subword']['config'].get('lr', 0):.2e}, "
              f"embed={results['subword']['config'].get('embed_dim', 0)}, "
              f"depth={results['subword']['config'].get('depth', 0)}")
        
        # Check if same KDA ratio was optimal
        char_kda = results['char']['config'].get('kda_ratio')
        subword_kda = results['subword']['config'].get('kda_ratio')
        if char_kda == subword_kda:
            print(f"\n[OK] Same optimal KDA:MLA ratio ({char_kda}:1) for both tokenizations!")
        else:
            print(f"\n[WARN] Different optimal KDA:MLA ratios:")
            print(f"  Character-level: {char_kda}:1")
            print(f"  Subword: {subword_kda}:1")
    
    print(f"\n{'='*60}")
    print(f"Full Hybrid Sweep Complete!")
    print(f"Check WandB projects:")
    if not args.skip_char:
        print(f"  - Character-level: {args.wandb_project}-char")
    if not args.skip_subword:
        print(f"  - Subword: {args.wandb_project}-subword")
    print(f"{'='*60}\n")
    
    return results


if __name__ == "__main__":
    main()
