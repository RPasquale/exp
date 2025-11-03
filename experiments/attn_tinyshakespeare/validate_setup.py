#!/usr/bin/env python3
"""
Validation script to verify all components are properly set up.
Run with: uv run python attn_tinyshakespeare/validate_setup.py
"""

import sys
import os

def check_imports():
    """Check all critical imports work"""
    print("Checking imports...")
    try:
        from attn_tinyshakespeare.train import train_run, get_device
        from attn_tinyshakespeare.sweep import run_sweep
        from attn_tinyshakespeare.grpo_trainer import GRPOTrainerLM, GRPOConfig
        from attn_tinyshakespeare.reward_metrics import (
            compute_bleu_score, compute_rouge_l, compute_perplexity_reward,
            compute_distinct_n, compute_meteor_like, compute_cider_like
        )
        from attn_tinyshakespeare.policy_router import PolicyRouter
        from attn_tinyshakespeare.mixture_training import MixtureConfig, ExpertConfig
        from attn_tinyshakespeare.bo import TinyGP, ei, acq_opt
        from attn_tinyshakespeare.optim_utils import muon_param_groups
        from attn_tinyshakespeare.logging_utils import setup_logger
        from attn_tinyshakespeare.data import load_tiny_shakespeare, CharTokenizer
        from attn_tinyshakespeare.model import TinyShakespeareTransformer
        print("✓ All imports successful")
        return True
    except Exception as e:
        print(f"✗ Import error: {e}")
        return False

def check_device():
    """Check device detection"""
    print("\nChecking device detection...")
    try:
        from attn_tinyshakespeare.train import get_device
        device = get_device()
        print(f"✓ Device detected: {device}")
        return True
    except Exception as e:
        print(f"✗ Device detection error: {e}")
        return False

def check_file_structure():
    """Check all required files exist"""
    print("\nChecking file structure...")
    required_files = [
        'model.py', 'data.py', 'train.py', 'grpo_trainer.py',
        'reward_metrics.py', 'policy_router.py', 'mixture_training.py',
        'bo.py', 'sweep.py', 'mixture_sweep.py', 'optim_utils.py',
        'logging_utils.py', 'viz.py', 'ablation_runner.py'
    ]
    
    base_dir = os.path.dirname(os.path.abspath(__file__))
    missing = []
    for f in required_files:
        path = os.path.join(base_dir, f)
        if not os.path.exists(path):
            missing.append(f)
    
    if missing:
        print(f"✗ Missing files: {missing}")
        return False
    else:
        print(f"✓ All {len(required_files)} required files present")
        return True

def main():
    print("=" * 60)
    print("Validating Experiments Setup")
    print("=" * 60)
    
    results = []
    results.append(("File Structure", check_file_structure()))
    results.append(("Imports", check_imports()))
    results.append(("Device Detection", check_device()))
    
    print("\n" + "=" * 60)
    print("Validation Summary")
    print("=" * 60)
    for name, passed in results:
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"{name:20s} {status}")
    
    all_passed = all(r[1] for r in results)
    if all_passed:
        print("\n✓ Setup validation complete! Ready to run experiments.")
        return 0
    else:
        print("\n✗ Some checks failed. Please review errors above.")
        return 1

if __name__ == "__main__":
    # Ensure the package root is importable when executed as a script
    exp_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if exp_dir not in sys.path:
        sys.path.insert(0, exp_dir)

    sys.exit(main())
