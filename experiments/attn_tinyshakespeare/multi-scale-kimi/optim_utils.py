"""
Optimizer utilities for Multi-Scale Kimi.

Includes Muon optimizer setup for 2D parameters (attention weights)
and AdamW for other parameters.
"""

import torch


def muon_param_groups(model, lr: float, wd: float,
                      momentum: float = 0.95, nesterov: bool = True,
                      ns_coeff=(3.4445, -4.775, 2.0315),
                      eps: float = 1e-7, ns_steps: int = 5,
                      adjust: str = "match_rms_adamw"):
    """
    Split parameters into 2D (for Muon) and others (for AdamW).
    
    Muon is specialized for 2D parameters (attention weights, embeddings).
    AdamW is used for 1D parameters (biases, scalars).
    """
    two_d, others = [], []
    for _, p in model.named_parameters():
        if p.ndim == 2:
            two_d.append(p)
        else:
            others.append(p)

    muon = None
    if len(two_d) > 0 and hasattr(torch.optim, 'Muon'):
        muon = torch.optim.Muon(
            two_d,
            lr=lr,
            weight_decay=wd,
            momentum=momentum,
            nesterov=nesterov,
            ns_coefficients=ns_coeff,
            eps=eps,
            ns_steps=ns_steps,
            adjust_lr_fn=adjust,
        )

    adamw = torch.optim.AdamW(others, lr=lr, weight_decay=wd) if len(others) > 0 else None
    return muon, adamw

