import math
import random
import os
from dataclasses import dataclass
from typing import List, Tuple
from collections import Counter, defaultdict

import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoTokenizer
from tqdm import tqdm


# ============================================================
# Config – small and fast for CPU / MPS / CUDA
# ============================================================
@dataclass
class Config:
    model_name: str = "gpt2"
    vocab_topk: int = 1024
    max_seq_len: int = 64
    latent_len: int = 8
    d_model: int = 128
    nhead: int = 4
    n_layers_rep: int = 2
    n_layers_dyn: int = 1
    unroll_K: int = 5
    gamma: float = 0.99
    batch_size: int = 16
    learning_rate: float = 2e-4
    weight_decay: float = 1e-4
    replay_size: int = 5000
    train_steps: int = 1000
    rollout_steps: int = 20
    sims_per_move: int = 20
    expand_topk: int = 16
    train_samples: int = 1000
    eval_samples: int = 50
    eval_steps: int = 20
    pi_label_smoothing: float = 0.05

    # Device
    device: str = (
        "mps" if torch.backends.mps.is_available()
        else "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    # ===== Dr.GRPO aux training =====
    drgrpo_every: int = 10      # run 1 Dr.GRPO step every N MuZero steps
    drgrpo_batch: int = 8       # contexts per Dr.GRPO update
    drgrpo_G: int = 4           # rollouts per context
    drgrpo_T: int = 8           # rollout length (tokens)
    drgrpo_clip: float = 0.2    # PPO clip epsilon

    # Aux RL sampling / regularization
    aux_temp: float = 1.0       # >1.0 increases exploration, e.g. 1.2
    aux_entropy_coef: float = 1e-3

    # Debug controls
    debug_level: int = 1        # 0 = quiet, 1 = summary per aux step, 2 = verbose per ctx
    debug_every: int = 10       # log verbose every N aux steps
    seed: int = 0


CFG = Config()
print(f"Running on device: {CFG.device}")


# ============================================================
# Helpers
# ============================================================
def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def topk_by_frequency(tokenized, tok, k):
    cnt = Counter()
    for ids in tokenized:
        cnt.update(ids)
    bad = {tok.eos_token_id} if tok.eos_token_id is not None else set()
    freq = [(tid, c) for tid, c in cnt.items() if tid not in bad]
    freq.sort(key=lambda x: x[1], reverse=True)
    return [tid for tid, _ in freq[:k]]

def grad_summary(model: nn.Module):
    total_norm = 0.0
    count_nonzero = 0
    for p in model.parameters():
        if p.grad is not None:
            g = p.grad.detach()
            total_norm += g.norm().item()
            count_nonzero += (g.abs() > 0).sum().item()
    return total_norm, count_nonzero


def make_pi_target(gt_token: int, allowed_lookup: dict, num_allowed: int, smoothing: float) -> List[float]:
    """Return a smoothed one-hot distribution over allowed tokens."""
    if gt_token not in allowed_lookup:
        raise ValueError(f"Ground-truth token {gt_token} not present in allowed vocabulary.")
    target = [0.0] * num_allowed
    idx = allowed_lookup[gt_token]
    if smoothing > 0 and num_allowed > 1:
        off = smoothing / (num_allowed - 1)
        for i in range(num_allowed):
            target[i] = off
        target[idx] = max(0.0, 1.0 - smoothing)
    else:
        target[idx] = 1.0
    return target


# ============================================================
# Simple environment: predict next token → reward 1 if correct
# ============================================================
class NextTokenEnv:
    def __init__(self, token_ids: List[int], vocab_allowed: List[int], max_seq_len: int):
        self.ids = token_ids
        self.allowed = vocab_allowed
        self.max_seq_len = max_seq_len
        center = len(self.ids) // 2
        if center == 0 and len(self.ids) > 1:
            center = 1
        self.pos = min(max_seq_len // 2, center)
        self.pos = min(self.pos, max(len(self.ids) - 1, 0))

    def get_obs(self) -> List[int]:
        s = max(0, self.pos - self.max_seq_len)
        return self.ids[s:self.pos]

    def step(self, action_id: int):
        if self.pos >= len(self.ids) - 1:
            return 0, True
        gt = self.ids[self.pos]
        r = 1 if action_id == gt else 0
        self.pos += 1
        return r, self.pos >= len(self.ids) - 1


# ============================================================
# Transformer MuZero model (tiny)
# ============================================================
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=2048):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):  # (B,L,D)
        return x + self.pe[:, :x.size(1)]


class TransformerMuZero(nn.Module):
    def __init__(self, vocab_size, d_model, nhead, n_layers_rep, n_layers_dyn, latent_len, max_obs_tokens):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.latent_len = latent_len
        self.cls = nn.Parameter(torch.randn(1, 1, d_model))
        self.tok_embed = nn.Embedding(vocab_size, d_model)
        self.pos_rep = PositionalEncoding(d_model, max_obs_tokens + 1)
        enc_layer = nn.TransformerEncoderLayer(d_model, nhead, 4 * d_model, batch_first=True, norm_first=True)
        self.rep = nn.TransformerEncoder(enc_layer, num_layers=n_layers_rep)

        self.action_embed = nn.Embedding(vocab_size, d_model)
        self.pos_dyn = PositionalEncoding(d_model, latent_len + 2)
        dyn_layer = nn.TransformerEncoderLayer(d_model, nhead, 4 * d_model, batch_first=True, norm_first=True)
        self.dyn = nn.TransformerEncoder(dyn_layer, num_layers=n_layers_dyn)

        self.head_policy = nn.Linear(d_model, vocab_size)
        self.head_value  = nn.Sequential(nn.Linear(d_model, d_model), nn.ReLU(), nn.Linear(d_model, 1))
        self.head_reward = nn.Sequential(nn.Linear(d_model, d_model), nn.ReLU(), nn.Linear(d_model, 1))

    def h(self, obs):  # (B,T)
        B = obs.size(0)
        x = self.tok_embed(obs)
        cls = self.cls.expand(B, 1, -1)
        x = torch.cat([cls, x], dim=1)
        x = self.pos_rep(x)
        x = self.rep(x)
        s0 = x[:, : 1 + self.latent_len, :]
        if s0.size(1) < 1 + self.latent_len:
            pad = torch.zeros(B, 1 + self.latent_len - s0.size(1), self.d_model, device=x.device)
            s0 = torch.cat([s0, pad], 1)
        return s0

    def g(self, s_prev, a):
        a_tok = self.action_embed(a).unsqueeze(1)
        x = torch.cat([s_prev, a_tok], dim=1)
        x = self.pos_dyn(x)
        x = self.dyn(x)
        cls = x[:, :1]
        r = self.head_reward(cls).squeeze(-1).squeeze(1)
        s_next = x[:, : 1 + self.latent_len]
        return r, s_next

    def f(self, s):
        cls = s[:, :1]
        p = self.head_policy(cls).squeeze(1)
        v = self.head_value(cls).squeeze(-1).squeeze(1)
        return p, v


# ============================================================
# Minimal “MCTS” (stochastic sampling over allowed)
# ============================================================
@torch.no_grad()
def run_mcts(net, s_root, allowed, cfg, sample: bool = False):
    p_logits, _ = net.f(s_root)
    p_logits = p_logits.squeeze(0)
    p_allowed = p_logits.index_select(0, allowed)
    probs = F.softmax(p_allowed, dim=-1)
    if sample and probs.numel() > 0:
        a_idx = torch.multinomial(probs, 1).item()
    else:
        a_idx = torch.argmax(probs).item()
    action = allowed[a_idx].item()
    return action, probs.tolist()


# ============================================================
# Replay buffer
# ============================================================
class Replay:
    def __init__(self, cap):
        self.buf = []
        self.cap = cap
    def add(self, x):
        if len(self.buf) >= self.cap:
            self.buf.pop(0)
        self.buf.append(x)
    def sample(self, bs):
        return random.sample(self.buf, bs)
    def __len__(self):
        return len(self.buf)


# ============================================================
# MuZero training utilities
# ============================================================
def muzero_loss(batch, net, cfg, allowed):
    B = len(batch)
    device = cfg.device
    maxlen = max(len(x["obs"]) for x in batch)
    obs = torch.full((B, min(cfg.max_seq_len, maxlen)), 0, dtype=torch.long, device=device)
    for i, x in enumerate(batch):
        toks = x["obs"][-cfg.max_seq_len:]
        obs[i, -len(toks):] = torch.tensor(toks, device=device)
    s = net.h(obs)
    v_loss, r_loss, p_loss = 0, 0, 0
    for k in range(cfg.unroll_K):
        a = torch.tensor(
            [x["actions"][k] if k < len(x["actions"]) else 0 for x in batch],
            device=device, dtype=torch.long
        )
        r_pred, s = net.g(s, a)
        p_pred, v_pred = net.f(s)
        r_true = torch.tensor(
            [x["rewards"][k] if k < len(x["rewards"]) else 0 for x in batch],
            device=device, dtype=torch.float
        )
        r_loss += F.mse_loss(r_pred, r_true)
        v_true = torch.tensor([
            sum((cfg.gamma ** i) * x["rewards"][k+i] for i in range(min(2, len(x["rewards"]) - k)))
            for x in batch
        ], device=device, dtype=torch.float)
        v_loss += F.mse_loss(v_pred, v_true)
        p_allowed = p_pred.index_select(1, allowed)
        pi_targets = torch.tensor(
            [x["mcts_pi"][k] if k < len(x["mcts_pi"]) else [0]*len(allowed)
             for x in batch], device=device, dtype=torch.float
        )
        logp = F.log_softmax(p_allowed, dim=-1)
        p_loss += -(pi_targets * logp).sum(dim=-1).mean()
    return (v_loss + r_loss + p_loss) / cfg.unroll_K


# ============================================================
# Dr.GRPO auxiliary training (PPO-style, with debug)
# ============================================================
def drgrpo_step(
    net, opt,
    tokenized: List[List[int]],
    allowed: torch.Tensor,
    allowed_set: set,
    tok,
    cfg: Config,
    step_idx: int
):
    """
    Dr.GRPO aux step:
      - For each context j, sample G rollouts of length T using current policy.
      - Reward = sum(correct next tokens), centered A_i = R_i - mean(R_j).
      - PPO-clipped objective on token-level logp ratios.
      - No length/std normalization; no KL.
      - Detailed logging of counts/returns/advantages/token terms/grad.
    """
    device = cfg.device
    net.train()
    opt.zero_grad(set_to_none=True)

    # ----- Precompute global->local action mapping for speed/robustness
    # allowed: Tensor [A]; build dict {global_id:int -> local_index:int}
    allowed_cpu = allowed.detach().cpu().tolist()
    gl2loc = {int(a): i for i, a in enumerate(allowed_cpu)}

    # 1) sample contexts
    contexts = []
    for _ in range(cfg.drgrpo_batch):
        seq = random.choice(tokenized)
        # find actionable start
        pos = len(seq) // 2
        pos = min(max(cfg.max_seq_len // 2, 1), max(len(seq)-1, 1), pos)
        while pos < len(seq) - 1 and seq[pos] not in allowed_set:
            pos += 1
        contexts.append((seq, pos))

    # 2) collect rollouts
    # For each context: list of groups; each group is a list of per-step (obs_tokens, a_global, logp_old, r)
    batch_groups = []
    totals_actionable_steps = 0
    totals_tokens = 0

    for (seq, start_pos) in contexts:
        ctx_groups = []
        for _ in range(cfg.drgrpo_G):
            pos = start_pos
            traj = []
            for t in range(cfg.drgrpo_T):
                if pos >= len(seq) - 1: break
                gt = seq[pos]
                if gt not in allowed_set:
                    pos += 1
                    continue
                obs_tokens = seq[max(0, pos-cfg.max_seq_len):pos]
                obs_t = torch.tensor([obs_tokens], device=device, dtype=torch.long)
                s = net.h(obs_t)
                with torch.no_grad():
                    p_logits, _ = net.f(s)              # (1,V)
                    p_allowed = p_logits.index_select(1, allowed)  # (1,A)
                    if cfg.aux_temp != 1.0:
                        p_allowed = p_allowed / cfg.aux_temp
                    probs = F.softmax(p_allowed, dim=-1)
                    a_local = torch.multinomial(probs, 1).item()
                    logp_old = torch.log(probs[0, a_local] + 1e-12).item()
                    a_global = int(allowed[a_local].item())
                r = 1 if a_global == gt else 0
                traj.append((obs_tokens, a_global, logp_old, r))
                totals_actionable_steps += 1
                pos += 1
            ctx_groups.append(traj)
            totals_tokens += len(traj)
        batch_groups.append(ctx_groups)

    # 3) compute centered advantages
    centered_adv = []
    per_ctx_returns = []
    for ctx_groups in batch_groups:
        returns = [sum(r for *_, r in traj) for traj in ctx_groups]
        per_ctx_returns.append(returns)
        if len(returns) == 0:
            centered_adv.append([])
            continue
        mean_R = sum(returns) / len(returns) if returns else 0.0
        A = [R - mean_R for R in returns]
        centered_adv.append(A)

    # 4) PPO loss over tokens
    losses = []
    ent_terms = []
    token_terms_count = 0

    for ctx_idx, ctx_groups in enumerate(batch_groups):
        A_list = centered_adv[ctx_idx]
        if not A_list:
            continue
        for traj, A in zip(ctx_groups, A_list):
            if not traj or A == 0.0:
                continue
            A_val = float(A)  # keep on CPU for debug prints
            for (obs_tokens, a_global, logp_old, r) in traj:
                if a_global not in gl2loc:
                    continue
                obs_t = torch.tensor([obs_tokens], device=device, dtype=torch.long)
                s = net.h(obs_t)
                p_logits, _ = net.f(s)
                p_allowed = p_logits.index_select(1, allowed)  # (1,A)
                if cfg.aux_temp != 1.0:
                    p_allowed = p_allowed / cfg.aux_temp
                probs = F.softmax(p_allowed, dim=-1)
                a_local = gl2loc[a_global]
                logp_new = torch.log(probs[0, a_local] + 1e-12)

                ratio = torch.exp(logp_new - torch.tensor([logp_old], device=device))
                unclipped = ratio * A_val
                clipped = torch.clamp(ratio, 1 - cfg.drgrpo_clip, 1 + cfg.drgrpo_clip) * A_val
                losses.append(-torch.min(unclipped, clipped))
                token_terms_count += 1

                if cfg.aux_entropy_coef > 0:
                    ent = -(probs * (probs.clamp_min(1e-12).log())).sum()
                    ent_terms.append(ent)

    if len(losses) == 0:
        if cfg.debug_level >= 1:
            # Basic summary when nothing contributed
            flat_returns = [r for ret in per_ctx_returns for r in ret]
            if len(flat_returns) == 0:
                print(f"[Dr.GRPO] skip: no returns (contexts={len(contexts)}) | "
                      f"actionable_steps={totals_actionable_steps}, token_terms=0")
            else:
                mr = sum(flat_returns)/len(flat_returns)
                sr = (sum((x-mr)**2 for x in flat_returns)/max(1,len(flat_returns)))**0.5
                print(f"[Dr.GRPO] skip: token_terms=0 | returns mean={mr:.3f} std={sr:.3f} "
                      f"min={min(flat_returns):.3f} max={max(flat_returns):.3f} "
                      f"actionable_steps={totals_actionable_steps}")
        return 0.0

    aux_loss = torch.stack(losses).mean()
    if ent_terms:
        aux_loss = aux_loss - cfg.aux_entropy_coef * torch.stack(ent_terms).mean()

    aux_loss.backward()
    gnorm, gcount = grad_summary(net)
    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
    opt.step()

    if cfg.debug_level >= 1:
        flat_returns = [r for ret in per_ctx_returns for r in ret]
        mr = sum(flat_returns)/len(flat_returns) if flat_returns else 0.0
        sr = (sum((x-mr)**2 for x in flat_returns)/max(1,len(flat_returns)))**0.5 if flat_returns else 0.0
        if (cfg.debug_level >= 2) and ((step_idx % cfg.debug_every) == 0):
            # print per ctx detail
            for ci, ret in enumerate(per_ctx_returns[:min(3, len(per_ctx_returns))]):
                if not ret: 
                    print(f"[Dr.GRPO dbg] ctx{ci}: no groups")
                else:
                    mean_ci = sum(ret)/len(ret)
                    adv_ci = [r - mean_ci for r in ret]
                    print(f"[Dr.GRPO dbg] ctx{ci}: returns={ret} mean={mean_ci:.2f} adv={['%.2f'%a for a in adv_ci]}")
        print(f"[Dr.GRPO] aux loss={aux_loss.item():.4f} | "
              f"token_terms={token_terms_count} actionable_steps={totals_actionable_steps} "
              f"returns mean={mr:.3f} std={sr:.3f} "
              f"grad_norm={gnorm:.3f} nonzero_grad_elems={int(gcount)}")

    return float(aux_loss.item())


# ============================================================
# Main
# ============================================================
def main():
    cfg = CFG
    set_seed(cfg.seed)

    tok = AutoTokenizer.from_pretrained(cfg.model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    # small dataset
    ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="train[:1%]")
    texts = [t["text"] for t in ds if t["text"]]
    print(f"Loaded {len(texts)} small samples.")

    tokenized = [
        tok(t, truncation=True, max_length=cfg.max_seq_len + 10, add_special_tokens=False)["input_ids"]
        for t in texts if t.strip()
    ]
    min_len = max(cfg.eval_steps + 2, cfg.rollout_steps + 2)
    tokenized = [x for x in tokenized if len(x) > min_len]
    if cfg.train_samples and len(tokenized) > cfg.train_samples:
        tokenized = tokenized[:cfg.train_samples]

    # frequency-based allowed set
    vocab_allowed = topk_by_frequency(tokenized, tok, cfg.vocab_topk)
    allowed = torch.tensor(vocab_allowed, device=cfg.device, dtype=torch.long)
    allowed_set = set(vocab_allowed)
    allowed_lookup = {tok_id: idx for idx, tok_id in enumerate(vocab_allowed)}

    net = TransformerMuZero(
        vocab_size=tok.vocab_size,
        d_model=cfg.d_model,
        nhead=cfg.nhead,
        n_layers_rep=cfg.n_layers_rep,
        n_layers_dyn=cfg.n_layers_dyn,
        latent_len=cfg.latent_len,
        max_obs_tokens=cfg.max_seq_len,
    ).to(cfg.device)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    replay = Replay(cfg.replay_size)

    # === selfplay & train ===
    print("Collecting and training ...")
    for step in tqdm(range(cfg.train_steps)):
        # --- Play 1 episode (actionable-only) ---
        seq = random.choice(tokenized)
        env = NextTokenEnv(seq, vocab_allowed, cfg.max_seq_len)

        # advance to actionable start
        while env.pos < len(seq) - 1 and seq[env.pos] not in allowed_set:
            env.pos += 1

        init_obs = env.get_obs()
        acts, rews, pis = [], [], []

        for _ in range(cfg.rollout_steps):
            if env.pos >= len(seq) - 1:
                break
            gt = seq[env.pos]
            if gt not in allowed_set:
                env.pos += 1
                continue

            pi = make_pi_target(gt, allowed_lookup, len(vocab_allowed), cfg.pi_label_smoothing)
            r, done = env.step(gt)
            acts.append(gt)
            rews.append(r)
            pis.append(pi)
            if done:
                break

        if acts:
            replay.add({
                "obs": init_obs,
                "actions": acts[:cfg.unroll_K],
                "rewards": rews[:cfg.unroll_K],
                "mcts_pi": pis[:cfg.unroll_K]
            })

        # --- MuZero update ---
        if len(replay) >= cfg.batch_size:
            batch = replay.sample(cfg.batch_size)
            loss = muzero_loss(batch, net, cfg, allowed)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            if (step + 1) % 20 == 0:
                print(f"[MuZero] step {step + 1}: loss={loss.item():.4f}, replay={len(replay)}")

        # --- Dr.GRPO aux update (every drgrpo_every steps) ---
        if (step + 1) % cfg.drgrpo_every == 0:
            aux = drgrpo_step(
                net, opt, tokenized, allowed, allowed_set, tok, cfg, step_idx=step+1
            )
            # aux logging is inside drgrpo_step

    # quick eval
    print(f"Quick eval on {cfg.eval_samples} samples...")
    accs = []
    with torch.no_grad():
        for _ in range(cfg.eval_samples):
            seq = random.choice(tokenized)
            env = NextTokenEnv(seq, vocab_allowed, cfg.max_seq_len)

            # advance to actionable start
            while env.pos < len(seq) - 1 and env.ids[env.pos] not in allowed_set:
                env.pos += 1

            correct, total = 0, 0
            for _ in range(cfg.eval_steps):
                if env.pos >= len(seq) - 1:
                    break
                gt = env.ids[env.pos]
                if gt not in allowed_set:
                    env.pos += 1
                    continue
                obs_t = torch.tensor([env.get_obs()[-cfg.max_seq_len:]], device=cfg.device)
                s0 = net.h(obs_t)
                a, _ = run_mcts(net, s0, allowed, cfg)
                correct += int(a == gt)
                total += 1
                _, done = env.step(a)
                if done: break
            if total:
                accs.append(correct / total)
    print(f"Mean step accuracy: {sum(accs)/len(accs):.3f}" if accs else "No evaluation episodes produced steps.")


if __name__ == "__main__":
    main()
