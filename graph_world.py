# wm_world_gnn_all_in_one.py
from __future__ import annotations
import math, random, time, os, argparse, hashlib, json
from dataclasses import dataclass
from typing import Optional, Tuple, Dict, Any, Callable, List
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ----------------------------- Device & utils -----------------------------
def dev():
    if torch.cuda.is_available(): return torch.device("cuda")
    if torch.backends.mps.is_available(): return torch.device("mps")
    return torch.device("cpu")

def init_linear(m):
    if isinstance(m, nn.Linear):
        nn.init.kaiming_uniform_(m.weight, a=math.sqrt(5))
        if m.bias is not None: nn.init.zeros_(m.bias)

def set_seed(seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)

# ----------------------------- Config -----------------------------
@dataclass
class Config:
    # text tokens
    vocab_size: int = 20000
    max_len: int = 256
    pad_id: int = 0

    # action
    continuous_actions: bool = True
    act_dim: int = 4
    action_tanh: bool = True
    action_scale: float = 1.0
    disc_actions: int = 8

    # model
    z_dim: int = 128
    enc_dim: int = 384
    n_heads: int = 6
    n_layers: int = 4
    ff_mult: int = 4

    ssm_state: int = 256
    lstm_hidden: int = 256
    policy_hidden: int = 256
    ctx_hidden: int = 160
    ctx_len: int = 16
    ssm_kernel: str = "s4d"  # "s4d" | "diag"

    # RL & losses
    gamma: float = 0.995
    lam: float = 0.95
    ent_coef: float = 0.01
    vf_coef: float = 0.5

    beta_recon: float = 0.05
    lambda_gan_init: float = 0.05
    lambda_gan_max: float = 0.3
    lambda_gp_init: float = 2.0
    lambda_gp_max: float = 10.0
    lambda_ctx_prior: float = 1e-3
    lambda_model_rl: float = 1.0
    lambda_term: float = 1.0
    lambda_disc: float = 0.1

    # anneal / jitter
    warmup_updates: int = 200
    jitter_ema_beta: float = 0.1
    jitter_downscale: float = 0.5
    jitter_upscale: float = 1.05
    jitter_high: float = 0.15
    jitter_low: float = 0.05

    # imagination
    imagine_horizon: int = 30
    imagine_batch: int = 128

    # optimization
    rollout_len: int = 256
    updates: int = 1000
    lr: float = 3e-4
    grad_clip: float = 1.0
    disc_steps: int = 1
    seed: int = 0
    log_interval: int = 10

    # surprise routing
    surprise_beta: float = 0.1
    surprise_scale: float = 3.0

# ----------------------------- Dataset→Env token helpers -----------------------------
def tok_hash_ids(text: str, vocab_size: int, max_len: int) -> np.ndarray:
    # simple hashing tokenizer; replace with a real tokenizer if desired
    out = []
    for w in text.split()[:max_len]:
        h = int(hashlib.md5(w.encode()).hexdigest(), 16)
        out.append(1 + (h % (vocab_size - 1)))
    out += [0] * max(0, max_len - len(out))
    return np.array(out[:max_len], dtype=np.int64)

# ----------------------------- Base Env + concrete envs -----------------------------
class BaseEnv:
    def reset(self, seed: Optional[int]=None) -> Tuple[np.ndarray, Dict[str, Any]]: raise NotImplementedError
    def step(self, action: Any) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]: raise NotImplementedError
    @property
    def obs_shape(self) -> Tuple[int, ...]: raise NotImplementedError
    def gnn_node_id(self) -> Optional[int]: return None

# Procedural text env (baseline)
class TextTaskEnv(BaseEnv):
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.hd = 128
        self.max_steps = 200
        self.W = None; self.g = None; self.P = None; self.cls = None
        self.t = 0; self.last_obs = None
    @property
    def obs_shape(self): return (self.cfg.max_len,)
    def _mk(self):
        torch.manual_seed(random.randint(0,10_000))
        self.W = F.normalize(torch.randn(self.cfg.vocab_size, self.hd), dim=-1)
        self.g = F.normalize(torch.randn(self.hd), dim=-1)
        if self.cfg.continuous_actions:
            self.P = torch.randn(self.hd, self.cfg.act_dim) / math.sqrt(self.hd)
        else:
            self.cls = torch.randn(self.hd, self.cfg.disc_actions) / math.sqrt(self.hd)
    def _sample_sentence(self):
        logits = self.W @ self.g
        probs = torch.softmax(2.0*logits, dim=-1)
        ids = torch.multinomial(probs, self.cfg.max_len, replacement=True)
        return ids.cpu().numpy().astype(np.int64)
    def reset(self, seed=None):
        if seed is not None: random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        self._mk(); self.t=0; self.last_obs=self._sample_sentence()
        return self.last_obs, {}
    def step(self, action):
        self.t += 1
        obs_ids = torch.tensor(self.last_obs)
        h = self.W[obs_ids].mean(dim=0)
        if self.cfg.continuous_actions:
            a = torch.tensor(action, dtype=torch.float32)
            target = (torch.tanh(h + 0.5*self.g) @ self.P).clamp(-3,3)
            r = 1.0 + (-(a - target).pow(2).mean()).item()/3.0
        else:
            logits = h @ self.cls
            y = int(torch.argmax(logits).item())
            r = 1.0 if int(action)==y else 0.0
        p_term = min(0.02*self.t, 0.5)
        done = (random.random() < p_term) or (self.t >= self.max_steps)
        self.last_obs = self._sample_sentence()
        return self.last_obs, r, done, False, {}

# Hugging Face dataset adapters (lazy import datasets)
def _lazy_load_dataset(name: str, split: str):
    from datasets import load_dataset
    return load_dataset(name, split=split)

class DeepCoderGoldEnv(BaseEnv):
    def __init__(self, cfg: Config, encoder_for_targets: nn.Module, device: torch.device, split="train"):
        self.cfg, self.device = cfg, device
        self.enc = encoder_for_targets.eval().to(device)
        ds = _lazy_load_dataset("PrimeIntellect/deepcoder-gold-standard-solutions", split=split)
        self.rows = [(r.get("prompt",""), r.get("gold_standard_solution","") or "") for r in ds]
        self.rng = random.Random(1234); self.last_obs=None; self.last_idx: Optional[int] = None
    @property
    def obs_shape(self): return (self.cfg.max_len,)
    def _sample_row(self):
        idx = self.rng.randrange(len(self.rows))
        return idx, self.rows[idx]
    def reset(self, seed=None):
        if seed is not None: self.rng.seed(seed)
        idx, (prm, _) = self._sample_row()
        self.last_idx = idx
        self.last_obs = tok_hash_ids(prm, self.cfg.vocab_size, self.cfg.max_len)
        return self.last_obs, {}
    def _embed(self, text: str) -> np.ndarray:
        with torch.no_grad():
            toks = torch.tensor([tok_hash_ids(text, self.cfg.vocab_size, self.cfg.max_len)], device=self.device)
            z = self.enc(toks)  # (1,z)
            return z.squeeze(0).cpu().numpy().astype(np.float32)
    def step(self, action):
        # reward vs gold embedding
        idx = self.last_idx if self.last_idx is not None else (hash(self.last_obs.tobytes()) % len(self.rows))
        _, gold = self.rows[idx]
        target = self._embed(gold)
        a = np.asarray(action, dtype=np.float32) if isinstance(action, (np.ndarray, list)) else np.array(action, dtype=np.float32)
        if a.ndim==0: a = np.array([a], dtype=np.float32)
        diff = ((a - target[: a.shape[-1]])**2).mean()
        r = float(1.0 - diff/3.0)
        idx, (prm, _) = self._sample_row()
        self.last_idx = idx
        self.last_obs = tok_hash_ids(prm, self.cfg.vocab_size, self.cfg.max_len)
        done=False
        return self.last_obs, r, done, False, {}
    def gnn_node_id(self) -> Optional[int]:
        return self.last_idx

class Synthetic2RLEnv(BaseEnv):
    def __init__(self, cfg: Config, encoder_for_targets: nn.Module, device: torch.device, split="train"):
        self.cfg, self.device = cfg, device
        self.enc = encoder_for_targets.eval().to(device)
        ds = _lazy_load_dataset("PrimeIntellect/SYNTHETIC-2-RL", split=split)
        def pick(row, keys): 
            for k in keys:
                if k in row and isinstance(row[k], str) and row[k]: return row[k]
            return ""
        def build(row):
            prompt = pick(row, ["prompt","instruction","question","input","description"])
            answer = pick(row, ["completion","best_response","reference_solution","solution"])
            diff = 0.5
            for k in row.keys():
                if "pass" in k or "difficulty" in k:
                    try: 
                        v=float(row[k]); 
                        if 0 <= v <= 1: diff=v; break
                    except: pass
            return (prompt, answer, diff)
        self.rows = [build(r) for r in ds]
        self.rng = random.Random(5678); self.last_obs=None; self.last_idx: Optional[int] = None
    @property
    def obs_shape(self): return (self.cfg.max_len,)
    def _sample_row(self):
        idx = self.rng.randrange(len(self.rows))
        return idx, self.rows[idx]
    def reset(self, seed=None):
        if seed is not None: self.rng.seed(seed)
        idx, (prm, _, _) = self._sample_row()
        self.last_idx = idx
        self.last_obs = tok_hash_ids(prm, self.cfg.vocab_size, self.cfg.max_len)
        return self.last_obs, {}
    def _embed(self, text: str) -> np.ndarray:
        with torch.no_grad():
            toks = torch.tensor([tok_hash_ids(text, self.cfg.vocab_size, self.cfg.max_len)], device=self.device)
            z = self.enc(toks)
            return z.squeeze(0).cpu().numpy().astype(np.float32)
    def step(self, action):
        idx = self.last_idx if self.last_idx is not None else (hash(self.last_obs.tobytes()) % len(self.rows))
        _, answer, diff = self.rows[idx]
        if answer:
            target = self._embed(answer)
        else:
            target = np.zeros(self.cfg.act_dim, dtype=np.float32); target[0] = diff
        a = np.asarray(action, dtype=np.float32) if isinstance(action, (np.ndarray, list)) else np.array(action, dtype=np.float32)
        if a.ndim==0: a = np.array([a], dtype=np.float32)
        mse = ((a - target[: a.shape[-1]])**2).mean()
        r = float((1.0 - mse/3.0) * (1.0 + 0.5*diff))
        idx, (prm, _, _) = self._sample_row()
        self.last_idx = idx
        self.last_obs = tok_hash_ids(prm, self.cfg.vocab_size, self.cfg.max_len)
        return self.last_obs, r, False, False, {}
    def gnn_node_id(self) -> Optional[int]:
        return self.last_idx

class CodeContestsEnv(BaseEnv):
    def __init__(self, cfg: Config, encoder_for_targets: nn.Module, device: torch.device, split="train"):
        self.cfg, self.device = cfg, device
        self.enc = encoder_for_targets.eval().to(device)
        ds = _lazy_load_dataset("deepmind/code_contests", split=split)
        def first_sol(row):
            sols = row.get("solutions", None)
            if isinstance(sols, list) and len(sols)>0 and isinstance(sols[0], dict):
                code = sols[0].get("solution", None) or sols[0].get("code", None)
                if isinstance(code, str) and code.strip(): return code
            if isinstance(sols, list) and len(sols)>0 and isinstance(sols[0], str):
                return sols[0]
            return ""
        self.rows=[]
        for r in ds:
            desc = r.get("description","")
            sol = first_sol(r)
            if not sol:
                pub = r.get("public_tests", {})
                inp = "\n".join(pub.get("input", []) or [])
                out = "\n".join(pub.get("output", []) or [])
                sol = f"# io-signature\n{inp}\n==>\n{out}"
            self.rows.append((desc, sol))
        self.rng=random.Random(91011); self.last_obs=None; self.last_idx: Optional[int] = None
    @property
    def obs_shape(self): return (self.cfg.max_len,)
    def _sample_row(self):
        idx = self.rng.randrange(len(self.rows))
        return idx, self.rows[idx]
    def reset(self, seed=None):
        if seed is not None: self.rng.seed(seed)
        idx, (desc, _) = self._sample_row()
        self.last_idx = idx
        self.last_obs = tok_hash_ids(desc, self.cfg.vocab_size, self.cfg.max_len)
        return self.last_obs, {}
    def _embed(self, text:str)->np.ndarray:
        with torch.no_grad():
            toks = torch.tensor([tok_hash_ids(text, self.cfg.vocab_size, self.cfg.max_len)], device=self.device)
            return self.enc(toks).squeeze(0).cpu().numpy().astype(np.float32)
    def step(self, action):
        idx = self.last_idx if self.last_idx is not None else (hash(self.last_obs.tobytes()) % len(self.rows))
        _, sol = self.rows[idx]
        target = self._embed(sol)
        a = np.asarray(action, dtype=np.float32) if isinstance(action, (np.ndarray, list)) else np.array(action, dtype=np.float32)
        if a.ndim==0: a = np.array([a], dtype=np.float32)
        diff = ((a - target[: a.shape[-1]])**2).mean()
        r = float(1.0 - diff/3.0)
        idx, (desc, _) = self._sample_row()
        self.last_idx = idx
        self.last_obs = tok_hash_ids(desc, self.cfg.vocab_size, self.cfg.max_len)
        return self.last_obs, r, False, False, {}
    def gnn_node_id(self) -> Optional[int]:
        return self.last_idx

# ----------------------------- Transformer text encoder -----------------------------
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=8192):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0)/d_model))
        pe[:,0::2] = torch.sin(pos*div); pe[:,1::2] = torch.cos(pos*div)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)
    def forward(self, x): return x + self.pe[:, :x.size(1), :]

class TransformerTextEncoder(nn.Module):
    def __init__(self, vocab, d_model, n_heads, n_layers, ff_mult, z_dim, pad_id=0):
        super().__init__()
        self.emb = nn.Embedding(vocab, d_model, padding_idx=pad_id)
        self.pos = PositionalEncoding(d_model)
        enc_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=n_heads,
                                               dim_feedforward=ff_mult*d_model, activation="gelu",
                                               batch_first=True)
        self.enc = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.cls = nn.Parameter(torch.randn(1,1,d_model)/math.sqrt(d_model))
        self.proj = nn.Linear(d_model, z_dim)
        self.apply(init_linear)
    def forward(self, token_ids):  # (B, L)
        B,L = token_ids.size()
        tok = self.emb(token_ids)
        cls = self.cls.expand(B,1,-1)
        x = torch.cat([cls, tok], dim=1)
        x = self.pos(x)
        x = self.enc(x)
        z = x[:,0,:]
        return self.proj(z)

# ----------------------------- FiLM & simple blocks -----------------------------
class FiLM(nn.Module):
    def __init__(self, e_dim, h_dim):
        super().__init__()
        self.proj = nn.Linear(e_dim, 2*h_dim); self.apply(init_linear)
    def forward(self, h, e):
        gamma, beta = self.proj(e).chunk(2, dim=-1)
        return gamma*h + beta

class LNProj(nn.Module):
    def __init__(self, d_in, d_out):
        super().__init__()
        self.proj = nn.Linear(d_in, d_out, bias=False)
        self.ln = nn.LayerNorm(d_out)
    def forward(self, x): return self.ln(self.proj(x))

# ----------------------------- SSMs + LSTM + Fusion -----------------------------
class DiagSSMCell(nn.Module):
    def __init__(self, state_dim, input_dim, out_dim):
        super().__init__()
        self.state_dim = state_dim
        self.log_decay = nn.Parameter(torch.zeros(state_dim))
        self.B = nn.Linear(input_dim, state_dim, bias=True)
        self.readout = nn.Linear(state_dim, out_dim)
        self.apply(init_linear)
    def forward(self, x, u):
        decay = F.softplus(self.log_decay)+1e-3
        x_next = x * torch.exp(-decay) + self.B(u)
        z = self.readout(x_next)
        return x_next, z

class S4DLiteCell(nn.Module):
    def __init__(self, state_dim, input_dim, out_dim, rank=4):
        super().__init__()
        self.state_dim = state_dim
        self.log_decay = nn.Parameter(torch.zeros(state_dim))
        self.U = nn.Parameter(torch.randn(state_dim, rank)/math.sqrt(state_dim))
        self.V = nn.Parameter(torch.randn(state_dim, rank)/math.sqrt(state_dim))
        self.B = nn.Linear(input_dim, state_dim, bias=True)
        self.readout = nn.Linear(state_dim, out_dim)
        self.apply(init_linear)
    def forward(self, x, u):
        decay = F.softplus(self.log_decay)+1e-3
        Dx = x * torch.exp(-decay)
        lr = x @ (self.V @ self.U.T)
        x_next = Dx + lr + self.B(u)
        return x_next, self.readout(x_next)

class LSTMDyn(nn.Module):
    def __init__(self, input_dim, hidden, out_dim):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden, batch_first=True)
        self.proj = nn.Linear(hidden, out_dim); self.apply(init_linear)
        self.h=None
    def reset(self, B,d):
        # On MPS, keep LSTM state on CPU to avoid known MPS LSTM backward issues
        if isinstance(d, torch.device) and d.type=="mps":
            # ensure LSTM parameters live on CPU for this session
            self.lstm.to("cpu")
            dev_cpu = torch.device("cpu")
            self.h=(torch.zeros(1,B,self.lstm.hidden_size,device=dev_cpu),
                    torch.zeros(1,B,self.lstm.hidden_size,device=dev_cpu))
        else:
            self.h=(torch.zeros(1,B,self.lstm.hidden_size,device=d),
                    torch.zeros(1,B,self.lstm.hidden_size,device=d))
    def forward(self, u):  # (B,1,D)
        # Re-init hidden state if batch size changed
        B = u.size(0)
        hB = self.h[0].size(1) if self.h is not None else None
        if hB is None or hB != B:
            dev = torch.device("cpu") if u.device.type=="mps" else u.device
            self.h=(torch.zeros(1,B,self.lstm.hidden_size,device=dev),
                    torch.zeros(1,B,self.lstm.hidden_size,device=dev))
        if u.device.type=="mps":
            u_cpu = u.to("cpu")
            h0 = self.h
            out_cpu, h_cpu = self.lstm(u_cpu, h0)
            self.h = h_cpu
            # project on proj's device, then return to original device
            proj_dev = next(self.proj.parameters()).device
            y = self.proj(out_cpu[:, -1, :].to(proj_dev))
            return y.to(u.device)
        else:
            out, self.h = self.lstm(u, self.h)
            return self.proj(out[:, -1, :])

class FusionDynamics(nn.Module):
    def __init__(self, z_dim, a_dim, ssm_state, lstm_hidden, e_dim, kernel="s4d"):
        super().__init__()
        self.ssm = S4DLiteCell(ssm_state, z_dim + a_dim, z_dim) if kernel=="s4d" else DiagSSMCell(ssm_state, z_dim+a_dim, z_dim)
        self.lstm = LSTMDyn(z_dim + a_dim, lstm_hidden, z_dim)
        self.pre_gate = nn.Linear(2*z_dim, z_dim)
        self.film_ssm = FiLM(e_dim, z_dim); self.film_lstm=FiLM(e_dim, z_dim); self.film_gate=FiLM(e_dim, z_dim)
        self.s_bias = nn.Linear(1, z_dim, bias=False); nn.init.zeros_(self.s_bias.weight)
        self.x=None; self.last_s=None
    def reset(self, B,d):
        self.x = torch.zeros(B, self.ssm.state_dim, device=d)
        self.lstm.reset(B,d)
        self.last_s = torch.zeros(B,1,device=d)
    def set_surprise(self, s): self.last_s = s
    def forward(self, z_t, a_vec, e):
        u = torch.cat([z_t, a_vec], dim=-1)
        # Ensure SSM state batch/device matches current input batch
        B = u.size(0)
        if (self.x is None) or (self.x.size(0) != B) or (self.x.device != u.device):
            self.x = torch.zeros(B, self.ssm.state_dim, device=u.device)
        self.x, z_ssm = self.ssm(self.x, u)
        z_lstm = self.lstm(u.unsqueeze(1))
        z_ssm = self.film_ssm(z_ssm, e); z_lstm = self.film_lstm(z_lstm, e)
        gate_logits = self.film_gate(self.pre_gate(torch.cat([z_ssm, z_lstm], dim=-1)), e)
        gate_logits = gate_logits + self.s_bias(self.last_s)
        g = torch.sigmoid(gate_logits)
        return g*z_ssm + (1-g)*z_lstm

# ----------------------------- Context encoder -----------------------------
class ContextEncoder(nn.Module):
    def __init__(self, in_dim, ctx_hidden, e_dim, K):
        super().__init__()
        self.K = K
        self.gru = nn.GRU(in_dim, ctx_hidden, batch_first=True)
        self.proj = nn.Linear(ctx_hidden, e_dim); self.apply(init_linear)
    def forward(self, seq):  # (B,K,D)
        out,_ = self.gru(seq)
        return self.proj(out[:, -1, :])

# ----------------------------- Heads -----------------------------
class GaussianPolicy(nn.Module):
    def __init__(self, z_dim, hidden, act_dim, e_dim, tanh=True, scale=1.0):
        super().__init__()
        self.fc1=nn.Linear(z_dim,hidden); self.film=FiLM(e_dim,hidden)
        self.mu=nn.Linear(hidden, act_dim); self.log_std=nn.Parameter(torch.zeros(act_dim))
        self.tanh=tanh; self.scale=scale; self.apply(init_linear)
    def forward(self,z,e):
        h = self.film(torch.tanh(self.fc1(z)), e)
        mu=self.mu(h); std=torch.exp(self.log_std).clamp(1e-5, 3.0)
        return mu,std
    def sample(self,z,e):
        mu,std=self.forward(z,e)
        dist=torch.distributions.Normal(mu,std); u=dist.rsample()
        if self.tanh:
            a=torch.tanh(u); logp=(dist.log_prob(u)-torch.log(1-a.pow(2)+1e-6)).sum(-1); a=a*self.scale
        else:
            a=u; logp=dist.log_prob(u).sum(-1)
        ent=(0.5*(1+math.log(2*math.pi))+torch.log(std)).sum(-1)
        return a, logp, ent
    def log_prob(self,z,e,a):
        mu,std=self.forward(z,e); dist=torch.distributions.Normal(mu,std)
        if self.tanh:
            u=torch.atanh((a/self.scale).clamp(-0.999,0.999))
            logp=(dist.log_prob(u)-torch.log(1-torch.tanh(u).pow(2)+1e-6)).sum(-1)
        else:
            logp=dist.log_prob(a).sum(-1)
        ent=(0.5*(1+math.log(2*math.pi))+torch.log(std)).sum(-1)
        return logp, ent

class CategoricalPolicy(nn.Module):
    def __init__(self, z_dim, hidden, n, e_dim):
        super().__init__()
        self.fc1=nn.Linear(z_dim,hidden); self.film=FiLM(e_dim,hidden); self.fc2=nn.Linear(hidden,n); self.apply(init_linear)
    def forward(self,z,e):
        h=self.film(torch.tanh(self.fc1(z)), e)
        return torch.distributions.Categorical(logits=self.fc2(h))

class ValueHead(nn.Module):
    def __init__(self, z_dim, hidden, e_dim):
        super().__init__()
        self.fc1=nn.Linear(z_dim,hidden); self.film=FiLM(e_dim,hidden); self.fc2=nn.Linear(hidden,1); self.apply(init_linear)
    def forward(self,z,e): return self.fc2(self.film(torch.tanh(self.fc1(z)),e)).squeeze(-1)

class RewardHead(nn.Module):
    def __init__(self,z_dim,a_dim,hid,e_dim):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(z_dim+a_dim+e_dim,hid),nn.ReLU(),nn.Linear(hid,hid),nn.ReLU(),nn.Linear(hid,1)); self.apply(init_linear)
    def forward(self,z,a,e): return self.net(torch.cat([z,a,e],dim=-1)).squeeze(-1)

class TerminalHead(nn.Module):
    def __init__(self,z_dim,a_dim,hid,e_dim):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(z_dim+a_dim+e_dim,hid),nn.ReLU(),nn.Linear(hid,1)); self.apply(init_linear)
    def forward(self,z,a,e): return torch.sigmoid(self.net(torch.cat([z,a,e],dim=-1))).squeeze(-1)

class DiscountHead(nn.Module):
    def __init__(self,z_dim,a_dim,hid,e_dim):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(z_dim+a_dim+e_dim,hid),nn.ReLU(),nn.Linear(hid,1)); self.apply(init_linear)
    def forward(self,z,a,e): return torch.sigmoid(self.net(torch.cat([z,a,e],dim=-1))).squeeze(-1)

# ----------------------------- WGAN-GP critic -----------------------------
class LatentCritic(nn.Module):
    def __init__(self,z_dim,hidden):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(z_dim,hidden),nn.LeakyReLU(0.2),nn.Linear(hidden,hidden),nn.LeakyReLU(0.2),nn.Linear(hidden,1)); self.apply(init_linear)
    def forward(self,z): return self.net(z)

def grad_penalty(critic, real, fake, gp_lambda):
    eps = torch.rand(real.size(0),1,device=real.device)
    x = eps*real + (1-eps)*fake; x.requires_grad_(True)
    s = critic(x)
    grad = torch.autograd.grad(s, x, grad_outputs=torch.ones_like(s), create_graph=True, retain_graph=True)[0]
    return gp_lambda*((grad.view(grad.size(0),-1).norm(2,dim=1)-1.0)**2).mean()

# ----------------------------- Agent (world model) -----------------------------
class Agent(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.encoder = TransformerTextEncoder(cfg.vocab_size, cfg.enc_dim, cfg.n_heads, cfg.n_layers, cfg.ff_mult, cfg.z_dim, cfg.pad_id)
        a_dim = cfg.act_dim if cfg.continuous_actions else cfg.disc_actions
        self.ctx_enc = ContextEncoder(cfg.z_dim + a_dim + 2, cfg.ctx_hidden, cfg.z_dim, cfg.ctx_len)
        self.dynamics = FusionDynamics(cfg.z_dim, a_dim, cfg.ssm_state, cfg.lstm_hidden, cfg.z_dim, kernel=cfg.ssm_kernel)
        self.policy = (GaussianPolicy(cfg.z_dim, cfg.policy_hidden, cfg.act_dim, cfg.z_dim, cfg.action_tanh, cfg.action_scale)
                       if cfg.continuous_actions else CategoricalPolicy(cfg.z_dim, cfg.policy_hidden, cfg.disc_actions, cfg.z_dim))
        self.value = ValueHead(cfg.z_dim, cfg.policy_hidden, cfg.z_dim)
        self.reward = RewardHead(cfg.z_dim, a_dim, cfg.enc_dim, cfg.z_dim)
        self.term = TerminalHead(cfg.z_dim, a_dim, cfg.enc_dim, cfg.z_dim)
        self.disc_pred = DiscountHead(cfg.z_dim, a_dim, cfg.enc_dim, cfg.z_dim)
        self.critic = LatentCritic(cfg.z_dim, cfg.enc_dim)
        self.register_buffer("ema_s", torch.tensor([0.0])); self.register_buffer("ema_s2", torch.tensor([1e-4]))
        self.register_buffer("ema_gap", torch.tensor([0.0])); self.register_buffer("ema_gap2", torch.tensor([1e-4]))
        self.lambda_gan = cfg.lambda_gan_init; self.lambda_gp = cfg.lambda_gp_init
    def reset_seq(self,B,d): self.dynamics.reset(B,d)
    @torch.no_grad()
    def upd_surprise(self, s, beta):
        v = s.mean().detach().cpu().item()
        m,v2 = self.ema_s.item(), self.ema_s2.item()
        m = (1-beta)*m + beta*v; v2 = (1-beta)*v2 + beta*(v*v)
        self.ema_s.fill_(m); self.ema_s2.fill_(v2)
    def norm_surprise(self, s, eps=1e-6):
        m = self.ema_s.to(s.device); v = (self.ema_s2.to(s.device)-m*m).clamp_min(eps)
        return (s - m)/torch.sqrt(v + eps)
    @torch.no_grad()
    def anneal_adversary(self, upd: int, cfg: Config, gaps: torch.Tensor):
        ramp = min(1.0, max(0.0, (upd+1)/max(1,cfg.warmup_updates)))
        tgt_gan = cfg.lambda_gan_init + ramp*(cfg.lambda_gan_max - cfg.lambda_gan_init)
        tgt_gp  = cfg.lambda_gp_init  + ramp*(cfg.lambda_gp_max  - cfg.lambda_gp_init)
        g = gaps.mean().item()
        self.ema_gap.mul_(1-cfg.jitter_ema_beta).add_(cfg.jitter_ema_beta*g)
        self.ema_gap2.mul_(1-cfg.jitter_ema_beta).add_(cfg.jitter_ema_beta*(g*g))
        gap_std = float(torch.sqrt((self.ema_gap2 - self.ema_gap*self.ema_gap).clamp_min(1e-8)))
        if gap_std > cfg.jitter_high:
            self.lambda_gan = max(cfg.lambda_gan_init, self.lambda_gan * cfg.jitter_downscale)
            self.lambda_gp  = max(cfg.lambda_gp_init,  self.lambda_gp  * cfg.jitter_downscale)
        elif gap_std < cfg.jitter_low:
            self.lambda_gan = min(tgt_gan, self.lambda_gan * cfg.jitter_upscale)
            self.lambda_gp  = min(tgt_gp,  self.lambda_gp  * cfg.jitter_upscale)
        else:
            self.lambda_gan = 0.9*self.lambda_gan + 0.1*tgt_gan
            self.lambda_gp  = 0.9*self.lambda_gp  + 0.1*tgt_gp

# ----------------------------- GNN bridge (service + adapter) -----------------------------
@dataclass
class GNNServiceConfig:
    node_dim: int
    graph_dim: Optional[int] = None
    device: Optional[torch.device] = None

class GNNService:
    def __init__(self, cfg: GNNServiceConfig, node_encoder: Optional[nn.Module]=None, graph_encoder: Optional[nn.Module]=None,
                 node_fn: Optional[Callable[[int], torch.Tensor]]=None, graph_fn: Optional[Callable[[int], torch.Tensor]]=None):
        self.cfg=cfg; self.node_enc=node_encoder; self.graph_enc=graph_encoder; self.node_fn=node_fn; self.graph_fn=graph_fn
        self.device=cfg.device or torch.device("cpu")
        if self.node_enc is not None: self.node_enc.to(self.device).eval()
        if self.graph_enc is not None: self.graph_enc.to(self.device).eval()
    @torch.no_grad()
    def node_embed(self, node_id: Optional[int]) -> Optional[torch.Tensor]:
        if node_id is None: return None
        if self.node_fn is not None: return self.node_fn(int(node_id)).to(self.device)
        if self.node_enc is not None:
            idx = torch.tensor([int(node_id)], device=self.device, dtype=torch.long)
            out = self.node_enc(idx); return out.squeeze(0)
        return None
    @torch.no_grad()
    def graph_embed(self, graph_id: Optional[int]) -> Optional[torch.Tensor]:
        if graph_id is None: return None
        if self.graph_fn is not None: return self.graph_fn(int(graph_id)).to(self.device)
        if self.graph_enc is not None:
            idx = torch.tensor([int(graph_id)], device=self.device, dtype=torch.long)
            out = self.graph_enc(idx); return out.squeeze(0)
        return None

class FiLMFuse(nn.Module):
    def __init__(self, e_dim:int, g_dim:int):
        super().__init__()
        self.pe = LNProj(e_dim, e_dim)
        self.pg = LNProj(g_dim, e_dim) if g_dim>0 else None
    def forward(self, e_text, h_gnn: Optional[torch.Tensor]):
        et = self.pe(e_text)
        if h_gnn is None or self.pg is None: return et
        return et + self.pg(h_gnn)

class GNNWorldModelAdapter(nn.Module):
    def __init__(self, e_dim:int, z_dim:int, gnn_node_dim:int, gnn_graph_dim: Optional[int]=None,
                 align_weight: float=0.05, link_weight: float=0.0, device: Optional[torch.device]=None):
        super().__init__()
        self.device = device or torch.device("cpu")
        g_dim = (gnn_node_dim or 0) + (gnn_graph_dim or 0)
        self.fuser = FiLMFuse(e_dim=e_dim, g_dim=g_dim)
        self.align_proj = LNProj(g_dim if g_dim>0 else e_dim, z_dim)
        self.align_weight = align_weight
        self.link_weight = link_weight
        self.link_temp = nn.Parameter(torch.tensor(1.0))
        self._last_gnn: Optional[torch.Tensor] = None
    def fuse(self, e_text: torch.Tensor, h_node: Optional[torch.Tensor], h_graph: Optional[torch.Tensor]):
        g = self._concat(h_node, h_graph); self._last_gnn = g
        return self.fuser(e_text, g)
    def _concat(self, h_node, h_graph):
        if h_node is None and h_graph is None: return None
        parts=[]
        if h_node is not None: parts.append(h_node)
        if h_graph is not None: parts.append(h_graph)
        return torch.cat(parts, dim=-1).to(self.device)
    def alignment_loss(self, z_t: torch.Tensor) -> torch.Tensor:
        if self._last_gnn is None or self.align_weight<=0: return z_t.new_zeros(())
        pg = self.align_proj(self._last_gnn)
        return self.align_weight * F.mse_loss(z_t, pg.detach())
    def link_aux_loss(self, z_t: torch.Tensor, pos_gnn: Optional[torch.Tensor]=None, neg_gnn: Optional[torch.Tensor]=None):
        if self.link_weight<=0 or pos_gnn is None or neg_gnn is None: return z_t.new_zeros(())
        P=self.align_proj; T=torch.clamp(self.link_temp, 0.1, 10.0)
        sp = torch.sum(z_t * P(pos_gnn.detach()), dim=-1)/T
        sn = torch.sum(z_t * P(neg_gnn.detach()), dim=-1)/T
        loss = F.softplus(-sp).mean() + F.softplus(sn).mean()
        return self.link_weight * loss

# ----------------------------- Buffer / returns -----------------------------
class RollBuf:
    def __init__(self, T, L, action_shape):
        self.obs = torch.zeros((T+1, L), dtype=torch.long)
        self.rew = torch.zeros(T); self.done=torch.zeros(T)
        self.val = torch.zeros(T); self.logp=torch.zeros(T)
        self.node = torch.full((T+1,), -1, dtype=torch.long)
        if len(action_shape)>0:
            self.act = torch.zeros((T,)+action_shape, dtype=torch.float32)
        else:
            self.act = torch.zeros((T,), dtype=torch.long)

def gae(rew,val,done,gamma,lam,last_v):
    T=len(rew); adv=torch.zeros(T); g=0.0
    for t in reversed(range(T)):
        delta = rew[t] + gamma*(1-done[t])*(last_v if t==T-1 else val[t+1]) - val[t]
        g = delta + gamma*lam*(1-done[t])*g; adv[t]=g
    return adv, adv+val

def td_lambda_returns(rewards, values, discounts, dones, lam=0.95):
    H,B = rewards.shape; ret=torch.zeros_like(rewards); g=torch.zeros(B, device=rewards.device)
    for t in reversed(range(H)):
        disc = discounts[t]*(1-dones[t]); delta = rewards[t] + disc*values[t+1] - values[t]
        g = delta + disc*lam*g; ret[t]=g+values[t]
    return ret

# ----------------------------- Training -----------------------------
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--env", type=str, default="text", choices=["text","deepcoder","synthetic2rl","codecontests"])
    p.add_argument("--continuous", action="store_true")
    p.add_argument("--discrete", action="store_true")
    p.add_argument("--updates", type=int, default=400)
    p.add_argument("--rollout-len", type=int, default=256)
    p.add_argument("--imagine-horizon", type=int, default=30)
    p.add_argument("--imagine-batch", type=int, default=128)
    p.add_argument("--ssm-kernel", type=str, default="s4d", choices=["s4d","diag"])
    p.add_argument("--use-gnn", action="store_true")
    p.add_argument("--gnn-data", type=str, default=None)
    p.add_argument("--gnn-arch", type=str, default="gtr", choices=["gatv2","gtr"])
    p.add_argument("--gnn-steps", type=int, default=200)
    p.add_argument("--gnn-download", type=str, default=None, choices=["deepcoder","synthetic2rl","codecontests"])
    p.add_argument("--gnn-outdir", type=str, default=None)
    p.add_argument("--gnn-max-nodes", type=int, default=5000)
    p.add_argument("--gnn-node-path", type=str, default=None)
    p.add_argument("--gnn-graph-path", type=str, default=None)
    p.add_argument("--align-weight", type=float, default=0.05)
    p.add_argument("--link-weight", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--log-interval", type=int, default=10)
    args = p.parse_args()

    cfg = Config()
    cfg.updates = args.updates
    cfg.rollout_len = args.rollout_len
    cfg.imagine_horizon = args.imagine_horizon
    cfg.imagine_batch = args.imagine_batch
    cfg.ssm_kernel = args.ssm_kernel
    cfg.continuous_actions = not args.discrete

    set_seed(args.seed)
    d = dev()
    print(f"[device] {d}")

    # ----- Agent
    agent = Agent(cfg).to(d)

    # ----- Env selection
    if args.env == "text":
        env: BaseEnv = TextTaskEnv(cfg)
        encoder_for_targets = agent.encoder  # reuse encoder for embeddings
    elif args.env == "deepcoder":
        encoder_for_targets = agent.encoder
        env = DeepCoderGoldEnv(cfg, encoder_for_targets, d, split="train")
    elif args.env == "synthetic2rl":
        encoder_for_targets = agent.encoder
        env = Synthetic2RLEnv(cfg, encoder_for_targets, d, split="train")
    else:  # codecontests
        encoder_for_targets = agent.encoder
        env = CodeContestsEnv(cfg, encoder_for_targets, d, split="train")

    # ----- GNN bridge (optional)
    gnn_adapter=None; gnn_svc=None
    if args.use_gnn:
        # load encoders if provided; else dummy callables that return zeros
        node_enc = torch.load(args.gnn_node_path, map_location=d) if args.gnn_node_path else None
        graph_enc= torch.load(args.gnn_graph_path, map_location=d) if args.gnn_graph_path else None
        # train-on-the-fly path using GNN.py stack
        if (node_enc is None) and (args.gnn_data is not None or args.gnn_download is not None):
            try:
                from gnn_bridge_factory import train_gnn_make_node_encoder, download_gnn_preset
                data_path = args.gnn_data
                if data_path is None and args.gnn_download is not None:
                    outdir = args.gnn_outdir or os.path.join(os.getcwd(), f"gnn_data_{args.gnn_download}")
                    print(f"[gnn] downloading preset '{args.gnn_download}' to {outdir}")
                    data_path = download_gnn_preset(args.gnn_download, outdir, max_rows=args.gnn_max_nodes)
                node_enc, node_dim = train_gnn_make_node_encoder(data_path, args.gnn_arch, d, steps=args.gnn_steps, lappe=True, rwse=False, max_nodes=args.gnn_max_nodes)
            except Exception as e:
                print(f"[warn] Failed to train GNN from data: {e}. Falling back to zeros.")
        if node_enc is None:
            def node_fn(idx:int): return torch.zeros(256, device=d)
        else:
            node_fn=None
        if graph_enc is None:
            def graph_fn(idx:int): return torch.zeros(256, device=d)
        else:
            graph_fn=None
        # infer dims from encoders if possible
        node_dim = 256
        graph_dim = 256
        if hasattr(node_enc, 'emb') and hasattr(node_enc.emb, 'weight'):
            node_dim = int(node_enc.emb.weight.size(1))
        gnn_svc = GNNService(GNNServiceConfig(node_dim=node_dim, graph_dim=graph_dim, device=d),
                             node_encoder=node_enc, graph_encoder=graph_enc,
                             node_fn=node_fn if node_enc is None else None,
                             graph_fn=graph_fn if graph_enc is None else None)
        e_dim = agent.cfg.z_dim
        gnn_adapter = GNNWorldModelAdapter(e_dim=e_dim, z_dim=agent.cfg.z_dim,
                                           gnn_node_dim=node_dim, gnn_graph_dim=graph_dim,
                                           align_weight=args.align_weight, link_weight=args.link_weight, device=d).to(d)

    # ----- Opts
    params = [
        *agent.encoder.parameters(), *agent.ctx_enc.parameters(), *agent.dynamics.parameters(),
        *agent.value.parameters(), *agent.reward.parameters(), *agent.term.parameters(), *agent.disc_pred.parameters(),
        *(agent.policy.parameters() if hasattr(agent.policy, "parameters") else [])
    ]
    opt = torch.optim.Adam(params, lr=cfg.lr)
    optC = torch.optim.Adam(agent.critic.parameters(), lr=cfg.lr)

    # ----- rollout init
    obs,_ = env.reset(seed=random.randint(0,10_000))
    last_obs = torch.tensor(obs, dtype=torch.long)
    a_dim = cfg.act_dim if cfg.continuous_actions else 0
    Bwin = torch.zeros((1, cfg.ctx_len, agent.ctx_enc.gru.input_size), device=d) # (z + a + r + d)
    agent.reset_seq(1,d); last_z_pred=None
    ep_ret=0.0; ep_len=0; gstep=0
    cfg.log_interval = args.log_interval

    for upd in range(cfg.updates):
        a_shape = (cfg.act_dim,) if cfg.continuous_actions else ()
        buf = RollBuf(cfg.rollout_len, cfg.max_len, a_shape)

        for t in range(cfg.rollout_len):
            buf.obs[t] = last_obs
            node_id_cur = env.gnn_node_id()
            buf.node[t] = int(node_id_cur) if node_id_cur is not None else -1
            with torch.no_grad():
                z_t = agent.encoder(last_obs.unsqueeze(0).to(d))
                e_text = agent.ctx_enc(Bwin).detach()

                # optionally fuse GNN context using mapped node ids
                if gnn_adapter is not None:
                    h_node = None
                    if (gnn_svc is not None) and (node_id_cur is not None):
                        h_node = gnn_svc.node_embed(node_id_cur)
                        if h_node is not None and h_node.dim()==1:
                            h_node = h_node.unsqueeze(0)
                    e_t = gnn_adapter.fuse(e_text, h_node, None).detach()
                else:
                    e_t = e_text

                if cfg.continuous_actions:
                    a_t, logp_t, ent_t = agent.policy.sample(z_t, e_t)
                    v_t = agent.value(z_t, e_t)
                    a_env = a_t.squeeze(0).cpu().numpy().astype(np.float32)
                else:
                    dist = agent.policy(z_t, e_t); a_idx=dist.sample()
                    logp_t = dist.log_prob(a_idx); ent_t = dist.entropy(); v_t=agent.value(z_t, e_t)
                    a_env = int(a_idx.item())

            next_obs, r, done, _, _ = env.step(a_env)
            buf.rew[t]=r; buf.done[t]=float(done); buf.val[t]=v_t.squeeze(0).cpu(); buf.logp[t]=logp_t.squeeze(0).cpu()
            if cfg.continuous_actions: buf.act[t]=a_t.squeeze(0).cpu()
            else: buf.act[t]=a_idx.squeeze(0).cpu().to(torch.long)

            # update context
            a_vec = (a_t if cfg.continuous_actions else F.one_hot(a_idx, cfg.disc_actions).float()).to(d)
            add = torch.cat([z_t.squeeze(0), a_vec.squeeze(0), torch.tensor([r,float(done)], device=d)], dim=-1)
            Bwin = torch.roll(Bwin, shifts=-1, dims=1); Bwin[:,-1,:]=add

            # surprise routing carry
            with torch.no_grad():
                if last_z_pred is not None:
                    s = torch.norm(z_t - last_z_pred, p=2, dim=-1, keepdim=True)
                    agent.upd_surprise(s.view(-1), cfg.surprise_beta)
                    ns = agent.norm_surprise(s); agent.dynamics.set_surprise(cfg.surprise_scale*torch.tanh(ns))
                else:
                    agent.dynamics.set_surprise(torch.zeros(1,1,device=d))
                last_z_pred = agent.dynamics(z_t, a_vec, e_t)

            ep_ret+=r; ep_len+=1; gstep+=1
            last_obs = torch.tensor(next_obs, dtype=torch.long)
            if done:
                obs,_=env.reset(seed=random.randint(0,10_000))
                last_obs=torch.tensor(obs,dtype=torch.long)
                Bwin.zero_(); last_z_pred=None
                print(f"upd {upd} step {gstep} | ep_ret={ep_ret:.2f} len={ep_len}")
                ep_ret=0.0; ep_len=0

        node_id_last = env.gnn_node_id()
        buf.obs[-1]=last_obs
        buf.node[-1] = int(node_id_last) if node_id_last is not None else -1

        # ===== tensors
        tokens_t = buf.obs[:-1].to(d); tokens_tp1 = buf.obs[1:].to(d)
        z_t = agent.encoder(tokens_t); z_tp1 = agent.encoder(tokens_tp1)
        acts = buf.act.to(d); rews = buf.rew.to(d); dones = buf.done.to(d)

        # rebuild e_t stream
        e_list=[]; Avec=[]
        Btrain = torch.zeros_like(Bwin)
        for t in range(cfg.rollout_len):
            e_text = agent.ctx_enc(Btrain)
            if gnn_adapter is not None:
                node_id = int(buf.node[t].item())
                h_node = None
                if node_id >= 0 and gnn_svc is not None:
                    h_node = gnn_svc.node_embed(node_id)
                    if h_node is not None and h_node.dim()==1:
                        h_node = h_node.unsqueeze(0)
                e = gnn_adapter.fuse(e_text, h_node, None)
            else:
                e = e_text
            e_list.append(e.squeeze(0))
            if cfg.continuous_actions: a_vec = acts[t:t+1]
            else: a_vec = F.one_hot(acts[t:t+1], cfg.disc_actions).float()
            Avec.append(a_vec.squeeze(0))
            add = torch.cat([z_t[t], a_vec.squeeze(0), rews[t:t+1], dones[t:t+1]], dim=-1)
            Btrain = torch.roll(Btrain, shifts=-1, dims=1); Btrain[:,-1,:]=add
        e_all = torch.stack(e_list,0); a_all = torch.stack(Avec,0)

        # dynamics roll teacher-forced
        agent.dynamics.reset(1,d)
        z_pred=[]
        for t in range(cfg.rollout_len):
            agent.dynamics.set_surprise(torch.zeros(1,1,device=d))
            z_next = agent.dynamics(z_t[t:t+1], a_all[t:t+1], e_all[t:t+1]); z_pred.append(z_next)
        z_pred = torch.cat(z_pred,0)

        # ===== losses: world model
        dyn_loss = F.mse_loss(z_pred, z_tp1.detach())

        # WGAN-GP critic
        gaps=[]
        for _ in range(cfg.disc_steps):
            real=z_tp1.detach(); fake=z_pred.detach()
            c_real=agent.critic(real).mean(); c_fake=agent.critic(fake).mean()
            gp = grad_penalty(agent.critic, real, fake, agent.lambda_gp)
            lossC = -(c_real - c_fake) + gp
            optC.zero_grad(set_to_none=True); lossC.backward()
            torch.nn.utils.clip_grad_norm_(agent.critic.parameters(), cfg.grad_clip); optC.step()
            gaps.append((c_real - c_fake).detach().item())
        lossG = -agent.critic(z_pred).mean()

        r_hat = agent.reward(z_t, a_all, e_all)
        t_hat = agent.term(z_t, a_all, e_all)
        g_hat = agent.disc_pred(z_t, a_all, e_all)
        reward_loss = F.mse_loss(r_hat, rews)
        term_loss = F.binary_cross_entropy(t_hat, dones)
        disc_target = (1.0 - dones).clamp(0,1)
        disc_loss = F.mse_loss(g_hat, disc_target)

        # ===== RL on real
        with torch.no_grad():
            last_e = agent.ctx_enc(Btrain)
            if gnn_adapter is not None:
                node_id = int(buf.node[-1].item())
                h_node = None
                if node_id >= 0 and gnn_svc is not None:
                    h_node = gnn_svc.node_embed(node_id)
                    if h_node is not None and h_node.dim()==1:
                        h_node = h_node.unsqueeze(0)
                last_e = gnn_adapter.fuse(last_e, h_node, None)
            last_v = agent.value(agent.encoder(buf.obs[-1].unsqueeze(0).to(d)), last_e).squeeze(0)
        adv, ret = gae(buf.rew, buf.val, buf.done, cfg.gamma, cfg.lam, last_v.cpu())
        adv = ((adv - adv.mean())/(adv.std()+1e-8)).to(d); ret=ret.to(d)
        if cfg.continuous_actions:
            logp, ent = agent.policy.log_prob(z_t, e_all, acts)
        else:
            dist = agent.policy(z_t, e_all); logp=dist.log_prob(acts); ent=dist.entropy()
        v_pred = agent.value(z_t, e_all)
        pi_real = -(logp * adv.detach()).mean() - cfg.ent_coef * ent.mean()
        v_real  = 0.5 * F.mse_loss(v_pred, ret)

        # ===== imagination
        with torch.no_grad():
            idx = torch.randint(0, cfg.rollout_len-1, (cfg.imagine_batch,), device=d)
            z0 = z_t[idx].detach(); e0 = e_all[idx].detach()
        agent.dynamics.reset(cfg.imagine_batch, d); agent.dynamics.set_surprise(torch.zeros(cfg.imagine_batch,1,device=d))
        zc=z0; ec=e0
        R,V,Disc,Done=[],[],[],[]
        for h in range(cfg.imagine_horizon):
            if cfg.continuous_actions:
                a_im,_,_ = agent.policy.sample(zc, ec); a_vec=a_im
            else:
                dist_im = agent.policy(zc, ec); a_idx = dist_im.sample(); a_vec=F.one_hot(a_idx, cfg.disc_actions).float()
            r = agent.reward(zc, a_vec, ec); dflag = agent.term(zc, a_vec, ec); g = agent.disc_pred(zc, a_vec, ec); v=agent.value(zc, ec)
            R.append(r); V.append(v); Disc.append(g); Done.append(dflag)
            zc = agent.dynamics(zc.detach(), a_vec.detach(), ec.detach())
        V.append(agent.value(zc, ec))
        R=torch.stack(R,0); V=torch.stack(V,0); Disc=torch.stack(Disc,0); Done=torch.stack(Done,0).float()
        Ret = td_lambda_returns(R, torch.cat([V, V.new_zeros(0)], dim=0), Disc, Done, lam=cfg.lam)

        pi_m = torch.tensor(0.0, device=d); v_m=torch.tensor(0.0, device=d)
        zc=z0.detach(); ec=e0.detach()
        for h in range(cfg.imagine_horizon):
            if cfg.continuous_actions:
                mu,std=agent.policy.forward(zc,ec); dist=torch.distributions.Normal(mu,std)
                u=dist.rsample(); a=torch.tanh(u)*agent.policy.scale if agent.policy.tanh else u
                logp=(dist.log_prob(u)-torch.log(1-torch.tanh(u).pow(2)+1e-6)).sum(-1) if agent.policy.tanh else dist.log_prob(u).sum(-1)
                ent=(0.5*(1+math.log(2*math.pi))+torch.log(std)).sum(-1)
                a_vec=a
            else:
                dist=agent.policy(zc,ec); a_idx=dist.sample(); logp=dist.log_prob(a_idx); ent=dist.entropy(); a_vec=F.one_hot(a_idx, cfg.disc_actions).float()
            v=agent.value(zc,ec); target=Ret[h].detach(); adv_m=(target - v).detach()
            pi_m = pi_m + (-(logp*adv_m).mean() - cfg.ent_coef*ent.mean()); v_m = v_m + 0.5*F.mse_loss(v, target)
            with torch.no_grad(): zc = agent.dynamics(zc, a_vec, ec)
        pi_m/=cfg.imagine_horizon; v_m/=cfg.imagine_horizon

        # ===== GNN alignment / link aux
        loss_align = gnn_adapter.alignment_loss(z_t.detach()) if gnn_adapter is not None else torch.tensor(0.0, device=d)
        loss_link  = torch.tensor(0.0, device=d)  # plug in your pos/neg neighbor mining to enable

        # ===== anneal adversary (schedule + jitter)
        if len(gaps)>0:
            agent.anneal_adversary(upd, cfg, torch.tensor(gaps))

        # ===== total & step
        total = dyn_loss + cfg.lambda_ctx_prior*(0.5*(e_all.pow(2)).mean()) \
              + reward_loss + cfg.lambda_term*term_loss + cfg.lambda_disc*disc_loss \
              + (pi_real + cfg.vf_coef*v_real) \
              + cfg.lambda_model_rl*(pi_m + cfg.vf_coef*v_m) \
              + agent.lambda_gan * (-agent.critic(z_pred).mean()) \
              + loss_align + loss_link

        opt.zero_grad(set_to_none=True); total.backward()
        torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip); opt.step()

        if upd % cfg.log_interval == 0:
            print(f"[upd {upd}] dyn={dyn_loss.item():.4f} "
                  f"gan(lam={agent.lambda_gan:.3f},gp={agent.lambda_gp:.1f}) "
                  f"rMSE={reward_loss.item():.4f} termBCE={term_loss.item():.4f} discMSE={disc_loss.item():.4f} "
                  f"piR={pi_real.item():.4f} vR={v_real.item():.4f} "
                  f"piM={pi_m.item():.4f} vM={v_m.item():.4f} "
                  f"align={float(loss_align):.4f}")

if __name__ == "__main__":
    main()
