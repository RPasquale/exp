# spct_pipeline.py
# Full SPCT pipeline (RFT + GRPO) on DeepMind CodeFeedback: deepmind/code_contests_codefeedback
# Standalone, 4090/Mac (MPS)-friendly defaults. Uses a compact K2-mini backbone.
#
# Usage:
#   uv run python spct_pipeline.py --steps-rft 1000 --steps-grpo 200
#   uv run python spct_pipeline.py --dataset-path /path/to/local/codefeedback/train --steps-rft 200
#
# Dependencies:
#   pip install torch datasets
#
# Notes:
# - This file is self-contained (no external imports from your other modules required).
# - It includes numerics guards (fp32 norms, grad clipping), ASCII-safe decoding, and a stable reward.
# - KL-to-EMA hooks are included and can be enabled with --kl-beta > 0.

from __future__ import annotations

import os, math, json, random, argparse, time, uuid, tempfile, subprocess, sys, textwrap, re
from dataclasses import dataclass
from typing import Optional, Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from datasets import load_dataset, load_from_disk, Dataset, DatasetDict

# -------------------------
# Device & helpers
# -------------------------

def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"

def format_seconds(s: float) -> str:
    s = float(max(0.0, s))
    h = int(s // 3600); m = int((s % 3600)//60); sec = int(s % 60)
    if h: return f"{h}h {m:02d}m {sec:02d}s"
    if m: return f"{m}m {sec:02d}s"
    if s >= 10: return f"{s:.1f}s"
    return f"{s:.2f}s"

# -------------------------
# Model: K2-mini (compact)
# -------------------------

class RMSNorm(nn.Module):
    def __init__(self, d_model, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))
    def forward(self, x):
        dtype = x.dtype
        y = x.to(torch.float32)
        y = y * torch.rsqrt(y.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (self.weight.to(torch.float32) * y).to(dtype)

def build_rope_cache(head_dim, max_seq_len, base=10000.0, device=None, dtype=torch.float32):
    inv = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device, dtype=dtype) / head_dim))
    t = torch.arange(max_seq_len, device=device, dtype=dtype)
    freqs = torch.einsum("i,j->ij", t, inv)
    return torch.cos(freqs), torch.sin(freqs)

def apply_rope(x, cos, sin):  # x: [B,T,H,D]
    B,T,H,D = x.shape
    x = x.view(B,T,H,D//2,2)
    x1,x2 = x[...,0], x[...,1]
    cos = cos[:T,:].view(1,T,1,-1)
    sin = sin[:T,:].view(1,T,1,-1)
    y1 = x1*cos - x2*sin
    y2 = x1*sin + x2*cos
    return torch.stack([y1,y2], dim=-1).view(B,T,H,D)

def masked_softmax_fp32(logits, mask, dim=-1):
    x = logits.float()
    if mask is not None:
        x = x + mask
    valid = torch.isfinite(x)
    row_has = valid.any(dim=dim, keepdim=True)
    x = torch.where(row_has, x, torch.zeros_like(x))
    x = x - x.max(dim=dim, keepdim=True).values
    ex = torch.exp(x)
    ex = torch.where(valid, ex, torch.zeros_like(ex))
    den = ex.sum(dim=dim, keepdim=True)
    return ex / (den + 1e-12)

class MLAAttention(nn.Module):
    def __init__(self, d_model, n_heads, head_dim, rope_max_len):
        super().__init__()
        self.nh, self.hd = n_heads, head_dim
        self.Wqc = nn.Linear(d_model, n_heads*head_dim, bias=False)
        self.Wkc = nn.Linear(d_model, n_heads*head_dim, bias=False)
        self.Wqr = nn.Linear(d_model, n_heads*head_dim, bias=False)
        self.Wkr = nn.Linear(d_model, head_dim, bias=False)  # shared per head via expand
        self.Wv  = nn.Linear(d_model, n_heads*head_dim, bias=False)
        self.Wo  = nn.Linear(n_heads*head_dim, d_model, bias=False)
        self.rope_max_len = rope_max_len
        self.register_buffer("rope_cos", None, persistent=False)
        self.register_buffer("rope_sin", None, persistent=False)
        self.last_max_logits = None
    def _rope(self, device, dtype):
        if self.rope_cos is None or self.rope_cos.device!=device or self.rope_cos.dtype!=dtype:
            c,s = build_rope_cache(self.hd, self.rope_max_len, device=device, dtype=dtype)
            self.rope_cos, self.rope_sin = c,s
    def forward(self, x, mask=None):
        B,T,C = x.shape
        self._rope(x.device, x.dtype)
        qc = self.Wqc(x).view(B,T,self.nh,self.hd)
        kc = self.Wkc(x).view(B,T,self.nh,self.hd)
        qr = self.Wqr(x).view(B,T,self.nh,self.hd)
        kr = self.Wkr(x).view(B,T,1,self.hd).expand(B,T,self.nh,self.hd)
        qr = apply_rope(qr, self.rope_cos, self.rope_sin)
        kr = apply_rope(kr, self.rope_cos, self.rope_sin)
        Q = qc + qr; K = kc + kr
        V = self.Wv(x).view(B,T,self.nh,self.hd)
        scale = 1.0 / math.sqrt(self.hd)
        logits = torch.einsum("bthd,bshd->bhts", Q,K).float() * scale
        with torch.no_grad():
            s = torch.nan_to_num(logits, nan=0.0, posinf=0.0, neginf=0.0)
            self.last_max_logits = s.amax(dim=(0,2,3)).detach()
        A = masked_softmax_fp32(logits, mask, dim=-1).to(Q.dtype)
        y = torch.einsum("bhts,bshd->bthd", A, V).contiguous()
        return self.Wo(y.view(B,T,self.nh*self.hd))

class SwiGLU(nn.Module):
    def __init__(self, d_model, hidden):
        super().__init__()
        self.w1 = nn.Linear(d_model, hidden, bias=False)
        self.w2 = nn.Linear(d_model, hidden, bias=False)
        self.w3 = nn.Linear(hidden, d_model, bias=False)
    def forward(self, x):
        return self.w3(F.silu(self.w1(x)) * self.w2(x))

class Expert(nn.Module):
    def __init__(self, d_model, d_ff):
        super().__init__()
        self.ff = SwiGLU(d_model, d_ff)
    def forward(self, x):
        return self.ff(x)

class TopKRouter(nn.Module):
    def __init__(self, d_model, n_experts, k):
        super().__init__()
        self.k, self.E = k, n_experts
        self.w = nn.Linear(d_model, n_experts, bias=False)
    def forward(self, x):
        logits = self.w(x.float())
        val, idx = torch.topk(logits, self.k, dim=-1)
        gates = F.softmax(val, dim=-1).to(x.dtype)
        return idx, gates, logits

class MoE(nn.Module):
    def __init__(self, d_model, n_experts, k_active, d_ff, shared=True):
        super().__init__()
        self.E = n_experts + (1 if shared else 0)
        self.k = k_active
        self.router = TopKRouter(d_model, self.E, self.k)
        self.experts = nn.ModuleList([Expert(d_model, d_ff) for _ in range(self.E)])
    def forward(self, x):
        B,T,C = x.shape
        idx, gates, logits = self.router(x)
        probs = F.softmax(logits.float(), dim=-1)
        me = probs.mean(dim=(0,1))
        ce = (probs > (1.0/self.E)).float().mean(dim=(0,1))
        aux = (me*ce).sum()*self.E
        out = torch.zeros_like(x)
        for i in range(self.k):
            ids = idx[...,i]          # (B,T)
            gate = gates[...,i].unsqueeze(-1)
            chunk = torch.zeros_like(x)
            for e in range(self.E):
                sel = (ids==e)
                if sel.any():
                    y = self.experts[e](x[sel])
                    chunk[sel] = y.to(chunk.dtype)
            out += gate.to(chunk.dtype) * chunk
        return out, aux

@dataclass
class K2Config:
    vocab_size: int = 32768
    d_model: int = 768
    n_heads: int = 12
    head_dim: int = 64
    n_layers: int = 8
    n_experts_total: int = 8
    top_k: int = 2
    d_ff: int = 1536
    rope_max_len: int = 4096
    qk_clip_tau: float = 100.0
    tie_word_embeddings: bool = False

class K2Mini(nn.Module):
    def __init__(self, cfg: K2Config):
        super().__init__()
        self.cfg = cfg
        self.tok = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList([self._block() for _ in range(cfg.n_layers)])
        self.norm = RMSNorm(cfg.d_model)
        self.lm = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_word_embeddings:
            self.lm.weight = self.tok.weight
        def _init(m):
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None: nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
        self.apply(_init)
    def _block(self):
        b = nn.Module()
        b.attn_norm = RMSNorm(self.cfg.d_model)
        b.attn = MLAAttention(self.cfg.d_model, self.cfg.n_heads, self.cfg.head_dim, self.cfg.rope_max_len)
        b.ff_norm = RMSNorm(self.cfg.d_model)
        b.moe = MoE(self.cfg.d_model, self.cfg.n_experts_total, self.cfg.top_k, self.cfg.d_ff, shared=True)
        return b
    def _ascii_mask(self, device):
        allowed = [9,10,13] + list(range(32,127))
        m = torch.zeros(self.cfg.vocab_size, dtype=torch.bool, device=device)
        m[allowed] = True
        return m
    def forward(self, ids, labels=None):
        B,T = ids.shape
        x = self.tok(ids)
        causal = torch.full((T,T), float("-inf"), device=x.device, dtype=torch.float32).triu(1)
        mask = causal.unsqueeze(0).unsqueeze(0)
        auxs=[]
        for blk in self.blocks:
            x = x + blk.attn(blk.attn_norm(x), mask=mask)
            ff,aux = blk.moe(blk.ff_norm(x))
            x = x + ff
            auxs.append(aux)
        x = self.norm(x)
        logits = self.lm(x)
        loss=None
        if labels is not None:
            ce_logits = logits[:,:-1].contiguous().view(-1, logits.size(-1)).float()
            ce_labels = labels[:,1:].contiguous().view(-1)
            loss = F.cross_entropy(ce_logits, ce_labels, ignore_index=-100)
        aux_mean = torch.stack(auxs).mean() if auxs else torch.tensor(0.0, device=x.device)
        return logits, aux_mean, loss
    def logprobs(self, ids):
        logits,_,_ = self(ids)
        logp = F.log_softmax(logits[:,-ids.size(1)+1:,:].float(), dim=-1)  # safe slice
        tgt = ids[:,1:].unsqueeze(-1)
        return logp.gather(-1, tgt).squeeze(-1)
    @torch.no_grad()
    def generate(self, ids, max_new_tokens=256, temperature=0.7, top_p=0.9):
        out = ids
        mask = self._ascii_mask(ids.device)
        for _ in range(max_new_tokens):
            logits,_,_ = self(out)
            next_logits = logits[:,-1,:].float().masked_fill(~mask, float("-inf"))
            if temperature>0:
                next_logits = next_logits/temperature
                probs = F.softmax(next_logits, dim=-1)
                if top_p<1.0:
                    sp, si = torch.sort(probs, dim=-1, descending=True)
                    cum = torch.cumsum(sp, dim=-1)
                    keep = cum<=top_p
                    keep[...,0]=True
                    filt = torch.zeros_like(probs)
                    filt.scatter_(dim=-1, index=si, src=sp*keep)
                    denom = filt.sum(dim=-1, keepdim=True).clamp_min(1e-12)
                    probs = filt/denom
                next_id = torch.multinomial(probs, num_samples=1)
            else:
                next_id = torch.argmax(next_logits, dim=-1, keepdim=True)
            out = torch.cat([out, next_id], dim=1)
        return out

# -------------------------
# Tokenizer & dataset adapter (DeepMind CodeFeedback)
# -------------------------

class ByteTokenizer:
    def __init__(self, vocab_size=32768):
        self.vocab_size = vocab_size
    def encode(self, s: str, max_len: Optional[int]=None) -> List[int]:
        ids = list(s.encode("utf-8"))
        return ids[:max_len] if max_len else ids
    def decode(self, ids: List[int]) -> str:
        b = bytes([(i & 0xFF) for i in ids])
        if b'\x00' in b: b = b.replace(b'\x00', b'')
        try:
            s = b.decode("utf-8")
        except UnicodeDecodeError:
            s = b.decode("utf-8", errors="ignore")
        out=[]
        for ch in s:
            oc=ord(ch)
            out.append(ch if ch in ("\n","\t","\r") or 32<=oc<=126 else " ")
        return "".join(out)

class CodeFeedbackAdapter:
    """
    Loads DeepMind CodeFeedback (or a saved-to-disk clone) and normalizes to:
    {
      'task': str,
      'candidates': [{'code': str, 'feedback': str, 'score': Optional[float], 'is_correct': bool}, ...],
      'best_index': int,
      'principles': List[str]
    }
    """
    DEFAULT_REPO = "HuggingFaceH4/Code-Feedback"
    def __init__(self, path_or_repo: Optional[str]=None, split="train", sample_limit: Optional[int]=None):
        repo = path_or_repo or self.DEFAULT_REPO
        # Map generic split names to H4 mirror split names when needed
        mapped_split = split
        if split in ("train", "test") and (repo.endswith("Code-Feedback") or "Code-Feedback" in repo):
            mapped_split = "train_sft" if split == "train" else "test_sft"
        self.dataset = self._load(repo, mapped_split)
        if sample_limit:
            self.dataset = self.dataset.select(range(min(sample_limit, len(self.dataset))))
        self.records = self._normalize_all(self.dataset)
        if not self.records:
            print("[SPCT] WARN: No usable records parsed.")
    def _load(self, path, split):
        if os.path.isdir(path):
            ds = load_from_disk(path)
            if isinstance(ds, DatasetDict):
                return ds[split]
            return ds
        return load_dataset(path, split=split)
    def _normalize_all(self, ds):
        out=[]
        for rec in ds:
            if "messages" in rec:
                norm = self._from_messages(rec["messages"])
            else:
                norm = self._from_legacy(rec)
            if norm is not None:
                out.append(norm)
        return out
    def _content_to_text(self, content) -> str:
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts=[]
            for chunk in content:
                if not isinstance(chunk, dict): continue
                tp = chunk.get("type")
                if tp == "text":
                    txt = chunk.get("text")
                    if isinstance(txt, str):
                        parts.append(txt)
                elif tp == "tool_call":
                    name = chunk.get("name") or "tool"
                    args = chunk.get("arguments")
                    args_str = ""
                    if isinstance(args, dict):
                        args_str = json.dumps(args, ensure_ascii=False)
                    elif isinstance(args, str):
                        args_str = args
                    parts.append(f"[Tool:{name}] {args_str}".strip())
            return "\n".join([p for p in parts if p])
        return ""
    def _from_messages(self, messages) -> Optional[Dict[str, any]]:
        if not isinstance(messages, list): return None
        user_chunks=[]
        assistant_msgs=[]
        for msg in messages:
            if not isinstance(msg, dict): continue
            text = self._content_to_text(msg.get("content"))
            if not text: continue
            role = msg.get("role","").lower()
            if role == "user":
                user_chunks.append(text.strip())
            elif role == "assistant":
                assistant_msgs.append(text.strip())
        if not assistant_msgs or not user_chunks:
            return None
        task = "\n\n".join(user_chunks)
        cands=[]
        last_idx = len(assistant_msgs) - 1
        for i, txt in enumerate(assistant_msgs):
            cands.append({
                "code": txt,
                "feedback": "",
                "score": float(10 if i==last_idx else 5 if i<last_idx else 0),
                "is_correct": i == last_idx
            })
        return {"task": task, "candidates": cands, "best_index": last_idx, "principles": []}
    def _from_legacy(self, rec) -> Optional[Dict[str, any]]:
        task = rec.get("prompt") or rec.get("question") or rec.get("problem") or rec.get("instruction") or ""
        if not isinstance(task,str): task=str(task)
        raw = rec.get("responses") or rec.get("solutions") or rec.get("candidates") \
            or rec.get("completions") or rec.get("samples") or rec.get("model_outputs")
        if raw is None: return None
        cands=[]; best_idx=None; best_score=-1e9
        for i,c in enumerate(raw):
            if isinstance(c,str):
                code=c; fb=""; score=None; corr=None
            else:
                code=c.get("solution") or c.get("code") or c.get("completion") or c.get("response") or c.get("text") or ""
                fb  = c.get("feedback") or c.get("critique") or c.get("rationale") or c.get("explanation") or ""
                sc  = c.get("score") or c.get("rating") or c.get("reward") or c.get("label") or c.get("quality")
                if isinstance(sc,(list,tuple)) and sc: sc=sc[0]
                score = float(sc) if isinstance(sc,(int,float)) else None
                v = c.get("verdict") or c.get("status") or c.get("result") or c.get("passed") or c.get("is_correct")
                if isinstance(v,bool): corr=v
                elif isinstance(v,(int,float)): corr=v>0
                else:
                    corr=None
            code = code or ""; fb = fb or ""
            corr = bool(corr) if corr is not None else False
            cands.append({"code":code,"feedback":fb,"score":score,"is_correct":corr})
            ns = score if isinstance(score,(int,float)) else (1.0 if corr else 0.0)
            if ns>best_score: best_score=ns; best_idx=i
        if not cands:
            return None
        if best_idx is None: best_idx=0
        pr = rec.get("principles")
        if isinstance(pr,list): pr=[str(p).strip() for p in pr if str(p).strip()]
        else: pr=[]
        return {"task":task,"candidates":cands,"best_index":int(best_idx),"principles":pr}
    def __len__(self): return len(self.records)
    def sample(self): return random.choice(self.records) if self.records else None

# -------------------------
# SPCT prompting & rewards
# -------------------------

SPCT_DEFAULT_PRINCIPLES = [
    "Reward responses that solve the task correctly and pass all tests.",
    "Prefer code that is concise, readable, and adheres to the requested interface.",
    "Penalize logic errors, missing edge-case handling, or unintended side effects.",
]

BEST_RESP_PATTERN = re.compile(
    r"best\s*(?:overall\s*)?(?:response|answer)\s*[:\-]?\s*(?:response\s*)?(?P<idx>\d+)",
    flags=re.IGNORECASE,
)

def detect_best_response_index(text: str) -> Optional[int]:
    m = BEST_RESP_PATTERN.search(text)
    if not m:
        return None
    try:
        return int(m.group("idx"))
    except Exception:
        return None

def spct_prompt(record: Dict[str,any]) -> str:
    lines=[
        "You are a self-principled reward model for coding tasks.",
        "Review each candidate solution, derive guiding principles, critique them, and assign integer scores.",
        "When you finish, identify the single best response.",
        "",
        "### Task",
        record.get("task","").strip(),
        "",
        "### Candidate Responses",
    ]
    for i,c in enumerate(record.get("candidates",[]),start=1):
        lines.append(f"[Response {i}]")
        lines.append(c.get("code","").rstrip() or "(no code provided)")
        lines.append("")
    lines.append("Respond with a structured analysis listing principles, per-response critiques, integer scores, and the index of the best response.")
    return "\n".join(lines)

def spct_target(record: Dict[str,any]) -> str:
    principles = record.get("principles") or SPCT_DEFAULT_PRINCIPLES
    cands = record.get("candidates",[])
    best = int(record.get("best_index",0))
    crit=[]; scores=[]
    for i,c in enumerate(cands, start=1):
        fb = c.get("feedback") or ""
        corr = bool(c.get("is_correct"))
        if fb: ct = fb.strip()
        elif corr: ct = "Implementation passes tests and returns the expected outputs."
        else: ct = "Fails to produce the required result or violates task constraints."
        crit.append(f"{i}. Response {i}: {ct}")
        sc = c.get("score")
        scores.append(f"{i}. Response {i}: {int(sc) if isinstance(sc,(int,float)) else (10 if corr else 0)}")
    parts=[
        "Principles:", *[f"- {p}" for p in principles], "",
        "Critiques:", *crit, "",
        "Scores:", *scores, "",
        f"Best response: Response {best+1}"
    ]
    return "\n".join(parts)

def deepcoder_like_reward(code: str, entry: str, tests: Optional[List[Dict[str,any]]]) -> float:
    # +0.10 parse & defines entry, +0.20 first test, +0.70 * fraction
    bonus=0.0
    try:
        import ast
        ast.parse(code)
        if f"def {entry}" in code: bonus+=0.10
    except Exception:
        return 0.0
    if not tests: return bonus
    try:
        if run_code_tests(code, [tests[0]], entry): bonus+=0.20
        passed=0
        for t in tests:
            try:
                if run_code_tests(code, [t], entry):
                    passed+=1
            except Exception:
                pass
        frac = passed / max(1,len(tests))
        return min(1.0, bonus + 0.70*frac)
    except Exception:
        return bonus

def run_code_tests(code: str, tests: List[Dict[str,any]], entry: str="solve", timeout_sec=2) -> bool:
    code = textwrap.dedent(code)
    with tempfile.TemporaryDirectory() as tmp:
        main_py = os.path.join(tmp,"main.py")
        with open(main_py,"w",encoding="utf-8") as f: f.write(code)
        drv = os.path.join(tmp,"driver.py")
        driver = f"""
import importlib, json, sys, traceback
m = importlib.import_module("main")
ok = True
tests = json.loads(sys.stdin.read())
for t in tests:
    func = getattr(m, t.get("entry", "{entry}"), None)
    if func is None:
        ok = False; break
    out = func(*t.get("input", []))
    if out != t.get("output"):
        ok = False; break
print("OK" if ok else "FAIL")
"""
        with open(drv,"w",encoding="utf-8") as f: f.write(textwrap.dedent(driver))
        p = subprocess.Popen([sys.executable, drv], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=tmp)
        out,err = p.communicate(input=json.dumps(tests).encode("utf-8"), timeout=timeout_sec)
        return out.decode("utf-8").strip()=="OK"

# -------------------------
# Training: RFT + GRPO
# -------------------------

@dataclass
class RFTConfig:
    steps: int = 1000
    max_prompt_len: int = 768
    max_target_len: int = 512
    lr: float = 5e-5
    betas: Tuple[float,float] = (0.9,0.95)
    eps: float = 1e-8
    grad_clip: float = 1.0
    log_every: int = 50

@dataclass
class GRPOConfig:
    steps: int = 200
    samples_per_prompt: int = 4
    max_prompt_len: int = 768
    max_target_len: int = 512
    temperature: float = 0.7
    top_p: float = 0.9
    lr: float = 1e-4
    betas: Tuple[float,float] = (0.9,0.95)
    eps: float = 1e-8
    grad_clip: float = 1.0
    kl_beta: float = 0.02         # KL to EMA (0 disables)
    ema_decay: float = 0.999
    debug_samples: bool = False

def build_optimizer(model, lr, betas, eps):
    decay, nodecay = [], []
    for n,p in model.named_parameters():
        if not p.requires_grad: continue
        is_bias = n.endswith(".bias")
        is_norm = "norm" in n.lower()
        is_emb  = "tok" in n.lower() and "weight" in n
        if p.ndim==1 or is_bias or is_norm or is_emb:
            nodecay.append(p)
        else:
            decay.append(p)
    return AdamW([{"params":decay, "weight_decay":0.1}, {"params":nodecay, "weight_decay":0.0}],
                 lr=lr, betas=betas, eps=eps)

def rft_loop(model: K2Mini, tok: ByteTokenizer, adapter: CodeFeedbackAdapter, device: str, cfg: RFTConfig):
    model.train()
    opt = build_optimizer(model, cfg.lr, cfg.betas, cfg.eps)
    t0=time.time(); last_log=t0
    for step in range(1, cfg.steps+1):
        rec = adapter.sample()
        if rec is None: continue
        prompt = spct_prompt(rec)
        target = spct_target(rec)
        p_ids = tok.encode(prompt, cfg.max_prompt_len)
        t_ids = tok.encode(target, cfg.max_target_len)
        ids = (p_ids + t_ids)[:cfg.max_prompt_len+cfg.max_target_len]
        if not ids: continue
        x = torch.tensor(ids, device=device).unsqueeze(0)
        labels = x.clone()
        cutoff = min(len(p_ids), len(ids))
        labels[:,:cutoff] = -100

        logits, aux, loss = model(x, labels=labels)
        if not torch.isfinite(loss):
            opt.zero_grad(set_to_none=True); continue

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        opt.step()

        if step==1 or step%cfg.log_every==0 or time.time()-last_log>=30:
            elapsed=time.time()-t0
            eta = elapsed/step * max(0,cfg.steps-step)
            loss_val = loss.detach().item()
            aux_val = aux.detach().item() if isinstance(aux, torch.Tensor) else float(aux)
            print(f"[SPCT RFT] step {step}/{cfg.steps} | loss={loss_val:.4f} | aux={aux_val:.4f} | elapsed={format_seconds(elapsed)} | eta={format_seconds(eta)}")
            last_log=time.time()

class EMAPolicy:
    def __init__(self, model: nn.Module, decay: float=0.999):
        self.decay=decay
        self.shadow = {k: v.detach().clone() for k,v in model.state_dict().items()}
        for t in self.shadow.values():
            t.requires_grad_(False)
    @torch.no_grad()
    def update(self, model: nn.Module):
        for k,v in model.state_dict().items():
            self.shadow[k].mul_(self.decay).add_(v.detach(), alpha=(1.0-self.decay))
    def to_model(self, model: nn.Module):
        model.load_state_dict(self.shadow, strict=True)

def grpo_loop(model: K2Mini, tok: ByteTokenizer, adapter: CodeFeedbackAdapter, device: str, cfg: GRPOConfig):
    model.train()
    opt = build_optimizer(model, cfg.lr, cfg.betas, cfg.eps)

    ema = EMAPolicy(model, decay=cfg.ema_decay) if cfg.kl_beta>0 else None
    t0=time.time(); last_log=t0
    for step in range(1, cfg.steps+1):
        rec = adapter.sample()
        if rec is None: continue
        prompt = spct_prompt(rec)
        p_ids = tok.encode(prompt, cfg.max_prompt_len)
        if not p_ids: continue
        x = torch.tensor(p_ids, device=device).unsqueeze(0)

        # Sample K candidates
        samples=[]
        with torch.no_grad():
            for _ in range(cfg.samples_per_prompt):
                gen = model.generate(x, max_new_tokens=cfg.max_target_len, temperature=cfg.temperature, top_p=cfg.top_p)
                samples.append(gen)

        decoded=[]
        for gen in samples:
            tail = tok.decode(gen[0].tolist()[len(p_ids):])
            decoded.append(tail)

        logps=[model.logprobs(gen) for gen in samples]

        # Derive reward from SPCT "best" index using a forgiving pattern match
        best = int(rec.get("best_index",0))+1
        rewards=[]; debug_rows=[]
        for idx, text in enumerate(decoded):
            text_clean = text.strip()
            match_idx = detect_best_response_index(text_clean)
            text_lower = text_clean.lower()
            reward = -1.0
            if match_idx == best:
                reward = 1.0
            elif match_idx is not None:
                reward = 0.3
            elif f"response {best}" in text_lower:
                reward = 0.2
            rewards.append(reward)
            if cfg.debug_samples:
                snippet = text_clean[:200].replace("\n"," ")
                snippet = "".join(ch if 32 <= ord(ch) <= 126 else " " for ch in snippet)
                debug_rows.append((idx+1, reward, match_idx, snippet))
        R = torch.tensor(rewards, device=device, dtype=torch.float32)
        adv = R - R.mean()

        # Loss: -(adv * avg_logp_tail) + KL(π||EMA) if enabled
        loss = torch.zeros((), device=device)
        denom = max(1, len(logps))
        for a, lp in zip(adv.detach(), logps):
            seq_lp = lp[:,-cfg.max_target_len:].mean()
            loss = loss - a * seq_lp
        loss = loss / denom

        if cfg.kl_beta>0:
            teacher = K2Mini(model.cfg).to(device)
            teacher.load_state_dict(ema.shadow, strict=True)
            with torch.no_grad():
                t_logits,_,_ = teacher(x)
            s_logits,_,_ = model(x)
            p = F.log_softmax(s_logits[:,-1,:].float(), dim=-1)
            q = F.softmax(t_logits[:,-1,:].float(), dim=-1)
            kl = F.kl_div(p, q, reduction="batchmean")
            loss = loss + cfg.kl_beta * kl

        if not torch.isfinite(loss):
            opt.zero_grad(set_to_none=True); continue
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        opt.step()
        if ema: ema.update(model)

        if step==1 or step%max(1,cfg.steps//10)==0 or time.time()-last_log>=60:
            elapsed=time.time()-t0
            reward_mean = float(R.mean().item())
            reward_std = float(R.std(unbiased=False).item()) if len(R)>1 else 0.0
            print(f"[SPCT GRPO] step {step}/{cfg.steps} | reward_mean={reward_mean:.3f} | reward_std={reward_std:.3f} | loss={loss.detach().item():.4f} | elapsed={format_seconds(elapsed)}")
            if cfg.debug_samples and debug_rows:
                for idx, reward, match_idx, snippet in debug_rows:
                    tag = f"match={match_idx}" if match_idx is not None else "match=None"
                    print(f"    [sample {idx}] reward={reward:.2f} {tag} | {snippet}")
            last_log=time.time()

# -------------------------
# CLI & entry
# -------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-path", type=str, default=None, help="Local saved dataset dir for Code-Feedback (optional).")
    ap.add_argument("--dataset-split", type=str, default="train_sft")
    ap.add_argument("--dataset-limit", type=int, default=None)
    ap.add_argument("--steps-rft", type=int, default=1000)
    ap.add_argument("--steps-grpo", type=int, default=200)
    ap.add_argument("--samples-per-prompt", type=int, default=4)
    ap.add_argument("--max-prompt", type=int, default=768)
    ap.add_argument("--max-target", type=int, default=512)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--rft-lr", type=float, default=5e-5)
    ap.add_argument("--grpo-lr", type=float, default=1e-4)
    ap.add_argument("--kl-beta", type=float, default=0.02, help="KL to EMA during GRPO (0 disables).")
    ap.add_argument("--grpo-debug", action="store_true", help="Print sample snippets and rewards during GRPO.")
    args = ap.parse_args()

    device = pick_device()
    print(f"[Device] {device}")

    # Model
    cfg = K2Config()
    model = K2Mini(cfg).to(device)
    # Keep fp32 norms for stability
    for m in model.modules():
        if isinstance(m, RMSNorm): m.to(dtype=torch.float32)
    model.to(dtype=torch.float32)
    print(f"[Model] d_model={cfg.d_model} | layers={cfg.n_layers} | heads={cfg.n_heads} | moe={cfg.n_experts_total}x, top_k={cfg.top_k}")

    # Dataset
    if args.dataset_path:
        print(f"[Data] Loading local dataset: {args.dataset_path}")
    adapter = CodeFeedbackAdapter(args.dataset_path, split=args.dataset_split, sample_limit=args.dataset_limit)
    print(f"[Data] DeepMind CodeFeedback: records={len(adapter)} split={args.dataset_split} source={'local' if args.dataset_path else 'hf'}")

    tok = ByteTokenizer(vocab_size=cfg.vocab_size)

    # RFT
    if args.steps_rft>0:
        rft_cfg = RFTConfig(steps=args.steps_rft, max_prompt_len=args.max_prompt,
                            max_target_len=args.max_target, lr=args.rft_lr)
        print(f"[Stage] SPCT RFT | steps={rft_cfg.steps} | lr={rft_cfg.lr}")
        rft_loop(model, tok, adapter, device, rft_cfg)

    # GRPO
    if args.steps_grpo>0:
        grpo_cfg = GRPOConfig(steps=args.steps_grpo, samples_per_prompt=args.samples_per_prompt,
                              max_prompt_len=args.max_prompt, max_target_len=args.max_target,
                              temperature=args.temperature, top_p=args.top_p, lr=args.grpo_lr,
                              kl_beta=args.kl_beta, debug_samples=args.grpo_debug)
        print(f"[Stage] SPCT GRPO | steps={grpo_cfg.steps} | K={grpo_cfg.samples_per_prompt} | lr={grpo_cfg.lr} | KL-beta={grpo_cfg.kl_beta}")
        grpo_loop(model, tok, adapter, device, grpo_cfg)

    # Save checkpoint
    ckpt = {"model": model.state_dict(), "cfg": cfg.__dict__}
    os.makedirs("checkpoints", exist_ok=True)
    path = os.path.join("checkpoints", f"spct_final_{uuid.uuid4().hex[:8]}.pt")
    torch.save(ckpt, path)
    print(f"[Save] Wrote {path}")

if __name__ == "__main__":
    main()
