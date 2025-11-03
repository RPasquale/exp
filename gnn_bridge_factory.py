import os
import csv
import torch
import torch.nn as nn
from typing import Optional, Tuple

# Defer heavy imports to avoid circulars and improve robustness
from importlib import import_module


class FrozenNodeEncoder(nn.Module):
    def __init__(self, embeddings: torch.Tensor):
        super().__init__()
        self.emb = nn.Embedding(embeddings.size(0), embeddings.size(1))
        with torch.no_grad():
            self.emb.weight.copy_(embeddings)
        for p in self.parameters():
            p.requires_grad_(False)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        return self.emb(idx)


def train_gnn_make_node_encoder(path: str, arch: str, device: torch.device,
                                steps: int = 200, lappe: bool = True, rwse: bool = False,
                                pos_method: str = "diff", max_nodes: int = 10000) -> Tuple[nn.Module, int]:
    # Try full GNN.py API first; fallback to local minimal pipeline
    try:
        GNN = import_module('GNN')
        if all(hasattr(GNN, nm) for nm in ("load_paths","assemble","build_homo_data","run_train_homo")):
            paths = GNN.load_paths(path)
            cfg = GNN.assemble(paths, label_override=None, edge_label_override=None, default_k=10, mutual=False)
            if cfg["mode"] != "homo":
                raise RuntimeError("Current integration expects homogeneous graphs for node embeddings")
            data, hyper, _best_label, edge_dim, pos_pack = GNN.build_homo_data(
                cfg, arch, device, label_override=None, add_lappe=lappe, add_rwse=rwse, pos_method=pos_method
            )
            node_pe, pos_ij, pos_dim = pos_pack
            # Optionally subsample nodes for memory-constrained quick test
            if max_nodes is not None and data.x.size(0) > max_nodes:
                idx = torch.arange(max_nodes)
                data.x = data.x[idx]
                if hasattr(data, 'edge_index') and data.edge_index is not None:
                    # filter edges to subgraph (approximate; drops edges to >max_nodes)
                    ei = data.edge_index
                    mask = (ei[0] < max_nodes) & (ei[1] < max_nodes)
                    data.edge_index = ei[:, mask]
            best_val, test_metric, enc, head = GNN.run_train_homo(
                data, arch, {**hyper, "eval_every": max(steps//10, 10)}, device,
                steps=steps, lr=3e-4, wd=1e-4, heads=8 if arch=="gtr" else 4, layers=3 if arch=="gtr" else 2,
                edge_dim=edge_dim, pos_dim=pos_dim, use_neighbor=False, fanout=(15,10,5), node_pe=node_pe, build_pos_from=pos_method
            )
            enc.eval()
            with torch.no_grad():
                if arch == "gatv2":
                    H = enc(data.x.to(device), data.edge_index.to(device))
                else:
                    H = enc(
                        data.x.to(device), data.edge_index.to(device),
                        data.edge_attr.to(device) if getattr(data, "edge_attr", None) is not None else None,
                        pos_ij.to(device) if pos_ij is not None else None
                    )
                H = H.detach().cpu()
            node_encoder = FrozenNodeEncoder(H)
            return node_encoder, H.size(1)
    except Exception:
        pass

    # ---------- Minimal local fallback (no torch_geometric dependency required) ----------
    import pandas as pd
    import numpy as np
    import torch.nn.functional as F

    nodes_csv = os.path.join(path, "nodes.csv") if os.path.isdir(path) else path
    if os.path.isdir(path) and not os.path.exists(nodes_csv):
        # search first csv under dir
        for fname in os.listdir(path):
            if fname.endswith(".csv"):
                nodes_csv = os.path.join(path, fname); break
    df = pd.read_csv(nodes_csv)
    # Expect id,text,label
    if "id" not in df.columns:
        df = df.reset_index().rename(columns={"index":"id"})
    text_col = "text" if "text" in df.columns else df.columns[1]

    # Simple hashing features
    def hash_embed(col: pd.Series, buckets=8192, dim=32):
        emb = nn.Embedding(buckets, dim).to(device)
        nn.init.normal_(emb.weight, mean=0.0, std=0.02)
        idx = torch.from_numpy(np.fromiter(((hash(str(v)) % buckets) for v in col.astype(str)), count=len(col), dtype=np.int64)).to(device)
        with torch.no_grad():
            return emb(idx).float()

    X = hash_embed(df[text_col])  # [N, d]
    N, d = X.shape
    # Cap N to avoid O(N^2) memory; subsample deterministically
    N_cap = max_nodes or 10000
    if N > N_cap:
        idx = torch.arange(N)[:N_cap]
        X = X[idx]
        N = N_cap
    # Cosine kNN (cheap):
    k = min(10, max(2, N-1))
    # Move to CPU for memory-heavy matmul
    Xn = F.normalize(X, p=2, dim=1).to("cpu")
    sims = Xn @ Xn.T
    topk = torch.topk(sims, k+1, dim=1).indices
    src = []; dst = []
    for i in range(N):
        for j in topk[i].tolist():
            if j==i: continue
            src.append(j); dst.append(i)
    edge_index = torch.tensor([src, dst], dtype=torch.long, device="cpu")

    # Simple 2-layer message passing (no PyG): one round of mean aggregation repeated L times
    hidden = 256
    out_dim = 256
    W0 = nn.Linear(d, out_dim).to(device)  # projection for reconstruction term
    W1 = nn.Linear(d, hidden).to(device)
    W2 = nn.Linear(hidden, out_dim).to(device)
    params = list(W0.parameters()) + list(W1.parameters()) + list(W2.parameters())
    opt = torch.optim.AdamW(params, lr=3e-4)

    def aggregate(x, ei):
        src, dst = ei
        msg = x[src]
        out = torch.zeros_like(x)
        out.index_add_(0, dst, msg)
        deg = torch.bincount(dst, minlength=x.size(0)).clamp_min(1).view(-1,1)
        return out / deg

    X = Xn.to(device)
    X0 = X.detach()
    ei_dev = edge_index.to(device)
    for step in range(min(steps, 200)):
        opt.zero_grad(set_to_none=True)
        h = F.relu(W1(X))
        for _ in range(2):
            h = aggregate(h, ei_dev)
            h = F.relu(h)
        z = W2(h)
        # Simple graph smoothing objective towards neighbors
        s = z[ei_dev[0]] - z[ei_dev[1]]
        recon = z - W0(X)
        loss = (s.pow(2).mean() + 1e-3 * recon.pow(2).mean())
        loss.backward(); opt.step()

    H = z.detach().cpu()
    node_encoder = FrozenNodeEncoder(H)
    return node_encoder, H.size(1)


def download_gnn_preset(preset: str, out_dir: str, max_rows: Optional[int] = None) -> str:
    """Download a small dataset and export a single nodes.csv suitable for GNN training.
    Returns the directory path containing the CSVs (can be passed to GNN assemble).
    Presets: deepcoder | synthetic2rl | codecontests
    """
    os.makedirs(out_dir, exist_ok=True)
    nodes_path = os.path.join(out_dir, "nodes.csv")
    try:
        from datasets import load_dataset
    except Exception as e:
        raise RuntimeError("Please install 'datasets' to use --gnn-download") from e

    rows = []
    if preset == "deepcoder":
        ds = load_dataset("PrimeIntellect/deepcoder-gold-standard-solutions", split="train")
        for i, r in enumerate(ds):
            text = (r.get("prompt", "") or "").strip()
            sol = (r.get("gold_standard_solution", "") or "").strip()
            label = 1 if len(sol) > 0 else 0
            rows.append((i, text, label))
    elif preset == "synthetic2rl":
        ds = load_dataset("PrimeIntellect/SYNTHETIC-2-RL", split="train")
        def pick(row, keys):
            for k in keys:
                if k in row and isinstance(row[k], str) and row[k]: return row[k]
            return ""
        for i, r in enumerate(ds):
            prompt = pick(r, ["prompt","instruction","question","input","description"]).strip()
            diff = 0.5
            for k in r.keys():
                if "pass" in k or "difficulty" in k:
                    try:
                        v = float(r[k]);
                        if 0 <= v <= 1: diff = v; break
                    except: pass
            rows.append((i, prompt, diff))
    elif preset == "codecontests":
        ds = load_dataset("deepmind/code_contests", split="train")
        def first_sol(row):
            sols = row.get("solutions", None)
            if isinstance(sols, list) and len(sols)>0 and isinstance(sols[0], dict):
                code = sols[0].get("solution", None) or sols[0].get("code", None)
                if isinstance(code, str) and code.strip(): return code
            if isinstance(sols, list) and len(sols)>0 and isinstance(sols[0], str):
                return sols[0]
            return ""
        for i, r in enumerate(ds):
            desc = (r.get("description", "") or "").strip()
            sol = first_sol(r)
            label = 1 if sol else 0
            rows.append((i, desc, label))
    else:
        raise ValueError(f"Unknown preset: {preset}")

    # Write nodes.csv with columns: id,text,label
    with open(nodes_path, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["id", "text", "label"])  # headers
        count = 0
        for i, text, label in rows:
            wr.writerow([i, text, label])
            count += 1
            if max_rows is not None and count >= max_rows:
                break
    return out_dir
