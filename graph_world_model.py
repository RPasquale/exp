# wm_world_gnn_all_in_one.py
from __future__ import annotations
import math, random, time, os, argparse, hashlib, json
from dataclasses import dataclass
from typing import Optional, Tuple, Dict, Any, Callable, List
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import os
import csv
import torch
import torch.nn as nn
from typing import Optional, Tuple

# Defer heavy imports to avoid circulars and improve robustness
from importlib import import_module

# autognn_linkpos.py
# Universal, auto-ingest GNN trainer with:
# - Multi-file ingest (nodes/edges or directory)
# - Homo + Hetero (bipartite & multi-relation) graphs
# - Node / Graph / Edge tasks + Link Prediction (neg sampling)
# - Graph Positional Encodings: LapPE + RWSE (edge-relative bias in GraphTransformer)
# - Edge features -> attention bias (GraphTransformer)
# - Optional NeighborLoader mini-batching for large graphs
# - Tiny AutoML over {heads,layers,lr,optim,scheduler}; AMP, grad-clip, early-stop
#
# Requirements: torch, torch_geometric, pandas, numpy
# Optional: scikit-learn (kNN), pyarrow (parquet)
# (No SciPy required; Laplacian built with PyG utils; eigen done with torch where feasible)

import argparse, os, glob, math, sys
from typing import List, Tuple, Optional, Dict, Any
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch_geometric.data import Data, HeteroData
from torch_geometric.nn import (
    GATv2Conv, HeteroConv, global_mean_pool
)
from torch_geometric.utils import (
    softmax, get_laplacian, to_undirected, negative_sampling, subgraph
)
from torch_geometric.loader import NeighborLoader

# ----------------------- Optional deps -----------------------
try:
    from sklearn.neighbors import NearestNeighbors
    HAVE_SK = True
except Exception:
    HAVE_SK = False

SUPPORTED = (".csv", ".tsv", ".parquet", ".pq", ".json", ".jsonl")

# ----------------------- IO helpers -----------------------
def _load_one(path: str) -> pd.DataFrame:
    ext = os.path.splitext(path)[1].lower()
    if ext in [".csv", ".tsv"]:
        return pd.read_csv(path, sep="," if ext==".csv" else "\t")
    if ext in [".parquet", ".pq"]:
        return pd.read_parquet(path)
    if ext in [".json", ".jsonl"]:
        return pd.read_json(path, lines=True)
    raise ValueError(f"Unsupported file: {ext}")

def load_paths(path_arg: str) -> List[str]:
    paths = []
    for tok in path_arg.split(","):
        tok = tok.strip()
        if os.path.isdir(tok):
            for ext in SUPPORTED:
                paths.extend(glob.glob(os.path.join(tok, f"*{ext}")))
        else:
            paths.append(tok)
    paths = [p for p in paths if os.path.splitext(p)[1].lower() in SUPPORTED]
    if not paths:
        raise FileNotFoundError(f"No supported files found in: {path_arg}")
    return sorted(paths)

# ----------------------- Schema inference -----------------------
def _first(mp, names):
    for n in names:
        if n in mp: return mp[n]
    return None

def guess_cols(df: pd.DataFrame) -> Dict[str, Optional[str]]:
    mp = {c.lower(): c for c in df.columns}
    src = _first(mp, ["src","source","u","from","user","node_u","left","head"])
    dst = _first(mp, ["dst","target","v","to","item","node_v","right","tail"])
    nid = _first(mp, ["id","node_id","nid","index","_id"])
    y   = _first(mp, ["label","y","target","class","category"])
    weight = _first(mp, ["weight","w","edge_weight","rating","score"])
    etype  = _first(mp, ["type","edge_type","rel","relation"])
    uid = _first(mp, ["user_id","uid","u_id","customer_id","account_id"])
    iid = _first(mp, ["item_id","iid","i_id","product_id","movie_id"])
    gid = _first(mp, ["graph_id","gid","session_id","mol_id","molecule_id","group_id","component_id"])
    eyl  = _first(mp, ["edge_label","y_edge","edge_class","edge_target"])
    return {"src":src,"dst":dst,"nid":nid,"y":y,"weight":weight,"etype":etype,"uid":uid,"iid":iid,"gid":gid,"edge_label":eyl}

def is_edge_table(df: pd.DataFrame) -> bool:
    c = guess_cols(df)
    return bool(c["src"] and c["dst"]) or bool(c["uid"] and c["iid"])

def is_node_table(df: pd.DataFrame) -> bool:
    return bool(guess_cols(df)["nid"])

def split_node_edge_tables(dfs: List[pd.DataFrame]) -> Tuple[Optional[pd.DataFrame], Optional[pd.DataFrame]]:
    nodes, edges = None, None
    for d in dfs:
        if is_edge_table(d) and edges is None:
            edges = d
        elif is_node_table(d) and nodes is None:
            nodes = d
    if nodes is None and edges is None:
        return dfs[0], None
    if nodes is None and edges is not None:
        return None, edges
    if nodes is not None and edges is None:
        return nodes, None
    return nodes, edges

def infer_label_candidates(df: pd.DataFrame, prefer: Optional[str]=None) -> List[Tuple[str,str]]:
    # Return [(column, task_type)], task_type in {"node_cls","node_reg","graph_cls","graph_reg"}
    cols = guess_cols(df)
    gid = cols["gid"]
    cands = []
    # Priority: explicit prefer
    if prefer and prefer in df.columns:
        t = "node_reg" if (pd.api.types.is_float_dtype(df[prefer]) or df[prefer].nunique()>100) else "node_cls"
        cands.append((prefer, t))
    # Named hints
    for nm in ["label","target","class","y","category"]:
        real = next((c for c in df.columns if c.lower()==nm), None)
        if real and real != prefer:
            t = "node_reg" if (pd.api.types.is_float_dtype(df[real]) or df[real].nunique()>100) else "node_cls"
            cands.append((real, t))
    # Other plausible columns
    for c in df.columns:
        if any(c==x for x,_ in cands): continue
        s = df[c]
        if pd.api.types.is_numeric_dtype(s) and s.nunique()>1:
            if s.nunique() <= 100 and pd.api.types.is_integer_dtype(s):
                cands.append((c,"node_cls"))
            else:
                cands.append((c,"node_reg"))
        elif s.dtype==object and 2 <= s.nunique() <= 1000:
            cands.append((c,"node_cls"))
    # Upgrade to graph-level if per-graph constant
    if gid and gid in df.columns:
        g = df.groupby(gid)
        out = []
        for col, t in cands:
            try:
                pg = g[col].nunique()
                if pg.max() == 1 and pg.min() == 1 and df[gid].nunique() > 1:
                    t = "graph_reg" if (pd.api.types.is_float_dtype(df[col]) or df[col].nunique()>100) else "graph_cls"
            except Exception:
                pass
            out.append((col, t))
        cands = out
    # unique preserve
    seen, uniq = set(), []
    for it in cands:
        if it[0] not in seen:
            uniq.append(it); seen.add(it[0])
    return uniq[:6]

# ----------------------- Feature encoders -----------------------
class HashEmbedder(nn.Module):
    def __init__(self, buckets=4096, dim=16):
        super().__init__()
        self.emb = nn.Embedding(buckets, dim)
        nn.init.normal_(self.emb.weight, mean=0.0, std=0.02)
        self.buckets = buckets
    @torch.no_grad()
    def encode(self, arr: np.ndarray) -> np.ndarray:
        idx = np.fromiter(((hash(str(v)) % self.buckets) for v in arr), count=len(arr), dtype=np.int64)
        return self.emb(torch.from_numpy(idx)).cpu().numpy().astype(np.float32)

def build_node_features(nodes: pd.DataFrame, drop_cols: List[str], add_cols: Optional[List[str]]=None) -> torch.Tensor:
    X_parts = []
    he = HashEmbedder(4096, 16)
    add_cols = add_cols or []
    for c in nodes.columns:
        if c in drop_cols and c not in add_cols: continue
        s = nodes[c]
        if pd.api.types.is_numeric_dtype(s):
            x = s.to_numpy(dtype=np.float32)
            mu, st = float(np.mean(x)), float(np.std(x) + 1e-8)
            x = (x-mu)/st
            X_parts.append(x.reshape(-1,1))
        else:
            X_parts.append(he.encode(s.astype(str).fillna("").to_numpy()))
    if not X_parts:
        return torch.zeros((len(nodes),1), dtype=torch.float32)
    X = np.concatenate(X_parts, axis=1)
    return torch.from_numpy(X.astype(np.float32))

# ----------------------- Graph builders -----------------------
def knn_edges(X: torch.Tensor, k: int=10, metric="euclidean", mutual=False) -> torch.Tensor:
    N = X.shape[0]
    if HAVE_SK:
        nbrs = NearestNeighbors(n_neighbors=min(k+1, N), metric=metric).fit(X.numpy())
        _, idx = nbrs.kneighbors(X.numpy(), return_distance=True)
        src, dst = [], []
        for i in range(N):
            neigh = idx[i,1:]
            for j in neigh:
                src.append(int(j)); dst.append(i)
        edge = torch.tensor([src, dst], dtype=torch.long)
    else:
        Xn = F.normalize(X, p=2, dim=1)
        sims = Xn @ Xn.T
        topk = torch.topk(sims, min(k+1, N), dim=1).indices
        src, dst = [], []
        for i in range(N):
            for j in topk[i].tolist():
                if j==i: continue
                src.append(j); dst.append(i)
        edge = torch.tensor([src, dst], dtype=torch.long)
    if mutual:
        E = set((int(s),int(d)) for s,d in zip(edge[0].tolist(), edge[1].tolist()))
        src2, dst2 = [], []
        for s,d in E:
            if (d,s) in E:
                src2.append(s); dst2.append(d)
        edge = torch.tensor([src2,dst2], dtype=torch.long)
    return edge

def degree_features(edge_index: torch.Tensor, N: int) -> torch.Tensor:
    deg = torch.zeros(N, dtype=torch.float32)
    deg.index_add_(0, edge_index[1], torch.ones(edge_index.size(1)))
    return deg.view(-1,1)

# ----------------------- Positional Encodings -----------------------
@torch.no_grad()
def laplacian_pe(edge_index: torch.Tensor, num_nodes: int, k: int = 16, norm: bool = True) -> Optional[torch.Tensor]:
    """Compute Laplacian eigenvectors (k) as node PE. Fallback to None if too large or fails."""
    try:
        ei = to_undirected(edge_index, num_nodes=num_nodes)
        L_edge, L_weight = get_laplacian(ei, normalization='sym' if norm else None, num_nodes=num_nodes)
        # Build dense Laplacian (may be heavy); try only for small graphs
        if num_nodes > 5000:
            return None
        L = torch.zeros((num_nodes, num_nodes), dtype=torch.float32)
        for (i, j), w in zip(L_edge.t().tolist(), L_weight.tolist()):
            L[i, j] += w
        # Symmetrize (just in case)
        L = (L + L.T) * 0.5
        # Eigen decomposition
        evals, evecs = torch.linalg.eigh(L)  # ascending
        k = min(k, num_nodes)
        return evecs[:, :k].float()
    except Exception:
        return None

@torch.no_grad()
def rwse_return_probs(edge_index: torch.Tensor, num_nodes: int, k: int = 8) -> Optional[torch.Tensor]:
    """Compute RWSE as k-step return probabilities (diag P^k)."""
    try:
        # Build row-normalized transition matrix P (sparse)
        ei = to_undirected(edge_index, num_nodes=num_nodes)
        row = ei[0]; col = ei[1]
        deg = torch.bincount(row, minlength=num_nodes).clamp(min=1).float()
        val = torch.ones(ei.size(1), dtype=torch.float32) / deg[row]
        P = torch.sparse_coo_tensor(ei, val, size=(num_nodes, num_nodes))
        # Compute diag(P^k)
        diag_list = []
        x = torch.eye(num_nodes, dtype=torch.float32)  # dense identity; will convert through sparse mm
        # Efficiently compute diag via power iteration on one-hot basis could be heavy; for moderate N okay.
        if num_nodes > 4000:
            return None
        Pk = P
        for step in range(1, k+1):
            # Multiply dense by sparse: (P^step) = Pk
            Pk_dense = Pk.to_dense()
            diag_list.append(torch.diag(Pk_dense).unsqueeze(1))
            Pk = torch.sparse.mm(P, Pk)  # next power
        RW = torch.cat(diag_list, dim=1)  # [N, k]
        # Standardize per-dim
        mu, st = RW.mean(0, keepdim=True), RW.std(0, keepdim=True) + 1e-8
        return ((RW - mu) / st).float()
    except Exception:
        return None

def build_edge_pos_bias_from_node_pe(node_pe: Optional[torch.Tensor], edge_index: torch.Tensor, method: str = "diff") -> Optional[torch.Tensor]:
    """Construct per-edge positional features from node PE to be fed as attention bias."""
    if node_pe is None: return None
    src, dst = edge_index
    if method == "diff":
        pe = node_pe[dst] - node_pe[src]  # [E, d]
    else:
        pe = torch.cat([node_pe[dst], node_pe[src]], dim=1)
    return pe

# ----------------------- Homo Models -----------------------
class GATEncoder(nn.Module):
    def __init__(self, in_dim, hid=256, out_dim=256, n_layers=3, heads=4, drop=0.2):
        super().__init__()
        dims = [in_dim] + [hid]*(n_layers-1) + [out_dim]
        self.layers = nn.ModuleList([
            GATv2Conv(dims[i], dims[i+1]//heads, heads=heads, concat=False, dropout=drop)
            for i in range(n_layers)
        ])
        self.lns = nn.ModuleList([nn.LayerNorm(dims[i+1]) for i in range(n_layers)])
        self.drop = nn.Dropout(drop)
    def forward(self, x, edge_index):
        for conv, ln in zip(self.layers, self.lns):
            h = conv(x, edge_index)
            x = ln(x + self.drop(F.relu(h)))
        return x

class GraphTransformerLayer(nn.Module):
    def __init__(self, d_in, d_out, heads=8, edge_dim: Optional[int]=None, pos_dim: Optional[int]=None, drop=0.1):
        super().__init__()
        assert d_out % heads == 0
        self.h = heads
        self.dk = d_out // heads
        self.q = nn.Linear(d_in,  d_out, bias=False)
        self.k = nn.Linear(d_in,  d_out, bias=False)
        self.v = nn.Linear(d_in,  d_out, bias=False)
        self.o = nn.Linear(d_out, d_out, bias=False)
        self.edge_mlp = nn.Linear(edge_dim, heads) if edge_dim else None
        self.pos_mlp  = nn.Linear(pos_dim, heads)  if pos_dim  else None
        self.ln = nn.LayerNorm(d_out)
        self.drop = nn.Dropout(drop)
    def forward(self, x, edge_index, edge_attr=None, pos_ij=None):
        N = x.size(0)
        q = self.q(x).view(N, self.h, self.dk)
        k = self.k(x).view(N, self.h, self.dk)
        v = self.v(x).view(N, self.h, self.dk)
        src, dst = edge_index
        qi, kj, vj = q[dst], k[src], v[src]
        att = (qi * kj).sum(-1) / math.sqrt(self.dk)
        if self.edge_mlp is not None and edge_attr is not None:
            att = att + self.edge_mlp(edge_attr)
        if self.pos_mlp is not None and pos_ij is not None:
            att = att + self.pos_mlp(pos_ij)
        att = softmax(att, dst)
        att = self.drop(att)
        msg = vj * att.unsqueeze(-1)
        out = torch.zeros_like(q)
        out.index_add_(0, dst, msg)
        out = out.reshape(N, -1)
        out = self.ln(x + self.drop(F.relu(self.o(out))))
        return out

class GraphTransformer(nn.Module):
    def __init__(self, in_dim, hid=256, out_dim=256, n_layers=4, heads=8, drop=0.1, edge_dim: Optional[int]=None, pos_dim: Optional[int]=None):
        super().__init__()
        dims = [in_dim] + [hid]*(n_layers-1) + [out_dim]
        self.layers = nn.ModuleList([
            GraphTransformerLayer(dims[i], dims[i+1], heads=heads, edge_dim=edge_dim, pos_dim=pos_dim, drop=drop)
            for i in range(n_layers)
        ])
        self.lns = nn.ModuleList([nn.LayerNorm(dims[i+1]) for i in range(n_layers)])
    def forward(self, x, edge_index, edge_attr=None, pos_ij=None):
        for layer, ln in zip(self.layers, self.lns):
            x = ln(layer(x, edge_index, edge_attr, pos_ij))
        return x

# ----------------------- Hetero Model -----------------------
class HeteroGATEncoder(nn.Module):
    """HeteroConv with GATv2 per relation; projects per-node-type dims to a shared out_dim."""
    def __init__(self, metadata, in_dims: Dict[str,int], hid=128, out_dim=256, heads=4, layers=2, drop=0.2):
        super().__init__()
        self.metadata = metadata
        self.proj_in = nn.ModuleDict({nt: nn.Linear(in_dims[nt], hid) for nt in metadata[0]})
        convs = []
        for _ in range(layers):
            convs.append(HeteroConv({
                et: GATv2Conv(hid, hid//heads, heads=heads, concat=False, dropout=drop)
                for et in metadata[1]
            }, aggr='mean'))
        self.convs = nn.ModuleList(convs)
        self.proj_out = nn.ModuleDict({nt: nn.Linear(hid, out_dim) for nt in metadata[0]})
        self.norms = nn.ModuleDict({nt: nn.LayerNorm(hid) for nt in metadata[0]})
        self.drop = nn.Dropout(drop)

    def forward(self, x_dict, edge_index_dict):
        h = {nt: F.relu(self.proj_in[nt](x)) for nt,x in x_dict.items()}
        for conv in self.convs:
            h_new = conv(h, edge_index_dict)
            for nt in h_new:
                h[nt] = self.norms[nt](h[nt] + self.drop(F.relu(h_new[nt])))
        h_out = {nt: self.proj_out[nt](h[nt]) for nt in h}
        return h_out

# ----------------------- Heads -----------------------
class NodeHead(nn.Module):
    def __init__(self, d, task_type, num_classes=None):
        super().__init__()
        self.task_type = task_type
        if task_type=="node_cls":
            assert num_classes is not None
            self.out = nn.Linear(d, num_classes)
        else:
            self.out = nn.Linear(d, 1)
    def forward(self, h): return self.out(h)

class GraphHead(nn.Module):
    def __init__(self, d, task_type, num_classes=None):
        super().__init__()
        self.task_type = task_type
        if task_type=="graph_cls":
            assert num_classes is not None
            self.out = nn.Linear(d, num_classes)
        else:
            self.out = nn.Linear(d, 1)
    def forward(self, hg): return self.out(hg)

class EdgeHead(nn.Module):
    """Bilinear or MLP edge scorer for edge cls/reg, homogeneous setting."""
    def __init__(self, d, task_type, num_classes=None, mode="bilinear"):
        super().__init__()
        self.task_type = task_type
        self.mode = mode
        outdim = num_classes if task_type=="edge_cls" else 1
        if mode=="bilinear":
            self.scorer = nn.Bilinear(d, d, outdim)
        else:
            self.scorer = nn.Sequential(nn.Linear(2*d, 2*d), nn.ReLU(), nn.Linear(2*d, outdim))
    def forward(self, hn, edge_index):
        src, dst = edge_index
        if self.mode=="bilinear":
            return self.scorer(hn[src], hn[dst])
        x = torch.cat([hn[src], hn[dst]], dim=-1)
        return self.scorer(x)

# ----------------------- Utils -----------------------
def make_masks(y: torch.Tensor, task_type: str, gid: Optional[torch.Tensor]=None, seed=0):
    rng = np.random.RandomState(seed)
    if task_type.startswith("graph_"):
        assert gid is not None, "graph task requires graph_id"
        gids = gid.unique().tolist()
        g2idx = {int(g):i for i,g in enumerate(gids)}
        grp = np.array([g2idx[int(v)] for v in gid.numpy()])
        idx = np.arange(len(gids)); rng.shuffle(idx)
        n = len(idx)
        trg, vag, teg = idx[:int(0.7*n)], idx[int(0.7*n):int(0.8*n)], idx[int(0.8*n):]
        tr = np.isin(grp, trg); va = np.isin(grp, vag); te = np.isin(grp, teg)
        return torch.from_numpy(tr), torch.from_numpy(va), torch.from_numpy(te)
    else:
        N = len(y)
        idx = np.arange(N); rng.shuffle(idx)
        if task_type.endswith("_cls"):
            try:
                import sklearn.model_selection as skms
                tr, te = skms.train_test_split(idx, test_size=0.2, stratify=y.numpy())
                tr, va = skms.train_test_split(tr, test_size=0.125, stratify=y[tr])
            except Exception:
                tr, va, te = idx[:int(0.7*N)], idx[int(0.7*N):int(0.8*N)], idx[int(0.8*N):]
        else:
            tr, va, te = idx[:int(0.7*N)], idx[int(0.7*N):int(0.8*N)], idx[int(0.8*N):]
        mtr = torch.zeros(N, dtype=torch.bool); mtr[tr]=True
        mva = torch.zeros(N, dtype=torch.bool); mva[va]=True
        mte = torch.zeros(N, dtype=torch.bool); mte[te]=True
        return mtr, mva, mte

def build_edgeattr_tensor(edge_attr: Optional[Dict], heads: int) -> Optional[torch.Tensor]:
    if edge_attr is None: return None
    parts = []
    if edge_attr.get("weight") is not None:
        w = edge_attr["weight"].astype(np.float32)
        mu, st = float(np.mean(w)), float(np.std(w) + 1e-8)
        w = (w - mu)/st
        parts.append(torch.from_numpy(w))
    if edge_attr.get("type") is not None:
        t = edge_attr["type"].astype(np.int64)
        num_types = int(t.max()+1) if t.size>0 and t.min()>=0 else 0
        if num_types>0 and num_types<=256:
            oh = torch.zeros(t.shape[0], num_types, dtype=torch.float32)
            oh[torch.arange(t.shape[0]), torch.from_numpy(t)] = 1.0
            parts.append(oh)
        else:
            parts.append(torch.from_numpy(t.astype(np.float32)).reshape(-1,1))
    if not parts: return None
    return torch.cat(parts, dim=1)

# ----------------------- Assembly (Homo + Hetero + Edge) -----------------------
def assemble(paths: List[str], label_override: Optional[str], edge_label_override: Optional[str], default_k: int, mutual: bool) -> Dict[str, Any]:
    dfs = [_load_one(p) for p in paths]
    nodes, edges = split_node_edge_tables(dfs)

    edge_task = None
    edge_label_col = None
    hetero = False
    bipartite = False
    raw_edge_attr = None
    node_type_vec = None
    gid_nodes = None
    edge_index = None
    nid = None

    if edges is not None:
        ec = guess_cols(edges)
        uid, iid, src, dst = ec["uid"], ec["iid"], ec["src"], ec["dst"]
        weight_col, type_col = ec["weight"], ec["etype"]
        gid_edges = ec["gid"]
        eyl = edge_label_override if edge_label_override else ec["edge_label"]

        if uid and iid:
            # bipartite hetero
            bipartite = True
            hetero = True
            u_vals = edges[uid].dropna().unique(); i_vals = edges[iid].dropna().unique()
            u_map = {v:i for i,v in enumerate(u_vals)}
            i_map = {v:i for i,v in enumerate(i_vals)}
            if gid_edges and gid_edges in edges.columns:
                gid_users = np.zeros(len(u_vals), dtype=np.int64)
                gid_items = np.zeros(len(i_vals), dtype=np.int64)
            else:
                gid_users = np.zeros(len(u_vals), dtype=np.int64)
                gid_items = np.zeros(len(i_vals), dtype=np.int64)

            edge_label_col = eyl if (eyl and eyl in edges.columns) else None
            if edge_label_col:
                col = edges[edge_label_col]
                edge_task = "edge_reg" if (pd.api.types.is_float_dtype(col) or col.nunique()>100) else "edge_cls"

            EA = {}
            if weight_col and weight_col in edges.columns:
                EA["weight"] = edges.loc[:, weight_col].astype(float).to_numpy().reshape(-1,1)
            if type_col and type_col in edges.columns:
                cat = pd.Categorical(edges.loc[:, type_col].astype(str))
                EA["type"] = cat.codes.to_numpy()
            raw_edge_attr = EA if EA else None

            return {
                "mode": "hetero",
                "hetero_schema": {
                    "user": {"nodes": pd.DataFrame({"id": np.arange(len(u_vals))}), "nid": "id"},
                    "item": {"nodes": pd.DataFrame({"id": np.arange(len(i_vals))}), "nid": "id"},
                    "edges": edges, "maps": {"user": u_map, "item": i_map},
                    "relations": [("user", "interacts", "item")],
                    "edge_label_col": edge_label_col,
                    "edge_task": edge_task,
                    "gid": {"user": torch.from_numpy(gid_users), "item": torch.from_numpy(gid_items)}
                },
                "default_k": default_k,
                "mutual": mutual,
                "arch_hint": "hetero",
            }

        if type_col and type_col in edges.columns:
            # hetero relations (one node type "entity", multi-relations)
            hetero = True
            if nodes is None:
                uniq = pd.unique(pd.concat([edges[src], edges[dst]], ignore_index=True))
                nid = "__id__"
                nodes = pd.DataFrame({nid: uniq})
                id_map = {v:i for i,v in enumerate(uniq.tolist())}
            else:
                nc = guess_cols(nodes)
                nid = nc["nid"] or "id"
                if nid not in nodes.columns:
                    nodes = nodes.reset_index().rename(columns={"index": nid})
                nodes = nodes.drop_duplicates(subset=[nid]).reset_index(drop=True)
                nodes = nodes.sort_values(by=nid).reset_index(drop=True)
                id_map = {v:i for i,v in enumerate(nodes[nid].tolist())}
            cat = pd.Categorical(edges[type_col].astype(str))
            rels = cat.categories.tolist()
            edge_index_dict = {}
            for ridx, rel_name in enumerate(rels):
                mask = (cat.codes.values == ridx)
                s = edges.loc[mask, src].map(id_map)
                d = edges.loc[mask, dst].map(id_map)
                m = s.notna() & d.notna()
                ei = torch.stack([torch.from_numpy(s[m].astype(int).to_numpy()),
                                  torch.from_numpy(d[m].astype(int).to_numpy())], dim=0)
                edge_index_dict[("entity", rel_name, "entity")] = ei

            edge_label_col = edge_label_override if (edge_label_override and edge_label_override in edges.columns) else ec["edge_label"]
            if edge_label_col and edge_label_col in edges.columns:
                col = edges[edge_label_col]
                edge_task = "edge_reg" if (pd.api.types.is_float_dtype(col) or col.nunique()>100) else "edge_cls"

            return {
                "mode": "hetero_rel",
                "nodes": nodes, "nid": nid,
                "edge_index_dict": edge_index_dict,
                "edge_task": edge_task,
                "edge_label_col": edge_label_col,
                "edges_df": edges,
                "default_k": default_k,
                "mutual": mutual,
                "arch_hint": "hetero"
            }

    # homogeneous
    raw_edge_attr = None
    edge_label_col = edge_label_override
    if edges is not None:
        ec = guess_cols(edges)
        src, dst = ec["src"], ec["dst"]
        weight_col, type_col = ec["weight"], ec["etype"]
        if edge_label_col is None:
            edge_label_col = ec["edge_label"]
        if edge_label_col and edge_label_col in edges.columns:
            col = edges[edge_label_col]
            edge_task = "edge_reg" if (pd.api.types.is_float_dtype(col) or col.nunique()>100) else "edge_cls"

        if nodes is None:
            uniq = pd.unique(pd.concat([edges[src], edges[dst]], ignore_index=True))
            nid = "__id__"
            nodes = pd.DataFrame({nid: uniq})
            id_map = {v:i for i,v in enumerate(uniq.tolist())}
        else:
            nc = guess_cols(nodes)
            nid = nc["nid"] or "id"
            if nid not in nodes.columns:
                nodes = nodes.reset_index().rename(columns={"index": nid})
            nodes = nodes.drop_duplicates(subset=[nid]).reset_index(drop=True)
            nodes = nodes.sort_values(by=nid).reset_index(drop=True)
            id_map = {v:i for i,v in enumerate(nodes[nid].tolist())}
        s = edges[src].map(id_map); d = edges[dst].map(id_map)
        m = s.notna() & d.notna()
        edge_index = torch.stack([torch.from_numpy(s[m].astype(int).to_numpy()),
                                  torch.from_numpy(d[m].astype(int).to_numpy())], dim=0)
        EA = {}
        if weight_col and weight_col in edges.columns:
            EA["weight"] = edges.loc[m, weight_col].astype(float).to_numpy().reshape(-1,1)
        if type_col and type_col in edges.columns:
            cat = pd.Categorical(edges.loc[m, type_col].astype(str))
            EA["type"] = cat.codes.to_numpy()
        raw_edge_attr = EA if EA else None
    else:
        if nodes is None:
            nodes = dfs[0].copy()
            nodes["__row_id__"] = np.arange(len(nodes))
            nid = "__row_id__"
        else:
            nc = guess_cols(nodes)
            nid = nc["nid"] or "id"
            if nid not in nodes.columns:
                nodes = nodes.reset_index().rename(columns={"index": nid})

    label_cands = infer_label_candidates(nodes, prefer=label_override)

    return {
        "mode": "homo",
        "nodes": nodes,
        "nid": nid,
        "edge_index": edge_index,
        "raw_edge_attr": raw_edge_attr,
        "label_cands": label_cands,
        "edge_task": edge_task,
        "edge_label_col": edge_label_col,
        "default_k": default_k,
        "mutual": mutual,
        "arch_hint": "auto"
    }

# ----------------------- Eval / Train (Homogeneous, with PE & NeighborLoader) -----------------------
def eval_score_homo(enc, head, data, device, arch, task_type, pos_ij=None):
    enc.eval(); head.eval()
    if arch=="gatv2":
        h = enc(data.x.to(device), data.edge_index.to(device))
    else:
        h = enc(data.x.to(device), data.edge_index.to(device), data.edge_attr.to(device) if data.edge_attr is not None else None, pos_ij.to(device) if pos_ij is not None else None)
    if task_type.startswith("graph_"):
        hg = global_mean_pool(h, data.batch.to(device))
        out = head(hg)
        mask = data.val_mask.to(device)
        if task_type=="graph_cls":
            yb = data.y_graph[mask].to(device)
            return (out[mask].argmax(-1)==yb).float().mean().item()
        else:
            yb = data.y_graph[mask].float().to(device)
            return -torch.mean(torch.abs(out.squeeze(-1)[mask] - yb)).item()
    elif task_type.startswith("edge_"):
        mask = data.edge_val_mask.to(device)
        logits = head(h, data.edge_index.to(device))
        if task_type=="edge_cls":
            yb = data.edge_label[mask].to(device)
            return (logits[mask].argmax(-1)==yb).float().mean().item()
        else:
            yb = data.edge_label[mask].float().to(device)
            return -torch.mean(torch.abs(logits.squeeze(-1)[mask] - yb)).item()
    else:
        out = head(h)
        if task_type=="node_cls":
            logits = out[data.val_mask.to(device)]
            yb = data.y[data.val_mask].to(device)
            return (logits.argmax(-1)==yb).float().mean().item()
        else:
            pred = out.squeeze(-1)[data.val_mask.to(device)]
            yb = data.y[data.val_mask].float().to(device)
            return -torch.mean(torch.abs(pred - yb)).item()

def run_train_homo(data: Data, arch: str, hyper: dict, device, steps=300, lr=3e-4, wd=1e-4, drop=0.2, heads=4, layers=3, edge_dim=None, pos_dim=None, optim_name="adamw", sched_name="none", use_neighbor=False, fanout=(15,10,5), node_pe=None, build_pos_from="diff"):
    in_dim = data.x.size(1)
    if arch=="gatv2":
        enc = GATEncoder(in_dim, hid=hyper["hid"], out_dim=hyper["out"], n_layers=layers, heads=heads, drop=drop).to(device)
    else:
        enc = GraphTransformer(in_dim, hid=hyper["hid"], out_dim=hyper["out"], n_layers=layers, heads=heads, drop=drop, edge_dim=edge_dim, pos_dim=pos_dim).to(device)

    task = hyper["task"]
    if task.startswith("graph_"):
        head = GraphHead(d=hyper["out"], task_type=task, num_classes=hyper.get("num_classes")).to(device)
    elif task.startswith("edge_"):
        head = EdgeHead(d=hyper["out"], task_type=task, num_classes=hyper.get("num_classes"), mode="bilinear").to(device)
    else:
        head = NodeHead(d=hyper["out"], task_type=task, num_classes=hyper.get("num_classes")).to(device)

    params = list(enc.parameters()) + list(head.parameters())
    if optim_name=="adam":
        opt = torch.optim.Adam(params, lr=lr, weight_decay=wd)
    else:
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=wd)
    if sched_name=="cosine":
        sched = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(opt, T_0=max(steps//4, 10), T_mult=1)
    else:
        sched = None

    scaler = torch.cuda.amp.GradScaler(enabled=(device.type=="cuda"))
    best = -1e9; best_state = None

    # Build per-edge positional bias once (full graph) if provided
    pos_ij_full = None
    if arch=="gtr" and node_pe is not None:
        pos_ij_full = build_edge_pos_bias_from_node_pe(node_pe, data.edge_index, method=build_pos_from)

    # Optional neighbor loader (node/edge/graph tasks: we do node mini-batching; edge tasks keep full for simplicity)
    if use_neighbor and not task.startswith("edge_"):
        loader = NeighborLoader(data, num_neighbors=list(fanout), batch_size=1024, input_nodes=None, shuffle=True)

    for step in range(steps):
        enc.train(); head.train()
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=(device.type in ["cuda","cpu"])):
            if use_neighbor and not task.startswith("edge_"):
                # one mini-batch iteration per step
                try:
                    batch = next(iter(loader))
                except StopIteration:
                    loader = NeighborLoader(data, num_neighbors=list(fanout), batch_size=1024, input_nodes=None, shuffle=True)
                    batch = next(iter(loader))
                if arch=="gatv2":
                    h = enc(batch.x.to(device), batch.edge_index.to(device))
                else:
                    # rebuild pos_ij for subgraph if available
                    pos_ij_mb = None
                    if pos_ij_full is not None:
                        # subgraph mapping is complex; simple fallback: recompute from node_pe for subgraph edges
                        if node_pe is not None:
                            pos_ij_mb = build_edge_pos_bias_from_node_pe(node_pe[batch.n_id], batch.edge_index, method=build_pos_from)
                    h = enc(batch.x.to(device), batch.edge_index.to(device), None, pos_ij_mb.to(device) if pos_ij_mb is not None else None)
                if task.startswith("graph_"):
                    hg = global_mean_pool(h, batch.batch.to(device))
                    out = head(hg); mask = batch.train_mask.to(device)
                    if task=="graph_cls":
                        loss = F.cross_entropy(out[mask], batch.y_graph[mask].to(device))
                    else:
                        loss = F.smooth_l1_loss(out.squeeze(-1)[mask], batch.y_graph[mask].float().to(device))
                else:
                    out = head(h)
                    if task=="node_cls":
                        loss = F.cross_entropy(out[batch.train_mask.to(device)], batch.y[batch.train_mask].to(device))
                    else:
                        loss = F.smooth_l1_loss(out.squeeze(-1)[batch.train_mask.to(device)], batch.y[batch.train_mask].float().to(device))
            else:
                if arch=="gatv2":
                    h = enc(data.x.to(device), data.edge_index.to(device))
                else:
                    h = enc(data.x.to(device), data.edge_index.to(device), data.edge_attr.to(device) if data.edge_attr is not None else None,
                            pos_ij_full.to(device) if pos_ij_full is not None else None)
                if task.startswith("graph_"):
                    hg = global_mean_pool(h, data.batch.to(device))
                    out = head(hg); mask = data.train_mask.to(device)
                    if task=="graph_cls":
                        loss = F.cross_entropy(out[mask], data.y_graph[mask].to(device))
                    else:
                        loss = F.smooth_l1_loss(out.squeeze(-1)[mask], data.y_graph[mask].float().to(device))
                elif task.startswith("edge_"):
                    logits = head(h, data.edge_index.to(device)); mask = data.edge_train_mask.to(device)
                    if task=="edge_cls":
                        loss = F.cross_entropy(logits[mask], data.edge_label[mask].to(device))
                    else:
                        loss = F.smooth_l1_loss(logits.squeeze(-1)[mask], data.edge_label[mask].float().to(device))
                else:
                    out = head(h)
                    if task=="node_cls":
                        loss = F.cross_entropy(out[data.train_mask.to(device)], data.y[data.train_mask].to(device))
                    else:
                        loss = F.smooth_l1_loss(out.squeeze(-1)[data.train_mask.to(device)], data.y[data.train_mask].float().to(device))

        if device.type=="cuda":
            scaler.scale(loss).backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt); scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
        if sched: sched.step(step)

        if (step+1) % max(1, hyper["eval_every"]) == 0:
            score = eval_score_homo(enc, head, data, device, arch, task, pos_ij_full)
            if score > best:
                best = score
                best_state = {"enc": {k:v.detach().cpu().clone() for k,v in enc.state_dict().items()},
                              "head": {k:v.detach().cpu().clone() for k,v in head.state_dict().items()}}

    if best_state:
        enc.load_state_dict(best_state["enc"])
        head.load_state_dict(best_state["head"])
    test_metric = test_score_homo(enc, head, data, device, arch, task, pos_ij_full)
    return best, test_metric, enc, head

@torch.no_grad()
def test_score_homo(enc, head, data, device, arch, task_type, pos_ij=None):
    enc.eval(); head.eval()
    if arch=="gatv2":
        h = enc(data.x.to(device), data.edge_index.to(device))
    else:
        h = enc(data.x.to(device), data.edge_index.to(device), data.edge_attr.to(device) if data.edge_attr is not None else None, pos_ij.to(device) if pos_ij is not None else None)
    if task_type.startswith("graph_"):
        hg = global_mean_pool(h, data.batch.to(device))
        out = head(hg); mask = data.test_mask.to(device)
        if task_type=="graph_cls":
            yb = data.y_graph[mask].to(device)
            return (out[mask].argmax(-1)==yb).float().mean().item()
        else:
            yb = data.y_graph[mask].float().to(device)
            return -torch.mean(torch.abs(out.squeeze(-1)[mask] - yb)).item()
    elif task_type.startswith("edge_"):
        logits = head(h, data.edge_index.to(device)); mask = data.edge_test_mask.to(device)
        if task_type=="edge_cls":
            yb = data.edge_label[mask].to(device)
            return (logits[mask].argmax(-1)==yb).float().mean().item()
        else:
            yb = data.edge_label[mask].float().to(device)
            return -torch.mean(torch.abs(logits.squeeze(-1)[mask] - yb)).item()
    else:
        out = head(h)
        if task_type=="node_cls":
            logits = out[data.test_mask.to(device)]
            yb = data.y[data.test_mask].to(device)
            return (logits.argmax(-1)==yb).float().mean().item()
        else:
            pred = out.squeeze(-1)[data.test_mask.to(device)]
            yb = data.y[data.test_mask].float().to(device)
            return -torch.mean(torch.abs(pred - yb)).item()

# ----------------------- Hetero Training (unchanged heads) -----------------------
def run_train_hetero(data: HeteroData, hyper: dict, device, steps=300, lr=3e-4, wd=1e-4, heads=4, layers=2, optim_name="adamw", sched_name="none"):
    in_dims = {nt: data[nt].x.size(1) for nt in data.node_types}
    enc = HeteroGATEncoder(data.metadata(), in_dims, hid=128, out_dim=hyper["out"], heads=heads, layers=layers, drop=0.2).to(device)

    task = hyper["task"]
    if task.startswith("node_"):
        tgt = hyper["target_nt"]; num_classes = hyper.get("num_classes")
        head = NodeHead(hyper["out"], task, num_classes if task=="node_cls" else None).to(device)
    elif task.startswith("graph_"):
        head = GraphHead(hyper["out"], task, hyper.get("num_classes")).to(device)
    else:
        head = EdgeHead(hyper["out"], task, hyper.get("num_classes"), mode="bilinear").to(device)

    params = list(enc.parameters()) + list(head.parameters())
    opt = torch.optim.Adam(params, lr=lr, weight_decay=wd) if optim_name=="adam" else torch.optim.AdamW(params, lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(opt, T_0=max(steps//4, 10), T_mult=1) if sched_name=="cosine" else None
    scaler = torch.cuda.amp.GradScaler(enabled=(device.type=="cuda"))
    best = -1e9; best_state = None

    for step in range(steps):
        enc.train(); head.train()
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=(device.type in ["cuda","cpu"])):
            h_dict = enc({nt: data[nt].x.to(device) for nt in data.node_types},
                         {et: data[et].edge_index.to(device) for et in data.edge_types})
            if task.startswith("node_"):
                tgt = hyper["target_nt"]
                h = h_dict[tgt]; out = head(h)
                if task=="node_cls":
                    loss = F.cross_entropy(out[data[tgt].train_mask.to(device)], data[tgt].y[data[tgt].train_mask].to(device))
                else:
                    loss = F.smooth_l1_loss(out.squeeze(-1)[data[tgt].train_mask.to(device)], data[tgt].y[data[tgt].train_mask].float().to(device))
            elif task.startswith("graph_"):
                nt0 = data.node_types[0]
                hg = global_mean_pool(h_dict[nt0], data[nt0].batch.to(device))
                out = head(hg)
                if task=="graph_cls":
                    loss = F.cross_entropy(out[data.graph_train_mask.to(device)], data.y_graph[data.graph_train_mask].to(device))
                else:
                    loss = F.smooth_l1_loss(out.squeeze(-1)[data.graph_train_mask.to(device)], data.y_graph[data.graph_train_mask].float().to(device))
            else:
                et = hyper["edge_type"]; ei = data[et].edge_index.to(device)
                src_nt,_,_ = et
                logits = head(h_dict[src_nt], ei)
                mask = data[et].edge_train_mask.to(device)
                if task=="edge_cls":
                    loss = F.cross_entropy(logits[mask], data[et].edge_label[mask].to(device))
                else:
                    loss = F.smooth_l1_loss(logits.squeeze(-1)[mask], data[et].edge_label[mask].float().to(device))
        if device.type=="cuda":
            scaler.scale(loss).backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt); scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
        if sched: sched.step(step)

        if (step+1) % max(1, hyper["eval_every"]) == 0:
            score = eval_score_hetero(enc, head, data, device, hyper)
            if score > best:
                best = score
                best_state = {"enc": {k:v.detach().cpu().clone() for k,v in enc.state_dict().items()},
                              "head": {k:v.detach().cpu().clone() for k,v in head.state_dict().items()}}

    if best_state:
        enc.load_state_dict(best_state["enc"])
        head.load_state_dict(best_state["head"])
    test_metric = test_score_hetero(enc, head, data, device, hyper)
    return best, test_metric, enc, head

@torch.no_grad()
def eval_score_hetero(enc, head, data, device, hyper):
    enc.eval(); head.eval()
    h_dict = enc({nt: data[nt].x.to(device) for nt in data.node_types},
                 {et: data[et].edge_index.to(device) for et in data.edge_types})
    task = hyper["task"]
    if task.startswith("node_"):
        tgt = hyper["target_nt"]
        out = head(h_dict[tgt]); mask = data[tgt].val_mask.to(device)
        if task=="node_cls":
            return (out[mask].argmax(-1)==data[tgt].y[mask].to(device)).float().mean().item()
        else:
            return -torch.mean(torch.abs(out.squeeze(-1)[mask] - data[tgt].y[mask].float().to(device))).item()
    if task.startswith("graph_"):
        nt0 = data.node_types[0]
        hg = global_mean_pool(h_dict[nt0], data[nt0].batch.to(device))
        out = head(hg); mask = data.graph_val_mask.to(device)
        if task=="graph_cls":
            return (out[mask].argmax(-1)==data.y_graph[mask].to(device)).float().mean().item()
        else:
            return -torch.mean(torch.abs(out.squeeze(-1)[mask] - data.y_graph[mask].float().to(device))).item()
    et = hyper["edge_type"]; ei = data[et].edge_index.to(device)
    src_nt,_,_ = et
    logits = head(h_dict[src_nt], ei); mask = data[et].edge_val_mask.to(device)
    if task=="edge_cls":
        return (logits[mask].argmax(-1)==data[et].edge_label[mask].to(device)).float().mean().item()
    return -torch.mean(torch.abs(logits.squeeze(-1)[mask] - data[et].edge_label[mask].float().to(device))).item()

@torch.no_grad()
def test_score_hetero(enc, head, data, device, hyper):
    enc.eval(); head.eval()
    h_dict = enc({nt: data[nt].x.to(device) for nt in data.node_types},
                 {et: data[et].edge_index.to(device) for et in data.edge_types})
    task = hyper["task"]
    if task.startswith("node_"):
        tgt = hyper["target_nt"]
        out = head(h_dict[tgt]); mask = data[tgt].test_mask.to(device)
        if task=="node_cls":
            return (out[mask].argmax(-1)==data[tgt].y[mask].to(device)).float().mean().item()
        else:
            return -torch.mean(torch.abs(out.squeeze(-1)[mask] - data[tgt].y[mask].float().to(device))).item()
    if task.startswith("graph_"):
        nt0 = data.node_types[0]
        hg = global_mean_pool(h_dict[nt0], data[nt0].batch.to(device))
        out = head(hg); mask = data.graph_test_mask.to(device)
        if task=="graph_cls":
            return (out[mask].argmax(-1)==data.y_graph[mask].to(device)).float().mean().item()
        else:
            return -torch.mean(torch.abs(out.squeeze(-1)[mask] - data.y_graph[mask].float().to(device))).item()
    et = hyper["edge_type"]; ei = data[et].edge_index.to(device)
    src_nt,_,_ = et
    logits = head(h_dict[src_nt], ei); mask = data[et].edge_test_mask.to(device)
    if task=="edge_cls":
        return (logits[mask].argmax(-1)==data[et].edge_label[mask].to(device)).float().mean().item()
    return -torch.mean(torch.abs(logits.squeeze(-1)[mask] - data[et].edge_label[mask].float().to(device))).item()

# ----------------------- Link Prediction (homogeneous) -----------------------
def prepare_link_pred_splits(edge_index: torch.Tensor, num_nodes: int, val_ratio=0.1, test_ratio=0.1, seed=0):
    rng = torch.Generator().manual_seed(seed)
    E = edge_index.size(1)
    perm = torch.randperm(E, generator=rng)
    a = int((1 - val_ratio - test_ratio) * E)
    b = int((1 - test_ratio) * E)
    train_pos = edge_index[:, perm[:a]]
    val_pos = edge_index[:, perm[a:b]]
    test_pos = edge_index[:, perm[b:]]

    # negative sampling per split
    num_neg_val = val_pos.size(1)
    num_neg_test = test_pos.size(1)
    val_neg = negative_sampling(edge_index, num_nodes=num_nodes, num_neg_samples=num_neg_val, method='sparse')
    test_neg = negative_sampling(edge_index, num_nodes=num_nodes, num_neg_samples=num_neg_test, method='sparse')
    return train_pos, val_pos, test_pos, val_neg, test_neg

def score_edges(h, edge_index):
    src, dst = edge_index
    return (h[src] * h[dst]).sum(dim=-1)  # dot product score

def train_link_pred(data: Data, arch: str, out_dim: int, device, steps=300, lr=1e-3, heads=4, layers=3, edge_dim=None, pos_dim=None, node_pe=None, build_pos_from="diff"):
    in_dim = data.x.size(1)
    if arch=="gatv2":
        enc = GATEncoder(in_dim, hid=out_dim, out_dim=out_dim, n_layers=layers, heads=heads, drop=0.2).to(device)
    else:
        enc = GraphTransformer(in_dim, hid=out_dim, out_dim=out_dim, n_layers=layers, heads=heads, drop=0.2, edge_dim=edge_dim, pos_dim=pos_dim).to(device)

    opt = torch.optim.AdamW(enc.parameters(), lr=lr)
    scaler = torch.cuda.amp.GradScaler(enabled=(device.type=="cuda"))

    # Splits
    train_pos, val_pos, test_pos, val_neg, test_neg = prepare_link_pred_splits(data.edge_index, data.x.size(0))
    pos_ij_full = None
    if arch=="gtr" and node_pe is not None:
        pos_ij_full = build_edge_pos_bias_from_node_pe(node_pe, data.edge_index, method=build_pos_from)

    best, best_state = -1e9, None
    for step in range(steps):
        enc.train()
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=(device.type in ["cuda","cpu"])):
            if arch=="gatv2":
                h = enc(data.x.to(device), data.edge_index.to(device))
            else:
                h = enc(data.x.to(device), data.edge_index.to(device), data.edge_attr.to(device) if data.edge_attr is not None else None,
                        pos_ij_full.to(device) if pos_ij_full is not None else None)
            # Sample equal number of negatives for training each step
            num_train_neg = train_pos.size(1)
            train_neg = negative_sampling(data.edge_index, num_nodes=data.x.size(0), num_neg_samples=num_train_neg, method='sparse')

            pos_score = score_edges(h, train_pos.to(device))
            neg_score = score_edges(h, train_neg.to(device))
            loss = F.binary_cross_entropy_with_logits(torch.cat([pos_score, neg_score], dim=0),
                                                      torch.cat([torch.ones_like(pos_score), torch.zeros_like(neg_score)], dim=0))
        if device.type=="cuda":
            scaler.scale(loss).backward()
            torch.nn.utils.clip_grad_norm_(enc.parameters(), 1.0)
            scaler.step(opt); scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(enc.parameters(), 1.0)
            opt.step()

        if (step+1) % 20 == 0:
            enc.eval()
            with torch.no_grad():
                if arch=="gatv2":
                    h = enc(data.x.to(device), data.edge_index.to(device))
                else:
                    h = enc(data.x.to(device), data.edge_index.to(device), data.edge_attr.to(device) if data.edge_attr is not None else None,
                            pos_ij_full.to(device) if pos_ij_full is not None else None)
                val_pos_s = torch.sigmoid(score_edges(h, val_pos.to(device)))
                val_neg_s = torch.sigmoid(score_edges(h, val_neg.to(device)))
                val_auc = 0.5 * (val_pos_s.mean() + (1 - val_neg_s).mean())  # crude AUC proxy
                if val_auc.item() > best:
                    best = val_auc.item()
                    best_state = {k:v.detach().cpu().clone() for k,v in enc.state_dict().items()}
    if best_state:
        enc.load_state_dict(best_state)
    # Test proxy
    enc.eval()
    with torch.no_grad():
        if arch=="gatv2":
            h = enc(data.x.to(device), data.edge_index.to(device))
        else:
            h = enc(data.x.to(device), data.edge_index.to(device), data.edge_attr.to(device) if data.edge_attr is not None else None,
                    pos_ij_full.to(device) if pos_ij_full is not None else None)
        test_pos_s = torch.sigmoid(score_edges(h, test_pos.to(device)))
        test_neg_s = torch.sigmoid(score_edges(h, test_neg.to(device)))
        test_auc = 0.5 * (test_pos_s.mean() + (1 - test_neg_s).mean())
    return best, test_auc.item()

# ----------------------- Build Homo Data (with PE) -----------------------
def build_homo_data(cfg: Dict[str,Any], arch: str, device, label_override: Optional[str], add_lappe: bool, add_rwse: bool, pos_method: str):
    nodes = cfg["nodes"]; nid = cfg["nid"]
    edge_index = cfg.get("edge_index")
    raw_edge_attr = cfg.get("raw_edge_attr")
    k = cfg["default_k"]; mutual = cfg["mutual"]

    cands = cfg["label_cands"] if "label_cands" in cfg else infer_label_candidates(nodes, prefer=label_override)
    if not cands:
        raise RuntimeError("No plausible label columns found; set --label")

    # Build initial features & edges
    # We'll compute PE on the final chosen edge_index
    # Try candidates quickly to pick best label
    best_label = None; best_val = -1e9
    for col, ttype in cands[:4]:
        try:
            drop_cols = [nid, col]
            X = build_node_features(nodes, drop_cols)
            if edge_index is None:
                ei = knn_edges(X, k=k, mutual=mutual)
            else:
                ei = edge_index
            X = torch.cat([X, degree_features(ei, X.size(0))], dim=1)
            # labels + quick score
            if ttype=="node_cls":
                cat = pd.Categorical(nodes[col].astype(str))
                y = torch.from_numpy(cat.codes.astype(np.int64)); num_classes = int(y.max().item()+1)
                tr, va, te = make_masks(y, ttype)
                data = Data(x=X, edge_index=ei, y=y, train_mask=tr, val_mask=va, test_mask=te); data.edge_attr=None
                hyper = {"hid":256,"out":256,"task":ttype,"num_classes":num_classes,"eval_every":20}
                val_score, _, _, _ = run_train_homo(data, arch, hyper, device, steps=60, heads=8 if arch=="gtr" else 4, layers=2)[0:1]
                val = val_score
            elif ttype=="node_reg":
                y = torch.from_numpy(nodes[col].astype(float).to_numpy()).float()
                tr, va, te = make_masks(y, ttype)
                data = Data(x=X, edge_index=ei, y=y, train_mask=tr, val_mask=va, test_mask=te); data.edge_attr=None
                hyper = {"hid":256,"out":256,"task":ttype,"num_classes":None,"eval_every":20}
                val_score, _, _, _ = run_train_homo(data, arch, hyper, device, steps=60, heads=8 if arch=="gtr" else 4, layers=2)[0:1]
                val = val_score
            else:
                # graph tasks
                gc = guess_cols(nodes)["gid"]
                if not gc or gc not in nodes.columns:
                    continue
                gids = pd.Categorical(nodes[gc].astype(str))
                batch = torch.from_numpy(gids.codes.astype(np.int64))
                gvals = nodes[[col]].groupby(batch.numpy()).first()[col]
                if ttype=="graph_cls":
                    cat = pd.Categorical(gvals.astype(str)); y_graph = torch.from_numpy(cat.codes.astype(np.int64)); num_classes=int(y_graph.max().item()+1)
                else:
                    y_graph = torch.from_numpy(gvals.astype(float).to_numpy()).float(); num_classes=None
                tr, va, te = make_masks(y_graph if ttype=="graph_cls" else y_graph, ttype, gid=batch)
                data = Data(x=X, edge_index=ei, batch=batch, y_graph=y_graph, train_mask=tr, val_mask=va, test_mask=te); data.edge_attr=None
                hyper = {"hid":256,"out":256,"task":ttype,"num_classes":num_classes,"eval_every":20}
                val_score, _, _, _ = run_train_homo(data, arch, hyper, device, steps=60, heads=8 if arch=="gtr" else 4, layers=3 if arch=="gtr" else 2)[0:1]
                val = val_score
            if val > best_val:
                best_val = val; best_label = (col, ttype)
        except Exception:
            continue
    if best_label is None:
        raise RuntimeError("Failed to score any label candidates; try --label")

    # FINAL build
    y_col, task_type = best_label
    drop_cols = [nid, y_col]
    X = build_node_features(nodes, drop_cols)
    if edge_index is None:
        ei = knn_edges(X, k=k, mutual=mutual)
    else:
        ei = edge_index
    # Positional encodings (per-node)
    node_pe_list = []
    if add_lappe:
        pe = laplacian_pe(ei, X.size(0), k=16, norm=True)
        if pe is not None: node_pe_list.append(pe)
    if add_rwse:
        rw = rwse_return_probs(ei, X.size(0), k=8)
        if rw is not None: node_pe_list.append(rw)
    node_pe = torch.cat(node_pe_list, dim=1) if node_pe_list else None

    X = torch.cat([X, degree_features(ei, X.size(0))], dim=1)
    EA_tensor = None; edge_dim = None; pos_dim = None; pos_ij = None
    if cfg.get("raw_edge_attr") is not None and edge_index is not None:
        EA_tensor = build_edgeattr_tensor(cfg["raw_edge_attr"], heads=8)
        if EA_tensor is not None and EA_tensor.size(0) != ei.size(1):
            EA_tensor = None
    if EA_tensor is not None: edge_dim = EA_tensor.size(1)
    if arch=="gtr" and node_pe is not None:
        pos_ij = build_edge_pos_bias_from_node_pe(node_pe, ei, method=pos_method)
        pos_dim = pos_ij.size(1)

    # Prepare Data & labels
    if task_type.startswith("graph_"):
        gc = guess_cols(nodes)["gid"]
        if not gc or gc not in nodes.columns:
            # fallback to node task
            task_type = "node_cls"
            cat = pd.Categorical(nodes[y_col].astype(str))
            y = torch.from_numpy(cat.codes.astype(np.int64)); num_classes = int(y.max().item()+1)
            tr, va, te = make_masks(y, task_type)
            data = Data(x=X, edge_index=ei, y=y, train_mask=tr, val_mask=va, test_mask=te)
        else:
            gids = pd.Categorical(nodes[gc].astype(str))
            batch = torch.from_numpy(gids.codes.astype(np.int64))
            gvals = nodes[[y_col]].groupby(batch.numpy()).first()[y_col]
            if task_type=="graph_cls":
                cat = pd.Categorical(gvals.astype(str)); y_graph = torch.from_numpy(cat.codes.astype(np.int64)); num_classes = int(y_graph.max().item()+1)
            else:
                y_graph = torch.from_numpy(gvals.astype(float).to_numpy()).float(); num_classes=None
            tr, va, te = make_masks(y_graph if task_type=="graph_cls" else y_graph, task_type, gid=batch)
            data = Data(x=X, edge_index=ei, batch=batch, y_graph=y_graph, train_mask=tr, val_mask=va, test_mask=te)
    else:
        if task_type=="node_cls":
            cat = pd.Categorical(nodes[y_col].astype(str))
            y = torch.from_numpy(cat.codes.astype(np.int64)); num_classes = int(y.max().item()+1)
        else:
            y = torch.from_numpy(nodes[y_col].astype(float).to_numpy()).float(); num_classes=None
        tr, va, te = make_masks(y if task_type=="node_cls" else y, task_type)
        data = Data(x=X, edge_index=ei, y=y, train_mask=tr, val_mask=va, test_mask=te)

    data.edge_attr = EA_tensor
    data._pos_ij_cache = pos_ij  # stash for caller if needed
    hyper = {"hid":256,"out":256,"task":task_type,"num_classes":num_classes, "eval_every":max(300//8,10)}
    return data, hyper, best_label, edge_dim, (node_pe, pos_ij, pos_dim)

# ----------------------- AutoML (tiny) -----------------------
def automl_homo(data: Data, hyper_base: dict, arch: str, device, edge_dim: Optional[int], pos_dim: Optional[int], use_neighbor, fanout, node_pe, pos_method):
    optims = ["adamw","adam"]; scheds = ["none","cosine"]; lrs=[3e-4,1e-3]
    results=[]
    for H in [4,8]:
        for L in [2,3]:
            for optn in optims:
                for scn in scheds:
                    for lr in lrs:
                        best_val, test_metric, _, _ = run_train_homo(
                            data, arch, {**hyper_base, "eval_every": max(200//8,10)}, device,
                            steps=200, lr=lr, wd=1e-4, drop=0.2, heads=H, layers=L,
                            edge_dim=edge_dim, pos_dim=pos_dim,
                            optim_name=optn, sched_name=scn,
                            use_neighbor=use_neighbor, fanout=fanout,
                            node_pe=node_pe, build_pos_from=pos_method
                        )
                        results.append({"heads":H,"layers":L,"optim":optn,"sched":scn,"lr":lr,"val":best_val,"test":test_metric})
                        print(f"[AutoML] H={H} L={L} opt={optn} sch={scn} lr={lr:.0e} | val={best_val:.4f} | test={test_metric:.4f}")
    return max(results, key=lambda r: r["val"])

def automl_hetero(data: HeteroData, hyper_base: dict, device):
    optims = ["adamw","adam"]; scheds=["none","cosine"]; lrs=[3e-4,1e-3]
    results=[]
    for heads in [2,4]:
        for layers in [2,3]:
            for optn in optims:
                for scn in scheds:
                    for lr in lrs:
                        best_val, test_metric, _, _ = run_train_hetero(
                            data, {**hyper_base, "eval_every": max(200//8,10)}, device,
                            steps=200, lr=lr, wd=1e-4, heads=heads, layers=layers,
                            optim_name=optn, sched_name=scn
                        )
                        results.append({"heads":heads,"layers":layers,"optim":optn,"sched":scn,"lr":lr,"val":best_val,"test":test_metric})
                        print(f"[AutoML][hetero] H={heads} L={layers} opt={optn} sch={scn} lr={lr:.0e} | val={best_val:.4f} | test={test_metric:.4f}")
    return max(results, key=lambda r: r["val"])

# ----------------------- Build HeteroData (bipartite / relations) -----------------------
def build_hetero_data_from_bipartite(schema: Dict[str,Any]):
    user_df = schema["user"]["nodes"]; item_df = schema["item"]["nodes"]
    uX = torch.zeros((len(user_df), 1), dtype=torch.float32)
    iX = torch.zeros((len(item_df), 1), dtype=torch.float32)
    data = HeteroData()
    data["user"].x = uX
    data["item"].x = iX

    u_map = schema["maps"]["user"]; i_map = schema["maps"]["item"]
    edges = schema["edges"]
    uid = guess_cols(edges)["uid"]; iid = guess_cols(edges)["iid"]
    su = edges[uid].map(u_map).astype(int).to_numpy()
    si = edges[iid].map(i_map).astype(int).to_numpy()
    ei = torch.tensor([su, si], dtype=torch.long)
    data[("user","interacts","item")].edge_index = ei

    # Edge labels?
    if schema["edge_task"]:
        col = schema["edge_label_col"]; lbl = edges[col]
        if schema["edge_task"]=="edge_cls":
            cat = pd.Categorical(lbl.astype(str)); y = torch.from_numpy(catl.codes.astype(np.int64)); num_classes=int(y.max().item()+1)
        else:
            y = torch.from_numpy(lbl.astype(float).to_numpy()).float(); num_classes=None
        M = ei.size(1)
        perm = torch.randperm(M); a,b = int(0.7*M), int(0.8*M)
        data[("user","interacts","item")].edge_label = y
        data[("user","interacts","item")].edge_train_mask = torch.zeros(M, dtype=torch.bool); data[("user","interacts","item")].edge_train_mask[perm[:a]]=True
        data[("user","interacts","item")].edge_val_mask = torch.zeros(M, dtype=torch.bool); data[("user","interacts","item")].edge_val_mask[perm[a:b]]=True
        data[("user","interacts","item")].edge_test_mask = torch.zeros(M, dtype=torch.bool); data[("user","interacts","item")].edge_test_mask[perm[b:]]=True
        hyper = {"out":256,"task":schema["edge_task"],"num_classes":num_classes,"edge_type":("user","interacts","item"),"eval_every":30}
        return data, hyper
    return data, None

def build_hetero_data_from_relations(nodes: pd.DataFrame, nid: str, edge_index_dict: Dict[tuple, torch.Tensor],
                                     edges_df: pd.DataFrame, edge_label_col: Optional[str], edge_task: Optional[str]):
    data = HeteroData()
    X = torch.zeros((nodes.shape[0], 1), dtype=torch.float32)
    data["entity"].x = X
    for et, ei in edge_index_dict.items():
        data[et].edge_index = ei
    if edge_task and edge_label_col:
        cat = pd.Categorical(edges_df[guess_cols(edges_df)["etype"]].astype(str))
        rels = cat.categories.tolist()
        idxs = []
        for ridx, rel in enumerate(rels):
            mask = (cat.codes.values == ridx)
            idxs.extend(np.where(mask)[0].tolist())
        lbl = edges_df.iloc[idxs][edge_label_col]
        if edge_task=="edge_cls":
            catl = pd.Categorical(lbl.astype(str)); y = torch.from_numpy(catl.codes.astype(np.int64)); num_classes=int(y.max().item()+1)
        else:
            y = torch.from_numpy(lbl.astype(float).to_numpy()).float(); num_classes=None
        et0 = list(edge_index_dict.keys())[0]
        M = data[et0].edge_index.size(1)
        perm = torch.randperm(M); a,b = int(0.7*M), int(0.8*M)
        data[et0].edge_label = y[:M]
        data[et0].edge_train_mask = torch.zeros(M, dtype=torch.bool); data[et0].edge_train_mask[perm[:a]]=True
        data[et0].edge_val_mask = torch.zeros(M, dtype=torch.bool); data[et0].edge_val_mask[perm[a:b]]=True
        data[et0].edge_test_mask = torch.zeros(M, dtype=torch.bool); data[et0].edge_test_mask[perm[b:]]=True
        hyper = {"out":256,"task":edge_task,"num_classes":num_classes,"edge_type":et0,"eval_every":30}
        return data, hyper
    return data, None

# ----------------------- Main -----------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--path", type=str, required=True, help="file, comma-separated files, or directory")
    ap.add_argument("--label", type=str, default=None, help="force node/graph label column")
    ap.add_argument("--edge_label", type=str, default=None, help="force edge label column")
    ap.add_argument("--arch", type=str, default="gtr", choices=["gatv2","gtr"], help="homogeneous encoder")
    ap.add_argument("--k", type=int, default=10, help="default k for kNN if no edges provided")
    ap.add_argument("--mutual", action="store_true", help="use mutual kNN when building edges")
    ap.add_argument("--search_heads", type=str, default="4,8")
    ap.add_argument("--search_layers", type=str, default="2,3")
    ap.add_argument("--use_neighbor_loader", action="store_true")
    ap.add_argument("--fanout", type=str, default="15,10,5")
    ap.add_argument("--pos_method", type=str, default="diff", choices=["diff","concat"], help="edge positional bias from node PE")
    ap.add_argument("--lappe", action="store_true", help="enable Laplacian PE")
    ap.add_argument("--rwse", action="store_true", help="enable RWSE PE")
    ap.add_argument("--link_pred", action="store_true", help="train link prediction instead of supervised label")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available()
                          else "mps" if torch.backends.mps.is_available()
                          else "cpu")
    print(f"[info] device={device}")

    paths = load_paths(args.path)
    print(f"[info] files: {paths}")

    cfg = assemble(paths, args.label, args.edge_label, args.k, args.mutual)

    # Heterogeneous
    if cfg["mode"] == "hetero":
        print("[mode] hetero (bipartite)")
        data, hyper_edge = build_hetero_data_from_bipartite(cfg["hetero_schema"])
        if hyper_edge is None:
            print("[warn] No edge label detected for hetero bipartite. For now, hetero auto-mode supports edge tasks. Provide --edge_label.")
            sys.exit(0)
        best_cfg = automl_hetero(data, hyper_edge, device)
        print(f"[choose] Best config: {best_cfg}")
        best_val, test_metric, _, _ = run_train_hetero(data, {**hyper_edge, "eval_every": max(400//8,10)}, device,
                                                       steps=400, lr=best_cfg["lr"], wd=1e-4,
                                                       heads=best_cfg["heads"], layers=best_cfg["layers"],
                                                       optim_name=best_cfg["optim"], sched_name=best_cfg["sched"])
        print("\n================ RESULT ================")
        print(f"Task: {hyper_edge['task']} (edge, hetero) | Best Val: {best_val:.4f} | Test: {test_metric:.4f}")
        print(f"Config: heads={best_cfg['heads']} layers={best_cfg['layers']} optim={best_cfg['optim']} sched={best_cfg['sched']} lr={best_cfg['lr']:.0e}")
        print("=======================================\n")
        return

    if cfg["mode"] == "hetero_rel":
        print("[mode] hetero (multi-relation)")
        data, hyper_edge = build_hetero_data_from_relations(cfg["nodes"], cfg["nid"], cfg["edge_index_dict"], cfg["edges_df"], cfg["edge_label_col"], cfg["edge_task"])
        if hyper_edge is None:
            print("[warn] No edge label detected for hetero relations. Currently only edge tasks are automated for hetero-rel mode.")
            sys.exit(0)
        best_cfg = automl_hetero(data, hyper_edge, device)
        print(f"[choose] Best config: {best_cfg}")
        best_val, test_metric, _, _ = run_train_hetero(data, {**hyper_edge, "eval_every": max(400//8,10)}, device,
                                                       steps=400, lr=best_cfg["lr"], wd=1e-4,
                                                       heads=best_cfg["heads"], layers=best_cfg["layers"],
                                                       optim_name=best_cfg["optim"], sched_name=best_cfg["sched"])
        print("\n================ RESULT ================")
        print(f"Task: {hyper_edge['task']} (edge, hetero-rel) | Best Val: {best_val:.4f} | Test: {test_metric:.4f}")
        print(f"Config: heads={best_cfg['heads']} layers={best_cfg['layers']} optim={best_cfg['optim']} sched={best_cfg['sched']} lr={best_cfg['lr']:.0e}")
        print("=======================================\n")
        return

    # Homogeneous
    print("[mode] homogeneous")

    # Link prediction branch
    if args.link_pred:
        if cfg.get("edge_index") is None:
            # need edges; build kNN
            nodes = cfg["nodes"]; nid = cfg["nid"]
            X = build_node_features(nodes, [nid])
            ei = knn_edges(X, k=cfg["default_k"], mutual=cfg["mutual"])
            data_lp = Data(x=torch.cat([X, degree_features(ei, X.size(0))], dim=1), edge_index=ei)
        else:
            nodes = cfg["nodes"]; nid = cfg["nid"]
            X = build_node_features(nodes, [nid])
            ei = cfg["edge_index"]
            data_lp = Data(x=torch.cat([X, degree_features(ei, X.size(0))], dim=1), edge_index=ei)

        # Build PE for GraphTransformer if selected
        node_pe_list = []
        if args.lappe:
            pe = laplacian_pe(data_lp.edge_index, data_lp.x.size(0), k=16)
            if pe is not None: node_pe_list.append(pe)
        if args.rwse:
            rw = rwse_return_probs(data_lp.edge_index, data_lp.x.size(0), k=8)
            if rw is not None: node_pe_list.append(rw)
        node_pe = torch.cat(node_pe_list, dim=1) if node_pe_list else None
        pos_dim = None
        if args.arch=="gtr" and node_pe is not None:
            pos_ij = build_edge_pos_bias_from_node_pe(node_pe, data_lp.edge_index, method=args.pos_method)
            pos_dim = pos_ij.size(1)

        best_val, test_auc = train_link_pred(
            data_lp, args.arch, out_dim=256, device=device, steps=400, lr=1e-3,
            heads=8 if args.arch=="gtr" else 4, layers=3 if args.arch=="gtr" else 2,
            edge_dim=None, pos_dim=pos_dim, node_pe=node_pe, build_pos_from=args.pos_method
        )
        print("\n================ RESULT (Link Prediction) ================")
        print(f"Val proxy AUC: {best_val:.4f} | Test proxy AUC: {test_auc:.4f} | arch={args.arch}")
        print("==========================================================\n")
        return

    # Build supervised (node/graph/edge) data with PE
    data, hyper, best_label, edge_dim, pos_pack = build_homo_data(cfg, args.arch, device, args.label, add_lappe=args.lappe, add_rwse=args.rwse, pos_method=args.pos_method)
    node_pe, pos_ij, pos_dim = pos_pack
    print(f"[choose] Best label = {best_label[0]} ({best_label[1]})")

    # Tiny AutoML
    fanout = tuple(int(x) for x in args.fanout.split(",")) if args.use_neighbor_loader else (15,10,5)
    best = automl_homo(
        data, hyper, args.arch, device, edge_dim, pos_dim,
        use_neighbor=args.use_neighbor_loader, fanout=fanout,
        node_pe=node_pe, pos_method=args.pos_method
    )
    print(f"[choose] Best config: {best}")

    # Final train
    best_val, test_metric, _, _ = run_train_homo(
        data, args.arch, {**hyper, "eval_every": max(400//8,10)}, device,
        steps=400, lr=best["lr"], wd=1e-4, heads=best["heads"], layers=best["layers"],
        edge_dim=edge_dim, pos_dim=pos_dim,
        optim_name=best["optim"], sched_name=best["sched"],
        use_neighbor=args.use_neighbor_loader, fanout=fanout,
        node_pe=node_pe, build_pos_from=args.pos_method
    )
    print("\n================ RESULT ================")
    kind = "acc" if hyper["task"] in ["node_cls","graph_cls","edge_cls"] else "-MAE (higher better)"
    print(f"Task: {hyper['task']} | Best Val: {best_val:.4f} | Test {kind}: {test_metric:.4f}")
    print(f"Config: heads={best['heads']} layers={best['layers']} optim={best['optim']} sched={best['sched']} lr={best['lr']:.0e} arch={args.arch} "
          f"edge_bias={'yes' if edge_dim else 'no'} pos_enc={'yes' if pos_dim else 'no'} neighbor_loader={'yes' if args.use_neighbor_loader else 'no'}")
    print("=======================================\n")

if __name__ == "__main__":
    main()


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
