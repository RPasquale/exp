#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
combined_agent.py

Minimal hybrid AlphaEvolve × LocAgent × ES↔GRPO trainer with pluggable eval harness.

This module wraps a Hugging Face causal language model to implement a combined
agent inspired by the AlphaEvolve and LocAgent papers.  It includes:

* A lightweight LM wrapper that supports generation and computing log probabilities.
* A code graph indexer for Python repositories that builds a heterogeneous graph
  (directories, files, classes, functions) with contain, import, invoke and
  inherit relations.  It provides three unified tools for searching, traversing
  and retrieving entities from the graph.  These tools are designed to mirror
  the LocAgent interface and encourage the model to reason over structure.
* A set of reward tasks for math problems, simple unit test synthesis, code
  localization, and a stub for PrimeIntellect's DeepCoder environment.  Each
  task defines an evaluate() method returning a score and auxiliary metrics.
* An evolutionary strategy (ES) optimizer that applies noise to model weights
  and updates the parameters based on z‑scored rewards.  It implements the
  memory‑lean Natural Evolution Strategies pattern with seeded perturbations.
* A token‑level Grouped REINFORCE (GRPO) trainer that optimizes the model via
  reinforcement learning on generated samples.
* A simple outer loop inspired by AlphaEvolve for mutating decoding knobs
  (temperature, top‑p, max token length) and selecting the best configuration.
* A CLI harness for indexing a repository, training the combined agent on a
  selection of tasks, and evaluating the trained model on benchmarks.

This file can be run directly:

  python combined_agent.py index --repo <path/to/python/repo>
  python combined_agent.py train --model_path <hf-model> --tasks math,code,loc --steps 200
  python combined_agent.py eval --model_path out/checkpoints/latest --bench math,code,loc

Note: this is a minimal implementation intended for educational purposes.

"""

import os
import sys
import json
import time
import math
import glob
import random
import logging
import tempfile
import subprocess
import importlib
import asyncio
import shutil
import dataclasses
from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Optional, Any, Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from transformers import AutoTokenizer, AutoModelForCausalLM
except ImportError as e:
    raise ImportError("Please install transformers: pip install transformers") from e

try:
    import ast
    import networkx as nx
    from pathlib import Path
except ImportError as e:
    raise ImportError("Please install networkx: pip install networkx") from e

try:
    import requests
except ImportError:
    requests = None

try:
    import deepcoder as local_deepcoder
except Exception:
    local_deepcoder = None

try:
    import wandb  # type: ignore

    WANDB_AVAILABLE = True
except ImportError:
    wandb = None  # type: ignore
    WANDB_AVAILABLE = False


logger = logging.getLogger(__name__)
_LOG_LEVEL = os.environ.get("LOG_LEVEL", "INFO").upper()
if not logging.getLogger().handlers:
    logging.basicConfig(
        level=_LOG_LEVEL,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
logger.setLevel(_LOG_LEVEL)


# -----------------------------------------------------------------------------
# Utility functions
# -----------------------------------------------------------------------------

def mps_is_available() -> bool:
    """Return True when the PyTorch MPS backend is usable."""
    return hasattr(torch.backends, "mps") and torch.backends.mps.is_available()


def resolve_device() -> torch.device:
    """Select the best available device, preferring CUDA, then MPS, then CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if mps_is_available():
        return torch.device("mps")
    return torch.device("cpu")


def select_dtype(cfg_dtype: str, device: torch.device) -> torch.dtype:
    """Pick an appropriate torch dtype for the target device."""
    if cfg_dtype == "bfloat16":
        if device.type == "cuda":
            return torch.bfloat16
        if device.type == "mps":
            return torch.float16  # MPS does not yet support bfloat16
        return torch.float32
    if cfg_dtype in ("float16", "half"):
        return torch.float16 if device.type in ("cuda", "mps") else torch.float32
    if cfg_dtype in ("float32", "fp32"):
        return torch.float32
    # Fallback: attempt to resolve attribute on torch, default to float32.
    return getattr(torch, cfg_dtype, torch.float32)


def set_seed(seed: int):
    """Set seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if mps_is_available():
        mps = getattr(torch, "mps", None)
        if mps and hasattr(mps, "manual_seed"):
            mps.manual_seed(seed)


def device_of(model: nn.Module) -> torch.device:
    """Return the device of the first parameter of the model.

    If the model is wrapped in ``torch.nn.DataParallel``, then ``model.module`` holds
    the underlying model.  In that case we inspect the parameters of the wrapped
    module to determine the device.  This helper is used throughout the code to
    move tensors to the correct GPU.
    """
    if isinstance(model, torch.nn.DataParallel):
        return next(model.module.parameters()).device
    return next(model.parameters()).device


def chunked(iterable: List[Any], n: int) -> List[List[Any]]:
    """Yield successive chunks from iterable of size n."""
    it = iter(iterable)
    while True:
        chunk = [next(it, None) for _ in range(n)]
        chunk = [x for x in chunk if x is not None]
        if not chunk:
            break
        yield chunk


# -----------------------------------------------------------------------------
# Language model wrapper
# -----------------------------------------------------------------------------

@dataclass
class LMConfig:
    # Default to a lightweight distilled Qwen model for efficient experiments.
    # To use a different Hugging Face model, override this field via CLI (--model_path).
    model_path: str = "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"
    dtype: str = "bfloat16"
    max_new_tokens: int = 512
    temperature: float = 0.7
    top_p: float = 0.95
    pad_token: Optional[str] = None


class LM:
    """Minimal Hugging Face CausalLM wrapper with generate and logprob helpers."""

    def __init__(self, cfg: LMConfig):
        self.cfg = cfg
        self.device = resolve_device()
        logger.info("Initializing language model '%s' on device '%s'", cfg.model_path, self.device)
        # Load tokenizer
        self.tok = AutoTokenizer.from_pretrained(cfg.model_path, padding_side="left", use_fast=True)
        if cfg.pad_token and self.tok.pad_token is None:
            self.tok.pad_token = cfg.pad_token
        # Choose appropriate dtype based on device capabilities.
        torch_dtype = select_dtype(cfg.dtype, self.device)
        if self.device.type == "mps":
            logger.info("Overriding dtype to float32 for stability on MPS")
            torch_dtype = torch.float32
        logger.debug("Selected dtype %s for model weights", torch_dtype)
        # Load model and move it onto the selected device.
        self.model = AutoModelForCausalLM.from_pretrained(cfg.model_path, torch_dtype=torch_dtype)
        self.model.eval()
        if self.device.type == "cuda":
            n_gpus = torch.cuda.device_count()
            if n_gpus > 1:
                # Wrap the model for multi‑GPU training/inference
                self.model = torch.nn.DataParallel(self.model)
                logger.info("Wrapped model with DataParallel across %d GPUs", n_gpus)
        self.model.to(self.device)
        total_params = sum(p.numel() for p in self.model.parameters())
        logger.info("Model ready with %d parameters", total_params)

    @torch.no_grad()
    def generate(self, prompts: List[str], temperature: Optional[float] = None, max_new_tokens: Optional[int] = None) -> List[str]:
        """Generate continuations for a batch of prompts."""
        temperature = self.cfg.temperature if temperature is None else temperature
        max_new_tokens = self.cfg.max_new_tokens if max_new_tokens is None else max_new_tokens
        enc = self.tok(prompts, return_tensors="pt", padding=True).to(device_of(self.model))
        out = self.model.generate(
            **enc,
            do_sample=True,
            temperature=temperature,
            top_p=self.cfg.top_p,
            max_new_tokens=max_new_tokens,
            pad_token_id=self.tok.eos_token_id,
        )
        texts = self.tok.batch_decode(out, skip_special_tokens=True)
        # Slice off prompt prefix
        completions = []
        for full, prompt in zip(texts, prompts):
            if full.startswith(prompt):
                completions.append(full[len(prompt):])
            else:
                completions.append(full)
        return completions

    def logprob(self, prompt: str, cont: str) -> float:
        """Compute average log probability of cont given prompt."""
        with torch.no_grad():
            text = prompt + cont
            tok = self.tok(text, return_tensors="pt").to(device_of(self.model))
            labels = tok.input_ids.clone()
            logits = self.model(**tok).logits
            # Shift for next-token prediction
            shift_logits = logits[:, :-1, :]
            shift_labels = labels[:, 1:]
            loss = F.cross_entropy(shift_logits.reshape(-1, shift_logits.size(-1)), shift_labels.reshape(-1), reduction='mean')
            return -float(loss)


# -----------------------------------------------------------------------------
# LocAgent-lite: Code graph and tools
# -----------------------------------------------------------------------------

class CodeGraph:
    """Heterogeneous graph with nodes and edges representing code structure."""

    def __init__(self):
        self.G = nx.DiGraph()

    def add_node(self, node_id: str, ntype: str, attrs: Optional[Dict[str, Any]] = None):
        self.G.add_node(node_id, ntype=ntype, **(attrs or {}))

    def add_edge(self, u: str, v: str, rtype: str):
        self.G.add_edge(u, v, rtype=rtype)

    def neighbors_by(self, node_id: str, relation: str) -> List[str]:
        return [v for u, v, a in self.G.edges(data=True) if u == node_id and a.get('rtype') == relation]


def py_parse_repo(repo_root: str) -> CodeGraph:
    """
    Build a code graph index for a Python repository. Nodes represent directories,
    files, classes and functions. Edges represent contain, import, invoke and
    inherit relations.  This function is a minimal parser, skipping huge files
    and ignoring syntax errors.
    """
    root = Path(repo_root).resolve()
    assert root.exists(), f"Repository path does not exist: {repo_root}"
    G = CodeGraph()
    # Add directory and file nodes with contain edges
    for p in root.rglob("*.py"):
        rel = str(p.relative_to(root))
        # File node
        G.add_node(f"file:{rel}", 'file', {'path': rel})
        # Containment: directory to file
        dir_path = p.parent.relative_to(root) if p.parent != root else Path('.')
        G.add_node(f"dir:{dir_path}", 'directory', {'path': str(dir_path)})
        G.add_edge(f"dir:{dir_path}", f"file:{rel}", 'contain')
    # Ensure root directory exists
    G.add_node("dir:.", 'directory', {'path': '.'})
    # Parse Python AST for classes/functions and edges
    for p in root.rglob("*.py"):
        rel = str(p.relative_to(root))
        try:
            tree = ast.parse(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        # Imports
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    G.add_edge(f"file:{rel}", f"mod:{alias.name}", 'import')
            elif isinstance(node, ast.ImportFrom):
                module_name = node.module or ""
                for alias in node.names:
                    target = f"mod:{module_name}.{alias.name}" if module_name else f"mod:{alias.name}"
                    G.add_edge(f"file:{rel}", target, 'import')
        # Classes and functions
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                cid = f"class:{rel}:{node.name}"
                G.add_node(cid, 'class', {'path': rel, 'name': node.name, 'lineno': getattr(node, 'lineno', None)})
                G.add_edge(f"file:{rel}", cid, 'contain')
                # Inheritance
                for base in node.bases:
                    base_name = getattr(base, 'id', None) or getattr(base, 'attr', None)
                    if base_name:
                        G.add_edge(cid, f"class:?::{base_name}", 'inherit')
            elif isinstance(node, ast.FunctionDef):
                # Determine qualified name (class.method or function)
                parent = None
                for anc in ast.walk(tree):
                    if isinstance(anc, ast.ClassDef) and node in anc.body:
                        parent = anc
                        break
                if parent:
                    qname = f"{parent.name}.{node.name}"
                    fid = f"func:{rel}:{qname}"
                    G.add_node(fid, 'function', {'path': rel, 'name': qname, 'lineno': getattr(node, 'lineno', None)})
                    G.add_edge(f"class:{rel}:{parent.name}", fid, 'contain')
                else:
                    fid = f"func:{rel}:{node.name}"
                    G.add_node(fid, 'function', {'path': rel, 'name': node.name, 'lineno': getattr(node, 'lineno', None)})
                    G.add_edge(f"file:{rel}", fid, 'contain')
                # Invoke edges: name calls only
                for call in [c for c in ast.walk(node) if isinstance(c, ast.Call)]:
                    callee = None
                    if isinstance(call.func, ast.Name):
                        callee = call.func.id
                    elif isinstance(call.func, ast.Attribute):
                        callee = call.func.attr
                    if callee:
                        # Attempt to link to any known function or method names
                        G.add_edge(fid, f"func:?::{callee}", 'invoke')
    return G


class LocTools:
    """
    A unified interface exposing SearchEntity, TraverseGraph and RetrieveEntity operations
    over a CodeGraph.  These correspond to the tools described in the LocAgent
    paper and are designed to be agent‑friendly and token efficient.
    """

    def __init__(self, G: CodeGraph, repo_root: str):
        self.G = G.G
        self.root = Path(repo_root).resolve()

    def search(self, keywords: List[str]) -> List[Dict[str, Any]]:
        """
        Simple substring matching across node identifiers and attributes. Returns
        previews of matching entities including code context where possible.
        """
        out = []
        query = [k.lower() for k in keywords]
        for node_id, attrs in self.G.nodes(data=True):
            text = node_id.lower() + " " + json.dumps(attrs).lower()
            if all(k in text for k in query):
                snippet = ""
                path = attrs.get("path")
                lineno = attrs.get("lineno")
                if path:
                    try:
                        lines = (self.root / path).read_text(encoding="utf-8").splitlines()
                        if lineno:
                            lo = max(1, lineno - 3)
                            hi = min(len(lines), lineno + 3)
                            snippet = "\n".join(f"{i:>4} | {lines[i - 1]}" for i in range(lo, hi + 1))
                    except Exception:
                        snippet = ""
                out.append({"id": node_id, "type": attrs.get("ntype"), "attrs": attrs, "preview": snippet})
                if len(out) >= 64:
                    break
        return out

    def traverse(self, start_ids: List[str], direction: str = "forward", hops: int = 2,
                 entity_types: Optional[List[str]] = None, relation_types: Optional[List[str]] = None) -> Dict[str, Any]:
        """
        Breadth‑first traversal from start_ids. Supports direction (forward/backward/both)
        and filters by entity types and relation types.  Returns a simple tree structure
        that can be easily consumed by language models.
        """
        entity_types_set = set(entity_types or [])
        relation_types_set = set(relation_types or [])
        tree: Dict[str, Any] = {}
        for s in start_ids:
            if s not in self.G:
                continue
            visited = {s}
            frontier = [s]
            root_node = {"id": s, "children": []}
            tree[s] = root_node
            current_level = {s: root_node}
            for _ in range(hops):
                next_frontier = []
                next_level: Dict[str, Any] = {}
                for u in frontier:
                    neighbors = []
                    if direction in ("forward", "both"):
                        neighbors += [(v, self.G[u][v]['rtype']) for v in self.G.successors(u)]
                    if direction in ("backward", "both"):
                        neighbors += [(v, self.G[v][u]['rtype']) for v in self.G.predecessors(u)]
                    for v, r in neighbors:
                        if v in visited:
                            continue
                        visited.add(v)
                        if entity_types_set and self.G.nodes[v].get('ntype') not in entity_types_set:
                            continue
                        if relation_types_set and r not in relation_types_set:
                            continue
                        child = {"id": v, "rtype": r, "children": []}
                        current_level[u].setdefault("children", []).append(child)
                        next_frontier.append(v)
                        next_level[v] = child
                frontier = next_frontier
                current_level = next_level
        return {"roots": [tree[s] for s in start_ids if s in tree]}

    def retrieve(self, entity_ids: List[str]) -> List[Dict[str, Any]]:
        """
        Retrieve full code for the given entity IDs.  Returns path, attributes and
        code for each entity.
        """
        results: List[Dict[str, Any]] = []
        for eid in entity_ids:
            attrs = self.G.nodes.get(eid, {})
            path = attrs.get("path")
            code = ""
            if path:
                try:
                    code = (self.root / path).read_text(encoding="utf-8")
                except Exception:
                    code = ""
            results.append({"id": eid, "attrs": attrs, "code": code, "lineno": attrs.get("lineno")})
        return results


# -----------------------------------------------------------------------------
# Reward tasks
# -----------------------------------------------------------------------------

class RewardTask:
    """Base class for evaluation tasks."""
    name: str = "base"

    def evaluate(self, lm: LM, batch: List[Dict[str, Any]]) -> Tuple[float, Dict[str, Any]]:
        raise NotImplementedError


class MathTask(RewardTask):
    """Simple math QA: evaluate numeric answers."""
    name = "math"

    def evaluate(self, lm: LM, batch: List[Dict[str, Any]]) -> Tuple[float, Dict[str, Any]]:
        correct = 0
        total = 0
        for ex in batch:
            prompt = ex["prompt"].strip() + "\n\nAnswer:"
            ans = lm.generate([prompt], temperature=ex.get("temperature", 0.6), max_new_tokens=128)[0]
            target = str(ex["answer"]).strip()
            got = "".join(ch for ch in ans.strip() if ch.isdigit() or ch in ".-").strip()
            if got == target:
                correct += 1
            total += 1
        return (correct / total if total else 0.0, {"n": total, "correct": correct})


class CodeUnitTestTask(RewardTask):
    """Unit test synthesis: evaluate ability to implement small functions."""
    name = "code"

    def evaluate(self, lm: LM, batch: List[Dict[str, Any]]) -> Tuple[float, Dict[str, Any]]:
        passed = 0
        total = 0
        for ex in batch:
            prompt = ex["prompt"] + "\n\n# Write Python code to satisfy the tests below. Provide only code."
            code_str = lm.generate([prompt], temperature=ex.get("temperature", 0.6), max_new_tokens=256)[0]
            with tempfile.TemporaryDirectory() as td:
                sol_path = Path(td) / "sol.py"
                sol_path.write_text(code_str)
                try:
                    spec = importlib.util.spec_from_file_location("sol", sol_path)
                    mod = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(mod)  # type: ignore
                    ok = True
                    for test in ex["tests"]:
                        try:
                            ok = ok and bool(eval(test, {"mod": mod}))
                        except Exception:
                            ok = False
                        if not ok:
                            break
                    if ok:
                        passed += 1
                except Exception:
                    pass
                total += 1
        return (passed / total if total else 0.0, {"n": total, "passed": passed})


class CodeLocalizationTask(RewardTask):
    """Locate code entities relevant to an issue.  Returns Acc@k for files/modules/functions."""
    name = "loc"

    def __init__(self, repo_root: str):
        self.repo = repo_root
        self.G = py_parse_repo(repo_root)
        self.tools = LocTools(self.G, repo_root)

    def evaluate(self, lm: LM, batch: List[Dict[str, Any]]) -> Tuple[float, Dict[str, Any]]:
        hits = 0
        total = 0
        for ex in batch:
            prompt = (
                "You are a code localization agent. First pick 2‑3 keywords. Then call SEARCH(keywords). "
                "After that TRAVERSE(start_ids=hits, direction='both', hops=2, entity_types=['class','function'], "
                "relation_types=['contain','invoke','inherit']). Finally output the top 5 entity ids (one per line).\n"
                f"Issue:\n{ex['issue']}"
            )
            keywords = ex.get("hints", [])[:3] or ex["issue"].split()[:3]
            search_results = self.tools.search(keywords)
            start_ids = [r["id"] for r in search_results[:2]] or []
            traverse = self.tools.traverse(start_ids, direction="both", hops=2,
                                           entity_types=['class', 'function'],
                                           relation_types=['contain', 'invoke', 'inherit'])
            cand = set(start_ids)
            def collect(node):
                cand.add(node["id"])
                for child in node.get("children", []):
                    collect(child)
            for r in traverse["roots"]:
                collect(r)
            top5 = list(cand)[:5]
            truth = set(ex.get("truth", []))
            if truth.issubset(set(top5)):
                hits += 1
            total += 1
        return (hits / total if total else 0.0, {"n": total, "hits": hits})


class PrimeIntellectDeepCoderTask(RewardTask):
    """PrimeIntellect DeepCoder environment connector.

    This task integrates with the Prime Intellect sandbox.  By default it makes authenticated
    HTTPS calls to the Prime API using `PI_TOKEN` and an optional `PI_API_URL` / `PI_EVAL_ENDPOINT`.
    If you prefer to run a local evaluator, provide `local_runner` when instantiating the task.
    """
    name = "primeintellect_deepcoder"

    def __init__(
        self,
        env_args: Optional[Dict[str, Any]] = None,
        timeout: int = 180,
        fail_reward: float = -1.0,
        local_runner: Optional[Callable[[Dict[str, Any], str], Tuple[float, Dict[str, Any]]]] = None,
    ):
        self.api = os.environ.get("PI_API_URL", "https://api.primeintellect.ai")
        self.endpoint_override = os.environ.get("PI_EVAL_ENDPOINT")
        self.token = os.environ.get("PI_TOKEN")
        self.env_args = env_args or {}
        self.timeout = timeout
        self.fail_reward = fail_reward
        if local_runner is not None:
            self.local_runner = local_runner
        elif local_deepcoder is not None:
            self.local_runner = self._deepcoder_local_runner
        else:
            self.local_runner = self._basic_local_runner
        self._session: Optional["requests.Session"] = None
        self._dc_parser = None
        if local_runner is None and self.token and requests is None:
            raise ImportError("PrimeIntellectDeepCoderTask requires the requests library; install it via pip.")
        if self.token and requests is not None:
            self._session = requests.Session()
            self._session.headers.update({
                "Authorization": f"Bearer {self.token}",
                "Content-Type": "application/json",
                "Accept": "application/json",
            })

    def _resolve_endpoint(self) -> str:
        if self.endpoint_override:
            return self.endpoint_override.rstrip("/")
        if not self.api:
            raise RuntimeError(
                "PrimeIntellectDeepCoderTask needs PI_API_URL or PI_EVAL_ENDPOINT set when no local_runner is provided."
            )
        return f"{self.api.rstrip('/')}/sandbox/run"

    def _call_prime_api(self, sample: Dict[str, Any], code: str) -> Tuple[float, Dict[str, Any]]:
        if not self._session:
            raise RuntimeError(
                "PrimeIntellectDeepCoderTask missing authenticated session; set PI_TOKEN or provide local_runner."
            )
        payload: Dict[str, Any] = {
            "environment_id": "deepcoder",
            "env_args": {**self.env_args, **sample.get("env_args", {})},
            "sample": {k: v for k, v in sample.items() if k != "env_args"},
            "completion": code,
        }
        prompt = sample.get("prompt")
        if prompt:
            payload["messages"] = [
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": code},
            ]
        endpoint = self._resolve_endpoint()
        resp = self._session.post(endpoint, json=payload, timeout=self.timeout)
        if resp.status_code >= 400:
            logger.warning("PrimeIntellect API error %s: %s", resp.status_code, resp.text[:512])
            return self.fail_reward, {"error": resp.text, "status": resp.status_code}
        try:
            data = resp.json()
        except Exception as err:
            logger.warning("Failed to parse PrimeIntellect response: %s", err)
            return self.fail_reward, {"error": str(err)}
        metrics = data.get("metrics") or {}
        reward = data.get("reward")
        if reward is None:
            reward = data.get("score")
        if reward is None:
            reward = metrics.get("deepcoder_reward_func") or metrics.get("reward") or metrics.get("score")
        if reward is None:
            numeric_metrics = [v for v in metrics.values() if isinstance(v, (int, float))]
            reward = numeric_metrics[0] if numeric_metrics else None
        if reward is None:
            logger.warning("PrimeIntellect response missing reward field: %s", data)
            return self.fail_reward, {"raw": data}
        return float(reward), {"raw": data}

    def _basic_local_runner(self, sample: Dict[str, Any], code: str) -> Tuple[float, Dict[str, Any]]:
        """Fallback evaluator that executes stdin/stdout tests locally."""
        tests_blob = sample.get("tests")
        if not tests_blob:
            return self.fail_reward, {"error": "no tests provided"}
        try:
            tests = json.loads(tests_blob)
        except Exception as err:
            return self.fail_reward, {"error": f"invalid tests format: {err}"}
        logger.debug("Running basic local DeepCoder runner on %d test cases", len(tests))
        total = 0
        passed = 0
        failures: List[Dict[str, Any]] = []
        with tempfile.TemporaryDirectory() as td:
            sol_path = Path(td) / "solution.py"
            sol_path.write_text(code)
            for test in tests:
                if test.get("type") != "stdin_stdout":
                    continue
                total += 1
                try:
                    proc = subprocess.run(
                        [sys.executable, str(sol_path)],
                        input=test.get("input", ""),
                        text=True,
                        capture_output=True,
                        timeout=test.get("timeout", self.timeout),
                    )
                    stdout = proc.stdout
                    stderr = proc.stderr
                    if proc.returncode != 0:
                        failures.append({"input": test.get("input", ""), "stderr": stderr, "code": proc.returncode})
                        continue
                    expected = test.get("output", "").strip()
                    actual = stdout.strip()
                    if actual == expected:
                        passed += 1
                    else:
                        failures.append({"input": test.get("input", ""), "expected": expected, "actual": actual})
                except subprocess.TimeoutExpired:
                    failures.append({"input": test.get("input", ""), "error": "timeout"})
                except Exception as err:
                    failures.append({"input": test.get("input", ""), "error": str(err)})
        reward = 1.0 if total and passed == total else self.fail_reward if total else 0.0
        logger.info("Basic local runner completed: passed %d/%d tests (reward=%.2f)", passed, total, reward)
        return reward, {"total": total, "passed": passed, "failures": failures}

    def _run_async(self, coro):
        try:
            return asyncio.run(coro)
        except RuntimeError as err:
            if "asyncio.run()" in str(err):
                loop = asyncio.new_event_loop()
                try:
                    asyncio.set_event_loop(loop)
                    return loop.run_until_complete(coro)
                finally:
                    asyncio.set_event_loop(None)
                    loop.close()
            raise

    def _deepcoder_local_runner(self, sample: Dict[str, Any], code: str) -> Tuple[float, Dict[str, Any]]:
        """Use the local DeepCoder verifier when available."""
        if local_deepcoder is None:
            return self._basic_local_runner(sample, code)
        info = sample.get("info")
        if not info:
            return self.fail_reward, {"error": "missing info for DeepCoder evaluation"}
        if isinstance(info, str):
            try:
                info = json.loads(info)
            except Exception as err:
                return self.fail_reward, {"error": f"invalid info payload: {err}"}
        if self._dc_parser is None:
            self._dc_parser = local_deepcoder.CodeBlockParser(parse_think_tags=True)
        parsed_code = code or ""
        try:
            parsed_code = self._dc_parser.parse(parsed_code)
        except Exception:
            parsed_code = code or ""
        if not parsed_code:
            return self.fail_reward, {"error": "unable to extract code from completion"}
        workspace_path = Path(tempfile.mkdtemp(prefix="deepcoder-train-"))
        timeout_per_test = int(self.env_args.get("timeout_per_test", 12))
        subset = info.get("subset")
        subset_idx = info.get("subset_idx")
        logger.info("Evaluating DeepCoder sample subset=%s idx=%s with timeout=%s", subset, subset_idx, timeout_per_test)
        try:
            all_correct, test_results = self._run_async(
                local_deepcoder.run_test_cases(
                    parsed_code,
                    info=info,
                    timeout_per_test=timeout_per_test,
                    workspace=workspace_path,
                )
            )
        except Exception as err:
            logger.error("DeepCoder local runner error on subset=%s idx=%s: %s", subset, subset_idx, err)
            return self.fail_reward, {"error": str(err)}
        finally:
            shutil.rmtree(workspace_path, ignore_errors=True)
        reward = 1.0 if all_correct else 0.0
        total_tests = len(test_results)
        passed_tests = sum(1 for result in test_results.values() if result)
        failed_cases = [i for i, value in test_results.items() if value is not True]
        aux = {
            "passed": bool(all_correct),
            "passed_tests": passed_tests,
            "total_tests": total_tests,
            "failed_cases": failed_cases,
        }
        if not all_correct and failed_cases:
            logger.info(
                "DeepCoder verification failed subset=%s idx=%s first_failed=%s",
                subset,
                subset_idx,
                failed_cases[0],
            )
        logger.info("DeepCoder verification result subset=%s idx=%s -> reward=%.2f", subset, subset_idx, reward)
        return reward, aux

    def evaluate(self, lm: LM, batch: List[Dict[str, Any]]) -> Tuple[float, Dict[str, Any]]:
        scores: List[float] = []
        details: List[Dict[str, Any]] = []
        logger.info("Evaluating PrimeIntellectDeepCoderTask on batch of size %d", len(batch))
        for ex in batch:
            prompt = ex.get("prompt", "")
            if not prompt:
                logger.warning("DeepCoder sample missing prompt; skipping.")
                continue
            code = lm.generate(
                [prompt],
                temperature=ex.get("temperature", 0.6),
                max_new_tokens=ex.get("max_new_tokens", 256),
            )[0]
            try:
                score = None
                aux: Dict[str, Any] = {}
                if self._session:
                    score, aux = self._call_prime_api(ex, code)
                    if score == self.fail_reward and "status" in aux and self.local_runner:
                        # Fallback to local execution if remote endpoint unavailable.
                        fallback = self.local_runner(ex, code)
                        if isinstance(fallback, tuple):
                            score, aux = fallback
                        else:
                            score, aux = float(fallback), {}
                elif self.local_runner:
                    result = self.local_runner(ex, code)
                    if isinstance(result, tuple):
                        score, aux = result
                    else:
                        score, aux = float(result), {}
                else:
                    raise RuntimeError(
                        "PrimeIntellectDeepCoderTask requires either PI_TOKEN for remote evaluation or a local_runner callable."
                    )
            except Exception as err:
                logger.warning("DeepCoder evaluation failed: %s", err)
                score, aux = self.fail_reward, {"error": str(err)}
            scores.append(score)
            details.append(aux)
            logger.info("DeepCoder sample evaluation complete with reward=%.2f", score)
        n = len(scores)
        return ((sum(scores) / n) if n else 0.0, {"n": n, "scores": scores, "details": details})


# -----------------------------------------------------------------------------
# Evolutionary strategies trainer
# -----------------------------------------------------------------------------

@dataclass
class ESConfig:
    pop_size: int = 30
    sigma: float = 0.001
    alpha: float = 5e-4
    iterations: int = 200
    parallel: int = 0
    seed: int = 42
    greedy_decoding: bool = True
    max_new_tokens: int = 128


class ESTrainer:
    """
    Natural Evolution Strategies (NES) implementation for training the language model
    with outcome rewards.  Applies seeded perturbations to parameters, evaluates
    rewards, normalizes them, and updates parameters accordingly.
    """

    def __init__(self, lm: LM, es_cfg: ESConfig):
        self.lm = lm
        self.cfg = es_cfg
        set_seed(es_cfg.seed)

    def _parameters(self) -> List[torch.Tensor]:
        return [p for p in self.lm.model.parameters() if p.requires_grad]

    def _make_generator(self, seed: int) -> torch.Generator:
        """Create a seeded generator compatible with the current device."""
        device = device_of(self.lm.model)
        if device.type in ("cuda", "mps"):
            return torch.Generator(device=device).manual_seed(seed)
        return torch.Generator().manual_seed(seed)

    def _perturb_with_seed(self, seed: int, sigma: float, sign: int = +1):
        rng = self._make_generator(seed)
        for p in self._parameters():
            noise = torch.normal(0.0, 1.0, size=p.shape, generator=rng, device=p.device, dtype=p.dtype)
            noise.requires_grad_(False)
            p.data.add_(sigma * sign * noise)

    def step(self, task_batches: List[List[Dict[str, Any]]], score_fn: Callable[[List[Dict[str, Any]]], float]) -> float:
        seeds = [random.randint(0, 2 ** 31 - 1) for _ in range(self.cfg.pop_size)]
        rewards: List[float] = []
        for seed in seeds:
            self._perturb_with_seed(seed, self.cfg.sigma, +1)
            reward = score_fn(task_batches[0])
            logger.debug("ES perturbation seed=%d reward=%.4f", seed, reward)
            rewards.append(reward)
            self._perturb_with_seed(seed, self.cfg.sigma, -1)
        r = torch.tensor(rewards, dtype=torch.float32)
        r = (r - r.mean()) / (r.std() + 1e-8)
        alpha = self.cfg.alpha / self.cfg.pop_size
        for seed, rs in zip(seeds, r.tolist()):
            rng = self._make_generator(seed)
            for p in self._parameters():
                noise = torch.normal(0.0, 1.0, size=p.shape, generator=rng, device=p.device, dtype=p.dtype)
                p.data.add_(alpha * rs * noise)
        rewards_tensor = torch.tensor(rewards)
        mean_reward = float(rewards_tensor.mean())
        std_reward = float(rewards_tensor.std(unbiased=False))
        logger.info("ES step completed: mean_reward=%.4f std=%.4f", mean_reward, std_reward)
        return mean_reward


# -----------------------------------------------------------------------------
# GRPO trainer
# -----------------------------------------------------------------------------

@dataclass
class GRPOConfig:
    group_size: int = 8
    lr: float = 5e-6
    temperature: float = 0.85
    steps: int = 100
    max_len: int = 512
    seed: int = 123


class GRPOTrainer:
    """Token‑level grouped REINFORCE (GRPO) trainer."""

    def __init__(self, lm: LM, cfg: GRPOConfig):
        self.lm = lm
        self.cfg = cfg
        set_seed(cfg.seed)
        self.opt = torch.optim.AdamW([p for p in self.lm.model.parameters() if p.requires_grad], lr=cfg.lr)

    def _rollout(self, prompts: List[str]) -> List[str]:
        return self.lm.generate(prompts, temperature=self.cfg.temperature, max_new_tokens=self.cfg.max_len)

    def step(self, make_prompts: Callable[[int], List[str]], score_fn: Callable[[List[str]], List[float]]) -> float:
        prompts = make_prompts(self.cfg.group_size)
        outputs = self._rollout(prompts)
        scores = torch.tensor(score_fn(outputs), dtype=torch.float32, device=device_of(self.lm.model))
        adv = (scores - scores.mean()) / (scores.std() + 1e-8)
        self.opt.zero_grad(set_to_none=True)
        total_loss = 0.0
        for p, o, w in zip(prompts, outputs, adv):
            text = p + o
            tok = self.lm.tok(text, return_tensors="pt").to(device_of(self.lm.model))
            logits = self.lm.model(**tok).logits[:, :-1, :]
            labels = tok.input_ids[:, 1:]
            log_probs = -F.cross_entropy(logits.reshape(-1, logits.size(-1)), labels.reshape(-1), reduction='none')
            loss = -(log_probs.mean() * w)
            total_loss += loss
        total_loss.backward()
        nn.utils.clip_grad_norm_(self.lm.model.parameters(), 1.0)
        self.opt.step()
        mean_score = float(scores.mean().cpu())
        logger.info("GRPO step mean_score=%.4f", mean_score)
        return mean_score


# -----------------------------------------------------------------------------
# AlphaEvolve‑lite knob mutation
# -----------------------------------------------------------------------------

@dataclass
class EvoConfig:
    trials: int = 20
    keep_k: int = 5
    seed: int = 777


def mutate_knobs(knobs: Dict[str, Any]) -> Dict[str, Any]:
    k = knobs.copy()
    if random.random() < 0.5:
        k["temperature"] = max(0.1, min(1.2, k.get("temperature", 0.7) + random.uniform(-0.15, 0.15)))
    if random.random() < 0.3:
        k["top_p"] = max(0.5, min(0.99, k.get("top_p", 0.95) + random.uniform(-0.05, 0.05)))
    if random.random() < 0.3:
        k["max_new_tokens"] = max(64, min(2048, int(k.get("max_new_tokens", 256) + random.choice([-64, 64, 128, -128]))))
    return k


def alphaevolve(
    lm: LM,
    cfg: EvoConfig,
    evaluate: Callable[[Dict[str, Any]], float],
    base_knobs: Dict[str, Any],
    trial_callback: Optional[Callable[[int, Dict[str, Any], float], None]] = None,
) -> Dict[str, Any]:
    set_seed(cfg.seed)
    pool = [base_knobs]
    logger.info("AlphaEvolve starting with base knobs: %s", base_knobs)
    base_score = evaluate(base_knobs)
    scores: List[float] = [base_score]
    logger.info("AlphaEvolve trial 0 score=%.4f", base_score)
    if trial_callback:
        trial_callback(0, base_knobs, base_score)
    for trial in range(1, cfg.trials):
        parent = random.choice(pool)
        child = mutate_knobs(parent)
        s = evaluate(child)
        pool.append(child)
        scores.append(s)
        idx = np.argsort(scores)[-cfg.keep_k:]
        pool = [pool[i] for i in idx]
        scores = [scores[i] for i in idx]
        logger.info("AlphaEvolve trial %d score=%.4f knobs=%s", trial, s, child)
        if trial_callback:
            trial_callback(trial, child, s)
    best_idx = int(np.argmax(scores))
    best_knobs = pool[best_idx]
    logger.info("AlphaEvolve selected knobs=%s with score=%.4f", best_knobs, scores[best_idx])
    return best_knobs


# -----------------------------------------------------------------------------
# CLI harness and training loop
# -----------------------------------------------------------------------------

@dataclass
class TrainConfig:
    out_dir: str = "out/checkpoints"
    steps: int = 200
    hybrid_cycle: int = 10
    es: ESConfig = field(default_factory=ESConfig)
    grpo: GRPOConfig = field(default_factory=GRPOConfig)
    evo: EvoConfig = field(default_factory=EvoConfig)


def load_default_batches(task_names: List[str], repo_root: Optional[str]) -> Dict[str, List[Dict[str, Any]]]:
    math_batch = [
        {"prompt": "Compute 17*13. Answer only a number.", "answer": str(17 * 13), "temperature": 0.6},
        {"prompt": "What is (144/12)+7 ? Answer only a number.", "answer": str(int(144 / 12) + 7), "temperature": 0.6},
    ]
    code_batch = [{
        # The prompt instructs the agent to implement a simple Fibonacci function.  Note the newline
        # is represented with "\n" rather than breaking the string, which avoids Python syntax errors.
        "prompt": "'''Implement function fib(n) that returns nth Fibonacci (0-indexed).'''\n# Write code below",
        "tests": [
            "getattr(mod,'fib',None) is not None",
            "all(mod.fib(i)==[0,1,1,2,3,5,8,13,21,34][i] for i in range(10))",
        ],
        "temperature": 0.6,
    }]
    loc_batch = [{
        "issue": "Autoreloader with StatReloader doesn't track changes in manage.py",
        "truth": [],
        "hints": ["manage.py", "reload"],
    }]
    batches: Dict[str, List[Dict[str, Any]]] = {}
    if "math" in task_names:
        batches["math"] = math_batch
    if "code" in task_names:
        batches["code"] = code_batch
    if "loc" in task_names and repo_root:
        batches["loc"] = loc_batch
    if "primeintellect_deepcoder" in task_names:
        try:
            from datasets import load_dataset  # type: ignore
            ds_name = "agentica-org/DeepCoder-Preview-Dataset"
            subset = "primeintellect"
            ds = load_dataset(ds_name, subset, split="train[:5]")
            pi_batch: List[Dict[str, Any]] = []
            for rec in ds:
                pi_batch.append({
                    "prompt": rec.get("problem", ""),
                    "problem": rec.get("problem", ""),
                    "tests": rec.get("tests"),
                    "info": rec.get("info"),
                    "solutions": rec.get("solutions"),
                    "env_args": {
                        "ds_name": ds_name,
                        "subsets": [subset],
                        "split": "train",
                        "parse_think_tags": True,
                    },
                })
            batches["primeintellect_deepcoder"] = pi_batch
        except Exception as err:
            logger.warning("Unable to load default DeepCoder batch: %s", err)
    return batches


def main():
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="cmd")
    idx_parser = subparsers.add_parser("index")
    idx_parser.add_argument("--repo", required=True)
    train_parser = subparsers.add_parser("train")
    train_parser.add_argument("--model_path", required=True)
    train_parser.add_argument("--tasks", default="math,code")
    train_parser.add_argument("--repo", default=None)
    train_parser.add_argument("--steps", type=int, default=200)
    train_parser.add_argument("--prime_env_args", default=None, help="JSON string of env args for PrimeIntellect DeepCoder task")
    train_parser.add_argument("--wandb_project", default=None, help="Weights & Biases project name for logging")
    train_parser.add_argument("--wandb_run_name", default=None, help="Optional W&B run name")
    train_parser.add_argument("--wandb_entity", default=None, help="Optional W&B entity / team")
    train_parser.add_argument("--wandb_tags", default=None, help="Comma-separated list of W&B tags")
    train_parser.add_argument("--enable_alpha_evolve", action="store_true", help="Run AlphaEvolve knob search before training")
    train_parser.add_argument("--alpha_trials", type=int, default=None, help="Override number of AlphaEvolve trials (requires --enable_alpha_evolve)")
    train_parser.add_argument("--enable_es", action="store_true", help="Enable evolution-strategy updates (disabled by default)")
    eval_parser = subparsers.add_parser("eval")
    eval_parser.add_argument("--model_path", required=True)
    eval_parser.add_argument("--bench", default="math,code")
    eval_parser.add_argument("--repo", default=None)
    eval_parser.add_argument("--prime_env_args", default=None, help="JSON string of env args for PrimeIntellect DeepCoder task")
    args = parser.parse_args()
    if args.cmd == "index":
        G = py_parse_repo(args.repo)
        print(f"Indexed {G.G.number_of_nodes()} nodes and {G.G.number_of_edges()} edges")
        return
    if args.cmd == "train":
        cfg = TrainConfig(steps=args.steps)
        lm = LM(LMConfig(model_path=args.model_path))
        tasks = [t.strip() for t in args.tasks.split(",")]
        logger.info("Starting training for tasks=%s with %d steps", tasks, cfg.steps)
        prime_env_args: Dict[str, Any] = {}
        if args.prime_env_args:
            try:
                prime_env_args = json.loads(args.prime_env_args)
            except json.JSONDecodeError as err:
                raise SystemExit(f"Invalid JSON for --prime_env_args: {err}") from err
        logger.debug("Prime env args: %s", prime_env_args)
        wandb_run = None
        alpha_logged_trials = 0
        if args.wandb_project:
            if not WANDB_AVAILABLE:
                logger.warning("wandb package not installed; skipping Weights & Biases logging.")
            else:
                wandb_tags = [t.strip() for t in args.wandb_tags.split(",")] if args.wandb_tags else None
                wandb_config = {
                    "model_path": args.model_path,
                    "tasks": tasks,
                    "steps": cfg.steps,
                    "device": str(lm.device),
                    "prime_env_args": prime_env_args,
                    "es": dataclasses.asdict(cfg.es),
                    "grpo": dataclasses.asdict(cfg.grpo),
                    "evo": dataclasses.asdict(cfg.evo),
                }
                wandb_run = wandb.init(
                    project=args.wandb_project,
                    name=args.wandb_run_name,
                    entity=args.wandb_entity,
                    tags=wandb_tags,
                    config=wandb_config,
                )
                logger.info("Initialized Weights & Biases run: %s", wandb_run.name if wandb_run else "N/A")
        batches = load_default_batches(tasks, args.repo)
        for batch_name, batch in batches.items():
            logger.info("Loaded batch '%s' with %d samples", batch_name, len(batch))
        task_objs: List[RewardTask] = []
        if "math" in tasks:
            task_objs.append(MathTask())
        if "code" in tasks:
            task_objs.append(CodeUnitTestTask())
        if "loc" in tasks and args.repo:
            task_objs.append(CodeLocalizationTask(args.repo))
        if "primeintellect_deepcoder" in tasks:
            task_objs.append(PrimeIntellectDeepCoderTask(env_args=prime_env_args))
        last_metrics: Dict[str, Dict[str, Any]] = {}
        def combined_score(batch_name_list: List[str]) -> Callable[[List[Dict[str, Any]]], float]:
            def fn(batch: List[Dict[str, Any]]) -> float:
                scores: List[float] = []
                last_metrics.clear()
                for name in batch_name_list:
                    logger.debug("Scoring task '%s'", name)
                    if name == "math":
                        s, aux = task_objs[[t.name for t in task_objs].index("math")].evaluate(lm, batches["math"])
                    elif name == "code":
                        s, aux = task_objs[[t.name for t in task_objs].index("code")].evaluate(lm, batches["code"])
                    elif name == "loc" and "loc" in batches:
                        s, aux = task_objs[[t.name for t in task_objs].index("loc")].evaluate(lm, batches["loc"])
                    elif name == "primeintellect_deepcoder" and "primeintellect_deepcoder" in batches:
                        idx = [t.name for t in task_objs].index("primeintellect_deepcoder")
                        s, aux = task_objs[idx].evaluate(lm, batches["primeintellect_deepcoder"])
                    else:
                        continue
                    last_metrics[name] = {"score": s, "details": aux}
                    logger.info("Task '%s' score: %.4f", name, s)
                    scores.append(s)
                result = float(np.mean(scores)) if scores else 0.0
                logger.debug("Combined score across %s: %.4f", batch_name_list, result)
                return result
            return fn
        use_es = args.enable_es
        if use_es:
            es = ESTrainer(lm, cfg.es)
        else:
            es = None
        grpo = GRPOTrainer(lm, cfg.grpo)
        def eval_knobs(knobs: Dict[str, Any]) -> float:
            old = (lm.cfg.temperature, lm.cfg.top_p, lm.cfg.max_new_tokens)
            lm.cfg.temperature = knobs.get("temperature", lm.cfg.temperature)
            lm.cfg.top_p = knobs.get("top_p", lm.cfg.top_p)
            lm.cfg.max_new_tokens = knobs.get("max_new_tokens", lm.cfg.max_new_tokens)
            s = combined_score(tasks)([])
            lm.cfg.temperature, lm.cfg.top_p, lm.cfg.max_new_tokens = old
            return s
        base_knobs = {
            "temperature": lm.cfg.temperature,
            "top_p": lm.cfg.top_p,
            "max_new_tokens": lm.cfg.max_new_tokens,
        }
        use_alpha = args.enable_alpha_evolve
        alpha_trials = args.alpha_trials or cfg.evo.trials
        if not use_alpha or alpha_trials <= 1:
            if use_alpha and alpha_trials <= 1:
                logger.info("AlphaEvolve requested but trial count <=1; skipping knob search")
            else:
                logger.info("Skipping AlphaEvolve knob search; using base knobs %s", base_knobs)
            best_knobs = base_knobs
        else:
            cfg.evo = dataclasses.replace(cfg.evo, trials=alpha_trials)

            def alpha_callback(trial_idx: int, knobs: Dict[str, Any], score: float):
                nonlocal alpha_logged_trials
                alpha_logged_trials += 1
                if wandb_run:
                    wandb.log(
                        {
                            "alpha/trial": trial_idx,
                            "alpha/trial_score": score,
                            "alpha/temperature": knobs.get("temperature"),
                            "alpha/top_p": knobs.get("top_p"),
                            "alpha/max_new_tokens": knobs.get("max_new_tokens"),
                        },
                        step=alpha_logged_trials,
                    )

            best_knobs = alphaevolve(lm, cfg.evo, eval_knobs, base_knobs, alpha_callback)
        lm.cfg.temperature = best_knobs.get("temperature", lm.cfg.temperature)
        lm.cfg.top_p = best_knobs.get("top_p", lm.cfg.top_p)
        lm.cfg.max_new_tokens = best_knobs.get("max_new_tokens", lm.cfg.max_new_tokens)
        logger.info(
            "Using decoding knobs temperature=%.3f top_p=%.3f max_new_tokens=%d",
            lm.cfg.temperature,
            lm.cfg.top_p,
            lm.cfg.max_new_tokens,
        )
        for step in range(1, cfg.steps + 1):
            if use_es and step % cfg.hybrid_cycle != 0:
                assert es is not None
                score = es.step([batches.get(tasks[0], [])], combined_score(tasks))
                tag = "ES"
                grpo_rollout_score = None
            else:
                base_prompts = [ex["prompt"] for ex in batches.get("math", [])] + [ex["prompt"] for ex in batches.get("code", [])]
                base_prompts += [ex["prompt"] for ex in batches.get("primeintellect_deepcoder", [])]
                if not base_prompts:
                    base_prompts = ["Write a function that returns the square of an integer. Provide only Python code."]

                def make_prompts(n: int) -> List[str]:
                    return random.sample(base_prompts, min(n, len(base_prompts)))

                def score_rollouts(outputs: List[str]) -> List[float]:
                    scores: List[float] = []
                    for o in outputs:
                        s = 0.0
                        if "def " in o:
                            s += 0.3
                        if len(o) < 800:
                            s += 0.2
                        scores.append(s)
                    return scores

                grpo_rollout_score = grpo.step(make_prompts, score_rollouts)
                tag = "GRPO"
                # Run full environment evaluation to obtain real rewards
                score = combined_score(tasks)([])

            metrics_summary = {f"task/{name}": data["score"] for name, data in last_metrics.items()}
            logger.info("[%s] step=%d combined_score=%.4f %s", tag, step, score, metrics_summary)
            if wandb_run:
                wandb_metrics = {"train/score": score, f"train/{tag.lower()}_score": score}
                if grpo_rollout_score is not None:
                    wandb_metrics["train/grpo_rollout_score"] = grpo_rollout_score
                wandb_metrics.update({f"tasks/{name}/score": data["score"] for name, data in last_metrics.items()})
                # include auxiliary task details when available
                for name, data in last_metrics.items():
                    details = data.get("details") or {}
                    for key, value in details.items():
                        if isinstance(value, (int, float)):
                            wandb_metrics[f"tasks/{name}/{key}"] = value
                wandb.log(wandb_metrics, step=alpha_logged_trials + step)
        out_dir = Path(cfg.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        lm.model.save_pretrained(out_dir / "latest")
        lm.tok.save_pretrained(out_dir / "latest")
        logger.info("Saved model checkpoint to %s", out_dir / "latest")
        if wandb_run:
            artifact_name = args.wandb_run_name or f"checkpoint-step-{cfg.steps}"
            artifact = wandb.Artifact(name=artifact_name, type="model")
            artifact.add_dir(str(out_dir / "latest"))
            wandb_run.log_artifact(artifact)
            wandb_run.finish()
        return
    if args.cmd == "eval":
        lm = LM(LMConfig(model_path=args.model_path))
        benches = [b.strip() for b in args.bench.split(",")]
        prime_env_args: Dict[str, Any] = {}
        if args.prime_env_args:
            try:
                prime_env_args = json.loads(args.prime_env_args)
            except json.JSONDecodeError as err:
                raise SystemExit(f"Invalid JSON for --prime_env_args: {err}") from err
        batches = load_default_batches(benches, args.repo)
        results: Dict[str, Any] = {}
        if "math" in benches:
            s, aux = MathTask().evaluate(lm, batches["math"])
            results["math"] = (s, aux)
        if "code" in benches:
            s, aux = CodeUnitTestTask().evaluate(lm, batches["code"])
            results["code"] = (s, aux)
        if "loc" in benches and args.repo:
            s, aux = CodeLocalizationTask(args.repo).evaluate(lm, batches["loc"])
            results["loc"] = (s, aux)
        if "primeintellect_deepcoder" in benches and "primeintellect_deepcoder" in batches:
            task = PrimeIntellectDeepCoderTask(env_args=prime_env_args)
            s, aux = task.evaluate(lm, batches["primeintellect_deepcoder"])
            results["primeintellect_deepcoder"] = (s, aux)
        print(json.dumps(results, indent=2))
        return

if __name__ == "__main__":
    import argparse  # Ensure argparse exists for CLI usage
    main()
