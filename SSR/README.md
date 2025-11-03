# SSR: AlphaEvolve × LocAgent × ES-GRPO Agent

This repository contains a fully self‑contained Python implementation of a **minimal hybrid agent** inspired by the [AlphaEvolve](https://arxiv.org/abs/2507.20534) and [LocAgent](https://arxiv.org/abs/2305.00270) papers.  The goal of this project is to demonstrate how evolutionary strategies (ES), reinforcement learning (RL) and graph‑guided tool use can be combined to build an agent capable of improving code by learning from external evaluations.

## Overview

The core of the project is `combined_agent.py`, which provides:

* **Causal language model wrapper** – loads any Hugging Face causal LM (e.g. [`moonshotai/Kimi-K2-Instruct`](https://huggingface.co/moonshotai/Kimi-K2-Instruct)) and exposes generation and log‑probability routines.
* **Repository graph indexer** – builds a heterogeneous graph over a Python codebase with nodes for directories, files, classes and functions, and edges for `contain`, `import`, `invoke` and `inherit` relations.  This enables LocAgent‑style reasoning tools: search, traverse and retrieve.
* **Reward tasks** – small tasks for math problems, unit test generation, code localization, and a stub for PrimeIntellect’s DeepCoder environment.  Each task defines an `evaluate()` method returning a reward and auxiliary metrics.
* **ES optimiser** – a memory‑lean Natural Evolution Strategies implementation which injects Gaussian noise into the model parameters and updates them based on normalised rewards.  This helps escape local minima when rewards are sparse or discontinuous.
* **GRPO trainer** – a Grouped REINFORCE implementation that computes token‑level policy gradients on generated completions and updates the model accordingly.
* **AlphaEvolve‑inspired outer loop** – mutates decoding hyper‑parameters (temperature, top‑p, maximum length) and performs a simple selection loop to pick the best configuration.
* **CLI harness** – command‑line entry points for indexing a repo, training the agent on selected tasks, and evaluating it on provided benchmarks.

## Project Layout

The key files in this repository are:

| Path                           | Description |
|--------------------------------|-------------|
| `combined_agent.py`            | Main module implementing the agent, graph indexer, tasks, ES/GRPO trainers and CLI. |
| `README.md`                    | This file, providing an overview and usage instructions. |
| `requirements.txt`             | Python dependencies required to run the code. |

## Installation

This repository now uses [uv](https://docs.astral.sh/uv/) to manage Python environments.  With Python ≥3.9 installed:

```bash
# Sync dependencies into a local .venv using pyproject.toml
uv sync

# Activate the virtual environment (macOS/Linux)
source .venv/bin/activate

# Windows (PowerShell)
# .\.venv\Scripts\Activate.ps1
```

After activation, the `python` and `uv run` commands will use the project environment.  If you prefer not to activate the environment, you can prefix commands with `uv run` (e.g. `uv run python SSR/combined_agent.py ...`).

On GPU‑enabled machines you may still want to install CUDA-specific builds of PyTorch; consult [PyTorch’s installation instructions](https://pytorch.org/get-started/locally/) and then rerun `uv sync --reinstall` pointing at the desired wheel index.

### GPU Support and Multi‑GPU Training

The agent is designed to run on NVIDIA GPUs when a CUDA‑enabled PyTorch installation is available.  The `combined_agent.py` script automatically moves the loaded language model onto the first available GPU and, if multiple GPUs are present, wraps the model in `torch.nn.DataParallel`.  This means you can scale training or evaluation from a single GPU up to 8 or more GPUs without modifying the code.

To take advantage of GPU acceleration:

1. Install a CUDA‑enabled PyTorch build.  For example, to install PyTorch 2.1 with CUDA 11.8 support on Linux:

   ```bash
   pip install --index-url https://download.pytorch.org/whl/cu118 torch torchvision
   pip install transformers networkx numpy
   ```

   Make sure the CUDA version in the package name matches your installed NVIDIA driver.  Consult [PyTorch’s installation guide](https://pytorch.org/get-started/locally/) for detailed instructions for your OS and CUDA version.

2. Verify that your GPUs are visible to PyTorch:

   ```bash
   python -c "import torch; print('CUDA available:', torch.cuda.is_available(), 'num GPUs:', torch.cuda.device_count())"
   ```

3. When running `combined_agent.py`, the script will automatically detect and use available GPUs.  If more than one GPU is present, the underlying model will be wrapped in `torch.nn.DataParallel` so that forward and backward passes are distributed across devices.  There is no need to set additional flags.  To restrict visible GPUs, set the `CUDA_VISIBLE_DEVICES` environment variable before launching the script.

4. For very large models or more efficient multi‑GPU utilisation, consider using [Accelerate](https://huggingface.co/docs/accelerate/index) or Hugging Face’s `device_map="auto"` argument when loading the model.  This minimal implementation opts for `DataParallel` for simplicity.

## Usage

### Index a Repository

Before training or evaluation on code‑localization tasks, you should index your Python project to build the heterogeneous graph.  For example, to index the current repository:

```bash
python combined_agent.py index --repo ./path/to/your/python/repo
```

This scans the repo for `.py` files, parses classes, functions, imports and call sites, and constructs an internal graph used by the search, traverse and retrieve tools.  The index lives in memory when running tasks; there is no on‑disk cache at the moment.

### Train the Agent

To train the agent on one or more tasks, use the `train` command.  You can choose among the supported tasks: `math`, `code` (unit test synthesis), `loc` (code localization).  For example, to train on math and unit test generation for 50 iterations:

```bash
python combined_agent.py train \
    --model_path your-pretrained-model-id \
    --tasks math,code \
    --steps 50
```

If you want to include code localization, supply the `--repo` argument pointing to the repository you indexed earlier:

```bash
python combined_agent.py train \
    --model_path your-pretrained-model-id \
    --repo ./path/to/repo \
    --tasks math,code,loc \
    --steps 50
```

During training, the script alternates between ES steps and GRPO steps (as controlled by the `hybrid_cycle` parameter in `TrainConfig`), and uses the simple AlphaEvolve‑style outer loop to explore decoding hyper‑parameters.

### Evaluate the Agent

After training, you can evaluate the agent on one or more benchmarks using the `eval` command.  For example, to compute scores on math and unit test tasks:

```bash
python combined_agent.py eval \
    --model_path out/checkpoints/latest \
    --bench math,code
```

To evaluate code localization, make sure you supply a repository path:

```bash
python combined_agent.py eval \
    --model_path out/checkpoints/latest \
    --bench loc \
    --repo ./path/to/repo
```

### PrimeIntellect DeepCoder

The `PrimeIntellectDeepCoderTask` integrates with Prime Intellect sandboxes out of the box.  To enable it:

1. Install the Prime CLI (`uv tool install prime`) and create an API token at <https://app.primeintellect.ai/dashboard/tokens>.
2. Export your credentials before launching training/evaluation:

   ```bash
   export PI_TOKEN="your-prime-token"
   # Optional – override if you are targeting a private deployment or custom endpoint
   export PI_API_URL="https://api.primeintellect.ai"
   # Optional – set a fully-qualified endpoint if Prime updates their API path
   # export PI_EVAL_ENDPOINT="https://api.primeintellect.ai/sandbox/run"
   ```

3. Include the task name `primeintellect_deepcoder` when invoking the CLI:

   ```bash
   python combined_agent.py train \
       --model_path deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B \
       --tasks math,primeintellect_deepcoder \
       --steps 10
   ```

   You can supply custom DeepCoder environment arguments by instantiating `PrimeIntellectDeepCoderTask` yourself and passing it into your training loop (see `combined_agent.py` for details).  By default the task forwards prompts/completions to the Prime API and parses the returned `deepcoder_reward_func`.

If you prefer to run evaluations locally (for example using a self-hosted sandbox), provide a `local_runner` callable when constructing `PrimeIntellectDeepCoderTask`.  The callable receives the dataset sample and the generated code, and should return either a reward float or `(reward, aux_metrics)` tuple.

## Contributing

This project is a minimal demonstration and is not intended for production use.  Feel free to fork and extend it by adding new tasks, improving the graph indexer (for example, with more robust import resolution or fuzzy matching), or experimenting with different optimisation algorithms.

## License

This repository is released under the MIT License.
