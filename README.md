# ETS Experiment Pipeline

> End-to-end pipeline for running Efficient Tree Search (ETS) experiments on math benchmarks, using a policy model, process reward model, and ILP-based node selection.

## Overview

### What is this?

ETS (Efficient Tree Search) is a method for scaling language model performance at inference time by searching over candidate solution steps. Instead of generating a single answer, ETS builds a tree of partial solutions, scores each step with a process reward model (PRM), and uses an Integer Linear Program (ILP) to decide which branches to keep exploring. The result is a set of diverse, high-quality candidate answers for each math problem.

### Why use this?

Standard tree search methods for LLMs face a fundamental tradeoff: exploring diverse trajectories improves accuracy but requires storing separate KV caches for each branch, leading to high memory consumption. ETS resolves this by formulating node selection as an optimization problem that explicitly encourages KV cache sharing (reducing memory) while maintaining semantic diversity across trajectories (preserving accuracy).

### When to use this?

Use this pipeline when you have a math benchmark dataset (e.g., MATH500, GSM8K) and want to generate high-quality candidate solutions with tree search. This is appropriate when:

- You need better accuracy than single-pass generation
- You have at least two GPUs (one for the policy model, one for the PRM)
- You want to experiment with different search widths and selection strategies

**Example use cases:**
- Benchmarking inference-time scaling on MATH500 or GSM8K
- Comparing ETS against beam search, DVTS, or vanilla softmax selection
- Generating diverse candidate solutions for downstream reranking or voting

---

## Quick Start

### Prerequisites

- Python 3.10+
- 2+ NVIDIA GPUs (one for the policy model, one for the reward model)
- CUDA toolkit compatible with your PyTorch version

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-squeezeailab-ets-ets-experiment-pipeline.git
cd workflow-squeezeailab-ets-ets-experiment-pipeline
pip install -r requirements.txt
```

You also need the modified SGLang fork that supports PRM-guided tree search:

```bash
git clone https://github.com/chooper1/sglang-ets.git
cd sglang-ets/python
pip install .
pip install outlines==0.0.44
cd ../..
```

### Basic Usage

**1. Launch model servers** (in separate terminals or tmux panes):

```bash
bash scripts/launch_servers.sh <path_to_policy_model> <path_to_reward_model>
```

**2. Run tree search:**

```bash
python scripts/run_search.py \
    --config config/default.yaml \
    --input_path data/math500_test.jsonl \
    --output_path exp_results/answers.json
```

**3. Evaluate results:**

```bash
python scripts/evaluate.py \
    --path exp_results/answers.json \
    --agg_func majority_vote \
    --model_type llemma \
    --weighted \
    --weight_agg last
```

---

## Project Structure

```
workflow-squeezeailab-ets-ets-experiment-pipeline/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   ├── default.yaml                    # Default hyperparameters
│   └── experiments/                    # Width-specific experiment configs
│       ├── ets_16_math500.yaml
│       ├── ets_64_math500.yaml
│       └── ets_256_math500.yaml
├── src/
│   ├── __init__.py
│   ├── search/                         # Tree search engine
│   │   ├── __init__.py
│   │   ├── tree_node.py                # TreeNode class
│   │   ├── tree.py                     # Tree class with selection strategies
│   │   ├── engine.py                   # SGLang reward_guided_search function
│   │   └── data_utils.py              # JSONL loading utilities
│   └── evaluation/                     # Result evaluation
│       ├── __init__.py
│       ├── aggregation.py              # Score aggregation (min/mean/prod/last)
│       ├── answer_extractors.py        # Model-specific answer extraction
│       ├── evaluator.py                # Best-of-n and majority voting
│       ├── data_processing/
│       │   ├── __init__.py
│       │   └── answer_extraction.py    # General answer extraction utilities
│       └── grading/
│           ├── __init__.py
│           ├── grader.py               # Answer grading with normalization
│           └── math_normalize.py       # MATH benchmark normalization
└── scripts/
    ├── run_search.py                   # Main tree search entry point
    ├── evaluate.py                     # Evaluation entry point
    ├── launch_servers.sh               # Launch policy + reward servers
    ├── run_sweep.sh                    # Sweep across widths 16/64/256
    └── run_evaluation.sh               # Evaluate all sweep results
```

**Why this structure?** The repository separates the tree search engine (`src/search/`) from result evaluation (`src/evaluation/`), reflecting the pipeline's two-phase design. Config files are isolated from code, and entry points in `scripts/` provide clear interfaces for each pipeline stage. This structure mirrors ML experiment workflows where search/generation and evaluation are independently reusable.

---

## Configuration

All hyperparameters are controlled via YAML config files in `config/`.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `width` | Number of candidate trajectories to explore | `16` |
| `select_method` | Node selection strategy (`softmax_costmodel`, `beam_search`, `dvts`, `softmax`) | `softmax_costmodel` |
| `temperature` | Sampling temperature for text generation | `1.0` |
| `softmax_temperature` | Temperature for score-based allocation in selection | `0.2` |
| `max_step_tokens` | Maximum tokens per solution step | `256` |
| `max_tokens` | Maximum total tokens per trajectory | `1024` |
| `lambdac` | Cost penalty weight (encourages KV cache sharing) | `1.0` |
| `lambdas` | Diversity penalty weight (sentence embedding clustering) | `1.5` |
| `num_threads` | Number of SGLang parallel threads | `8` |
| `policy_model_type` | Policy model format (`llemma`, `mistral`, `llama`) | `llemma` |
| `store_path` | Directory for per-question intermediate result files | `./exp_results/default/` |

### Pre-built Experiment Configs

| Config | Width | lambdas | Use case |
|--------|-------|---------|----------|
| `config/experiments/ets_16_math500.yaml` | 16 | 1.5 | Fast experiments, low GPU memory |
| `config/experiments/ets_64_math500.yaml` | 64 | 1.4 | Balanced speed/accuracy |
| `config/experiments/ets_256_math500.yaml` | 256 | 1.45 | Maximum accuracy |

---

## Detailed Usage

### Step-by-Step Guide

#### 1. Install dependencies

Install the ETS-modified SGLang fork (required for PRM-guided tree search):

```bash
git clone https://github.com/chooper1/sglang-ets.git
cd sglang-ets/python && pip install . && pip install outlines==0.0.44
cd ../..
pip install -r requirements.txt
```

#### 2. Launch model servers

Start the policy (generator) and reward (PRM) model servers on separate GPUs:

```bash
# Option A: Use the convenience script
bash scripts/launch_servers.sh /path/to/policy-model /path/to/reward-model

# Option B: Launch manually in separate terminals
CUDA_VISIBLE_DEVICES=0 python3 -m sglang.launch_server \
    --model-path /path/to/policy-model --port 30000 --tp-size 1 --trust-remote-code

CUDA_VISIBLE_DEVICES=1 python3 -m sglang.launch_server \
    --model-path /path/to/reward-model --port 30020 --tp-size 1 \
    --trust-remote-code --mem-fraction-static 0.85
```

Wait for both servers to report ready. Verify with:
```bash
curl http://localhost:30000/get_model_info
curl http://localhost:30020/get_model_info
```

#### 3. Run tree search

```bash
python scripts/run_search.py \
    --config config/experiments/ets_64_math500.yaml \
    --input_path data/math500_test.jsonl \
    --output_path exp_results/ets_64_math500/answers.json \
    --policy_host http://localhost:30000 \
    --reward_host http://localhost:30020 \
    --embed_device 1
```

#### 4. Evaluate results

```bash
# Best-of-n with last-step score
python scripts/evaluate.py \
    --path exp_results/ets_64_math500/answers.json \
    --agg_func last --model_type llemma

# Weighted majority voting
python scripts/evaluate.py \
    --path exp_results/ets_64_math500/answers.json \
    --agg_func majority_vote --model_type llemma \
    --weighted --weight_agg last \
    --output_path exp_results/ets_64_math500/results.txt
```

### Running a Full Sweep

To run ETS across widths 16, 64, and 256:

```bash
bash scripts/run_sweep.sh         # Run tree search for all widths
bash scripts/run_evaluation.sh    # Evaluate all results
```

### Advanced Options

| Flag | Description |
|------|-------------|
| `--num_samples N` | Process only the first N problems (useful for debugging) |
| `--embed_device GPU` | Place the sentence embedding model on a specific GPU |
| `--policy_host URL` | Custom policy server URL |
| `--reward_host URL` | Custom reward server URL |

Environment variables for shell scripts:

| Variable | Description | Default |
|----------|-------------|---------|
| `POLICY_PORT` | Policy server port | `30000` |
| `REWARD_PORT` | Reward server port | `30020` |
| `POLICY_GPU` | GPU index for policy server | `0` |
| `REWARD_GPU` | GPU index for reward server | `1` |
| `TP_SIZE` | Tensor parallelism size | `1` |

---

## References

- **Paper:** [ETS: Efficient Tree Search for Inference-Time Scaling](https://arxiv.org/abs/2502.13575)
- **Original repository:** [SqueezeAILab/ETS](https://github.com/SqueezeAILab/ETS)
- **SGLang fork with PRM support:** [chooper1/sglang-ets](https://github.com/chooper1/sglang-ets)
- **Based on:** [REBASE](https://arxiv.org/abs/2408.00724)
- **Benchmarks:** [MATH](https://github.com/hendrycks/math), [GSM8K](https://github.com/openai/grade-school-math)

### Citation

```bibtex
@article{hooper2025ets,
  title={ETS: Efficient Tree Search for Inference-Time Scaling},
  author={Hooper, Coleman and Kim, Sehoon and Moon, Suhong and Dilmen, Kerem and Maheswaran, Monishwaran and Lee, Nicholas and Mahoney, Michael W and Shao, Sophia and Keutzer, Kurt and Gholami, Amir},
  journal={arXiv preprint arXiv:2502.13575},
  year={2025}
}
```

---

## License

This project is based on [SqueezeAILab/ETS](https://github.com/SqueezeAILab/ETS). Please refer to the original repository for license terms.
