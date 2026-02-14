#!/usr/bin/env python3
"""
Run ETS tree search on a math benchmark dataset.

This is the main entry point for the ETS experiment pipeline. It loads the
dataset and hyperparameters, connects to the policy and reward model servers,
and runs batched tree search across all problems.

Usage:
    python scripts/run_search.py --config config/default.yaml \\
        --input_path data/math500_test.jsonl \\
        --output_path exp_results/answers.json

    python scripts/run_search.py --help
"""

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

import requests
import yaml

# Ensure the project root is on the Python path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to YAML hyperparameter config file",
    )
    parser.add_argument(
        "--input_path",
        type=str,
        required=True,
        help="Path to JSONL benchmark dataset (each line has 'problem' and 'answer')",
    )
    parser.add_argument(
        "--output_path",
        type=str,
        required=True,
        help="Path for the output answers.json file",
    )
    parser.add_argument(
        "--policy_host",
        type=str,
        default="http://localhost:30000",
        help="URL of the SGLang policy model server (default: http://localhost:30000)",
    )
    parser.add_argument(
        "--reward_host",
        type=str,
        default="http://localhost:30020",
        help="URL of the SGLang reward model server (default: http://localhost:30020)",
    )
    parser.add_argument(
        "--num_samples",
        type=int,
        default=None,
        help="Limit number of problems to process (default: all)",
    )
    parser.add_argument(
        "--embed_device",
        type=int,
        default=None,
        help="CUDA device index for the sentence embedding model (default: CPU)",
    )
    args = parser.parse_args()

    # Import SGLang and search components
    from sglang import RuntimeEndpoint
    from sentence_transformers import SentenceTransformer
    from transformers import AutoConfig

    from src.search.data_utils import get_prompts
    from src.search.engine import reward_guided_search
    from src.search.tree import reset_global_stats, global_kv_size, global_num_model_calls, global_num_tokens_generated

    logger.info("Starting ETS tree search pipeline")

    # Load hyperparameters
    with open(args.config, "r", encoding="utf-8") as file:
        paras = yaml.safe_load(file)
    logger.info("Loaded config from %s (width=%d, method=%s)",
                args.config, paras["width"], paras["select_method"])

    # Load dataset
    prompts, test_examples = get_prompts(args.input_path, args.num_samples)
    logger.info("Loaded %d problems from %s", len(prompts), args.input_path)

    # Ensure output directory exists
    os.makedirs(os.path.dirname(args.output_path), exist_ok=True)
    os.makedirs(paras.get("store_path", "."), exist_ok=True)

    # Set up embedding device
    if args.embed_device is not None:
        device = f"cuda:{args.embed_device}"
    else:
        device = "cpu"

    # Initialize sentence transformer for diversity enforcement
    if paras.get("lambdas", 0) > 0:
        logger.info("Loading SentenceTransformer for diversity enforcement (device=%s)", device)
        multimodel = SentenceTransformer(
            "math-similarity/Bert-MLM_arXiv-MP-class_zbMath", device=device
        )
    else:
        multimodel = None

    # Load policy model config
    url = args.policy_host + "/get_model_info"
    logger.info("Fetching model info from %s", url)
    response = requests.get(url)
    response_json = response.json()
    model_config = AutoConfig.from_pretrained(response_json["model_path"])

    # Build batch input
    t1 = time.time()
    input_list_dict = []
    for i, prompt in enumerate(prompts):
        input_list_dict.append({
            "id": i,
            "question": prompt,
            "ground_truth_answer": test_examples[i],
            "paras": paras,
            "reward_host": RuntimeEndpoint(args.reward_host),
            "multimodel": multimodel,
            "model_config": model_config,
        })

    # Run batched tree search
    logger.info("Running tree search with %d threads...", paras["num_threads"])
    states = reward_guided_search.run_batch(
        input_list_dict,
        backend=RuntimeEndpoint(args.policy_host),
        num_threads=paras["num_threads"],
        progress_bar=True,
    )

    # Collect results
    results = []
    total_gen_tokens = 0
    for s in states:
        answer = s.ret_value
        total_gen_tokens += answer["total_tokens"]
        results.append(answer)

    json.dump(results, open(args.output_path, "w"), indent=4)
    logger.info("Wrote %d results to %s", len(results), args.output_path)

    # Write statistics
    t2 = time.time()
    output_dir = os.path.dirname(args.output_path)
    log_file_path = os.path.join(output_dir, "stats.log")

    from src.search import tree as tree_module
    with open(log_file_path, "w") as log_file:
        stats = [
            f"Total KV cache size: {tree_module.global_kv_size}",
            f"Number of Model Calls: {tree_module.global_num_model_calls}",
            f"Number of Tokens Generated: {tree_module.global_num_tokens_generated}",
            f"Time: {t2 - t1:.2f}s",
        ]
        for line in stats:
            logger.info(line)
            log_file.write(line + "\n")

    logger.info("ETS tree search completed successfully!")


if __name__ == "__main__":
    main()
