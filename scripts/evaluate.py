#!/usr/bin/env python3
"""
Evaluate ETS tree search results.

Computes accuracy using best-of-n selection or weighted majority voting
on the answers.json output from the tree search pipeline.

Usage:
    python scripts/evaluate.py --path exp_results/answers.json \\
        --agg_func last --model_type llemma

    python scripts/evaluate.py --path exp_results/answers.json \\
        --agg_func majority_vote --weighted --weight_agg last \\
        --model_type llemma

    python scripts/evaluate.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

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
        "--path",
        type=str,
        required=True,
        help="Path to answers.json from tree search",
    )
    parser.add_argument(
        "--agg_func",
        type=str,
        choices=["min", "prod", "mean", "last", "majority_vote"],
        required=True,
        help="Score aggregation strategy",
    )
    parser.add_argument(
        "--model_type",
        type=str,
        choices=["llemma", "mistral", "mistral_7b"],
        required=True,
        help="Policy model type (determines answer extraction format)",
    )
    parser.add_argument(
        "--weighted",
        action="store_true",
        default=False,
        help="Use weighted voting for majority_vote (default: unweighted)",
    )
    parser.add_argument(
        "--weight_agg",
        type=str,
        choices=["min", "prod", "mean", "last"],
        default=None,
        help="Aggregation function for vote weights (required with --weighted)",
    )
    parser.add_argument(
        "--output_path",
        type=str,
        default=None,
        help="Optional path to write accuracy results",
    )
    args = parser.parse_args()

    from src.evaluation.aggregation import get_agg_function
    from src.evaluation.answer_extractors import get_extract_function
    from src.evaluation.evaluator import evaluate, majority_vote

    extract_func = get_extract_function(args.model_type)

    if args.agg_func == "majority_vote":
        weight_func = None
        if args.weighted:
            if args.weight_agg is None:
                parser.error("--weight_agg is required when using --weighted")
            weight_func = get_agg_function(args.weight_agg)
        accuracy = majority_vote(args.path, args.weighted, weight_func, extract_func)
    else:
        aggfunc = get_agg_function(args.agg_func)
        accuracy = evaluate(args.path, aggfunc, extract_func)

    logger.info("Accuracy: %.4f", accuracy)

    if args.output_path:
        with open(args.output_path, "a") as file:
            file.write(
                f"\nagg_function {args.agg_func} weighted: {args.weighted}"
                f"\n accuracy: {accuracy}\n"
            )
        logger.info("Results appended to %s", args.output_path)


if __name__ == "__main__":
    main()
