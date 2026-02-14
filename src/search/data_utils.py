"""
Data loading utilities for the ETS search engine.

Provides functions to read JSONL benchmark datasets and prepare
question prompts for the tree search.
"""

import json
from typing import List, Tuple


def read_jsonl(path: str) -> List[dict]:
    """Read a JSONL file into a list of dictionaries.

    Args:
        path: Path to the JSONL file.

    Returns:
        List of parsed JSON objects.
    """
    with open(path) as fh:
        return [json.loads(line) for line in fh.readlines() if line]


def get_prompts(
    input_path: str, num_samples: int = None
) -> Tuple[List[str], List[dict]]:
    """Load benchmark problems and extract prompts.

    Args:
        input_path: Path to the JSONL dataset file.
        num_samples: Optional limit on number of problems to load.

    Returns:
        Tuple of (list of problem text strings, list of full test case dicts).
    """
    test_cases = read_jsonl(input_path)
    if num_samples is not None:
        test_cases = test_cases[:num_samples]
    prompts = [test["problem"] for test in test_cases]
    return prompts, test_cases
