"""
Model-specific answer extraction functions.

Different policy models produce answers in different formats. This module
provides extractors tailored to each model type (llemma/shepherd, GSM, MetaMath).
"""

import re
from typing import Callable, Dict

INVALID_ANS = "[invalid]"

ANS_RE = re.compile(r"The answer is: (\-?[0-9\.\,]+)")
SHEPHERD_RE = re.compile(r"The answer is:(.+) \u043a\u0438")
METAMATH_RE = re.compile(r"The answer is:(.+)\n\n")
GT_RE = re.compile(r"#### (\-?[0-9\.\,]+)")


def extract_gsm_answer(completion: str) -> str:
    """Extract answer from GSM8K-format completion.

    Looks for 'The answer is: <number>' pattern.
    """
    match = ANS_RE.search(completion)
    if match:
        match_str = match.group(1).strip()
        match_str = match_str.replace(",", "")
        return match_str
    return INVALID_ANS


def extract_shepherd_answer(completion: str) -> str:
    """Extract answer from Shepherd/llemma-format completion.

    Looks for 'The answer is:<answer> \u043a\u0438' pattern where \u043a\u0438 is the step delimiter.
    """
    if completion is None:
        return INVALID_ANS
    match = SHEPHERD_RE.search(completion)
    if match:
        match_str = match.group(1).strip()
        match_str = match_str.replace(",", "")
        return match_str
    return INVALID_ANS


def extract_metamath_answer(completion: str) -> str:
    """Extract answer from MetaMath-format completion.

    Looks for 'The answer is:<answer>\\n\\n' pattern.
    """
    match = METAMATH_RE.search(completion)
    if match:
        match_str = match.group(1).strip()
        match_str = match_str.replace(",", "")
        return match_str
    return INVALID_ANS


def extract_ground_truth(completion: str) -> str:
    """Extract ground truth answer from GSM8K '#### <answer>' format."""
    match = GT_RE.search(completion)
    if match:
        match_str = match.group(1).strip()
        match_str = match_str.replace(",", "")
        return match_str
    return INVALID_ANS


EXTRACT_FUNCTIONS: Dict[str, Callable] = {
    "llemma": extract_shepherd_answer,
    "mistral_7b": extract_shepherd_answer,
    "mistral": extract_shepherd_answer,
    "gsm": extract_gsm_answer,
    "metamath": extract_metamath_answer,
}


def get_extract_function(model_type: str) -> Callable:
    """Look up an answer extraction function by model type.

    Args:
        model_type: One of "llemma", "mistral_7b", "mistral", "gsm", "metamath".

    Returns:
        The corresponding extraction function.

    Raises:
        ValueError: If the model type is not recognized.
    """
    if model_type not in EXTRACT_FUNCTIONS:
        raise ValueError(
            f"Unknown model_type: {model_type}. "
            f"Choose from: {list(EXTRACT_FUNCTIONS.keys())}"
        )
    return EXTRACT_FUNCTIONS[model_type]
