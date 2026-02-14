"""
Evaluation methods for ETS tree search results.

Provides best-of-n selection and weighted majority voting to compute
accuracy on math benchmark datasets.
"""

import json
import logging
from typing import Callable, Optional

from src.evaluation.grading.grader import grade_answer

logger = logging.getLogger(__name__)


def evaluate(path: str, aggfunc: Callable, extract_function: Callable) -> float:
    """Best-of-n evaluation: select the highest-scoring candidate per question.

    For each question, picks the candidate with the highest aggregated step
    score, extracts its answer, and grades against ground truth.

    Args:
        path: Path to the answers.json file from tree search.
        aggfunc: Aggregation function for combining step scores.
        extract_function: Function to extract the answer from model text.

    Returns:
        Accuracy as a float (num_correct / total).
    """
    data = json.load(open(path, "r"))
    num_correct = 0
    total = len(data)

    for qapair in data:
        max_score = -999.999
        answer = None
        for cand in qapair["model_answer"]:
            score = aggfunc(cand["step_scores"])
            if score > max_score:
                answer = cand["text"]
                max_score = score
        answer = extract_function(answer)
        ground_truth = qapair["ground_truth_answer"]
        if grade_answer(answer, ground_truth):
            num_correct += 1

    logger.info("Correct: %d / %d", num_correct, total)
    return num_correct / total if total > 0 else 0.0


def majority_vote(
    path: str,
    weighted: bool,
    weight_func: Optional[Callable],
    extract_function: Callable,
) -> float:
    """Weighted majority voting evaluation.

    Groups candidates into equivalence classes (using grade_answer for
    equality testing), sums their weights, and selects the answer class
    with the highest total weight.

    Args:
        path: Path to the answers.json file from tree search.
        weighted: Whether to weight votes by step scores.
        weight_func: Aggregation function for computing vote weights
            (required if weighted=True).
        extract_function: Function to extract the answer from model text.

    Returns:
        Accuracy as a float (num_correct / total).
    """
    data = json.load(open(path, "r"))
    num_correct = 0
    total = len(data)

    for qapair in data:
        max_vote = 0
        max_rep = None
        equiv_classes = []
        equiv_weights = []

        for cand in qapair["model_answer"]:
            answer = extract_function(cand["text"])
            weight = 1
            if weighted and weight_func is not None:
                weight = weight_func(cand["step_scores"])

            flag = False
            for i, rep in enumerate(equiv_classes):
                if grade_answer(answer, rep):
                    flag = True
                    equiv_weights[i] += weight
                    if equiv_weights[i] > max_vote:
                        max_vote = equiv_weights[i]
                        max_rep = answer
            if flag:
                continue

            equiv_classes.append(answer)
            equiv_weights.append(weight)
            if weight > max_vote:
                max_vote = weight
                max_rep = answer

        if grade_answer(str(max_rep), qapair["ground_truth_answer"]):
            num_correct += 1

    logger.info("Correct: %d / %d (%.4f)", num_correct, total, num_correct / total if total > 0 else 0.0)
    return num_correct / total if total > 0 else 0.0
