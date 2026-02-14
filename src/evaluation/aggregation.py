"""
Score aggregation functions for combining per-step PRM scores.

Each function takes a list of per-step scores and returns a single
aggregated score used to rank candidate trajectories or weight votes.
"""

from typing import Callable, Dict, List, Optional


def agg_min(step_scores: List[float]) -> float:
    """Return the minimum step score (most conservative).

    Penalizes any trajectory that has a weak step.
    """
    if not step_scores:
        return 0
    minn = 1.0
    for s in step_scores:
        if s is not None and s < minn:
            minn = s
    return minn


def agg_mean(step_scores: List[float]) -> float:
    """Return the arithmetic mean of step scores."""
    if not step_scores:
        return 0
    return sum(step_scores) / len(step_scores)


def agg_prod(step_scores: List[float]) -> float:
    """Return the product of all step scores (multiplicative aggregation)."""
    if not step_scores:
        return 0
    prod = 1.0
    for score in step_scores:
        prod *= score
    return prod


def agg_last(step_scores: List[float]) -> float:
    """Return the last step score."""
    if not step_scores:
        return 0
    if step_scores[-1] is None:
        return 0
    return step_scores[-1]


AGG_FUNCTIONS: Dict[str, Callable] = {
    "min": agg_min,
    "mean": agg_mean,
    "prod": agg_prod,
    "last": agg_last,
}


def get_agg_function(name: str) -> Callable:
    """Look up an aggregation function by name.

    Args:
        name: One of "min", "mean", "prod", "last".

    Returns:
        The corresponding aggregation function.

    Raises:
        ValueError: If the name is not recognized.
    """
    if name not in AGG_FUNCTIONS:
        raise ValueError(
            f"Unknown aggregation function: {name}. "
            f"Choose from: {list(AGG_FUNCTIONS.keys())}"
        )
    return AGG_FUNCTIONS[name]
