"""
ETS search engine: the main reward-guided tree search function.

This module provides the `reward_guided_search` SGLang function that
orchestrates the tree search for a single math problem, plus the
batch runner entry point used from the main script.
"""

import json
import os
import threading

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

from sglang import RuntimeEndpoint, function, system, user

from src.search.tree import Tree


@function
def reward_guided_search(
    s, id, question, ground_truth_answer, paras, reward_host, multimodel, model_config
):
    """Run ETS tree search for a single math problem.

    This SGLang function initializes a search tree from the question prompt,
    then iteratively selects and expands nodes until the search width budget
    is exhausted or maximum depth is reached.

    Args:
        s: SGLang state object (injected by decorator).
        id: Integer index of the question in the dataset.
        question: The math problem text.
        ground_truth_answer: Dict with an "answer" key containing the reference answer.
        paras: Hyperparameter dictionary from YAML config.
        reward_host: SGLang RuntimeEndpoint for the PRM server.
        multimodel: SentenceTransformer model for diversity (or None).
        model_config: AutoConfig for the policy model.

    Returns:
        Dict with keys: id, question, model_answer (list of trajectory dicts),
        ground_truth_answer, total_tokens.
    """
    # Handle instruction-tuned llama model prompt format
    if paras["policy_model_type"] == "llama":
        system_prompt = (
            "Cutting Knowledge Date: December 2023\n"
            "Today Date: 05 Jan 2025\n\n"
            "Solve the following math problem efficiently and clearly:\n\n"
            "- For simple problems (2 steps or fewer):\n"
            "Provide a concise solution with minimal explanation.\n\n"
            "- For complex problems (3 steps or more):\n"
            "Use this step-by-step format:\n\n"
            "## Step 1: [Concise description]\n"
            "[Brief explanation and calculations]\n\n"
            "## Step 2: [Concise description]\n"
            "[Brief explanation and calculations]\n\n"
            "...\n\n"
            "Regardless of the approach, always conclude with:\n\n"
            "Therefore, the final answer is: $\\boxed{answer}$. I hope it is correct.\n\n"
            "Where [answer] is just the final number or expression that solves the problem."
        )
        s += system(system_prompt)
        s += user(question)
    else:
        s += question + "\n"

    tree = Tree(s, paras, reward_host, multimodel, model_config)
    depth = 0
    max_depth = 25

    while True:
        tree.reset_running_list()
        continue_search = tree.select_and_expand(depth)
        if not continue_search:
            break
        running_list = tree.get_running_list()
        for state, parent in running_list:
            tree.insert(state, parent)
        depth += 1
        if depth >= max_depth:
            break

    # Collect results from all leaf nodes
    history_list = tree.get_history_list()
    total_tokens = sum(
        state.get_meta_info("step")["completion_tokens"] for state in history_list
    )

    all_nodes = tree.get_nodes()
    answers = []
    answer_store_path = paras["store_path"] + f"answer_q{id}.json"

    for node in all_nodes:
        if node.is_leaf():
            step_scores = []
            last_node = node
            while last_node.get_depth() > 0:
                step_scores.append(last_node.get_score())
                last_node = last_node.get_parent()
            step_scores.reverse()
            answers.append({"text": node.get_text(), "step_scores": step_scores})

    answer_for_the_question = {
        "id": id,
        "question": question,
        "model_answer": answers,
        "ground_truth_answer": ground_truth_answer["answer"],
        "total_tokens": total_tokens,
    }
    json.dump(answer_for_the_question, open(answer_store_path, "w"), indent=4)
    return answer_for_the_question
