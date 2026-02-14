"""
Search tree for ETS (Efficient Tree Search).

Manages tree expansion, node selection strategies (beam search, softmax,
softmax+cost model/ILP, DVTS), and KV cache size tracking.
"""

import math
import threading
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from pulp import PULP_CBC_CMD, LpMaximize, LpProblem, LpVariable, lpSum
from scipy.cluster.hierarchy import fcluster, linkage

from src.search.tree_node import TreeNode

# Thread-safe lock for global statistics
lock = threading.Lock()

# Global statistics counters (shared across threads)
global_num_model_calls = 0
global_num_tokens_generated = 0
global_kv_size = 0


def reset_global_stats() -> None:
    """Reset all global statistics counters to zero."""
    global global_num_model_calls, global_num_tokens_generated, global_kv_size
    global_num_model_calls = 0
    global_num_tokens_generated = 0
    global_kv_size = 0


class Tree:
    """ETS search tree that manages node selection and expansion.

    The tree maintains depth-indexed node lists and dispatches to one of several
    selection strategies: beam_search, softmax, softmax_costmodel (ETS), or dvts.

    Args:
        root_state: Initial SGLang state containing the question prompt.
        paras: Hyperparameter dictionary from YAML config.
        reward_backend: SGLang RuntimeEndpoint for the PRM server.
        multimodel: SentenceTransformer model for diversity (or None).
        config: AutoConfig from the policy model for tokenizer initialization.
    """

    def __init__(self, root_state, paras: dict, reward_backend, multimodel, config):
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(config._name_or_path)
        num_root_tokens = len(tokenizer(root_state.text()))

        self.size_ = 1
        self.nodes: List[TreeNode] = []
        self.paras = paras
        self.reward_backend = reward_backend
        self.root_ = TreeNode(0, root_state, 1.0, num_step_tokens=num_root_tokens)
        self.remaining_width = paras["width"]
        self.init_width = paras["width"]
        self.history_list = []
        self.running_list = []
        self.depth_nodes: List[List[TreeNode]] = [[] for _ in range(100)]
        self.nodes.append(self.root_)
        self.depth_nodes[0].append(self.root_)

        # Beam search fixed-width parameter
        self.fixedwidth = paras.get("fixedwidth", -1)

        # DVTS subtree initialization
        if paras["select_method"] == "dvts":
            if self.fixedwidth > -1:
                num_subtrees = self.fixedwidth
                tree_width = self.remaining_width // num_subtrees
            else:
                num_subtrees = int(math.ceil(math.sqrt(self.remaining_width)))
                tree_width = self.remaining_width // num_subtrees
            self.remaining_width_dvts = [tree_width for _ in range(num_subtrees)]
        else:
            self.remaining_width_dvts = None

        # Cost model parameters
        self.lambdac = paras.get("lambdac", 0)
        self.lambdas = paras.get("lambdas", 0)

        # Sentence embedding model for diversity enforcement
        self.model = multimodel

        # Question length for text slicing
        self.question_length = len(self.root_.get_text())

    def reset_running_list(self) -> None:
        self.running_list = []

    def get_running_list(self) -> list:
        return self.running_list

    def get_history_list(self) -> list:
        return self.history_list

    def get_nodes(self) -> List[TreeNode]:
        return self.nodes

    def expand(self, node: TreeNode, wid: int) -> None:
        """Expand a node by forking its SGLang state and generating next steps.

        Creates `wid` forks of the node's state, generates the next solution step
        for each fork using the policy model, then scores with the PRM.

        Args:
            node: The TreeNode to expand.
            wid: Number of child branches to create.
        """
        from sglang import assistant, gen

        state = node.get_state()
        forks = state.fork(wid)
        for fork in forks:
            fork.set_score_backend(self.reward_backend)
            if self.paras["policy_model_type"] == "llemma":
                fork += gen(
                    "step",
                    self.paras["max_step_tokens"],
                    stop="\u043a\u0438",
                    temperature=self.paras["temperature"],
                )
                fork += gen(
                    "score", max_tokens=0, forward_only=True, logits_require_id=8094
                )
            elif self.paras["policy_model_type"] == "mistral":
                fork += gen(
                    "step",
                    self.paras["max_step_tokens"],
                    stop="\u043a\u0438",
                    temperature=self.paras["temperature"],
                )
                fork += gen(
                    "score",
                    max_tokens=0,
                    forward_only=True,
                    logits_require_id=[648, 387, 12902],
                )
            elif self.paras["policy_model_type"] == "llama":
                fork += assistant(
                    gen(
                        "step",
                        self.paras["max_step_tokens"],
                        stop="\n\n",
                        temperature=self.paras["temperature"],
                    )
                )
                fork += gen(
                    "score",
                    max_tokens=0,
                    forward_only=True,
                    logits_require_id=[10, 12, -3],
                )
            else:
                raise ValueError(
                    f"Unknown policy_model_type: {self.paras['policy_model_type']}"
                )

            self.running_list.append((fork, node))
            self.history_list.append(fork)

            with lock:
                global global_num_model_calls
                global_num_model_calls += 1

    def insert(self, state, parent: TreeNode) -> None:
        """Insert a newly expanded node into the tree.

        Extracts the PRM score from the state and creates a new TreeNode.

        Args:
            state: Completed SGLang generation state.
            parent: The parent TreeNode that was expanded.
        """
        num_step_tokens = state.get_meta_info("step")["completion_tokens"]
        with lock:
            global global_num_tokens_generated
            global_num_tokens_generated += num_step_tokens

        if state.scores() == [] or state.scores is None:
            return

        if isinstance(state.scores(), list):
            score = state.scores()[-1]
        else:
            assert isinstance(state.scores(), float)
            score = state.scores()

        new_node = TreeNode(self.size_, state, score, num_step_tokens, parent)
        self.size_ += 1
        depth = new_node.get_depth()
        self.depth_nodes[depth].append(new_node)
        self.nodes.append(new_node)

    def get_kv_size(self, nodes: List[TreeNode]) -> int:
        """Compute total KV cache size for a set of leaf nodes.

        Traces each leaf back to the root, deduplicating shared ancestor nodes,
        and sums up all token counts.

        Args:
            nodes: List of leaf TreeNodes.

        Returns:
            Total number of tokens stored in the KV cache.
        """
        leaf_node_lengths = []
        non_leaf_node_lengths: Dict[int, int] = {}
        for leaf_node in nodes:
            leaf_node_lengths.append(leaf_node.num_step_tokens)
            node = leaf_node.parent
            while node is not None:
                non_leaf_node_lengths[node.id] = node.num_step_tokens
                node = node.parent

        kv_size = sum(leaf_node_lengths)
        for v in non_leaf_node_lengths.values():
            kv_size += v
        return kv_size

    def select_beam_search(
        self,
        node_list: List[TreeNode],
        node_weights: List[float],
        width: int,
        depth: int,
    ) -> Tuple[List[TreeNode], List[int]]:
        """Beam search node selection: keep top-k nodes by score.

        Args:
            node_list: Candidate nodes at current depth.
            node_weights: PRM scores for each candidate.
            width: Remaining search width budget.
            depth: Current search depth.

        Returns:
            Tuple of (ordered nodes, expansion counts per node).
        """
        node_weight_pairs = sorted(
            zip(node_list, node_weights), key=lambda p: p[1], reverse=True
        )
        nodes = []
        select_num = []

        if self.fixedwidth > 0:
            keep = self.fixedwidth
        else:
            keep = int(math.ceil(math.sqrt(width)))

        if depth == 0:
            assert len(node_list) == 1
            num = width
        else:
            num = int(math.ceil(width / keep))

        for idx, (node, _weight) in enumerate(node_weight_pairs):
            nodes.append(node)
            if idx < keep:
                select_num.append(num)
            else:
                select_num.append(0)

        kv_size = self.get_kv_size(nodes)
        with lock:
            global global_kv_size
            global_kv_size += kv_size

        return nodes, select_num

    def select_dvts(
        self,
        node_list: List[TreeNode],
        node_weights: List[float],
        width: int,
        depth: int,
    ) -> Tuple[List[TreeNode], List[int]]:
        """DVTS (Diverse Verifier Tree Search) node selection.

        Splits the search into independent subtrees, each retaining
        the best node per parent branch.

        Args:
            node_list: Candidate nodes at current depth.
            node_weights: PRM scores for each candidate.
            width: Remaining search width budget.
            depth: Current search depth.

        Returns:
            Tuple of (ordered nodes, expansion counts per node).
        """
        import itertools

        node_weight_pairs = list(zip(node_list, node_weights))

        if self.fixedwidth > 0:
            num_subtrees = self.fixedwidth
        else:
            num_subtrees = int(math.ceil(math.sqrt(self.paras["width"])))

        share_list = {}
        share_list_weight = {}

        if depth == 1:
            if len(node_weights) < num_subtrees:
                cycled_nodes = itertools.cycle(node_list)
                cycled_weights = itertools.cycle(node_weights)
                node_list = list(itertools.islice(cycled_nodes, num_subtrees))
                node_weights = list(itertools.islice(cycled_weights, num_subtrees))
                node_weight_pairs = list(zip(node_list, node_weights))

            split_size = len(node_weights) // num_subtrees
            num_remaining = len(node_weights) - (split_size * num_subtrees)

            start_idx = 0
            for i in range(num_subtrees):
                end_idx = start_idx + split_size
                if num_remaining > 0:
                    end_idx += 1
                    num_remaining -= 1

                pair = node_weight_pairs[start_idx]
                share_list[i] = pair[0].id
                share_list_weight[i] = pair[1]
                for j in range(start_idx, end_idx):
                    pair = node_weight_pairs[j]
                    pair[0].set_dvts_id(i)
                    if pair[1] > share_list_weight[i]:
                        share_list[i] = pair[0].id
                        share_list_weight[i] = pair[1]
                start_idx = end_idx
        else:
            for node, weight in node_weight_pairs:
                if node.parent is not None:
                    node.set_dvts_id(node.parent.get_dvts_id())
                    if node.parent.id not in share_list:
                        share_list[node.parent.id] = node.id
                        share_list_weight[node.parent.id] = weight
                    else:
                        if weight > share_list_weight[node.parent.id]:
                            share_list[node.parent.id] = node.id
                            share_list_weight[node.parent.id] = weight
                else:
                    assert depth == 0

        nodes = []
        select_num = []

        if depth == 0:
            num = self.paras["width"]
            for node, _weight in node_weight_pairs:
                nodes.append(node)
                select_num.append(num)
        else:
            num_list = self.remaining_width_dvts
            keep_node_ids = list(share_list.values())
            for node, _weight in node_weight_pairs:
                nodes.append(node)
                num = num_list[node.get_dvts_id()]
                if node.id in keep_node_ids:
                    select_num.append(num)
                else:
                    select_num.append(0)

        kv_size = self.get_kv_size(nodes)
        with lock:
            global global_kv_size
            global_kv_size += kv_size

        return nodes, select_num

    def select_softmax_costmodel(
        self,
        node_list: List[TreeNode],
        node_weights: List[float],
        width: int,
        depth: int,
    ) -> Tuple[List[TreeNode], List[int]]:
        """ETS core selection: softmax weighting with ILP-based cost model.

        Formulates node selection as an Integer Linear Program that maximizes
        softmax-weighted outcome scores while penalizing KV cache cost and
        optionally enforcing trajectory diversity via sentence embedding clustering.

        Args:
            node_list: Candidate nodes at current depth.
            node_weights: PRM scores for each candidate.
            width: Remaining search width budget.
            depth: Current search depth.

        Returns:
            Tuple of (ordered nodes, expansion counts per node).
        """

        def compute_branch_leaf_mapping(
            leaf_list: List[TreeNode],
        ) -> Dict[int, List[int]]:
            branch_leaf_mapping: Dict[int, List[int]] = {}
            for leaf in leaf_list:
                current_node = leaf
                while current_node.parent is not None:
                    parent = current_node.parent
                    if parent.id not in branch_leaf_mapping:
                        branch_leaf_mapping[parent.id] = []
                    branch_leaf_mapping[parent.id].append(leaf.id)
                    current_node = parent
            for branch_id in branch_leaf_mapping:
                branch_leaf_mapping[branch_id] = list(
                    set(branch_leaf_mapping[branch_id])
                )
            return branch_leaf_mapping

        branch_leaf_mapping = compute_branch_leaf_mapping(node_list)

        N = len(node_list)
        M = len(branch_leaf_mapping)
        x = [LpVariable(f"x_{i}", cat="Binary") for i in range(N)]
        y = [LpVariable(f"y_{j}", cat="Binary") for j in range(M)]

        if self.lambdac == 0:
            lambdac = 1e-4
        else:
            lambdac = -self.lambdac

        leafnodemap = {node_list[i].id: i for i in range(N)}
        branchnodemap = {}
        for idx, j in enumerate(branch_leaf_mapping.keys()):
            branchnodemap[j] = idx

        problem = LpProblem("Tree_Selection_Problem", LpMaximize)
        Cost = [1 / (M + N) for _ in range(M + N)]

        # Compute softmax-weighted outcome scores
        node_weight_triplets = [
            (i, node, weight)
            for i, (node, weight) in enumerate(zip(node_list, node_weights))
        ]
        sorted_triplets = sorted(node_weight_triplets, key=lambda t: t[2], reverse=True)
        weights = torch.tensor([t[2] for t in sorted_triplets])
        T = self.paras["softmax_temperature"]
        exp_weights = torch.exp(weights / T)
        sum_exp_weights = exp_weights.sum()
        outcome_score = []
        width_tmp = width
        for weight in exp_weights:
            if sum_exp_weights > 0:
                num = int(math.ceil(width_tmp * weight / sum_exp_weights))
                outcome_score.append(num)
                width_tmp -= num
                sum_exp_weights -= weight
            else:
                outcome_score.append(0)

        score_in_original_order = [0] * len(node_weights)
        for i, (orig_idx, _node, _weight) in enumerate(sorted_triplets):
            score_in_original_order[orig_idx] = outcome_score[i]
        total_score = sum(score_in_original_order)
        O = [
            score_in_original_order[i] / total_score if total_score > 0 else 0
            for i in range(len(score_in_original_order))
        ]

        # Collect step-level text for diversity computation
        sentences = []
        for i in range(N):
            if node_list[i].parent is not None:
                prevlen = len(node_list[i].parent.get_text())
            else:
                prevlen = 0
            s = node_list[i].get_text()[prevlen:]
            sentences.append(s)

        unique_sequences = set(sentences)
        num_unique = len(unique_sequences)

        # Optionally add diversity enforcement via clustering
        lambdas = self.lambdas
        apply_sim = lambdas > 0 and N > 1 and num_unique > 1
        if apply_sim:
            embeddings = self.model.encode(sentences, batch_size=64)
            embeddings = np.array(embeddings)
            Z = linkage(embeddings, method="average", metric="cosine")
            clusters = fcluster(Z, 0.05, criterion="distance") - 1
            K = len(np.unique(clusters))

            coverage = [
                LpVariable(f"coverage_{i}", cat="Binary") for i in range(K)
            ]
            for k in range(K):
                cluster_indices = [i for i, c in enumerate(clusters) if c == k]
                problem += (
                    lpSum(x[i] for i in cluster_indices) >= coverage[k],
                    f"Coverage_Lower_{k}",
                )

            lambdas /= K

            problem += (
                lpSum(O[i] * x[i] for i in range(N))
                + lpSum(lambdac * Cost[j] * y[j] for j in range(M))
                + lpSum(lambdac * Cost[j + M] * x[j] for j in range(N))
                + lpSum(lambdas * coverage[k] for k in range(K)),
                "Objective",
            )
        else:
            problem += (
                lpSum(O[i] * x[i] for i in range(N))
                + lpSum(lambdac * Cost[j] * y[j] for j in range(M))
                + lpSum(lambdac * Cost[j + M] * x[j] for j in range(N)),
                "Objective",
            )

        # Link branch variables to leaf variables
        for j, leaf_nodes in branch_leaf_mapping.items():
            branch_node_idx = branchnodemap[j]
            leaf_nodes_mapped = [leafnodemap[i] for i in leaf_nodes]
            problem += (
                y[branch_node_idx] <= lpSum(x[i] for i in leaf_nodes_mapped),
                f"Branch_{j}_activation",
            )
            for i in leaf_nodes_mapped:
                problem += (
                    y[branch_node_idx] >= x[i],
                    f"Branch_{j}_leaf_{i}_link",
                )

        # Ensure at least one node is kept
        problem += lpSum(x[i] for i in range(N)) >= 1, "Keep_Node_Constraint"

        problem.solve(PULP_CBC_CMD(msg=0))

        # Re-apply softmax allocation to retained nodes
        node_weight_pairs = list(zip(node_list, node_weights))
        weights_list = []
        for idx, (node, weight) in enumerate(node_weight_pairs):
            keep_node = x[idx].value() == 1
            if keep_node:
                weights_list.append(weight / T)
            else:
                weights_list.append(float("-inf"))

        sorted_pairs = sorted(
            zip(node_list, weights_list), key=lambda p: p[1], reverse=True
        )
        nodes = [p[0] for p in sorted_pairs]
        sorted_weights = [p[1] for p in sorted_pairs]

        weights_tensor = torch.tensor(sorted_weights)
        exp_weights = torch.exp(weights_tensor)
        sum_exp_weights = exp_weights.sum()
        select_num = []
        for idx, weight in enumerate(exp_weights):
            if sum_exp_weights > 0:
                num = int(math.ceil(width * weight / sum_exp_weights))
                select_num.append(num)
                width -= num
                sum_exp_weights -= weight
            else:
                select_num.append(0)

        kv_size = self.get_kv_size(nodes)
        with lock:
            global global_kv_size
            global_kv_size += kv_size

        return nodes, select_num

    def select_softmax(
        self,
        node_list: List[TreeNode],
        node_weights: List[float],
        width: int,
        depth: int,
    ) -> Tuple[List[TreeNode], List[int]]:
        """Softmax-weighted node selection without cost model.

        Allocates expansion budget proportional to exponentiated PRM scores.

        Args:
            node_list: Candidate nodes at current depth.
            node_weights: PRM scores for each candidate.
            width: Remaining search width budget.
            depth: Current search depth.

        Returns:
            Tuple of (ordered nodes, expansion counts per node).
        """
        sorted_pairs = sorted(
            zip(node_list, node_weights), key=lambda p: p[1], reverse=True
        )
        nodes = [p[0] for p in sorted_pairs]
        weights = torch.tensor([p[1] for p in sorted_pairs])
        T = self.paras["softmax_temperature"]
        exp_weights = torch.exp(weights / T)
        sum_exp_weights = exp_weights.sum()
        select_num = []
        for idx, weight in enumerate(exp_weights):
            num = int(math.ceil(width * weight / sum_exp_weights))
            select_num.append(num)
            width -= num
            sum_exp_weights -= weight

        kv_size = self.get_kv_size(nodes)
        with lock:
            global global_kv_size
            global_kv_size += kv_size

        return nodes, select_num

    def select_and_expand(self, depth: int) -> bool:
        """Main loop body: select nodes at current depth and expand them.

        Filters out leaf nodes and nodes exceeding the token budget, then
        dispatches to the configured selection strategy. Selected nodes
        are expanded with their allocated width.

        Args:
            depth: Current search depth to process.

        Returns:
            True if search should continue, False if no width remains.
        """
        cand_node_list = []
        cand_node_weights = []
        for node in self.depth_nodes[depth]:
            if node.is_leaf() or node.get_cum_tokens() >= self.paras["max_tokens"]:
                self.remaining_width -= 1
                if (
                    self.remaining_width_dvts is not None
                    and node.get_dvts_id() is not None
                ):
                    dvts_id = node.get_dvts_id()
                    self.remaining_width_dvts[dvts_id] -= 1
            else:
                cand_node_list.append(node)
                cand_node_weights.append(node.get_score())

        if self.remaining_width <= 0 or not cand_node_list:
            return False

        method = self.paras["select_method"]
        if method == "beam_search":
            nodes, widths = self.select_beam_search(
                cand_node_list, cand_node_weights, self.remaining_width, depth
            )
        elif method == "softmax_costmodel":
            nodes, widths = self.select_softmax_costmodel(
                cand_node_list, cand_node_weights, self.remaining_width, depth
            )
        elif method == "dvts":
            nodes, widths = self.select_dvts(
                cand_node_list, cand_node_weights, self.remaining_width, depth
            )
        elif method == "softmax":
            nodes, widths = self.select_softmax(
                cand_node_list, cand_node_weights, self.remaining_width, depth
            )
        else:
            raise ValueError(f"Unknown select_method: {method}")

        for expand_node, w in zip(nodes, widths):
            if w >= 1:
                self.expand(expand_node, w)

        return True
