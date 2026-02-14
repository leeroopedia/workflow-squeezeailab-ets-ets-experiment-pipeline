"""
Tree node representation for the ETS search tree.

Each TreeNode wraps an SGLang generation state along with its PRM score,
depth in the search tree, cumulative token count, and leaf detection.
"""

from typing import Optional


class TreeNode:
    """A single node in the ETS search tree.

    Attributes:
        id: Unique integer identifier for this node.
        state: The SGLang generation state object.
        text_: Cached text output from the state.
        score_: PRM score for this node's generation step.
        parent: Reference to the parent TreeNode (None for root).
        leaf_: Whether this node contains a final answer.
        depth: Depth in the search tree (root = 0).
        cum_tokens: Cumulative tokens from root to this node.
        num_step_tokens: Tokens generated in this specific step.
        dvts_id: Subtree identifier for DVTS selection method.
    """

    # Patterns that indicate a final answer has been produced
    ANSWER_PATTERNS = [
        "The answer is",
        "The final answer is:",
        "Therefore, the final answer is",
    ]

    def __init__(
        self,
        id: int,
        state,
        score: float,
        num_step_tokens: int = 0,
        parent: Optional["TreeNode"] = None,
    ):
        self.id = id
        self.state = state
        self.text_ = state.text()
        self.score_ = score
        self.parent = parent
        self.leaf_ = False
        self.cum_tokens = 0
        self.num_step_tokens = num_step_tokens

        # Detect leaf nodes by checking for answer patterns in the generated text
        if parent is not None:
            parent_text = parent.get_text()
            new_text = self.text_
            if (
                "The answer is" in new_text
                or "The final answer is:" in new_text
                or "Therefore, the final answer is" in new_text[len(parent_text):]
            ):
                self.leaf_ = True

        if parent is not None:
            self.depth = parent.get_depth() + 1
            self.cum_tokens = parent.get_cum_tokens() + num_step_tokens
        else:
            self.depth = 0
            self.cum_tokens = num_step_tokens

        self.dvts_id = None

    def get_id(self) -> int:
        return self.id

    def get_parent(self) -> Optional["TreeNode"]:
        return self.parent

    def get_text(self) -> str:
        return self.text_

    def get_state(self):
        return self.state

    def get_depth(self) -> int:
        return self.depth

    def get_score(self) -> float:
        return self.score_

    def is_leaf(self) -> bool:
        return self.leaf_

    def get_cum_tokens(self) -> int:
        return self.cum_tokens

    def set_dvts_id(self, dvts_id: int) -> None:
        self.dvts_id = dvts_id

    def get_dvts_id(self) -> Optional[int]:
        return self.dvts_id
