"""Path-dependent TreeSHAP explainer for Decision Trees and Random Forests."""
from typing import List, Optional
from .base import BaseExplainer, AttributionResult
from ..models.trees import DecisionTreeClassifier, RandomForestClassifier, TreeNode


class TreeSHAPExplainer(BaseExplainer):
    """
    Fast path-dependent Shapley value estimator for DecisionTreeClassifier
    and RandomForestClassifier using recursive conditional tree expectations.
    """

    def __init__(self, model, background_data: List[List[float]],
                 feature_names: Optional[List[str]] = None, random_seed: int = 42):
        super().__init__(model, background_data, feature_names, random_seed)

    def _expected_tree_value(self, node: TreeNode, x: List[float],
                             subset_features: set) -> float:
        if node.is_leaf:
            return node.prob_class1
        if node.feature_idx in subset_features:
            if x[node.feature_idx] <= node.threshold:
                return self._expected_tree_value(node.left, x, subset_features) if node.left else node.prob_class1
            return self._expected_tree_value(node.right, x, subset_features) if node.right else node.prob_class1
        # Marginalize proportionally across child subtrees
        n_l = node.left.n_node_samples if node.left else 0
        n_r = node.right.n_node_samples if node.right else 0
        tot = n_l + n_r
        if tot == 0:
            val_l = self._expected_tree_value(node.left, x, subset_features) if node.left else node.prob_class1
            val_r = self._expected_tree_value(node.right, x, subset_features) if node.right else node.prob_class1
            return 0.5 * (val_l + val_r)
        val_l = self._expected_tree_value(node.left, x, subset_features) if node.left else 0.0
        val_r = self._expected_tree_value(node.right, x, subset_features) if node.right else 0.0
        return (n_l * val_l + n_r * val_r) / float(tot)

    def _collect_tree_features(self, node: Optional[TreeNode], used: set):
        if node is None or node.is_leaf:
            return
        used.add(node.feature_idx)
        self._collect_tree_features(node.left, used)
        self._collect_tree_features(node.right, used)

    def _explain_single_tree(self, root: TreeNode, x: List[float]) -> List[float]:
        import math
        d = self.n_features
        phi = [0.0] * d
        used = set()
        self._collect_tree_features(root, used)
        active = sorted(used)
        m = len(active)
        if m == 0:
            return phi

        # Exact Shapley over active features in tree (bounded complexity for tabular depth <= 8)
        if m <= 8:
            for feat in active:
                others = [f for f in active if f != feat]
                n_other = len(others)
                for mask in range(1 << n_other):
                    subset = {others[b] for b in range(n_other) if (mask >> b) & 1}
                    s_len = len(subset)
                    weight = (math.factorial(s_len) * math.factorial(m - s_len - 1)) / float(math.factorial(m))
                    v_with = self._expected_tree_value(root, x, subset | {feat})
                    v_without = self._expected_tree_value(root, x, subset)
                    phi[feat] += weight * (v_with - v_without)
        else:
            # Path attribution fallback for very wide trees
            node = root
            while node and not node.is_leaf:
                go_left = x[node.feature_idx] <= node.threshold
                child = node.left if go_left else node.right
                if child is not None:
                    phi[node.feature_idx] += child.prob_class1 - node.prob_class1
                node = child
        return phi

    def explain_instance(self, x: List[float]) -> AttributionResult:
        d = self.n_features
        if isinstance(self.model, DecisionTreeClassifier) and self.model.root is not None:
            phi = self._explain_single_tree(self.model.root, x)
        elif isinstance(self.model, RandomForestClassifier) and self.model.trees:
            phi = [0.0] * d
            for tree in self.model.trees:
                if tree.root is not None:
                    t_phi = self._explain_single_tree(tree.root, x)
                    for j in range(d):
                        phi[j] += t_phi[j] / float(len(self.model.trees))
        else:
            raise TypeError("TreeSHAPExplainer requires a fitted DecisionTreeClassifier or RandomForestClassifier.")

        prob = self.model.predict_proba([x])[0][1]
        return AttributionResult(
            attributions=phi,
            base_value=self.expected_value,
            prediction_value=prob,
            feature_names=self.feature_names,
        )
