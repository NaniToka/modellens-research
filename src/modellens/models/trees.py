"""Decision Trees and Random Forest ensembles."""
import math
import random
from typing import List, Optional, Tuple, Dict, Any
from .base import BaseModel
from .registry import register_model

class TreeNode:
    def __init__(self, is_leaf: bool = False, prob_class1: float = 0.5,
                 feature_idx: int = -1, threshold: float = 0.0):
        self.is_leaf = is_leaf
        self.prob_class1 = prob_class1
        self.feature_idx = feature_idx
        self.threshold = threshold
        self.left: Optional[TreeNode] = None
        self.right: Optional[TreeNode] = None

def _gini_impurity(y: List[int]) -> float:
    if not y:
        return 0.0
    p1 = sum(y) / len(y)
    p0 = 1.0 - p1
    return 1.0 - (p0**2 + p1**2)

@register_model("decision_tree")
class DecisionTreeClassifier(BaseModel):
    """CART binary decision tree optimizing Gini impurity."""
    def __init__(self, max_depth: int = 5, min_samples_split: int = 2, random_seed: int = 42):
        super().__init__(random_seed)
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.root: Optional[TreeNode] = None

    def _best_split(self, X: List[List[float]], y: List[int], feature_indices: List[int]) -> Tuple[int, float, float]:
        best_gain = -1.0
        best_feat = -1
        best_thresh = 0.0
        n = len(y)
        current_gini = _gini_impurity(y)

        for feat in feature_indices:
            values = sorted(set(X[i][feat] for i in range(n)))
            # Sample thresholds
            step = max(1, len(values) // 10)
            thresholds = [values[k] for k in range(0, len(values), step)]
            
            for thresh in thresholds:
                left_y = [y[i] for i in range(n) if X[i][feat] <= thresh]
                right_y = [y[i] for i in range(n) if X[i][feat] > thresh]
                if not left_y or not right_y:
                    continue
                gini_split = (len(left_y)/n) * _gini_impurity(left_y) + (len(right_y)/n) * _gini_impurity(right_y)
                gain = current_gini - gini_split
                if gain > best_gain:
                    best_gain = gain
                    best_feat = feat
                    best_thresh = thresh
        return best_feat, best_thresh, best_gain

    def _build_tree(self, X: List[List[float]], y: List[int], depth: int, max_features: Optional[int] = None) -> TreeNode:
        n_samples = len(y)
        p1 = sum(y) / n_samples if n_samples > 0 else 0.5
        
        # Stopping criteria
        if depth >= self.max_depth or n_samples < self.min_samples_split or p1 == 0.0 or p1 == 1.0:
            return TreeNode(is_leaf=True, prob_class1=p1)

        n_features = len(X[0])
        feat_indices = list(range(n_features))
        if max_features and max_features < n_features:
            rng = random.Random(self.random_seed + depth * 13)
            feat_indices = rng.sample(feat_indices, max_features)

        feat, thresh, gain = self._best_split(X, y, feat_indices)
        if gain <= 1e-7 or feat == -1:
            return TreeNode(is_leaf=True, prob_class1=p1)

        node = TreeNode(is_leaf=False, prob_class1=p1, feature_idx=feat, threshold=thresh)
        left_idx = [i for i in range(n_samples) if X[i][feat] <= thresh]
        right_idx = [i for i in range(n_samples) if X[i][feat] > thresh]

        node.left = self._build_tree([X[i] for i in left_idx], [y[i] for i in left_idx], depth + 1, max_features)
        node.right = self._build_tree([X[i] for i in right_idx], [y[i] for i in right_idx], depth + 1, max_features)
        return node

    def fit(self, X: List[List[float]], y: List[int]):
        self.root = self._build_tree(X, y, depth=0)
        self.is_fitted = True
        return self

    def _predict_row(self, node: TreeNode, row: List[float]) -> float:
        if node.is_leaf:
            return node.prob_class1
        if row[node.feature_idx] <= node.threshold:
            return self._predict_row(node.left, row) if node.left else node.prob_class1
        else:
            return self._predict_row(node.right, row) if node.right else node.prob_class1

    def predict_proba(self, X: List[List[float]]) -> List[List[float]]:
        assert self.is_fitted and self.root is not None
        probs = []
        for row in X:
            p1 = self._predict_row(self.root, row)
            probs.append([1.0 - p1, p1])
        return probs

@register_model("random_forest")
class RandomForestClassifier(BaseModel):
    """Random Forest ensemble of CART trees with bootstrap and feature subsampling."""
    def __init__(self, n_estimators: int = 15, max_depth: int = 6,
                 min_samples_split: int = 2, random_seed: int = 42):
        super().__init__(random_seed)
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.trees: List[DecisionTreeClassifier] = []

    def fit(self, X: List[List[float]], y: List[int]):
        n_samples = len(X)
        n_features = len(X[0])
        max_feat = max(1, int(math.sqrt(n_features)))
        self.trees = []
        
        rng = random.Random(self.random_seed)
        for i in range(self.n_estimators):
            # Bootstrap sample
            boot_idx = [rng.randint(0, n_samples - 1) for _ in range(n_samples)]
            boot_X = [X[idx] for idx in boot_idx]
            boot_y = [y[idx] for idx in boot_idx]
            
            tree = DecisionTreeClassifier(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                random_seed=self.random_seed + i * 37
            )
            tree.root = tree._build_tree(boot_X, boot_y, depth=0, max_features=max_feat)
            tree.is_fitted = True
            self.trees.append(tree)
            
        self.is_fitted = True
        return self

    def predict_proba(self, X: List[List[float]]) -> List[List[float]]:
        assert self.is_fitted and self.trees
        n_samples = len(X)
        accum_p1 = [0.0] * n_samples
        for tree in self.trees:
            t_probs = tree.predict_proba(X)
            for i in range(n_samples):
                accum_p1[i] += t_probs[i][1]
        
        final_probs = []
        for i in range(n_samples):
            p1 = accum_p1[i] / len(self.trees)
            final_probs.append([1.0 - p1, p1])
        return final_probs
