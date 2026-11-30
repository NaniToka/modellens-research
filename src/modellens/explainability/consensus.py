"""Multi-Explainer Agreement & Consensus Matrix."""
from dataclasses import dataclass
from typing import Dict, List
from .base import BaseExplainer
from .stability.rank_correlation import spearman_rank_correlation
from .stability.distance import cosine_similarity
from .stability.top_k import top_k_overlap


@dataclass
class ConsensusReport:
    explainer_names: List[str]
    spearman_matrix: List[List[float]]
    cosine_matrix: List[List[float]]
    topk_matrix: List[List[float]]
    mean_consensus_spearman: float


class MultiExplainerConsensus:
    """
    Computes pairwise agreement matrices across multiple XAI explainers
    (e.g., SHAP, LIME, Integrated Gradients, TreeSHAP) on identical instances.
    """

    def __init__(self, explainers: Dict[str, BaseExplainer], top_k: int = 3):
        self.explainers = explainers
        self.top_k = top_k

    def evaluate_instance(self, x: List[float]) -> ConsensusReport:
        names = list(self.explainers.keys())
        m = len(names)
        attrs = {name: exp.explain_instance(x).attributions for name, exp in self.explainers.items()}

        s_mat = [[1.0] * m for _ in range(m)]
        c_mat = [[1.0] * m for _ in range(m)]
        k_mat = [[1.0] * m for _ in range(m)]

        off_diag_spearman = []
        for i in range(m):
            for j in range(m):
                if i == j:
                    continue
                a_i = attrs[names[i]]
                a_j = attrs[names[j]]
                rho = spearman_rank_correlation([abs(v) for v in a_i], [abs(v) for v in a_j])
                cos = cosine_similarity(a_i, a_j)
                tk = top_k_overlap(a_i, a_j, k=self.top_k)
                s_mat[i][j] = rho
                c_mat[i][j] = cos
                k_mat[i][j] = tk
                if i < j:
                    off_diag_spearman.append(rho)

        mean_consensus = sum(off_diag_spearman) / len(off_diag_spearman) if off_diag_spearman else 1.0
        return ConsensusReport(
            explainer_names=names,
            spearman_matrix=s_mat,
            cosine_matrix=c_mat,
            topk_matrix=k_mat,
            mean_consensus_spearman=mean_consensus,
        )
