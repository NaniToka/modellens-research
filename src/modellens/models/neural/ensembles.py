"""Deep Ensembles for uncertainty quantification and robust prediction."""
from typing import List, Tuple
from ..base import BaseModel
from .mlp import MLPClassifier
from ..registry import register_model

@register_model("deep_ensemble")
class DeepEnsembleClassifier(BaseModel):
    """
    Ensemble of independently initialized MLPs providing predictive variance
    and ensemble-averaged probabilities.
    """
    def __init__(self, n_models: int = 5, hidden_dim: int = 32, lr: float = 0.01,
                 n_epochs: int = 80, random_seed: int = 42):
        super().__init__(random_seed)
        self.n_models = n_models
        self.hidden_dim = hidden_dim
        self.lr = lr
        self.n_epochs = n_epochs
        self.models: List[MLPClassifier] = []

    def fit(self, X: List[List[float]], y: List[int]):
        self.models = []
        for i in range(self.n_models):
            m = MLPClassifier(
                hidden_dim=self.hidden_dim,
                lr=self.lr,
                n_epochs=self.n_epochs,
                random_seed=self.random_seed + i * 101
            )
            m.fit(X, y)
            self.models.append(m)
        self.is_fitted = True
        return self

    def predict_proba(self, X: List[List[float]]) -> List[List[float]]:
        assert self.is_fitted and self.models
        n_samples = len(X)
        all_probs = [m.predict_proba(X) for m in self.models]

        final_probs = []
        for i in range(n_samples):
            p1_avg = sum(all_probs[m_idx][i][1] for m_idx in range(self.n_models)) / self.n_models
            final_probs.append([1.0 - p1_avg, p1_avg])
        return final_probs

    def predict_with_variance(self, X: List[List[float]]) -> Tuple[List[List[float]], List[float]]:
        """Returns averaged probabilities alongside empirical ensemble variance."""
        assert self.is_fitted and self.models
        n_samples = len(X)
        all_probs = [m.predict_proba(X) for m in self.models]

        final_probs = []
        variances = []
        for i in range(n_samples):
            p1_samples = [all_probs[m_idx][i][1] for m_idx in range(self.n_models)]
            p1_avg = sum(p1_samples) / self.n_models
            var = sum((p - p1_avg)**2 for p in p1_samples) / max(1, self.n_models - 1)
            final_probs.append([1.0 - p1_avg, p1_avg])
            variances.append(var)
        return final_probs, variances
