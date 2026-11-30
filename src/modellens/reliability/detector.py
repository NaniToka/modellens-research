"""Secondary Reliability Classifier for pointwise prediction error detection."""
from typing import List
from ..models.linear import LogisticRegression
from ..models.trees import RandomForestClassifier
from ..models.neural.mlp import MLPClassifier
from ..preprocessing.transformers import StandardScaler


class SecondaryReliabilityClassifier:
    """
    Meta-classifier g(z_i) -> P(error | z_i) predicting the probability that
    the base model's prediction on instance i is incorrect.
    Standardizes heterogeneous reliability signals internally before scoring.
    """

    def __init__(self, meta_type: str = "logistic_regression", n_iter: int = 150, lr: float = 0.05):
        self.meta_type = meta_type.lower()
        self.scaler = StandardScaler()
        if self.meta_type == "random_forest":
            self.meta_model = RandomForestClassifier(n_estimators=10, max_depth=4)
        elif self.meta_type == "mlp":
            self.meta_model = MLPClassifier(hidden_dim=16, n_epochs=60, lr=0.02, optimizer="adam")
        else:
            self.meta_model = LogisticRegression(n_iter=n_iter, lr=lr)
        self.is_fitted = False

    def fit(self, Z_calib: List[List[float]], error_labels: List[int]):
        """error_labels: 1 if base model was wrong, 0 if correct."""
        Z_scaled = self.scaler.fit_transform(Z_calib)
        self.meta_model.fit(Z_scaled, error_labels)
        self.is_fitted = True
        return self

    def predict_error_probability(self, Z: List[List[float]]) -> List[float]:
        """Returns predicted probability of prediction error."""
        assert self.is_fitted
        Z_scaled = self.scaler.transform(Z)
        probs = self.meta_model.predict_proba(Z_scaled)
        return [p[1] for p in probs]
