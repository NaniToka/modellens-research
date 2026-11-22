"""Secondary Reliability Classifier for pointwise prediction error detection."""
from typing import List
from ..models.linear import LogisticRegression

class SecondaryReliabilityClassifier:
    """
    Meta-classifier g(z_i) -> P(error | z_i) predicting the probability that
    the base model's prediction on instance i is incorrect.
    Fitted on calibration split with known error labels (y_pred != y_true).
    """
    def __init__(self, n_iter: int = 150, lr: float = 0.05):
        self.meta_model = LogisticRegression(n_iter=n_iter, lr=lr)
        self.is_fitted = False

    def fit(self, Z_calib: List[List[float]], error_labels: List[int]):
        """error_labels: 1 if base model was wrong, 0 if correct."""
        self.meta_model.fit(Z_calib, error_labels)
        self.is_fitted = True
        return self

    def predict_error_probability(self, Z: List[List[float]]) -> List[float]:
        """Returns predicted probability of prediction error."""
        assert self.is_fitted
        probs = self.meta_model.predict_proba(Z)
        return [p[1] for p in probs]
