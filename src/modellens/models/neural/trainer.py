"""Neural training manager with loss logging and validation checkpoints."""
from typing import List, Dict, Any, Tuple
from .mlp import MLPClassifier

class NeuralTrainer:
    """Orchestrates training cycles with validation tracking."""
    def __init__(self, model: MLPClassifier):
        self.model = model
        self.history: Dict[str, List[float]] = {"train_loss": [], "val_loss": []}

    def train(self, X_train: List[List[float]], y_train: List[int],
              X_val: List[List[float]], y_val: List[int]) -> Dict[str, Any]:
        self.model.fit(X_train, y_train)
        
        # Calculate final log-loss
        train_probs = self.model.predict_proba(X_train)
        val_probs = self.model.predict_proba(X_val)
        
        t_loss = -sum(math_log(p[y] for p, y in zip(train_probs, y_train))) / len(y_train)
        v_loss = -sum(math_log(p[y] for p, y in zip(val_probs, y_val))) / len(y_val)
        
        self.history["train_loss"].append(t_loss)
        self.history["val_loss"].append(v_loss)
        
        return {
            "train_loss": t_loss,
            "val_loss": v_loss,
            "epochs": self.model.n_epochs
        }

def math_log(p_val: float) -> float:
    import math
    return math.log(max(1e-12, min(1.0 - 1e-12, p_val)))
