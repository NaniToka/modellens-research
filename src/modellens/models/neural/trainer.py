"""Neural training manager with mini-batch optimization, validation checkpoints, and early stopping."""
import math
import copy
from typing import List, Dict, Any, Optional
from .mlp import MLPClassifier


def _safe_log(p_val: float) -> float:
    return math.log(max(1e-12, min(1.0 - 1e-12, p_val)))


def _compute_log_loss(probs: List[List[float]], y: List[int]) -> float:
    if not y:
        return 0.0
    return -sum(_safe_log(p[label]) for p, label in zip(probs, y)) / float(len(y))


class NeuralTrainer:
    """Orchestrates epoch-level training cycles with validation tracking and early stopping."""

    def __init__(self, model: MLPClassifier, patience: int = 10, min_delta: float = 1e-4, lr_decay: float = 0.98):
        self.model = model
        self.patience = patience
        self.min_delta = min_delta
        self.lr_decay = lr_decay
        self.history: Dict[str, List[float]] = {"train_loss": [], "val_loss": [], "val_acc": []}
        self.best_epoch: int = 0

    def train(
        self,
        X_train: List[List[float]],
        y_train: List[int],
        X_val: List[List[float]],
        y_val: List[int],
        epochs: Optional[int] = None,
    ) -> Dict[str, Any]:
        total_epochs = epochs if epochs is not None else self.model.n_epochs
        self.history = {"train_loss": [], "val_loss": [], "val_acc": []}

        # Initialize parameters on epoch 0
        orig_epochs = self.model.n_epochs
        orig_lr = self.model.lr
        self.model.n_epochs = 1

        best_val_loss = float("inf")
        best_state = None
        stale_epochs = 0

        # Train epoch-by-epoch while maintaining weights across epochs
        self.model.fit(X_train, y_train, warm_start=False)
        for ep in range(total_epochs):
            if ep > 0:
                self.model.lr = orig_lr * (self.lr_decay ** ep)
                self.model.fit(X_train, y_train, warm_start=True)

            train_probs = self.model.predict_proba(X_train)
            val_probs = self.model.predict_proba(X_val)
            val_preds = [0 if p[0] >= p[1] else 1 for p in val_probs]

            t_loss = _compute_log_loss(train_probs, y_train)
            v_loss = _compute_log_loss(val_probs, y_val)
            v_acc = sum(p == y for p, y in zip(val_preds, y_val)) / max(1, len(y_val))

            self.history["train_loss"].append(t_loss)
            self.history["val_loss"].append(v_loss)
            self.history["val_acc"].append(v_acc)

            if v_loss < best_val_loss - self.min_delta:
                best_val_loss = v_loss
                self.best_epoch = ep + 1
                best_state = copy.deepcopy((self.model.W1, self.model.b1, self.model.W2, self.model.b2))
                stale_epochs = 0
            else:
                stale_epochs += 1
                if stale_epochs >= self.patience and ep >= 5:
                    break

        if best_state is not None:
            self.model.W1, self.model.b1, self.model.W2, self.model.b2 = best_state

        self.model.n_epochs = orig_epochs
        self.model.lr = orig_lr

        final_t = self.history["train_loss"][-1]
        final_v = best_val_loss if best_state is not None else self.history["val_loss"][-1]
        return {
            "train_loss": final_t,
            "val_loss": final_v,
            "best_epoch": self.best_epoch,
            "epochs": len(self.history["train_loss"]),
        }
