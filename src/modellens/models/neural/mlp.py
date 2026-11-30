"""Multi-Layer Perceptron neural network with Adam/SGD, multi-activation, and logit extraction."""
import math
import random
from typing import List, Optional
from ..base import BaseModel
from ..registry import register_model


def _act(x: float, kind: str) -> float:
    if kind == "tanh":
        return math.tanh(max(-20.0, min(20.0, x)))
    if kind == "gelu":
        c = math.sqrt(2.0 / math.pi)
        x_c = max(-10.0, min(10.0, x))
        return 0.5 * x * (1.0 + math.tanh(c * (x_c + 0.044715 * (x_c ** 3))))
    return max(0.0, x)


def _act_grad(x: float, kind: str) -> float:
    if kind == "tanh":
        t = math.tanh(max(-20.0, min(20.0, x)))
        return 1.0 - t * t
    if kind == "gelu":
        # Smooth approximation derivative
        s = _sigmoid(1.702 * x)
        return s + 1.702 * x * s * (1.0 - s)
    return 1.0 if x > 0.0 else 0.0


def _sigmoid(x: float) -> float:
    if x < -35.0:
        return 0.0
    if x > 35.0:
        return 1.0
    return 1.0 / (1.0 + math.exp(-x))


@register_model("mlp")
class MLPClassifier(BaseModel):
    """Feedforward Multi-Layer Perceptron with configurable activation, optimizer, and logit output."""

    def __init__(
        self,
        hidden_dim: int = 32,
        lr: float = 0.01,
        n_epochs: int = 100,
        l2_reg: float = 1e-4,
        activation: str = "relu",
        optimizer: str = "sgd",
        random_seed: int = 42,
    ):
        super().__init__(random_seed)
        self.hidden_dim = hidden_dim
        self.lr = lr
        self.n_epochs = n_epochs
        self.l2_reg = l2_reg
        self.activation = activation
        self.optimizer = optimizer
        self.W1: Optional[List[List[float]]] = None
        self.b1: Optional[List[float]] = None
        self.W2: Optional[List[float]] = None
        self.b2: float = 0.0

    def fit(self, X: List[List[float]], y: List[int], warm_start: bool = False):
        n_samples = len(X)
        n_in = len(X[0])
        rng = random.Random(self.random_seed)

        if not warm_start or self.W1 is None or self.b1 is None or self.W2 is None:
            std1 = math.sqrt(2.0 / (n_in + self.hidden_dim))
            self.W1 = [[rng.gauss(0.0, std1) for _ in range(self.hidden_dim)] for _ in range(n_in)]
            self.b1 = [0.0] * self.hidden_dim
            std2 = math.sqrt(2.0 / (self.hidden_dim + 1))
            self.W2 = [rng.gauss(0.0, std2) for _ in range(self.hidden_dim)]
            self.b2 = 0.0

        # Adam state
        m_W1 = [[0.0] * self.hidden_dim for _ in range(n_in)]
        v_W1 = [[0.0] * self.hidden_dim for _ in range(n_in)]
        m_b1 = [0.0] * self.hidden_dim
        v_b1 = [0.0] * self.hidden_dim
        m_W2 = [0.0] * self.hidden_dim
        v_W2 = [0.0] * self.hidden_dim
        m_b2 = 0.0
        v_b2 = 0.0
        step = 0
        beta1, beta2, eps = 0.9, 0.999, 1e-8

        for _ in range(self.n_epochs):
            for i in range(n_samples):
                xi = X[i]
                target = float(y[i])
                h_pre = [sum(xi[j] * self.W1[j][k] for j in range(n_in)) + self.b1[k] for k in range(self.hidden_dim)]
                h = [_act(v, self.activation) for v in h_pre]
                out_pre = sum(h[k] * self.W2[k] for k in range(self.hidden_dim)) + self.b2
                pred = _sigmoid(out_pre)

                err = pred - target
                dW2 = [err * h[k] + self.l2_reg * self.W2[k] for k in range(self.hidden_dim)]
                db2 = err
                dh = [err * self.W2[k] * _act_grad(h_pre[k], self.activation) for k in range(self.hidden_dim)]
                dW1 = [[xi[j] * dh[k] + self.l2_reg * self.W1[j][k] for k in range(self.hidden_dim)] for j in range(n_in)]
                db1 = dh

                if self.optimizer == "adam":
                    step += 1
                    b1_corr = 1.0 - (beta1 ** step)
                    b2_corr = 1.0 - (beta2 ** step)
                    for k in range(self.hidden_dim):
                        m_W2[k] = beta1 * m_W2[k] + (1.0 - beta1) * dW2[k]
                        v_W2[k] = beta2 * v_W2[k] + (1.0 - beta2) * (dW2[k] ** 2)
                        self.W2[k] -= self.lr * (m_W2[k] / b1_corr) / (math.sqrt(v_W2[k] / b2_corr) + eps)

                        m_b1[k] = beta1 * m_b1[k] + (1.0 - beta1) * db1[k]
                        v_b1[k] = beta2 * v_b1[k] + (1.0 - beta2) * (db1[k] ** 2)
                        self.b1[k] -= self.lr * (m_b1[k] / b1_corr) / (math.sqrt(v_b1[k] / b2_corr) + eps)

                        for j in range(n_in):
                            m_W1[j][k] = beta1 * m_W1[j][k] + (1.0 - beta1) * dW1[j][k]
                            v_W1[j][k] = beta2 * v_W1[j][k] + (1.0 - beta2) * (dW1[j][k] ** 2)
                            self.W1[j][k] -= self.lr * (m_W1[j][k] / b1_corr) / (math.sqrt(v_W1[j][k] / b2_corr) + eps)

                    m_b2 = beta1 * m_b2 + (1.0 - beta1) * db2
                    v_b2 = beta2 * v_b2 + (1.0 - beta2) * (db2 ** 2)
                    self.b2 -= self.lr * (m_b2 / b1_corr) / (math.sqrt(v_b2 / b2_corr) + eps)
                else:
                    for k in range(self.hidden_dim):
                        self.W2[k] -= self.lr * dW2[k]
                        self.b1[k] -= self.lr * db1[k]
                        for j in range(n_in):
                            self.W1[j][k] -= self.lr * dW1[j][k]
                    self.b2 -= self.lr * db2

        self.is_fitted = True
        return self

    def predict_logits(self, X: List[List[float]]) -> List[float]:
        assert self.is_fitted and self.W1 is not None and self.W2 is not None and self.b1 is not None
        n_in = len(self.W1)
        logits = []
        for row in X:
            h = [_act(sum(row[j] * self.W1[j][k] for j in range(n_in)) + self.b1[k], self.activation) for k in range(self.hidden_dim)]
            logits.append(sum(h[k] * self.W2[k] for k in range(self.hidden_dim)) + self.b2)
        return logits

    def predict_proba(self, X: List[List[float]]) -> List[List[float]]:
        logits = self.predict_logits(X)
        return [[1.0 - _sigmoid(z), _sigmoid(z)] for z in logits]
