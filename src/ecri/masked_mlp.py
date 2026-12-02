"""Masked-input pre-training for T32.

The estimator is deliberately small and dependency-free.  It pre-trains the
encoder by aligning the embedding of a masked input with the embedding of the
same unmasked input using cosine loss, then fine-tunes a binary head.
"""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin


class MaskedMLPClassifier(BaseEstimator, ClassifierMixin):
    """A two-layer MLP with cosine-alignment masked-input pre-training."""

    def __init__(
        self,
        hidden_layer_sizes: tuple[int, int] = (32, 16),
        alpha: float = 1.0,
        mask_rate: float = 0.2,
        mask_mode: str = "independent",
        pretrain_epochs: int = 40,
        fine_tune_epochs: int = 120,
        learning_rate: float = 0.003,
        random_state: int | None = None,
    ) -> None:
        self.hidden_layer_sizes = hidden_layer_sizes
        self.alpha = alpha
        self.mask_rate = mask_rate
        self.mask_mode = mask_mode
        self.pretrain_epochs = pretrain_epochs
        self.fine_tune_epochs = fine_tune_epochs
        self.learning_rate = learning_rate
        self.random_state = random_state

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        if X.ndim != 2 or len(X) != len(y):
            raise ValueError("X must be a 2-D matrix with one label per row")
        if self.mask_mode not in {"independent", "blocks"}:
            raise ValueError("mask_mode must be 'independent' or 'blocks'")
        if not 0 <= self.mask_rate < 1:
            raise ValueError("mask_rate must be in [0, 1)")
        self.classes_ = np.array([0, 1])
        rng = np.random.default_rng(self.random_state)
        h1, h2 = self.hidden_layer_sizes
        self.n_features_in_ = X.shape[1]
        scale = 1.0 / np.sqrt(max(1, X.shape[1]))
        self.W1_ = rng.normal(0, scale, (X.shape[1], h1))
        self.b1_ = np.zeros(h1)
        self.W2_ = rng.normal(0, 1.0 / np.sqrt(h1), (h1, h2))
        self.b2_ = np.zeros(h2)
        self.wc_ = rng.normal(0, 1.0 / np.sqrt(h2), h2)
        self.bc_ = 0.0

        for _ in range(self.pretrain_epochs):
            masked = self._mask(X, rng)
            _, _, clean_z = self._forward(X)
            m_h1, m_h2, masked_z = self._forward(masked)
            grad = self._cosine_grad(masked_z, clean_z)
            gW2 = m_h1.T @ grad / len(X) + self.alpha * self.W2_
            gb2 = grad.mean(axis=0)
            gh1 = (grad @ self.W2_.T) * (1 - m_h1**2)
            gW1 = masked.T @ gh1 / len(X) + self.alpha * self.W1_
            gb1 = gh1.mean(axis=0)
            self.W2_ -= self.learning_rate * gW2
            self.b2_ -= self.learning_rate * gb2
            self.W1_ -= self.learning_rate * gW1
            self.b1_ -= self.learning_rate * gb1

        for _ in range(self.fine_tune_epochs):
            h1v, h2v, z = self._forward(X)
            logits = z @ self.wc_ + self.bc_
            p = 1.0 / (1.0 + np.exp(-np.clip(logits, -30, 30)))
            dlogit = p - y
            dz = dlogit[:, None] * self.wc_ / len(X)
            g_wc = z.T @ dlogit / len(X) + self.alpha * self.wc_
            g_bc = float(dlogit.mean())
            gh1 = (dz @ self.W2_.T) * (1 - h1v**2)
            gW2 = h1v.T @ dz + self.alpha * self.W2_
            gb2 = dz.sum(axis=0)
            gW1 = X.T @ gh1 + self.alpha * self.W1_
            gb1 = gh1.sum(axis=0)
            self.wc_ -= self.learning_rate * g_wc
            self.bc_ -= self.learning_rate * g_bc
            self.W2_ -= self.learning_rate * gW2
            self.b2_ -= self.learning_rate * gb2
            self.W1_ -= self.learning_rate * gW1
            self.b1_ -= self.learning_rate * gb1
        return self

    def predict_proba(self, X):
        self._check_is_fitted()
        _, _, z = self._forward(np.asarray(X, dtype=float))
        logits = z @ self.wc_ + self.bc_
        p = 1.0 / (1.0 + np.exp(-np.clip(logits, -30, 30)))
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)

    def _forward(self, X):
        h1 = np.tanh(X @ self.W1_ + self.b1_)
        h2 = np.tanh(h1 @ self.W2_ + self.b2_)
        return h1, h2, h2

    def _mask(self, X, rng):
        if self.mask_mode == "independent":
            mask = rng.random(X.shape) < self.mask_rate
        else:
            # Transformed columns are grouped into contiguous blocks by the
            # preprocessor; masking a chunk approximates missing whole inputs.
            n_blocks = min(4, X.shape[1])
            block = np.array_split(np.arange(X.shape[1]), n_blocks)
            chosen = rng.random(n_blocks) < self.mask_rate
            mask = np.zeros_like(X, dtype=bool)
            for take, indices in zip(chosen, block, strict=True):
                if take:
                    mask[:, indices] = True
        return X.copy().astype(float) * (~mask)

    @staticmethod
    def _cosine_grad(a, b):
        eps = 1e-8
        an = np.linalg.norm(a, axis=1, keepdims=True).clip(min=eps)
        bn = np.linalg.norm(b, axis=1, keepdims=True).clip(min=eps)
        cosine = (a * b).sum(axis=1, keepdims=True) / (an * bn)
        return -(b / (an * bn) - cosine * a / (an**2))

    def _check_is_fitted(self):
        if not hasattr(self, "W1_"):
            raise AttributeError("MaskedMLPClassifier is not fitted")
