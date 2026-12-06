"""Masked-input pre-training, the paper's MaskMLP (T32).

Shangguan et al. (2024) pre-train an MLP so that a student's embedding barely
moves when part of their record is hidden, then fine-tune it as a classifier.
This module follows their description:

* every input is min-max scaled to [0, 1] on the training rows, and a missing
  value becomes -1, outside that range, so "not measured" is its own signal;
* pre-training hides 25% of each row's observed inputs (sets them to -1) and
  minimises 1 - cos(E, E_masked) between the embeddings of the clean and the
  masked row, computed by one shared encoder;
* fine-tuning adds a logistic head and trains the whole network with
  cross-entropy, stopping early on a held-out tenth and keeping its best
  weights.

Pre-training sees only the rows the estimator is fitted on. In cross-validation
that is the training fold: the paper pre-trained on every sample, which would
let held-out students shape the encoder.

`mask_mode="blocks"` hides whole groups of inputs that go missing together in
the training rows (F5's block missingness) instead of independent cells.

Plain NumPy with hand-written gradients; tests check them against finite
differences, because a wrong gradient trains without complaint (F18).
"""

from __future__ import annotations

import warnings

import numpy as np
from scipy.special import expit
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import train_test_split
from sklearn.utils.validation import check_is_fitted

# What a missing or hidden input looks like to the network: outside [0, 1].
MISSING = -1.0
_EPS = 1e-12


def co_missing_blocks(observed: np.ndarray, threshold: float = 0.5) -> list[np.ndarray]:
    """Group columns whose missing rows overlap (Jaccard index >= threshold).

    A column that is never missing stays on its own: there is no pattern to
    group it by.
    """
    missing = ~np.asarray(observed, dtype=bool)
    d = missing.shape[1]
    counts = missing.sum(axis=0).astype(float)
    both = missing.T.astype(float) @ missing.astype(float)
    union = counts[:, None] + counts[None, :] - both
    parent = list(range(d))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(d):
        for j in range(i + 1, d):
            if counts[i] and counts[j] and both[i, j] / union[i, j] >= threshold:
                parent[root(j)] = root(i)
    groups: dict[int, list[int]] = {}
    for i in range(d):
        groups.setdefault(root(i), []).append(i)
    return [np.array(g, dtype=int) for g in sorted(groups.values())]


def _hide_counts(observed: np.ndarray, rate: float, rng: np.random.Generator) -> np.ndarray:
    """Cells to hide per row: `rate` of its observed cells, never all of them.

    Stochastic rounding keeps the expected hidden share at exactly `rate`.
    """
    n_obs = observed.sum(axis=1)
    k = np.floor(rate * n_obs + rng.random(len(observed))).astype(int)
    return np.minimum(k, np.maximum(n_obs - 1, 0))


def mask_cells(observed: np.ndarray, rate: float, rng: np.random.Generator) -> np.ndarray:
    """Hide `rate` of each row's observed cells, chosen independently."""
    k = _hide_counts(observed, rate, rng)
    keys = rng.random(observed.shape)
    keys[~observed] = np.inf
    ranks = np.argsort(np.argsort(keys, axis=1), axis=1)
    return ranks < k[:, None]


def mask_blocks(
    observed: np.ndarray, rate: float, rng: np.random.Generator, membership: np.ndarray
) -> np.ndarray:
    """Hide whole blocks, in random order, up to `rate` of each row's observed cells.

    `membership` is (columns, blocks) 0/1. A block that would overshoot the
    row's quota is skipped, so smaller blocks fill the remainder.
    """
    k = _hide_counts(observed, rate, rng)
    per_block = observed.astype(float) @ membership
    order = np.argsort(rng.random(per_block.shape), axis=1)
    rows = np.arange(len(observed))
    taken = np.zeros(per_block.shape, dtype=bool)
    hidden = np.zeros(len(observed))
    for j in range(per_block.shape[1]):
        block = order[:, j]
        size = per_block[rows, block]
        take = (size > 0) & (hidden + size <= k)
        taken[rows, block] = take
        hidden += np.where(take, size, 0.0)
    return ((taken.astype(float) @ membership.T) > 0) & observed


class _Adam:
    """Adam as scikit-learn's MLP uses it, updating the arrays in place."""

    def __init__(self, params: list[np.ndarray], lr: float) -> None:
        self.params, self.lr, self.t = params, lr, 0
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]

    def step(self, grads: list[np.ndarray], b1: float = 0.9, b2: float = 0.999) -> None:
        self.t += 1
        lr = self.lr * np.sqrt(1 - b2**self.t) / (1 - b1**self.t)
        for p, g, m, v in zip(self.params, grads, self.m, self.v, strict=True):
            m *= b1
            m += (1 - b1) * g
            v *= b2
            v += (1 - b2) * g * g
            p -= lr * m / (np.sqrt(v) + 1e-8)


class MaskedMLPClassifier(ClassifierMixin, BaseEstimator):
    """MLP with masked-input cosine pre-training, then supervised fine-tuning.

    Accepts NaN. `pretrain_epochs=0` gives the same network and fine-tuning
    without pre-training: the ablation that isolates what pre-training adds.
    L2 follows scikit-learn's MLP (`alpha` scaled by the batch size), at its
    default strength. The project MLP's alpha=1.0 is too strong for the -1
    sentinel: a network must grow large weights to tell "missing" from "low",
    and at alpha=1.0 neither this class nor scikit-learn's MLP learns to.
    """

    def __init__(
        self,
        hidden_layer_sizes: tuple[int, ...] = (64, 64),
        alpha: float = 1e-4,
        mask_rate: float = 0.25,
        mask_mode: str = "independent",
        block_threshold: float = 0.5,
        pretrain_epochs: int = 50,
        fine_tune_epochs: int = 1000,
        learning_rate: float = 1e-3,
        # Small batches and a patient stop: at 200 rows a batch there are only
        # four steps an epoch, and a 25-epoch patience stopped runs that were
        # still improving.
        batch_size: int = 64,
        validation_fraction: float = 0.1,
        n_iter_no_change: int = 50,
        tol: float = 1e-4,
        # -1 keeps "missing" outside the [0, 1] range of real values. The
        # paper's MLP (Zeros) baseline fills 0 instead: indistinguishable from
        # the lowest observed score.
        missing_value: float = MISSING,
        random_state: int | None = None,
    ) -> None:
        self.hidden_layer_sizes = hidden_layer_sizes
        self.alpha = alpha
        self.mask_rate = mask_rate
        self.mask_mode = mask_mode
        self.block_threshold = block_threshold
        self.pretrain_epochs = pretrain_epochs
        self.fine_tune_epochs = fine_tune_epochs
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.validation_fraction = validation_fraction
        self.n_iter_no_change = n_iter_no_change
        self.tol = tol
        self.missing_value = missing_value
        self.random_state = random_state

    # ── input encoding ──────────────────────────────────────────────────────

    def _scale(self, X) -> tuple[np.ndarray, np.ndarray]:
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != self.n_features_in_:
            raise ValueError(f"expected a 2-D matrix with {self.n_features_in_} columns")
        observed = ~np.isnan(X)
        scaled = np.clip((X - self.min_) / self.range_, 0.0, 1.0)
        return np.where(observed, scaled, self.missing_value), observed

    # ── the network ─────────────────────────────────────────────────────────

    def _initialize(self, n_features: int, rng: np.random.Generator) -> None:
        sizes = [n_features, *self.hidden_layer_sizes]
        # Glorot uniform, scikit-learn's scale for tanh.
        self.coefs_ = [
            rng.uniform(-1, 1, (a, b)) * np.sqrt(6.0 / (a + b))
            for a, b in zip(sizes[:-1], sizes[1:], strict=True)
        ]
        self.intercepts_ = [np.zeros(b) for b in sizes[1:]]
        last = sizes[-1]
        self.head_coef_ = rng.uniform(-1, 1, last) * np.sqrt(6.0 / (last + 1))
        self.head_intercept_ = np.zeros(1)

    def _encode(self, Z: np.ndarray) -> list[np.ndarray]:
        activations = [Z]
        for W, b in zip(self.coefs_, self.intercepts_, strict=True):
            activations.append(np.tanh(activations[-1] @ W + b))
        return activations

    def _encoder_grads(
        self, activations: list[np.ndarray], grad_embedding: np.ndarray
    ) -> tuple[list[np.ndarray], list[np.ndarray]]:
        n_layers = len(self.coefs_)
        g_w: list[np.ndarray] = [np.empty(0)] * n_layers
        g_b: list[np.ndarray] = [np.empty(0)] * n_layers
        delta = grad_embedding * (1 - activations[-1] ** 2)
        for layer in reversed(range(n_layers)):
            g_w[layer] = activations[layer].T @ delta
            g_b[layer] = delta.sum(axis=0)
            if layer:
                delta = (delta @ self.coefs_[layer].T) * (1 - activations[layer] ** 2)
        return g_w, g_b

    def _penalty(self, n: int, *, head: bool) -> float:
        weights = self.coefs_ + ([self.head_coef_] if head else [])
        return 0.5 * self.alpha * sum(float((w * w).sum()) for w in weights) / n

    def _cosine_loss_and_grads(
        self, Z: np.ndarray, Z_masked: np.ndarray
    ) -> tuple[float, list[np.ndarray]]:
        """mean(1 - cos(E, E_masked)) + L2, with gradients through both branches."""
        n = len(Z)
        clean, masked = self._encode(Z), self._encode(Z_masked)
        e, m = clean[-1], masked[-1]
        ne = np.maximum(np.linalg.norm(e, axis=1), _EPS)[:, None]
        nm = np.maximum(np.linalg.norm(m, axis=1), _EPS)[:, None]
        cos = (e * m).sum(axis=1, keepdims=True) / (ne * nm)
        loss = float(np.mean(1 - cos)) + self._penalty(n, head=False)
        grad_e = -(m / (ne * nm) - cos * e / ne**2) / n
        grad_m = -(e / (ne * nm) - cos * m / nm**2) / n
        w_clean, b_clean = self._encoder_grads(clean, grad_e)
        w_masked, b_masked = self._encoder_grads(masked, grad_m)
        g_w = [
            a + b + self.alpha * W / n
            for a, b, W in zip(w_clean, w_masked, self.coefs_, strict=True)
        ]
        g_b = [a + b for a, b in zip(b_clean, b_masked, strict=True)]
        return loss, g_w + g_b

    def _logits(self, Z: np.ndarray) -> np.ndarray:
        return self._encode(Z)[-1] @ self.head_coef_ + self.head_intercept_[0]

    def _cross_entropy(self, Z: np.ndarray, y: np.ndarray) -> float:
        logits = self._logits(Z)
        return float(np.mean(np.logaddexp(0.0, logits) - y * logits))

    def _bce_loss_and_grads(self, Z: np.ndarray, y: np.ndarray) -> tuple[float, list[np.ndarray]]:
        """Cross-entropy + L2, with gradients for the encoder and the head."""
        n = len(Z)
        activations = self._encode(Z)
        logits = activations[-1] @ self.head_coef_ + self.head_intercept_[0]
        loss = float(np.mean(np.logaddexp(0.0, logits) - y * logits))
        loss += self._penalty(n, head=True)
        d_logit = (expit(logits) - y) / n
        g_head = activations[-1].T @ d_logit + self.alpha * self.head_coef_ / n
        g_head_b = np.array([d_logit.sum()])
        g_w, g_b = self._encoder_grads(activations, np.outer(d_logit, self.head_coef_))
        g_w = [g + self.alpha * W / n for g, W in zip(g_w, self.coefs_, strict=True)]
        return loss, g_w + g_b + [g_head, g_head_b]

    # ── training ────────────────────────────────────────────────────────────

    def _hide(self, observed: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        if self.mask_mode == "blocks":
            return mask_blocks(observed, self.mask_rate, rng, self.membership_)
        return mask_cells(observed, self.mask_rate, rng)

    def _pretrain(self, Z: np.ndarray, observed: np.ndarray, rng: np.random.Generator) -> None:
        optimizer = _Adam(self.coefs_ + self.intercepts_, self.learning_rate)
        n = len(Z)
        size = min(self.batch_size, n)
        for _ in range(self.pretrain_epochs):
            order = rng.permutation(n)
            total = 0.0
            for start in range(0, n, size):
                rows = order[start : start + size]
                hidden = self._hide(observed[rows], rng)
                loss, grads = self._cosine_loss_and_grads(
                    Z[rows], np.where(hidden, self.missing_value, Z[rows])
                )
                optimizer.step(grads)
                total += loss * len(rows)
            self.pretrain_loss_.append(total / n)
        # Mean cosine between DIFFERENT students' embeddings. The objective has
        # no negative pairs, so mapping everyone to one direction minimises it:
        # a value near 1 means pre-training collapsed the encoder (F18).
        unit = self._encode(Z)[-1]
        unit = unit / np.maximum(np.linalg.norm(unit, axis=1, keepdims=True), _EPS)
        total = float((unit.sum(axis=0) ** 2).sum())
        self.pair_cosine_ = (total - n) / (n * (n - 1)) if n > 1 else float("nan")

    def _fine_tune(self, Z: np.ndarray, y: np.ndarray, rng: np.random.Generator) -> None:
        rows = np.arange(len(Z))
        validation = None
        n_val = int(np.ceil(self.validation_fraction * len(Z)))
        if n_val >= 2 and np.bincount(y.astype(int), minlength=2).min() >= 2:
            rows, validation = train_test_split(
                rows,
                test_size=self.validation_fraction,
                stratify=y,
                random_state=int(rng.integers(2**31 - 1)),
            )
        params = self.coefs_ + self.intercepts_ + [self.head_coef_, self.head_intercept_]
        optimizer = _Adam(params, self.learning_rate)
        size = min(self.batch_size, len(rows))
        best, best_params, stalled = np.inf, None, 0
        for epoch in range(self.fine_tune_epochs):
            order = rng.permutation(rows)
            for start in range(0, len(order), size):
                batch = order[start : start + size]
                _, grads = self._bce_loss_and_grads(Z[batch], y[batch])
                optimizer.step(grads)
            self.n_epochs_ = epoch + 1
            if validation is None:
                continue
            loss = self._cross_entropy(Z[validation], y[validation])
            self.validation_loss_.append(loss)
            if loss < best - self.tol:
                best, best_params, stalled = loss, [p.copy() for p in params], 0
            else:
                stalled += 1
                if stalled >= self.n_iter_no_change:
                    break
        if best_params is not None:
            for p, kept in zip(params, best_params, strict=True):
                p[...] = kept

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        if X.ndim != 2 or len(X) != len(y):
            raise ValueError("X must be a 2-D matrix with one label per row")
        if self.mask_mode not in {"independent", "blocks"}:
            raise ValueError("mask_mode must be 'independent' or 'blocks'")
        if not 0 <= self.mask_rate < 1:
            raise ValueError("mask_rate must be in [0, 1)")
        if not 0 < self.block_threshold <= 1:
            raise ValueError("block_threshold must be in (0, 1]")
        self.classes_, y01 = np.unique(y, return_inverse=True)
        if len(self.classes_) > 2:
            raise ValueError("MaskedMLPClassifier is binary only")

        rng = np.random.default_rng(self.random_state)
        self.n_features_in_ = X.shape[1]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # an all-NaN column
            low, high = np.nanmin(X, axis=0), np.nanmax(X, axis=0)
        low = np.where(np.isnan(low), 0.0, low)
        span = high - low
        self.min_ = low
        self.range_ = np.where(span > 0, span, 1.0)
        Z, observed = self._scale(X)

        self._initialize(X.shape[1], rng)
        self.blocks_ = (
            co_missing_blocks(observed, self.block_threshold)
            if self.mask_mode == "blocks"
            else [np.array([j]) for j in range(X.shape[1])]
        )
        self.membership_ = np.zeros((X.shape[1], len(self.blocks_)))
        for b, columns in enumerate(self.blocks_):
            self.membership_[columns, b] = 1.0
        self.pretrain_loss_: list[float] = []
        self.validation_loss_: list[float] = []
        self.pair_cosine_ = float("nan")
        self.n_epochs_ = 0
        if len(self.classes_) < 2:  # a degenerate one-class training fold
            return self
        if self.pretrain_epochs > 0:
            self._pretrain(Z, observed, rng)
        self._fine_tune(Z, y01.astype(float), rng)
        return self

    def predict_proba(self, X) -> np.ndarray:
        check_is_fitted(self, "coefs_")
        Z, _ = self._scale(X)
        if len(self.classes_) < 2:
            return np.ones((len(Z), 1))
        p = expit(self._logits(Z))
        return np.column_stack([1 - p, p])

    def predict(self, X) -> np.ndarray:
        proba = self.predict_proba(X)
        if proba.shape[1] == 1:
            return np.full(len(proba), self.classes_[0])
        return self.classes_[(proba[:, 1] >= 0.5).astype(int)]
