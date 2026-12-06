import numpy as np
import pytest
from sklearn.base import clone
from sklearn.metrics import roc_auc_score

from ecri.masked_mlp import (
    MISSING,
    MaskedMLPClassifier,
    co_missing_blocks,
    mask_blocks,
    mask_cells,
)


def _tiny_network(alpha=0.3):
    model = MaskedMLPClassifier(hidden_layer_sizes=(5, 4), alpha=alpha)
    rng = np.random.default_rng(0)
    model._initialize(6, rng)
    model.head_intercept_ += 0.2
    for b in model.intercepts_:
        b += rng.normal(0, 0.1, b.shape)
    Z = rng.uniform(0, 1, (7, 6))
    Z_masked = np.where(rng.random(Z.shape) < 0.3, MISSING, Z)
    y = np.array([0, 1, 1, 0, 1, 0, 1], dtype=float)
    return model, Z, Z_masked, y


def _check_gradients(model, params, loss_and_grads, h=1e-6):
    _, grads = loss_and_grads()
    rng = np.random.default_rng(1)
    for p, g in zip(params, grads, strict=True):
        flat, gflat = p.reshape(-1), g.reshape(-1)
        for i in rng.choice(flat.size, size=min(4, flat.size), replace=False):
            kept = flat[i]
            flat[i] = kept + h
            up, _ = loss_and_grads()
            flat[i] = kept - h
            down, _ = loss_and_grads()
            flat[i] = kept
            numeric = (up - down) / (2 * h)
            assert gflat[i] == pytest.approx(numeric, rel=1e-5, abs=1e-8)


def test_cosine_pretraining_gradients_match_finite_differences():
    model, Z, Z_masked, _ = _tiny_network()
    params = model.coefs_ + model.intercepts_
    _check_gradients(model, params, lambda: model._cosine_loss_and_grads(Z, Z_masked))


def test_fine_tuning_gradients_match_finite_differences():
    model, Z, _, y = _tiny_network()
    params = model.coefs_ + model.intercepts_ + [model.head_coef_, model.head_intercept_]
    _check_gradients(model, params, lambda: model._bce_loss_and_grads(Z, y))


def _problem(n=600, seed=4):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 8))
    y = (X[:, 0] + X[:, 1] - 0.5 * X[:, 2] + rng.normal(0, 0.5, n) > 0).astype(int)
    X[rng.random(X.shape) < 0.1] = np.nan
    return X, y


@pytest.mark.parametrize("mode", ["independent", "blocks"])
@pytest.mark.parametrize("pretrain_epochs", [0, 10])
def test_it_learns_a_held_out_signal_through_missing_values(mode, pretrain_epochs):
    X, y = _problem()
    model = MaskedMLPClassifier(
        mask_mode=mode, pretrain_epochs=pretrain_epochs, random_state=2
    ).fit(X[:450], y[:450])
    proba = model.predict_proba(X[450:])
    assert proba.shape == (150, 2)
    assert np.allclose(proba.sum(axis=1), 1)
    assert roc_auc_score(y[450:], proba[:, 1]) > 0.8
    assert model.n_epochs_ < model.fine_tune_epochs  # stopped early
    if pretrain_epochs:
        assert len(model.pretrain_loss_) == pretrain_epochs
        assert model.pretrain_loss_[-1] < model.pretrain_loss_[0]
        assert -1.0 <= model.pair_cosine_ <= 1.0
    else:
        assert model.pretrain_loss_ == []
        assert np.isnan(model.pair_cosine_)


def test_inputs_scale_to_unit_range_and_missing_becomes_the_sentinel():
    X = np.array([[0.0, 10.0], [5.0, np.nan], [10.0, 30.0]])
    model = MaskedMLPClassifier(pretrain_epochs=0, fine_tune_epochs=1).fit(X, [0, 1, 0])
    Z, observed = model._scale(np.array([[5.0, np.nan], [20.0, -5.0]]))
    assert Z[0, 0] == 0.5 and Z[0, 1] == MISSING
    assert Z[1].tolist() == [1.0, 0.0]  # outside the training range: clipped
    assert observed.tolist() == [[True, False], [True, True]]


def test_an_all_missing_column_is_harmless():
    X, y = _problem(n=120)
    X[:, 3] = np.nan
    model = MaskedMLPClassifier(pretrain_epochs=2, fine_tune_epochs=5, random_state=0)
    assert np.isfinite(model.fit(X, y).predict_proba(X)).all()


def test_cell_masking_hides_a_quarter_of_observed_cells_and_never_a_missing_one():
    rng = np.random.default_rng(3)
    observed = rng.random((4000, 12)) > 0.2
    hidden = mask_cells(observed, 0.25, rng)
    assert not (hidden & ~observed).any()
    assert ((observed & ~hidden).sum(axis=1)[observed.sum(axis=1) > 0] >= 1).all()
    assert hidden.sum() / observed.sum() == pytest.approx(0.25, abs=0.01)


def test_block_masking_hides_whole_blocks_within_each_rows_quota():
    rng = np.random.default_rng(5)
    blocks = [np.array([0, 1, 2]), np.array([3, 4]), *[np.array([j]) for j in range(5, 12)]]
    membership = np.zeros((12, len(blocks)))
    for b, columns in enumerate(blocks):
        membership[columns, b] = 1.0
    observed = np.ones((3000, 12), dtype=bool)
    observed[::7, 3] = False
    hidden = mask_blocks(observed, 0.25, rng, membership)
    assert not (hidden & ~observed).any()
    for columns in blocks[:2]:
        part = hidden[:, columns] | ~observed[:, columns]
        whole = part.all(axis=1) | (~hidden[:, columns]).all(axis=1)
        assert whole.all()
    assert (hidden.sum(axis=1) <= np.ceil(0.25 * observed.sum(axis=1))).all()
    assert hidden.sum() / observed.sum() == pytest.approx(0.25, abs=0.02)


def test_co_missing_blocks_group_columns_that_go_missing_together():
    rng = np.random.default_rng(6)
    observed = np.ones((500, 6), dtype=bool)
    survey = rng.random(500) < 0.2
    observed[survey, 1] = observed[survey, 2] = observed[survey, 4] = False
    observed[rng.random(500) < 0.1, 5] = False  # missing on its own
    blocks = co_missing_blocks(observed, 0.5)
    assert [b.tolist() for b in blocks] == [[0], [1, 2, 4], [3], [5]]


def test_blocks_mode_learns_its_blocks_from_the_training_rows():
    X, y = _problem(n=200)
    gap = np.random.default_rng(8).random(200) < 0.3
    X[gap, 5] = X[gap, 6] = np.nan
    model = MaskedMLPClassifier(mask_mode="blocks", pretrain_epochs=1, fine_tune_epochs=2)
    model.fit(X, y)
    assert any(b.tolist() == [5, 6] for b in model.blocks_)


def test_same_seed_same_model_and_clone_keeps_every_parameter():
    X, y = _problem(n=200)
    first = MaskedMLPClassifier(pretrain_epochs=3, fine_tune_epochs=20, random_state=7)
    second = clone(first)
    assert second.get_params() == first.get_params()
    a = first.fit(X, y).predict_proba(X)
    b = second.fit(X, y).predict_proba(X)
    assert np.array_equal(a, b)


def test_a_one_class_training_fold_predicts_that_class():
    X, _ = _problem(n=40)
    model = MaskedMLPClassifier(random_state=0).fit(X, np.zeros(40, dtype=int))
    assert model.predict_proba(X).shape == (40, 1)
    assert (model.predict(X) == 0).all()


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"mask_mode": "random"}, "mask_mode"),
        ({"mask_rate": 1.0}, "mask_rate"),
        ({"block_threshold": 0.0}, "block_threshold"),
    ],
)
def test_invalid_settings_are_rejected(kwargs, message):
    with pytest.raises(ValueError, match=message):
        MaskedMLPClassifier(**kwargs).fit(np.ones((4, 2)), [0, 1, 0, 1])


def test_the_zeros_baseline_fills_missing_inputs_with_zero():
    X = np.array([[0.0, 10.0], [5.0, np.nan], [10.0, 30.0]])
    model = MaskedMLPClassifier(missing_value=0.0, pretrain_epochs=0, fine_tune_epochs=1)
    Z, _ = model.fit(X, [0, 1, 0])._scale(X)
    assert Z[1].tolist() == [0.5, 0.0]
