import numpy as np
import pytest

from ecri.masked_mlp import MaskedMLPClassifier


@pytest.mark.parametrize("mode", ["independent", "blocks"])
def test_masked_mlp_fits_and_predicts(mode):
    rng = np.random.default_rng(4)
    X = rng.normal(size=(80, 8))
    y = (X[:, 0] + X[:, 1] > 0).astype(int)
    model = MaskedMLPClassifier(
        mask_mode=mode, pretrain_epochs=3, fine_tune_epochs=5, random_state=2
    ).fit(X, y)
    proba = model.predict_proba(X)
    assert proba.shape == (80, 2)
    assert np.isfinite(proba).all()
    assert np.allclose(proba.sum(axis=1), 1)


def test_masked_mlp_rejects_unknown_mask_mode():
    with pytest.raises(ValueError, match="mask_mode"):
        MaskedMLPClassifier(mask_mode="random").fit(np.ones((4, 2)), [0, 1, 0, 1])
