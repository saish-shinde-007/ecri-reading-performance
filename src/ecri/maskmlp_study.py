"""The MaskMLP comparison (T32), shared by `ecri maskmlp` and the gate.

Three questions, each on identical folds: does MaskMLP beat logistic (the
project's reference), does it beat a plain MLP, and does pre-training add
anything over the same network trained without it (the ablation)?
"""

from __future__ import annotations

import pandas as pd

from . import evaluate, split
from .models import zoo

NAMES = ("logistic", "mlp", "masked_mlp", "masked_mlp_blocks", "masked_mlp_nopretrain")
PRETRAINED = ("masked_mlp", "masked_mlp_blocks")
ABLATION = "masked_mlp_nopretrain"


def pretraining_effects(
    results: dict[str, evaluate.CVResult], *, n_boot: int, seed: int
) -> dict[str, evaluate.Comparison]:
    """Each pre-trained variant minus the same network without pre-training."""
    return {
        name: evaluate.paired_bootstrap(results[name], results[ABLATION], n_boot=n_boot, seed=seed)
        for name in PRETRAINED
    }


def diagnostics(frame: pd.DataFrame, target: str, *, seed: int) -> dict[str, dict]:
    """Fit each pre-trained variant once on every labelled student.

    Reports whether pre-training collapsed the encoder (mean cosine between
    different students' embeddings near 1) and which inputs the block variant
    found going missing together.
    """
    X, y, _ = split.features_and_target(frame, target)
    out: dict[str, dict] = {}
    for name in PRETRAINED:
        pipeline = zoo.build(name, X, seed=seed)
        pipeline.fit(X, y)
        clf = pipeline.named_steps["clf"]
        columns = [str(c) for c in pipeline.named_steps["pre"].get_feature_names_out()]
        out[name] = {
            "pair_cosine": float(clf.pair_cosine_),
            "pretrain_loss_first": float(clf.pretrain_loss_[0]),
            "pretrain_loss_last": float(clf.pretrain_loss_[-1]),
            "blocks": [[columns[i] for i in block] for block in clf.blocks_ if len(block) > 1],
        }
    return out
