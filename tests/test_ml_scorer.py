"""Tests for the buildability classifier and feature extractor."""

from __future__ import annotations

import numpy as np
import pytest

from synbio_buildcheck.ml_scorer import (
    FEATURE_NAMES,
    N_FEATURES,
    BuildabilityModel,
    extract_features,
    generate_training_set,
    train_model,
)


def _seq(length: int = 300, gc: float = 0.5) -> str:
    """Deterministic pseudo-random sequence at a target GC fraction."""
    rng = np.random.default_rng(abs(hash((length, round(gc, 3))) % (2**31)))
    bases = np.array(list("ACGT"))
    probs = np.array([(1 - gc) / 2, (1 - gc) / 2, gc / 2, gc / 2])
    return "".join(rng.choice(bases, size=length, p=probs))


def _stat(seq: str) -> str:
    """A short substring statistically indistinguishable from random (no repeats)."""
    return seq


def test_feature_count():
    assert N_FEATURES == 24
    assert len(FEATURE_NAMES) == 24
    feats = extract_features(_seq())
    assert feats.shape == (24,)


def test_feature_names_unique():
    assert len(set(FEATURE_NAMES)) == len(FEATURE_NAMES)


def test_gc_feature_matches_manual():
    seq = "GC" * 150
    feats = extract_features(seq)
    assert feats[0] == pytest.approx(1.0)
    assert feats[23] == pytest.approx(0.5)


def test_homopolymer_feature():
    seq = "ACGT" * 20 + "A" * 12 + "ACGT" * 20
    feats = extract_features(seq)
    assert feats[4] >= 12


def test_restriction_site_feature_counts():
    seq = "ACGT" * 20 + "GGTCTC" + "ACGT" * 20
    feats = extract_features(seq)
    assert feats[20] >= 1


def test_sd_motif_feature():
    seq = "ACGT" * 20 + "TAAGGAG" + "ACGT" * 20
    feats = extract_features(seq)
    assert feats[21] >= 1


def test_features_finite():
    feats = extract_features(_seq(400, 0.45))
    assert np.all(np.isfinite(feats))


def test_generate_training_set_shape():
    df = generate_training_set(n=80, seed=7)
    assert len(df) == 80
    for name in FEATURE_NAMES:
        assert name in df.columns
    assert "label" in df.columns
    assert set(df["label"].unique()) <= {0, 1}


def test_generate_training_set_deterministic():
    a = generate_training_set(n=40, seed=11)
    b = generate_training_set(n=40, seed=11)
    assert a.equals(b)


def test_train_and_score(tmp_path):
    df = generate_training_set(n=600, seed=42)
    csv = tmp_path / "bench.csv"
    df.to_csv(csv, index=False)

    model = train_model(csv, seed=42)
    assert isinstance(model, BuildabilityModel)
    assert 0.5 < model.val_auc <= 1.0
    assert model.train_auc >= model.val_auc - 0.05

    prob, top = model.score(_seq(300, 0.5))
    assert 0.0 <= prob <= 1.0
    assert len(top) == 10
    assert all(isinstance(name, str) and isinstance(val, float) for name, val in top)
    # attributions sorted descending
    vals = [v for _, v in top]
    assert vals == sorted(vals, reverse=True)


def test_model_save_load_roundtrip(tmp_path):
    df = generate_training_set(n=400, seed=3)
    csv = tmp_path / "b.csv"
    df.to_csv(csv, index=False)
    model = train_model(csv, seed=3)

    path = tmp_path / "m.joblib"
    model.save(path)
    loaded = BuildabilityModel.load(path)
    p1, _ = model.score(_seq(250, 0.55))
    p2, _ = loaded.score(_seq(250, 0.55))
    assert p1 == pytest.approx(p2)
    assert loaded.feature_names == FEATURE_NAMES


def test_train_rejects_missing_columns(tmp_path):
    csv = tmp_path / "bad.csv"
    csv.write_text("gc_pct,label\n0.5,1\n0.4,0\n")
    with pytest.raises(ValueError, match="missing required columns"):
        train_model(csv)


def test_train_rejects_single_class(tmp_path):
    df = generate_training_set(n=50, seed=5)
    df["label"] = 1
    csv = tmp_path / "one.csv"
    df.to_csv(csv, index=False)
    with pytest.raises(ValueError, match="both classes"):
        train_model(csv)
