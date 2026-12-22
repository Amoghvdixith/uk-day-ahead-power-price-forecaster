"""Tests for the Diebold-Mariano test. Made-up errors, used only for testing."""
import numpy as np
import pandas as pd

from evaluation.report import diebold_mariano


def errors(gain):
    rng = np.random.default_rng(1)
    model = pd.Series(rng.normal(10, 2, 300))
    return model + gain + rng.normal(0, 2, 300), model


def test_clear_improvement_is_significant():
    gain, stat, p = diebold_mariano(*errors(1.0))
    assert gain > 0 and stat > 3 and p < 0.001


def test_a_worse_model_is_not_significant():
    naive, model = errors(1.0)
    assert diebold_mariano(model, naive)[2] > 0.99


def test_no_real_difference_is_rarely_significant():
    rng = np.random.default_rng(2)
    p = [diebold_mariano(pd.Series(rng.normal(size=300)), pd.Series(rng.normal(size=300)))[2] for _ in range(200)]
    assert np.mean(np.array(p) < 0.05) < 0.11
