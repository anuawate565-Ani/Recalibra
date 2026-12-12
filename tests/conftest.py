"""Shared pytest fixtures."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification, make_regression

from app.config import get_app_config, get_settings


@pytest.fixture(autouse=True)
def _clear_config_caches():
    """Make sure cached settings never leak between tests."""
    get_settings.cache_clear()
    get_app_config.cache_clear()
    yield
    get_settings.cache_clear()
    get_app_config.cache_clear()


@pytest.fixture()
def clf_frame() -> pd.DataFrame:
    """Small binary classification frame with a missing value and a categorical column."""
    X, y = make_classification(
        n_samples=600, n_features=8, n_informative=5, n_redundant=1, random_state=0, flip_y=0.02
    )
    df = pd.DataFrame(X, columns=[f"f{i}" for i in range(8)])
    df["cat"] = np.random.default_rng(0).choice(["a", "b", "c"], size=len(df))
    df.loc[::25, "f1"] = np.nan
    df["target"] = y
    return df


@pytest.fixture()
def reg_frame() -> pd.DataFrame:
    """Small regression frame."""
    X, y = make_regression(n_samples=500, n_features=6, noise=10.0, random_state=0)
    df = pd.DataFrame(X, columns=[f"f{i}" for i in range(6)])
    df["target"] = y
    return df
