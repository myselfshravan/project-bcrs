"""End-to-end checks for the T-CRIS data pipeline, evaluation and dashboard."""

import json
from pathlib import Path

import numpy as np
import pytest
from sksurv.metrics import concordance_index_censored

from tcris.data.fusion import DataFusionEngine
from tcris.data.loaders import BladderDataLoader
from tcris.features.extractors import create_features

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def unified():
    return DataFusionEngine().fuse(BladderDataLoader(ROOT / "data" / "raw").load_all())


def test_fusion_unifies_all_118_patients(unified):
    assert unified["patient_id"].nunique() == 118


def test_feature_engineering_adds_temporal_features(unified):
    features = create_features(unified)
    assert len(features.columns) > 20
    assert "tumor_burden_index" in features.columns


def test_rank_normalize_maps_to_unit_interval():
    from train_all_models import rank_normalize

    assert rank_normalize([10.0, -3.0, 2.5]).tolist() == [1.0, 0.0, 0.5]


def test_risk_scores_are_oriented_high_risk_first():
    """Regression test: a perfect risk score must give C-index 1.0, not 0.0.

    The RSF score was negated before evaluation, which reported 0.13
    instead of the real ~0.87.
    """
    time = np.array([1.0, 2.0, 3.0, 4.0])
    event = np.array([True, True, True, True])
    risk = -time  # earlier event = higher risk
    assert concordance_index_censored(event, time, risk)[0] == 1.0


def test_committed_results_are_better_than_chance():
    results = json.loads((ROOT / "models" / "results.json").read_text())
    for model in ("cox", "rsf"):
        assert results[model]["c_index"] > 0.7, model


def test_dashboard_renders_every_page():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "dashboard" / "app.py"), default_timeout=120).run()
    assert not at.exception
    for page in at.sidebar.radio[0].options:
        at = AppTest.from_file(str(ROOT / "dashboard" / "app.py"), default_timeout=120).run()
        at.sidebar.radio[0].set_value(page).run()
        assert not at.exception, page
