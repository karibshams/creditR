"""Tests for Phase 4: Early Warning, Simulator, Monitoring, and Incremental Updater."""

import json
import shutil
from pathlib import Path

import pandas as pd

from src.early_warning import get_early_warning_watchlist
from src.features import load_application_dataset
from src.monitoring import compute_monitoring_drift, load_registry
from src.simulator import load_simulation_cohort, simulate_cutoff_economics
from src.updater import run_incremental_update, validate_incoming_dataframe


def test_early_warning_watchlist():
    watchlist, summary = get_early_warning_watchlist(risk_threshold=0.20, limit=50)
    assert summary["total_active_under_30dpd"] > 20000
    assert summary["flagged_high_risk"] > 0
    assert len(watchlist) <= 50
    assert (watchlist["hist_last_dpd"] < 30).all()


def test_simulator_economics():
    cohort = load_simulation_cohort()
    strict = simulate_cutoff_economics(cohort, pd_cutoff=0.10)
    loose = simulate_cutoff_economics(cohort, pd_cutoff=0.35)
    assert strict["approval_rate_pct"] < loose["approval_rate_pct"]
    assert strict["expected_loss_bdt"] < loose["expected_loss_bdt"]
    assert strict["total_ead_bdt"] > 0


def test_monitoring_drift_psi():
    drift = compute_monitoring_drift()
    assert drift["pd_psi"] >= 0.0
    assert drift["recent_count"] > 10000
    assert len(drift["feature_psi"]) == 4


def test_incremental_updater_validation_and_safe_promotion(tmp_path: Path):
    # Create isolated models_dir and incoming_dir so production models aren't mutated
    models_copy = tmp_path / "models"
    shutil.copytree("models", models_copy)
    incoming = tmp_path / "incoming"
    incoming.mkdir()

    # Empty incoming returns no_files
    res_empty = run_incremental_update(incoming_dir=incoming, models_dir=models_copy)
    assert res_empty["status"] == "no_files"

    # Valid incoming batch
    df_sample = load_application_dataset(mature_only=True).sample(n=300, random_state=7)
    validate_incoming_dataframe(df_sample)
    df_sample.to_parquet(incoming / "batch_01.parquet", index=False)

    res = run_incremental_update(incoming_dir=incoming, models_dir=models_copy)
    assert res["status"] in {"promoted", "kept_existing"}
    assert res["incoming_rows"] == 300
    reg = load_registry(models_copy)
    assert len(reg["history"]) == 2
