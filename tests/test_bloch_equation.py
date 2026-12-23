"""Tests for the Bloch RF, relaxation, and FID demo."""

from __future__ import annotations

import inspect
import json
import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import pytest

from fid_to_image.bloch_equation import (
    DEMO_SEED,
    FLIP_MAIN_DEG,
    FLIP_OTHER_DEG,
    HEADING,
    PD,
    RF_DURATION_S,
    RF_SAMPLES,
    T1_S,
    T2_S,
    TITLE_ZH,
    acquire_fid,
    acquire_recovery,
    acquire_rf_path,
    run_bloch,
)
from fid_to_image.fid_spectrum import B0_TESLA, F0_HZ, GAMMA_BAR_1H_HZ_PER_T, WATER_PPM
from fid_to_image.sequences import pulse_acquire

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "demo_outputs" / "bloch_equation"


@pytest.fixture(scope="module")
def bloch():
    return run_bloch(seed=42)


@pytest.fixture(scope="module")
def document():
    return json.loads((OUT / "bloch_equation.json").read_text())


def test_field_title_and_teaching_values():
    assert DEMO_SEED == 42
    assert TITLE_ZH == "Bloch 方程：射频翻转、弛豫和自由感应衰减"
    assert HEADING == "Bloch equation"
    assert GAMMA_BAR_1H_HZ_PER_T == 42_576_000.0
    assert B0_TESLA == 3.0
    assert abs(F0_HZ - 127_728_000.0) < 1e-6
    assert WATER_PPM == 4.70
    assert PD == 1.0
    assert T1_S == 1.0
    assert T2_S == 0.150
    assert FLIP_MAIN_DEG == 90.0
    assert FLIP_OTHER_DEG == 30.0
    assert RF_SAMPLES == 40
    seq = pulse_acquire(
        flip_deg=90.0,
        n_adc=512,
        adc_duration=0.256,
        rf_duration=RF_DURATION_S,
        b0_tesla=B0_TESLA,
    )
    ok, errors = seq.check_timing()
    assert ok, errors
    rf = seq.get_block(1).rf
    assert abs(float(rf.shape_dur) - RF_DURATION_S) < 1e-12
    assert abs(float(np.max(np.abs(rf.signal))) - 1250.0) < 1e-9


def test_rf_flip_tips_mz_into_the_transverse_plane(bloch):
    rf_90 = bloch["rf_90"]
    rf_30 = bloch["rf_30"]
    fid_90 = bloch["fid_90"]
    fid_30 = bloch["fid_30"]
    assert abs(fid_90["mz_after_rf"]) < 1e-6
    assert abs(fid_90["mxy_after_rf"] - 1.0) < 1e-6
    assert abs(fid_90["my_after_rf"] + 1.0) < 1e-6
    assert abs(fid_30["mz_after_rf"] - np.cos(np.deg2rad(30.0))) < 1e-6
    assert abs(fid_30["mxy_after_rf"] - 0.5) < 1e-6
    assert rf_90["n_subpulses"] == 40
    assert rf_90["mz_after"] < 0.002
    assert rf_90["mxy_after"] > 0.998
    assert abs(rf_30["mz_after"] - np.cos(np.deg2rad(30.0))) < 0.002
    assert abs(rf_30["mxy_after"] - 0.5) < 0.002
    assert rf_90["max_abs_path_error"] < 1e-3
    assert rf_30["max_abs_path_error"] < 1e-3
    assert rf_90["adc_match_max_abs"] == 0.0
    assert rf_30["adc_match_max_abs"] == 0.0
    # The rotation stays in the My–Mz plane.
    assert float(np.max(np.abs(rf_90["mx"]))) < 1e-5
    assert float(np.max(np.abs(rf_30["mx"]))) < 1e-5


def test_t1_recovery_and_t2_decay(bloch):
    rec_90 = bloch["recovery_90"]
    rec_30 = bloch["recovery_30"]
    fid_90 = bloch["fid_90"]
    fid_30 = bloch["fid_30"]
    assert rec_90["mz_after_rf"] < 1e-6
    assert rec_90["mz"][0] < 0.05
    assert rec_90["mz_end"] > 0.97
    assert rec_30["mz_after_rf"] == pytest.approx(np.cos(np.deg2rad(30.0)), abs=1e-6)
    assert rec_90["max_abs_mz_model_error"] < 1e-6
    assert rec_30["max_abs_mz_model_error"] < 1e-6
    assert rec_90["adc_match_max_abs"] == 0.0
    assert fid_90["max_abs_model_error"] < 1e-4
    assert fid_30["max_abs_model_error"] < 1e-4
    assert fid_90["adc_match_max_abs"] == 0.0
    assert fid_90["peak_hz"] == 0.0
    assert fid_30["peak_hz"] == 0.0
    assert abs(fid_90["first_sample_imag"]) < 1e-5
    assert fid_90["first_sample_real"] > 0.99
    assert fid_30["first_sample_real"] == pytest.approx(0.5, abs=0.01)
    # |Mxy| near t = T2 is near exp(−1) of the first sample, after the first-sample delay.
    assert fid_90["mxy_at_t2_over_first"] == pytest.approx(np.exp(-1.0), abs=0.01)
    mag = np.abs(fid_90["signal"])
    assert mag[0] > mag[-1]
    assert np.all(np.diff(mag) < 0.0)


def test_committed_seed42_outputs(bloch, document):
    assert document["seed"] == 42
    assert document["title_zh"] == TITLE_ZH
    assert document["heading"] == HEADING
    assert document["method"] == "bloch_rf_t1_t2_fid"
    assert document["simulation"]["engine"] == "MRzeroCore.isochromat_sim"
    assert document["simulation"]["backend"] == "pulseq_rs"
    assert document["simulation"]["gradients"] is False
    assert document["isochromat"]["T1_s"] == 1.0
    assert document["isochromat"]["T2_s"] == 0.15
    assert "Teaching values" in document["isochromat"]["T1_T2_note"]
    assert document["fid_90"]["peak_hz"] == 0.0
    assert document["fid_90"]["apodization"] == "none"
    assert document["fid_90"]["zero_filling"] == "none"
    assert abs(document["fid_90"]["first_sample_real"] - bloch["fid_90"]["first_sample_real"]) < 1e-6
    assert abs(document["fid_90"]["max_abs_model_error"] - bloch["fid_90"]["max_abs_model_error"]) < 1e-8
    assert abs(document["rf_flip"]["flip_90"]["mz_after"] - bloch["rf_90"]["mz_after"]) < 1e-7
    assert abs(document["recovery_90"]["mz_at_t1"] - bloch["recovery_90"]["mz_at_t1"]) < 1e-7
    assert document["fid_90"]["adc_match_max_abs"] == 0.0
    for name in (
        "bloch_sequence.png",
        "bloch_rf_flip.png",
        "bloch_relaxation.png",
        "bloch_fid_spectrum.png",
        "bloch_equation.json",
    ):
        file = OUT / name
        assert file.is_file()
        assert file.stat().st_size > 1000


def test_limits_are_stated_and_figures_are_named():
    import fid_to_image.bloch_equation as mod

    source = Path(mod.__file__).read_text()
    doc = (ROOT / "docs" / "bloch-equation.md").read_text()
    readme = (ROOT / "README.md").read_text()
    for text in (source, doc):
        assert "Educational simulation" not in text
        assert "not in-vivo" not in text
        assert "in vivo" not in text
        assert "literature values" not in text
        assert "已复现" not in text
        assert "clinical" not in text.lower()
        assert "patient" not in text.lower()
        assert "brain" not in text.lower()
        assert "scanner-validated" not in text
        assert "pull request" not in text.lower()
        assert "steady state" in text.lower() or "steady-state" in text.lower()
    assert TITLE_ZH in doc
    assert TITLE_ZH in readme
    assert "bloch-equation.md" in readme
    assert "run_bloch_equation_demo.py" in readme
    assert "teaching values" in doc
    assert "0.997536" in doc
    assert "0.628468" in doc
    assert "0.368198" in doc
    assert "1250" in doc
    assert "T2* was not simulated" in doc
    assert f"# {HEADING}" in doc
    for name in (
        "render_f1_sequence",
        "render_f2_rf_flip",
        "render_f3_relaxation",
        "render_f4_fid_spectrum",
    ):
        body = inspect.getsource(getattr(mod, name))
        assert "echo time" not in body.lower()
    fresh_rf = acquire_rf_path(flip_deg=90.0, seed=42)
    fresh_fid = acquire_fid(flip_deg=90.0, seed=42)
    fresh_rec = acquire_recovery(flip_deg=90.0, seed=42)
    assert fresh_rf["adc_match_max_abs"] == 0.0
    assert fresh_fid["peak_hz"] == 0.0
    assert fresh_rec["max_abs_mz_model_error"] < 1e-6
