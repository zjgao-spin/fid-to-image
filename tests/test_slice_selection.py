"""Tests for the slice-selection demo."""

from __future__ import annotations

import inspect
import json
import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import pytest

from fid_to_image.fid_spectrum import B0_TESLA, F0_HZ, GAMMA_BAR_1H_HZ_PER_T, WATER_PPM
from fid_to_image.sequences import slice_select_excitation
from fid_to_image.slice_selection import (
    FWHM_TOLERANCE_M,
    N_Z,
    RF_DURATION_S,
    SLICE_THICKNESS_M,
    SLICE_THICKNESS_THIN_M,
    TIME_BW_PRODUCT,
    Z_MAX_M,
    profile_samples,
    run_slice_profile,
)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "demo_outputs" / "slice_selection"


@pytest.fixture(scope="module")
def main_run():
    return run_slice_profile(seed=42, slice_thickness_m=SLICE_THICKNESS_M)


@pytest.fixture(scope="module")
def thin_run():
    return run_slice_profile(seed=42, slice_thickness_m=SLICE_THICKNESS_THIN_M)


def test_field_and_bandwidth_definition():
    assert GAMMA_BAR_1H_HZ_PER_T == 42_576_000.0
    assert B0_TESLA == 3.0
    assert abs(F0_HZ - 127_728_000.0) < 1e-6
    assert WATER_PPM == 4.70
    bandwidth_hz = TIME_BW_PRODUCT / RF_DURATION_S
    assert abs(bandwidth_hz - 1562.5) < 1e-9
    g_hz_per_m = bandwidth_hz / SLICE_THICKNESS_M
    assert abs(g_hz_per_m / GAMMA_BAR_1H_HZ_PER_T - bandwidth_hz / (GAMMA_BAR_1H_HZ_PER_T * SLICE_THICKNESS_M)) < 1e-15
    assert abs(bandwidth_hz / g_hz_per_m - 0.010) < 1e-15


def test_sequence_is_a_symmetric_slice_select():
    seq, meta = slice_select_excitation(
        gamma_hz_per_t=GAMMA_BAR_1H_HZ_PER_T,
        b0_tesla=B0_TESLA,
    )
    ok, _errors = seq.check_timing()
    assert ok
    assert meta["n_rf"] == 256
    assert abs(meta["bandwidth_hz"] - 1562.5) < 1e-9
    assert abs(meta["predicted_thickness_m"] - 0.010) < 1e-12
    assert abs(meta["g_abs_T_per_m"] - (1562.5 / (GAMMA_BAR_1H_HZ_PER_T * 0.010))) < 1e-12
    assert abs(meta["rephaser_over_slice_select_area"] + 0.5) < 1e-12
    assert abs(meta["k_adc_per_m"] - meta["k_rf_center_per_m"]) < 1e-6
    assert abs(meta["k_rf_center_per_m"] - 0.5 * meta["gz_area_per_m"]) < 1e-4
    assert meta["rf_min_Hz"] < 0.0
    assert meta["rf_peak_Hz"] > 0.0
    assert meta["apodization"] == 0.0
    assert meta["center_pos"] == 0.5
    assert meta["time_rf_center_to_adc_s"] > 0.0
    refocus = np.asarray(seq.calculate_kspace(output_as_dict=True)["t_refocusing"])
    assert refocus.size == 0

    keys = list(seq.block_events)
    assert len(keys) == 3
    exc = seq.get_block(keys[0])
    reph = seq.get_block(keys[1])
    adc = seq.get_block(keys[2])
    assert exc.rf is not None and exc.gz is not None and exc.gx is None and exc.gy is None
    assert exc.adc is None
    assert exc.rf.use == "excitation"
    assert reph.rf is None and reph.gz is not None and reph.gx is None and reph.gy is None
    assert reph.adc is None
    assert adc.rf is None and adc.adc is not None and adc.gx is None and adc.gy is None and adc.gz is None
    assert exc.gz.amplitude > 0.0
    assert reph.gz.amplitude < 0.0
    assert abs(exc.rf.delay - (exc.gz.delay + exc.gz.rise_time)) < 1e-12
    assert abs(exc.gz.flat_time - RF_DURATION_S) < 1e-12

    _seq_thin, thin = slice_select_excitation(
        slice_thickness_m=SLICE_THICKNESS_THIN_M,
        gamma_hz_per_t=GAMMA_BAR_1H_HZ_PER_T,
        b0_tesla=B0_TESLA,
    )
    assert abs(thin["bandwidth_hz"] - meta["bandwidth_hz"]) < 1e-9
    assert abs(thin["g_abs_T_per_m"] / meta["g_abs_T_per_m"] - 2.0) < 1e-12
    assert abs(thin["predicted_thickness_m"] - 0.005) < 1e-12
    assert abs(thin["rephaser_over_slice_select_area"] + 0.5) < 1e-12
    assert abs(thin["k_adc_per_m"] - thin["k_rf_center_per_m"]) < 1e-6
    assert thin["gzr_rise_s"] > meta["gzr_rise_s"]


def test_main_profile_matches_nominal_width_and_is_not_flat(main_run):
    summary = main_run["summary"]
    meta = main_run["meta"]
    assert main_run["seed"] == 42
    assert main_run["z_m"].size == N_Z
    assert abs(float(main_run["z_m"][0]) + Z_MAX_M) < 1e-12
    assert abs(float(main_run["z_m"][-1]) - Z_MAX_M) < 1e-12
    assert abs(summary["fwhm_error_m"]) <= FWHM_TOLERANCE_M
    assert abs(summary["fwhm_m"] - 0.010) < FWHM_TOLERANCE_M
    assert summary["argmax_z_m"] == 0.0
    assert summary["symmetry_max_abs"] < 1e-4
    assert abs(summary["center_minus_t2_scale"]) < 1e-3
    assert abs(summary["subpulse_moment_per_m"] - meta["g_plateau_Hz_per_m"] * meta["rf_raster_s"]) < 1e-4
    assert abs(summary["subpulse_moment_per_m"] - 1.5625) < 1e-6
    # Nominal edge sits near half the center; a rectangle would be near 1 or near 0.
    edge_ratio = summary["magnitude_at_half_predicted"] / summary["center_magnitude"]
    assert 0.40 < edge_ratio < 0.60
    # Passband ripple: Δz/4 is below the center, and |Mxy| rises again before the edge.
    z_m = main_run["z_m"]
    magnitude = main_run["magnitude"]
    assert summary["magnitude_at_quarter_predicted"] / summary["center_magnitude"] < 0.97
    shoulder = magnitude[(z_m > 0.003) & (z_m < 0.004)]
    assert float(np.max(shoulder)) > 0.97
    assert summary["transition_10_90_m"] > 1.2e-3
    assert 0.10 < summary["sidelobe_peak_relative"] < 0.30
    assert 0.006 < summary["sidelobe_peak_z_m"] < 0.009
    assert summary["tail_max_relative"] < 0.05
    assert 10.0 < summary["phase_max_abs_deg"] < 40.0
    assert abs(meta["k_adc_per_m"] - meta["k_rf_center_per_m"]) < 1e-6


def test_doubling_gradient_halves_thickness(main_run, thin_run):
    assert abs(thin_run["meta"]["g_abs_T_per_m"] / main_run["meta"]["g_abs_T_per_m"] - 2.0) < 1e-12
    assert abs(thin_run["meta"]["bandwidth_hz"] - main_run["meta"]["bandwidth_hz"]) < 1e-9
    assert abs(thin_run["summary"]["fwhm_error_m"]) <= FWHM_TOLERANCE_M
    ratio = main_run["summary"]["fwhm_m"] / thin_run["summary"]["fwhm_m"]
    assert abs(ratio - 2.0) < 0.01
    assert thin_run["summary"]["fwhm_m"] < main_run["summary"]["fwhm_m"]
    assert 0.10 < thin_run["summary"]["sidelobe_peak_relative"] < 0.30
    assert thin_run["summary"]["sidelobe_peak_z_m"] < main_run["summary"]["sidelobe_peak_z_m"]
    assert abs(thin_run["meta"]["k_adc_per_m"] - thin_run["meta"]["k_rf_center_per_m"]) < 1e-6


def test_one_isochromat_matches_its_coil(main_run):
    samples = profile_samples(np.array([0.0, 0.0075]), slice_thickness_m=SLICE_THICKNESS_M, seed=42)
    z_m = main_run["z_m"]
    magnitude = main_run["magnitude"]
    assert abs(abs(samples[0]) - float(magnitude[np.argmin(np.abs(z_m))])) < 1e-5
    assert abs(abs(samples[1]) - float(np.interp(0.0075, z_m, magnitude))) < 1e-5


def test_committed_seed42_outputs(main_run, thin_run):
    document = json.loads((OUT / "slice_selection.json").read_text())
    assert document["seed"] == 42
    assert document["title_zh"] == "层面选择：射频脉冲和层面轮廓"
    assert document["tolerance_m"] == FWHM_TOLERANCE_M
    assert document["simulation"]["backend"] == "pulseq_rs"
    assert document["simulation"]["samples_slicesel"] == 256
    assert document["simulation"]["perfect_spoiling"] is False
    assert document["simulation"]["exact_trajectories"] is True
    assert document["simulation"]["mrzero_B0_Hz"] == 0.0
    assert "numpy.sinc" in document["bw_definition"]
    assert abs(document["rf"]["bandwidth_hz"] - 1562.5) < 1e-9
    assert abs(document["gradient"]["rephaser_over_slice_select_area"] + 0.5) < 1e-12
    assert abs(document["gradient"]["k_adc_per_m"] - document["gradient"]["k_rf_center_per_m"]) < 1e-6
    main = document["main"]["profile"]
    assert abs(main["fwhm_m"] - main_run["summary"]["fwhm_m"]) < 1e-9
    assert abs(main["fwhm_error_m"]) <= FWHM_TOLERANCE_M
    assert abs(main["sidelobe_peak_relative"] - main_run["summary"]["sidelobe_peak_relative"]) < 1e-6
    for stored, fresh in zip(main["landmark_magnitude"], main_run["summary"]["landmark_magnitude"]):
        assert abs(stored - fresh) < 1e-6
    thin = document["thickness_compare"]["twice_gz"]["profile"]
    assert abs(thin["fwhm_m"] - thin_run["summary"]["fwhm_m"]) < 1e-9
    assert abs(document["thickness_compare"]["g_ratio"] - 2.0) < 1e-12
    assert abs(document["thickness_compare"]["fwhm_ratio"] - 2.0) < 0.01
    for name in (
        "slice_selection_sequence.png",
        "slice_selection_profile.png",
        "slice_selection_thickness.png",
        "slice_selection.json",
    ):
        file = OUT / name
        assert file.is_file()
        assert file.stat().st_size > 1000


def test_figure_text_has_no_disclaimer_or_te_label():
    import fid_to_image.slice_selection as mod

    source = Path(mod.__file__).read_text()
    assert "Educational simulation" not in source
    assert "not in-vivo" not in source
    assert "in vivo" not in source
    assert "literature values" not in source
    assert "已复现" not in source
    for name in ("render_f1_sequence", "render_f2_profile", "render_f3_thickness"):
        body = inspect.getsource(getattr(mod, name))
        assert "TE" not in body
        assert "echo time" not in body.lower()
    doc = (ROOT / "docs" / "slice-selection.md").read_text()
    readme = (ROOT / "README.md").read_text()
    for text in (doc, readme):
        assert "Educational simulation" not in text
        assert "not in-vivo" not in text
        assert "in vivo" not in text
        assert "literature values" not in text
        assert "已复现" not in text
    assert "slice-selection.md" in readme
    assert "run_slice_selection_demo.py" in readme
    assert "It is not an echo time." in doc
    assert "1562.5" in doc
    assert "numpy.sinc" in doc
    assert "0.15" in doc
    assert "层面选择：射频脉冲和层面轮廓" in doc
