"""Tests for the frequency-encoding 1D projection demo."""

from __future__ import annotations

import inspect
import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import pytest

from fid_to_image.fid_spectrum import B0_TESLA, F0_HZ, GAMMA_BAR_1H_HZ_PER_T, fft_spectrum
from fid_to_image.frequency_encoding import (
    ALIAS_RODS,
    FOV_COMPARE_RODS,
    FOV_M,
    FOV_NARROW_M,
    MAIN_RODS,
    N_ADC,
    READOUT_SIGN,
    run_frequency_encode,
    wrap_fov,
)
from fid_to_image.frequency_encoding import fft_spectrum as fe_fft_spectrum
from fid_to_image.sequences import frequency_encode_readout

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def main_run():
    return run_frequency_encode(seed=42, rods=MAIN_RODS)


@pytest.fixture(scope="module")
def alias_run():
    return run_frequency_encode(seed=42, rods=ALIAS_RODS)


@pytest.fixture(scope="module")
def fov_wide_run():
    return run_frequency_encode(seed=42, rods=FOV_COMPARE_RODS, dwell_s=20e-6, fov_m=FOV_M)


@pytest.fixture(scope="module")
def fov_narrow_run():
    return run_frequency_encode(
        seed=42, rods=FOV_COMPARE_RODS, dwell_s=40e-6, fov_m=FOV_NARROW_M
    )


def test_fft_helper_matches_fid_spectrum():
    assert fe_fft_spectrum is fft_spectrum
    assert GAMMA_BAR_1H_HZ_PER_T == 42_576_000.0
    assert B0_TESLA == 3.0
    assert abs(F0_HZ - 127_728_000.0) < 1e-6
    assert READOUT_SIGN == -1.0


def test_rods_avoid_fov_edges():
    for rod in MAIN_RODS:
        assert abs(rod.x_m) < FOV_M / 2 - 1e-3
    extra = ALIAS_RODS[-1]
    assert extra.x_m == 0.10
    assert extra.pd == 0.85
    assert abs(wrap_fov(extra.x_m, FOV_M) - (0.10 - 0.16)) < 1e-12
    outside = FOV_COMPARE_RODS[-1]
    assert outside.x_m == 0.06
    assert abs(wrap_fov(outside.x_m, FOV_NARROW_M) - (0.06 - 0.08)) < 1e-12
    for rod in FOV_COMPARE_RODS:
        assert abs(abs(rod.x_m) - FOV_NARROW_M / 2) > 1e-3
    assert all(rod.t2_s == 0.150 for rod in ALIAS_RODS + FOV_COMPARE_RODS)


def test_sequence_timing_and_fov_formula():
    seq, meta = frequency_encode_readout(
        gamma_hz_per_t=GAMMA_BAR_1H_HZ_PER_T,
        b0_tesla=B0_TESLA,
    )
    ok, _errors = seq.check_timing()
    assert ok
    bandwidth_hz = 1.0 / 20e-6
    g_abs = bandwidth_hz / (GAMMA_BAR_1H_HZ_PER_T * 0.16)
    assert abs(meta["g_abs_T_per_m"] - g_abs) / g_abs < 1e-12
    assert abs(bandwidth_hz / (GAMMA_BAR_1H_HZ_PER_T * g_abs) - 0.16) < 1e-12
    assert abs(meta["pixel_bandwidth_hz"] - bandwidth_hz / N_ADC) < 1e-9
    assert abs(meta["pixel_bandwidth_hz"] - 390.625) < 1e-9
    assert meta["readout_sign"] == -1.0
    assert abs(meta["kx_mid_adc_per_m"]) < 1e-6

    keys = list(seq.block_events)
    assert len(keys) == 3
    rf_block = seq.get_block(keys[0])
    pre = seq.get_block(keys[1])
    read = seq.get_block(keys[2])
    assert rf_block.rf is not None and rf_block.gx is None and rf_block.adc is None
    assert pre.gx is not None and pre.adc is None and pre.rf is None
    assert pre.gy is None and pre.gz is None
    assert read.gx is not None and read.adc is not None and read.rf is None
    assert read.gy is None and read.gz is None
    assert pre.gx.amplitude * read.gx.amplitude < 0
    assert read.gx.amplitude < 0
    assert abs(pre.gx.area + 0.5 * read.gx.area) <= 1e-6 * abs(read.gx.area)
    assert abs(read.gx.amplitude / GAMMA_BAR_1H_HZ_PER_T + g_abs) / g_abs < 1e-9
    assert read.adc.num_samples == N_ADC
    assert abs(read.adc.dwell - 20e-6) < 1e-15
    assert abs(read.adc.delay - read.gx.rise_time) < 1e-12
    assert abs(read.adc.dwell * N_ADC - read.gx.flat_time) < 1e-9
    assert abs(rf_block.rf.shape_dur - 200e-6) < 1e-12
    assert rf_block.rf.use == "excitation"
    flip = 2.0 * np.pi * float(np.real(rf_block.rf.signal[0])) * float(rf_block.rf.shape_dur)
    assert abs(flip - np.pi / 2) < 1e-8
    refocus = np.asarray(seq.calculate_kspace(output_as_dict=True)["t_refocusing"])
    assert refocus.size == 0

    _seq_n, narrow = frequency_encode_readout(
        dwell_s=40e-6,
        fov_m=0.08,
        gamma_hz_per_t=GAMMA_BAR_1H_HZ_PER_T,
        b0_tesla=B0_TESLA,
    )
    assert abs(narrow["g_abs_T_per_m"] - meta["g_abs_T_per_m"]) / meta["g_abs_T_per_m"] < 1e-12
    assert abs(narrow["fov_m"] - 0.5 * meta["fov_m"]) < 1e-12
    assert abs(narrow["bandwidth_hz"] - 0.5 * meta["bandwidth_hz"]) < 1e-6
    assert abs(narrow["pixel_bandwidth_hz"] - 0.5 * meta["pixel_bandwidth_hz"]) < 1e-9
    assert abs(narrow["pixel_bandwidth_hz"] - 195.3125) < 1e-9
    assert abs(narrow["readout_amplitude_Hz_per_m"] - meta["readout_amplitude_Hz_per_m"]) < 1e-6


def test_main_rod_positions(main_run):
    by_name = {rod["name"]: rod for rod in main_run["rods"]}
    assert abs(by_name["x_-4cm"]["x_reconstructed_m"] - (-0.04)) < 1e-5
    assert abs(by_name["x_0cm"]["x_reconstructed_m"]) < 1e-5
    assert abs(by_name["x_+3cm"]["x_reconstructed_m"] - 0.03) < 1e-5
    assert main_run["max_abs_error"] < 1e-3
    assert main_run["gradient_moment_max_abs"] > 0.0
    assert main_run["signal"].dtype == np.complex128
    for rod in main_run["rods"]:
        assert rod["mrzero_B0_Hz"] == 0.0
        assert abs(rod["x_reconstructed_m"] - rod["x_m"]) < 1e-5


def test_spatial_alias_wraps_to_minus_6cm(alias_run, main_run):
    extra = next(rod for rod in alias_run["rods"] if rod["name"] == "x_+10cm")
    assert abs(extra["x_wrapped_m"] - (-0.06)) < 1e-12
    assert abs(extra["x_reconstructed_m"] - (-0.06)) < 1e-5
    assert alias_run["max_abs_error"] < 1e-3
    j_alias = int(np.argmin(np.abs(alias_run["x_m"] - (-0.06))))
    j_main = int(np.argmin(np.abs(main_run["x_m"] - (-0.06))))
    assert alias_run["magnitude"][j_alias] > 10.0 * main_run["magnitude"][j_main]
    # The other three rods stay on their prescribed coordinates.
    by_name = {rod["name"]: rod for rod in alias_run["rods"]}
    assert abs(by_name["x_-4cm"]["x_reconstructed_m"] - (-0.04)) < 1e-5
    assert abs(by_name["x_0cm"]["x_reconstructed_m"]) < 1e-5
    assert abs(by_name["x_+3cm"]["x_reconstructed_m"] - 0.03) < 1e-5


def test_half_fov_wraps_plus_6cm_to_minus_2cm(fov_wide_run, fov_narrow_run):
    assert abs(fov_wide_run["meta"]["g_abs_T_per_m"] - fov_narrow_run["meta"]["g_abs_T_per_m"]) < 1e-12
    wide = next(rod for rod in fov_wide_run["rods"] if rod["name"] == "x_+6cm")
    narrow = next(rod for rod in fov_narrow_run["rods"] if rod["name"] == "x_+6cm")
    assert abs(wide["x_reconstructed_m"] - 0.06) < 1e-5
    assert abs(narrow["x_wrapped_m"] - (-0.02)) < 1e-12
    assert abs(narrow["x_reconstructed_m"] - (-0.02)) < 1e-5
    stayed = next(rod for rod in fov_narrow_run["rods"] if rod["name"] == "x_+3cm")
    assert abs(stayed["x_reconstructed_m"] - 0.03) < 1e-5
    center = next(rod for rod in fov_narrow_run["rods"] if rod["name"] == "x_0cm")
    assert abs(center["x_reconstructed_m"]) < 1e-5
    assert fov_narrow_run["max_abs_error"] < 1e-3
    assert abs(fov_narrow_run["meta"]["fov_m"] - 0.08) < 1e-12
    assert abs(fov_narrow_run["meta"]["pixel_bandwidth_hz"] - (25_000.0 / 128.0)) < 1e-9


def test_figure_text_has_no_disclaimer_or_te_label():
    import fid_to_image.frequency_encoding as mod

    source = Path(mod.__file__).read_text()
    assert "Educational simulation" not in source
    assert "not in-vivo" not in source
    assert "literature values" not in source
    for name in (
        "render_f1_sequence",
        "render_f2_frequency_to_position",
        "render_f3_kspace",
        "render_f4_fov",
        "render_f5_alias",
    ):
        body = inspect.getsource(getattr(mod, name))
        assert "TE" not in body
        assert "echo time" not in body.lower()
    doc = (ROOT / "docs" / "frequency-encoding.md").read_text()
    assert "Educational simulation" not in doc
    assert "not in-vivo" not in doc
    assert "literature values" not in doc
