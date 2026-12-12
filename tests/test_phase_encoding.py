"""Tests for the Cartesian phase-encoding demo."""

from __future__ import annotations

import inspect
import json
import math
import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import pypulseq as pp
import pytest

from fid_to_image.fid_spectrum import B0_TESLA, F0_HZ, GAMMA_BAR_1H_HZ_PER_T, WATER_PPM
from fid_to_image.frequency_encoding import READOUT_SIGN, wrap_fov
from fid_to_image.phase_encoding import (
    ALIAS_REGIONS,
    COM_MARGIN_M,
    FOV_X_M,
    FOV_Y_M,
    FOV_Y_NARROW_M,
    MAIN_REGIONS,
    MODEL_REL_ERROR_MAX,
    N_PHASE,
    N_READ,
    NYQUIST_PER_M,
    PHASE_PROBES,
    POSITION_TOLERANCE_M,
    RECOVERY_S,
    SAMPLE_SPACING_M,
    T1_PLACEHOLDER_S,
    bright_pixel_count,
    half_extents_m,
    magnitude_com,
    one_line_localization,
    region_isochromats,
    run_phase_encode,
    run_reference_spin,
)
from fid_to_image.sequences import phase_encode_cartesian, phase_encode_ordinates

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "demo_outputs" / "phase_encoding"


@pytest.fixture(scope="module")
def main_run():
    return run_phase_encode(seed=42, regions=MAIN_REGIONS)


@pytest.fixture(scope="module")
def alias_run():
    return run_phase_encode(seed=42, regions=ALIAS_REGIONS)


@pytest.fixture(scope="module")
def fov_narrow_run():
    return run_phase_encode(seed=42, regions=MAIN_REGIONS, fov_y_m=FOV_Y_NARROW_M)


@pytest.fixture(scope="module")
def phase_runs():
    return [
        run_reference_spin(name=name, x_m=x_m, y_m=y_m, seed=42)
        for name, x_m, y_m in PHASE_PROBES
    ]


def test_field_and_ky_formula():
    assert GAMMA_BAR_1H_HZ_PER_T == 42_576_000.0
    assert B0_TESLA == 3.0
    assert abs(F0_HZ - 127_728_000.0) < 1e-6
    assert WATER_PPM == 4.70
    assert READOUT_SIGN == -1.0
    assert NYQUIST_PER_M == 1.0e9
    assert SAMPLE_SPACING_M == 0.0025
    ky = phase_encode_ordinates(N_PHASE, FOV_Y_M)
    assert ky.shape == (N_PHASE,)
    assert abs(ky[0] - 96.875) < 1e-12
    assert abs(ky[-1] - (-96.875)) < 1e-12
    assert abs((ky[1] - ky[0]) - (-1.0 / FOV_Y_M)) < 1e-12
    assert abs(0.5 * (ky[N_PHASE // 2 - 1] + ky[N_PHASE // 2])) < 1e-12
    assert np.all(np.diff(ky) < 0)
    narrow = phase_encode_ordinates(N_PHASE, FOV_Y_NARROW_M)
    assert abs(narrow[0] / ky[0] - 2.0) < 1e-12
    assert abs(narrow[1] - narrow[0] - (-1.0 / FOV_Y_NARROW_M)) < 1e-12
    assert abs(FOV_Y_M / N_PHASE - 0.005) < 1e-12
    assert abs(FOV_Y_NARROW_M / N_PHASE - 0.0025) < 1e-12
    assert abs((FOV_Y_NARROW_M / N_PHASE) / (FOV_Y_M / N_PHASE) - 0.5) < 1e-12
    assert math.exp(-RECOVERY_S / T1_PLACEHOLDER_S) < 1e-6


def test_phantom_is_filled_water_shapes():
    by_name = {region.name: region for region in ALIAS_REGIONS}
    disk = by_name["disk"]
    ellipse = by_name["ellipse"]
    bar = by_name["bar"]
    alias = by_name["alias_disk"]
    assert disk.kind == "disk" and disk.pd == 1.00 and disk.radius_m == 0.0125
    assert disk.x_m == -0.050 and disk.y_m == -0.020
    assert ellipse.kind == "ellipse" and ellipse.pd == 0.55
    assert ellipse.semi_x_m == 0.012 and ellipse.semi_y_m == 0.0175
    assert ellipse.semi_y_m > ellipse.semi_x_m
    assert bar.kind == "rectangle" and bar.pd == 0.80
    assert bar.width_m == 0.040 and bar.height_m == 0.015
    assert bar.width_m > bar.height_m
    assert bar.x_m == 0.005 and bar.y_m == 0.060
    assert alias.kind == "disk" and alias.pd == 0.70 and alias.radius_m == 0.010
    assert alias.x_m == 0.065 and alias.y_m == 0.100
    counts = {"disk": 81, "ellipse": 103, "bar": 119, "alias_disk": 49}
    for region in ALIAS_REGIONS:
        spins = region_isochromats(region)
        assert len(spins) == counts[region.name]
        assert abs(np.mean([spin.x_m for spin in spins]) - region.x_m) < 1e-12
        assert abs(np.mean([spin.y_m for spin in spins]) - region.y_m) < 1e-12
        assert all(spin.pd == region.pd for spin in spins)
        assert all(spin.t2_s == 0.150 for spin in spins)
        assert region.x_m != region.y_m
    # The bar is outside ±4 cm and inside ±8 cm. The alias disk is outside ±8 cm.
    assert abs(bar.y_m) > FOV_Y_NARROW_M / 2
    assert abs(bar.y_m) + 0.5 * bar.height_m < FOV_Y_M / 2
    assert abs(alias.y_m) - alias.radius_m > FOV_Y_M / 2
    assert abs(disk.y_m) + disk.radius_m < FOV_Y_NARROW_M / 2
    assert abs(ellipse.y_m) + ellipse.semi_y_m < FOV_Y_NARROW_M / 2
    assert abs(wrap_fov(alias.y_m, FOV_Y_M) - (0.10 - 0.16)) < 1e-12
    assert abs(wrap_fov(bar.y_m, FOV_Y_NARROW_M) - (0.06 - 0.08)) < 1e-12
    # Wrapped shapes do not land on each other.
    landings = []
    for region, fov in (
        (disk, FOV_Y_M),
        (ellipse, FOV_Y_M),
        (bar, FOV_Y_M),
        (alias, FOV_Y_M),
        (disk, FOV_Y_NARROW_M),
        (ellipse, FOV_Y_NARROW_M),
        (bar, FOV_Y_NARROW_M),
    ):
        hx, hy = half_extents_m(region)
        cy = wrap_fov(region.y_m, fov)
        landings.append((region.x_m - hx, region.x_m + hx, cy - hy, cy + hy, fov))
    for i, a in enumerate(landings):
        for b in landings[i + 1 :]:
            if a[4] != b[4]:
                continue
            separated = a[1] <= b[0] or b[1] <= a[0] or a[3] <= b[2] or b[3] <= a[2]
            assert separated


def test_sequence_steps_gy_before_the_readout():
    seq, meta = phase_encode_cartesian(
        gamma_hz_per_t=GAMMA_BAR_1H_HZ_PER_T,
        b0_tesla=B0_TESLA,
    )
    ok, _errors = seq.check_timing()
    assert ok
    bandwidth_hz = 1.0 / 20e-6
    g_abs = bandwidth_hz / (GAMMA_BAR_1H_HZ_PER_T * FOV_X_M)
    assert abs(meta["g_abs_T_per_m"] - g_abs) / g_abs < 1e-12
    assert abs(meta["pixel_bandwidth_hz"] - 1562.5) < 1e-9
    assert abs(meta["delta_ky_per_m"] - (-1.0 / FOV_Y_M)) < 1e-12
    assert abs(meta["delta_y_m"] - FOV_Y_M / N_PHASE) < 1e-12
    assert abs(meta["delta_y_m"] - 0.005) < 1e-12
    assert abs(meta["delta_x_m"] - 0.005) < 1e-12
    assert abs(meta["kx_mid_adc_per_m"]) < 1e-6
    assert meta["readout_sign"] == -1.0
    assert meta["recovery_s"] == 15.0
    assert meta["n_read"] == N_READ and meta["n_phase"] == N_PHASE
    assert abs(meta["gy_steps"][0]["amplitude_mT_per_m"] - 16.252449401406558) < 1e-9
    assert abs(meta["gy_steps"][-1]["amplitude_mT_per_m"] + meta["gy_steps"][0]["amplitude_mT_per_m"]) < 1e-9
    assert abs(meta["gy_duration_s"] - 280e-6) < 1e-12
    for step in meta["gy_steps"]:
        # pypulseq amplitude is Hz/m, so the trapezoid area is (γ/2π) ∫ Gy dt.
        area = float(step["amplitude_Hz_per_m"]) * (
            0.5 * float(step["rise_s"]) + float(step["flat_s"]) + 0.5 * float(step["fall_s"])
        )
        scale = max(abs(float(step["ky_per_m"])), 1.0)
        assert abs(area - float(step["ky_per_m"])) / scale < 1e-6
        assert abs(float(step["area_per_m"]) - float(step["ky_per_m"])) / scale < 1e-6

    keys = list(seq.block_events)
    assert len(keys) == 5 * N_PHASE
    areas = []
    for index in range(N_PHASE):
        rf, gy, pre, read, delay = (seq.get_block(keys[5 * index + slot]) for slot in range(5))
        assert rf.rf is not None and rf.gx is None and rf.gy is None and rf.gz is None
        assert rf.adc is None and rf.rf.use == "excitation"
        assert gy.gy is not None and gy.gx is None and gy.gz is None and gy.rf is None and gy.adc is None
        assert pre.gx is not None and pre.gy is None and pre.gz is None and pre.adc is None
        assert read.gx is not None and read.adc is not None and read.gy is None and read.gz is None
        assert delay.rf is None and delay.gx is None and delay.gy is None and delay.gz is None
        assert delay.adc is None
        assert abs(pp.calc_duration(delay) - 15.0) < 1e-9
        assert read.gx.amplitude < 0
        assert pre.gx.amplitude > 0
        assert abs(pre.gx.area + 0.5 * read.gx.area) <= 1e-6 * abs(read.gx.area)
        assert abs(read.adc.dwell - 20e-6) < 1e-15
        assert read.adc.num_samples == N_READ
        areas.append(float(gy.gy.area))
    assert areas[0] > 0 and areas[-1] < 0
    assert abs(areas[0] - 96.875) < 1e-9
    assert abs(areas[-1] - (-96.875)) < 1e-9
    assert abs(areas[0] - areas[1] - (1.0 / FOV_Y_M)) < 1e-9
    refocus = np.asarray(seq.calculate_kspace(output_as_dict=True)["t_refocusing"])
    assert refocus.size == 0

    _seq_n, narrow = phase_encode_cartesian(
        fov_y_m=FOV_Y_NARROW_M,
        gamma_hz_per_t=GAMMA_BAR_1H_HZ_PER_T,
        b0_tesla=B0_TESLA,
    )
    assert abs(narrow["g_abs_T_per_m"] - meta["g_abs_T_per_m"]) / meta["g_abs_T_per_m"] < 1e-12
    assert abs(narrow["readout_amplitude_Hz_per_m"] - meta["readout_amplitude_Hz_per_m"]) < 1e-6
    assert abs(narrow["delta_ky_per_m"] / meta["delta_ky_per_m"] - 2.0) < 1e-12
    assert abs(narrow["delta_y_m"] - 0.0025) < 1e-12
    assert abs(narrow["delta_y_m"] / meta["delta_y_m"] - 0.5) < 1e-12
    assert abs(narrow["ky_first_per_m"] - 193.75) < 1e-9
    assert abs(narrow["gy_steps"][0]["area_per_m"] / meta["gy_steps"][0]["area_per_m"] - 2.0) < 1e-12
    assert abs(narrow["gy_steps"][0]["amplitude_mT_per_m"] - 23.95097806523072) < 1e-9
    assert narrow["fov_x_m"] == meta["fov_x_m"]


def _assert_centers(result, expectations):
    by_name = {region["name"]: region for region in result["regions"]}
    for name, x_m, y_m in expectations:
        region = by_name[name]
        assert abs(region["x_reconstructed_m"] - x_m) < POSITION_TOLERANCE_M
        assert abs(region["y_reconstructed_m"] - y_m) < POSITION_TOLERANCE_M
        assert region["mrzero_B0_Hz"] == 0.0
        assert abs(region["sample_com_x_m"] - region["x_m"]) < 1e-12
        assert abs(region["sample_com_y_m"] - region["y_m"]) < 1e-12


def test_shapes_reconstruct_at_prescribed_centers(main_run):
    assert main_run["seed"] == 42
    assert main_run["signal"].shape == (N_PHASE, N_READ)
    assert main_run["signal"].dtype == np.complex128
    assert main_run["image"].shape == main_run["signal"].shape
    assert main_run["n_isochromats"] == 81 + 103 + 119
    assert main_run["max_rel_error"] < MODEL_REL_ERROR_MAX
    assert main_run["ky_area_max_abs_error"] < 1e-3
    assert abs(main_run["meta"]["kx_mid_adc_per_m"]) < 1e-6
    assert abs(main_run["meta"]["delta_y_m"] - 0.005) < 1e-12
    assert np.all(np.diff(main_run["ky_line_per_m"]) < 0)
    prescribed = phase_encode_ordinates(N_PHASE, FOV_Y_M)
    assert np.max(np.abs(main_run["ky_line_per_m"] - prescribed)) < 1e-3
    assert np.max(np.abs(main_run["ky_line_per_m"] - main_run["ky_area_per_m"])) < 1e-3
    _assert_centers(
        main_run,
        (
            ("disk", -0.050, -0.020),
            ("ellipse", 0.040, 0.015),
            ("bar", 0.005, 0.060),
        ),
    )
    disk = next(region for region in main_run["regions"] if region["name"] == "disk")
    bar = next(region for region in main_run["regions"] if region["name"] == "bar")
    assert (
        bright_pixel_count(
            main_run["x_m"],
            main_run["y_m"],
            main_run["magnitude"],
            disk["x_m"],
            disk["y_m"],
            disk["radius_m"] + COM_MARGIN_M,
            disk["radius_m"] + COM_MARGIN_M,
        )
        >= 4
    )
    assert (
        bright_pixel_count(
            main_run["x_m"],
            main_run["y_m"],
            main_run["magnitude"],
            bar["x_m"],
            bar["y_m"],
            0.5 * bar["width_m"] + COM_MARGIN_M,
            0.5 * bar["height_m"] + COM_MARGIN_M,
        )
        >= 6
    )
    column = one_line_localization(
        main_run["signal"],
        main_run["x_m"],
        main_run["y_m"],
        x_expected_m=disk["x_m"],
        y_expected_m=disk["y_m"],
        dwell_s=main_run["meta"]["dwell_s"],
        g_abs_t_per_m=main_run["meta"]["g_abs_T_per_m"],
        fov_y_m=main_run["meta"]["fov_y_m"],
        name="disk",
    )
    assert column["one_line_max_over_min"] < 1.01
    assert column["full_max_over_min"] > 20.0
    assert abs(column["y_at_max_m"] - (-0.020)) < POSITION_TOLERANCE_M


def test_phase_matches_ky_times_y(phase_runs):
    assert [probe["phase"]["name"] for probe in phase_runs] == ["probe_y+4", "probe_y-2.5"]
    slopes = []
    for probe in phase_runs:
        phase = probe["phase"]
        assert phase["x_m"] == 0.0
        assert phase["max_abs_phase_error_rad"] < 1e-4
        assert abs(phase["slope_rad_m"] - phase["expected_slope_rad_m"]) < 1e-6
        assert abs(phase["expected_slope_rad_m"] - (-2.0 * np.pi * phase["y_m"])) < 1e-12
        assert probe["max_rel_error"] < MODEL_REL_ERROR_MAX
        slopes.append(phase["slope_rad_m"] / phase["y_m"])
    # Both slopes equal -2π, so the phase is proportional to y.
    assert abs(slopes[0] - slopes[1]) < 1e-6
    assert abs(slopes[0] - (-2.0 * np.pi)) < 1e-6


def test_phase_alias_wraps_along_y_only(alias_run, main_run):
    extra = next(region for region in alias_run["regions"] if region["name"] == "alias_disk")
    assert abs(extra["y_wrapped_m"] - (-0.06)) < 1e-12
    assert abs(extra["y_reconstructed_m"] - (-0.06)) < POSITION_TOLERANCE_M
    assert abs(extra["x_reconstructed_m"] - 0.065) < POSITION_TOLERANCE_M
    assert alias_run["max_rel_error"] < MODEL_REL_ERROR_MAX
    _assert_centers(
        alias_run,
        (
            ("disk", -0.050, -0.020),
            ("ellipse", 0.040, 0.015),
            ("bar", 0.005, 0.060),
        ),
    )
    hx = extra["radius_m"] + COM_MARGIN_M
    _, _, alias_mass = magnitude_com(
        alias_run["x_m"],
        alias_run["y_m"],
        alias_run["magnitude"],
        extra["x_m"],
        extra["y_wrapped_m"],
        hx,
        hx,
    )
    _, _, empty_mass = magnitude_com(
        main_run["x_m"],
        main_run["y_m"],
        main_run["magnitude"],
        extra["x_m"],
        extra["y_wrapped_m"],
        hx,
        hx,
    )
    assert alias_mass > 5.0 * empty_mass


def test_half_fov_wraps_bar_and_halves_pixel_size(main_run, fov_narrow_run):
    assert abs(main_run["meta"]["g_abs_T_per_m"] - fov_narrow_run["meta"]["g_abs_T_per_m"]) < 1e-12
    assert abs(fov_narrow_run["meta"]["delta_ky_per_m"] / main_run["meta"]["delta_ky_per_m"] - 2.0) < 1e-12
    assert abs(fov_narrow_run["meta"]["delta_y_m"] / main_run["meta"]["delta_y_m"] - 0.5) < 1e-12
    assert abs(fov_narrow_run["meta"]["delta_y_m"] - 0.0025) < 1e-12
    assert abs(fov_narrow_run["meta"]["delta_x_m"] - main_run["meta"]["delta_x_m"]) < 1e-12
    assert abs(fov_narrow_run["meta"]["fov_y_m"] - 0.08) < 1e-12
    assert fov_narrow_run["ky_area_max_abs_error"] < 1e-3
    wide = next(region for region in main_run["regions"] if region["name"] == "bar")
    narrow = next(region for region in fov_narrow_run["regions"] if region["name"] == "bar")
    assert abs(wide["y_reconstructed_m"] - 0.06) < POSITION_TOLERANCE_M
    assert abs(wide["x_reconstructed_m"] - 0.005) < POSITION_TOLERANCE_M
    assert abs(narrow["y_wrapped_m"] - (-0.02)) < 1e-12
    assert abs(narrow["y_reconstructed_m"] - (-0.02)) < POSITION_TOLERANCE_M
    assert abs(narrow["x_reconstructed_m"] - 0.005) < POSITION_TOLERANCE_M
    for name, x_m, y_m in (("disk", -0.050, -0.020), ("ellipse", 0.040, 0.015)):
        stayed_w = next(region for region in main_run["regions"] if region["name"] == name)
        stayed_n = next(region for region in fov_narrow_run["regions"] if region["name"] == name)
        assert abs(stayed_w["x_reconstructed_m"] - x_m) < POSITION_TOLERANCE_M
        assert abs(stayed_w["y_reconstructed_m"] - y_m) < POSITION_TOLERANCE_M
        assert abs(stayed_n["x_reconstructed_m"] - x_m) < POSITION_TOLERANCE_M
        assert abs(stayed_n["y_reconstructed_m"] - y_m) < POSITION_TOLERANCE_M
    assert fov_narrow_run["max_rel_error"] < MODEL_REL_ERROR_MAX


def test_committed_seed42_outputs(main_run, alias_run, fov_narrow_run, phase_runs):
    document = json.loads((OUT / "phase_encoding.json").read_text())
    assert document["seed"] == 42
    assert document["title_zh"] == "相位编码：k 空间怎样从一条线铺成一张面"
    assert document["simulation"]["readout_sign"] == -1.0
    assert document["simulation"]["backend"] == "pulseq_rs"
    assert document["simulation"]["nyquist_per_m"] == 1.0e9
    assert document["simulation"]["perfect_spoiling"] is False
    assert document["phantom"]["sample_spacing_m"] == 0.0025
    counts = {row["name"]: row["n_isochromats"] for row in document["phantom"]["regions"]}
    assert counts == {"disk": 81, "ellipse": 103, "bar": 119, "alias_disk": 49}
    assert document["fft"]["apodization"] == "none"
    assert document["fft"]["zero_filling"] == "none"
    assert document["fft"]["signal_shape"] == [32, 32]
    assert document["fft"]["image_shape"] == [32, 32]
    assert abs(document["fft"]["delta_y_16cm_m"] - 0.005) < 1e-12
    assert abs(document["fft"]["delta_y_8cm_m"] - 0.0025) < 1e-12
    assert abs(document["gradient"]["delta_ky_per_m"] - (-6.25)) < 1e-12
    assert abs(document["gradient"]["ky_first_per_m"] - 96.875) < 1e-12
    assert abs(document["gradient"]["g_abs_mT_per_m"] - 7.339815858699736) < 1e-12
    assert abs(document["gradient"]["gy_first_mT_per_m"] - 16.252449401406558) < 1e-9
    assert abs(document["gradient"]["gy_first_area_per_m"] - 96.875) < 1e-9
    assert document["gradient"]["ky_area_max_abs_error_per_m"] < 1e-3
    assert abs(document["one_line"]["one_line_max_over_min"] - 1.0) < 1e-9
    assert document["one_line"]["full_max_over_min"] > 20.0
    assert abs(document["one_line"]["y_at_max_m"] - (-0.020)) < POSITION_TOLERANCE_M
    by_name = {region["name"]: region for region in document["main"]["regions"]}
    fresh = {region["name"]: region for region in main_run["regions"]}
    for name in ("disk", "ellipse", "bar"):
        assert abs(by_name[name]["x_reconstructed_m"] - fresh[name]["x_reconstructed_m"]) < 1e-9
        assert abs(by_name[name]["y_reconstructed_m"] - fresh[name]["y_reconstructed_m"]) < 1e-9
    alias = document["phase_alias"]
    assert alias["wrap_arithmetic"] == "+10.0 cm - 16 cm = -6.0 cm"
    assert abs(alias["reconstructed_y_m"] - (-0.06)) < POSITION_TOLERANCE_M
    assert abs(alias["reconstructed_x_m"] - 0.065) < POSITION_TOLERANCE_M
    assert abs(alias["reconstructed_y_m"] - next(
        region["y_reconstructed_m"] for region in alias_run["regions"] if region["name"] == "alias_disk"
    )) < 1e-9
    wrap = document["fov_compare"]["narrow_wrap"]
    assert wrap["wrap_arithmetic"] == "+6.0 cm - 8 cm = -2.0 cm"
    assert abs(wrap["reconstructed_y_m"] - (-0.02)) < POSITION_TOLERANCE_M
    assert abs(wrap["reconstructed_x_m"] - 0.005) < POSITION_TOLERANCE_M
    assert abs(document["fov_compare"]["fov_y_8cm"]["delta_ky_per_m"] - (-12.5)) < 1e-12
    assert abs(document["fov_compare"]["fov_y_8cm"]["delta_y_m"] - 0.0025) < 1e-12
    assert abs(document["fov_compare"]["fov_y_8cm"]["max_rel_model_error"] - fov_narrow_run["max_rel_error"]) < 1e-8
    probes = {row["name"]: row for row in document["phase_probes"]}
    for probe in phase_runs:
        saved = probes[probe["phase"]["name"]]
        assert abs(saved["max_abs_phase_error_rad"] - probe["phase"]["max_abs_phase_error_rad"]) < 1e-12
        assert abs(saved["slope_rad_m"] - probe["phase"]["expected_slope_rad_m"]) < 1e-6
    for name in (
        "phase_encoding_sequence.png",
        "phase_encoding_kspace_lines.png",
        "phase_encoding_fov_wrap.png",
        "phase_encoding_alias.png",
        "phase_encoding_phase.png",
        "phase_encoding.json",
    ):
        file = OUT / name
        assert file.is_file()
        assert file.stat().st_size > 1000


def test_figure_text_has_no_disclaimer_or_te_label():
    import fid_to_image.phase_encoding as mod

    source = Path(mod.__file__).read_text()
    assert "Educational simulation" not in source
    assert "not in-vivo" not in source
    assert "in vivo" not in source
    assert "literature values" not in source
    assert "已复现" not in source
    for name in (
        "render_f1_sequence",
        "render_f2_kspace_lines",
        "render_f3_fov",
        "render_f4_alias",
        "render_f5_phase",
    ):
        body = inspect.getsource(getattr(mod, name))
        assert "TE" not in body
        assert "echo time" not in body.lower()
    doc = (ROOT / "docs" / "phase-encoding.md").read_text()
    readme = (ROOT / "README.md").read_text()
    for text in (doc, source):
        assert "Educational simulation" not in text
        assert "not in-vivo" not in text
        assert "in vivo" not in text
        assert "clinical" not in text.lower()
        assert "scanner-validated" not in text
        assert "patient" not in text.lower()
        assert "brain" not in text.lower()
        assert "literature values" not in text
        assert "已复现" not in text
        assert "pull request" not in text.lower()
    for text in (doc, readme):
        assert "Educational simulation" not in text
        assert "not in-vivo" not in text
        assert "in vivo" not in text
        assert "literature values" not in text
        assert "已复现" not in text
    assert "phase-encoding.md" in readme
    assert "run_phase_encoding_demo.py" in readme
    assert "It is not an echo time." in doc
    assert "1562.5" in doc
    assert "16.2524" in doc
    assert "−6.25" in doc or "-6.25" in doc
    assert "FOV_y / Ny" in doc
    assert "5.0 mm" in doc and "2.5 mm" in doc
    assert "相位编码：k 空间怎样从一条线铺成一张面" in doc
    assert "no zero-fill" in source or "no zero-filling" in source
