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
    ALIAS_OBJECTS,
    FOV_OBJECTS,
    FOV_X_M,
    FOV_Y_M,
    FOV_Y_NARROW_M,
    MAIN_OBJECTS,
    MODEL_ERROR_MAX,
    N_PHASE,
    N_READ,
    NYQUIST_PER_M,
    POSITION_TOLERANCE_M,
    RECOVERY_S,
    T1_PLACEHOLDER_S,
    one_line_localization,
    run_phase_encode,
)
from fid_to_image.sequences import phase_encode_cartesian, phase_encode_ordinates

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "demo_outputs" / "phase_encoding"


@pytest.fixture(scope="module")
def main_run():
    return run_phase_encode(seed=42, objects=MAIN_OBJECTS)


@pytest.fixture(scope="module")
def alias_run():
    return run_phase_encode(seed=42, objects=ALIAS_OBJECTS)


@pytest.fixture(scope="module")
def fov_wide_run():
    return run_phase_encode(seed=42, objects=FOV_OBJECTS, fov_y_m=FOV_Y_M)


@pytest.fixture(scope="module")
def fov_narrow_run():
    return run_phase_encode(seed=42, objects=FOV_OBJECTS, fov_y_m=FOV_Y_NARROW_M)


def test_field_and_ky_formula():
    assert GAMMA_BAR_1H_HZ_PER_T == 42_576_000.0
    assert B0_TESLA == 3.0
    assert abs(F0_HZ - 127_728_000.0) < 1e-6
    assert WATER_PPM == 4.70
    assert READOUT_SIGN == -1.0
    assert NYQUIST_PER_M == 1.0e9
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
    assert math.exp(-RECOVERY_S / T1_PLACEHOLDER_S) < 1e-6


def test_objects_make_y_unambiguous():
    main_xy = {(obj.x_m, obj.y_m) for obj in MAIN_OBJECTS}
    assert (-0.04, -0.02) in main_xy
    assert (0.0, 0.0) in main_xy
    assert (0.03, 0.04) in main_xy
    for obj in MAIN_OBJECTS:
        assert abs(obj.x_m) < FOV_X_M / 2 - 1e-3
        assert abs(obj.y_m) < FOV_Y_M / 2 - 1e-3
        assert obj.x_m != obj.y_m or obj.x_m == 0.0
    extra = ALIAS_OBJECTS[-1]
    assert extra.x_m == 0.02
    assert extra.y_m == 0.10
    assert extra.pd == 0.85
    assert abs(wrap_fov(extra.y_m, FOV_Y_M) - (0.10 - 0.16)) < 1e-12
    assert (extra.x_m, wrap_fov(extra.y_m, FOV_Y_M)) not in main_xy
    outside = FOV_OBJECTS[-1]
    assert outside.y_m == 0.06
    assert outside.x_m == 0.03
    assert abs(wrap_fov(outside.y_m, FOV_Y_NARROW_M) - (0.06 - 0.08)) < 1e-12
    narrow_landings = {(obj.x_m, wrap_fov(obj.y_m, FOV_Y_NARROW_M)) for obj in FOV_OBJECTS}
    assert len(narrow_landings) == len(FOV_OBJECTS)
    assert all(obj.t2_s == 0.150 for obj in ALIAS_OBJECTS + FOV_OBJECTS)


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
    assert abs(meta["kx_mid_adc_per_m"]) < 1e-6
    assert meta["readout_sign"] == -1.0
    assert meta["recovery_s"] == 15.0
    assert meta["n_read"] == N_READ and meta["n_phase"] == N_PHASE
    assert abs(meta["gy_steps"][0]["amplitude_mT_per_m"] - 16.252449401406558) < 1e-9
    assert abs(meta["gy_steps"][-1]["amplitude_mT_per_m"] + meta["gy_steps"][0]["amplitude_mT_per_m"]) < 1e-9
    assert abs(meta["gy_duration_s"] - 280e-6) < 1e-12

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
    assert abs(narrow["ky_first_per_m"] - 193.75) < 1e-9
    assert abs(narrow["gy_steps"][0]["area_per_m"] / meta["gy_steps"][0]["area_per_m"] - 2.0) < 1e-12
    assert abs(narrow["gy_steps"][0]["amplitude_mT_per_m"] - 23.95097806523072) < 1e-9
    assert narrow["fov_x_m"] == meta["fov_x_m"]


def test_main_positions_match_prescription(main_run):
    assert main_run["seed"] == 42
    assert main_run["signal"].shape == (N_PHASE, N_READ)
    assert main_run["signal"].dtype == np.complex128
    assert main_run["image"].shape == main_run["signal"].shape
    assert main_run["max_abs_error"] < MODEL_ERROR_MAX
    assert abs(main_run["meta"]["kx_mid_adc_per_m"]) < 1e-6
    assert np.all(np.diff(main_run["ky_line_per_m"]) < 0)
    prescribed = phase_encode_ordinates(N_PHASE, FOV_Y_M)
    assert np.max(np.abs(main_run["ky_line_per_m"] - prescribed)) < 1e-3
    by_name = {rod["name"]: rod for rod in main_run["objects"]}
    assert abs(by_name["x-4_y-2"]["x_reconstructed_m"] - (-0.04)) < POSITION_TOLERANCE_M
    assert abs(by_name["x-4_y-2"]["y_reconstructed_m"] - (-0.02)) < POSITION_TOLERANCE_M
    assert abs(by_name["x0_y0"]["x_reconstructed_m"]) < POSITION_TOLERANCE_M
    assert abs(by_name["x0_y0"]["y_reconstructed_m"]) < POSITION_TOLERANCE_M
    assert abs(by_name["x+3_y+4"]["x_reconstructed_m"] - 0.03) < POSITION_TOLERANCE_M
    assert abs(by_name["x+3_y+4"]["y_reconstructed_m"] - 0.04) < POSITION_TOLERANCE_M
    scale = by_name["x-4_y-2"]["peak_magnitude"] / by_name["x-4_y-2"]["PD"]
    for rod in main_run["objects"]:
        assert rod["mrzero_B0_Hz"] == 0.0
        assert abs(rod["peak_magnitude"] / rod["PD"] - scale) / scale < 1e-3
    column = one_line_localization(
        main_run["signal"],
        main_run["x_m"],
        main_run["y_m"],
        x_expected_m=0.03,
        y_expected_m=0.04,
        dwell_s=main_run["meta"]["dwell_s"],
        g_abs_t_per_m=main_run["meta"]["g_abs_T_per_m"],
        fov_y_m=main_run["meta"]["fov_y_m"],
    )
    assert column["one_line_max_over_min"] < 1.01
    assert column["full_peak_over_next"] > 100.0


def test_phase_alias_wraps_along_y_only(alias_run, main_run):
    extra = next(rod for rod in alias_run["objects"] if rod["name"] == "x+2_y+10")
    assert abs(extra["y_wrapped_m"] - (-0.06)) < 1e-12
    assert abs(extra["y_reconstructed_m"] - (-0.06)) < POSITION_TOLERANCE_M
    assert abs(extra["x_reconstructed_m"] - 0.02) < POSITION_TOLERANCE_M
    assert alias_run["max_abs_error"] < MODEL_ERROR_MAX
    by_name = {rod["name"]: rod for rod in alias_run["objects"]}
    assert abs(by_name["x-4_y-2"]["y_reconstructed_m"] - (-0.02)) < POSITION_TOLERANCE_M
    assert abs(by_name["x0_y0"]["y_reconstructed_m"]) < POSITION_TOLERANCE_M
    assert abs(by_name["x+3_y+4"]["y_reconstructed_m"] - 0.04) < POSITION_TOLERANCE_M
    # The wrapped pixel is empty in the acquisition that has no rod there.
    iy = int(np.argmin(np.abs(alias_run["y_m"] - (-0.06))))
    ix = int(np.argmin(np.abs(alias_run["x_m"] - 0.02)))
    jy = int(np.argmin(np.abs(main_run["y_m"] - (-0.06))))
    jx = int(np.argmin(np.abs(main_run["x_m"] - 0.02)))
    assert alias_run["magnitude"][iy, ix] > 10.0 * main_run["magnitude"][jy, jx]


def test_half_fov_wraps_plus_6cm_to_minus_2cm(fov_wide_run, fov_narrow_run):
    assert abs(fov_wide_run["meta"]["g_abs_T_per_m"] - fov_narrow_run["meta"]["g_abs_T_per_m"]) < 1e-12
    assert abs(fov_narrow_run["meta"]["delta_ky_per_m"] / fov_wide_run["meta"]["delta_ky_per_m"] - 2.0) < 1e-12
    assert abs(fov_narrow_run["meta"]["fov_y_m"] - 0.08) < 1e-12
    wide = next(rod for rod in fov_wide_run["objects"] if rod["name"] == "x+3_y+6")
    narrow = next(rod for rod in fov_narrow_run["objects"] if rod["name"] == "x+3_y+6")
    assert abs(wide["y_reconstructed_m"] - 0.06) < POSITION_TOLERANCE_M
    assert abs(wide["x_reconstructed_m"] - 0.03) < POSITION_TOLERANCE_M
    assert abs(narrow["y_wrapped_m"] - (-0.02)) < 1e-12
    assert abs(narrow["y_reconstructed_m"] - (-0.02)) < POSITION_TOLERANCE_M
    assert abs(narrow["x_reconstructed_m"] - 0.03) < POSITION_TOLERANCE_M
    for name in ("x-4_y-3", "x0_y+3"):
        stayed_w = next(rod for rod in fov_wide_run["objects"] if rod["name"] == name)
        stayed_n = next(rod for rod in fov_narrow_run["objects"] if rod["name"] == name)
        assert abs(stayed_w["x_reconstructed_m"] - stayed_w["x_m"]) < POSITION_TOLERANCE_M
        assert abs(stayed_w["y_reconstructed_m"] - stayed_w["y_m"]) < POSITION_TOLERANCE_M
        assert abs(stayed_n["x_reconstructed_m"] - stayed_n["x_m"]) < POSITION_TOLERANCE_M
        assert abs(stayed_n["y_reconstructed_m"] - stayed_n["y_m"]) < POSITION_TOLERANCE_M
    assert fov_narrow_run["max_abs_error"] < MODEL_ERROR_MAX


def test_committed_seed42_outputs(main_run, alias_run, fov_narrow_run):
    document = json.loads((OUT / "phase_encoding.json").read_text())
    assert document["seed"] == 42
    assert document["title_zh"] == "相位编码：k 空间怎样从一条线铺成一张面"
    assert document["simulation"]["readout_sign"] == -1.0
    assert document["simulation"]["backend"] == "pulseq_rs"
    assert document["simulation"]["nyquist_per_m"] == 1.0e9
    assert document["simulation"]["perfect_spoiling"] is False
    assert document["fft"]["apodization"] == "none"
    assert document["fft"]["zero_filling"] == "none"
    assert document["fft"]["signal_shape"] == [32, 32]
    assert document["fft"]["image_shape"] == [32, 32]
    assert abs(document["gradient"]["delta_ky_per_m"] - (-6.25)) < 1e-12
    assert abs(document["gradient"]["ky_first_per_m"] - 96.875) < 1e-12
    assert abs(document["gradient"]["g_abs_mT_per_m"] - 7.339815858699736) < 1e-12
    assert abs(document["gradient"]["gy_first_mT_per_m"] - 16.252449401406558) < 1e-9
    assert abs(document["one_line"]["one_line_max_over_min"] - 1.0) < 1e-9
    assert document["one_line"]["full_peak_over_next"] > 100.0
    by_name = {rod["name"]: rod for rod in document["main"]["objects"]}
    fresh = {rod["name"]: rod for rod in main_run["objects"]}
    for name in ("x-4_y-2", "x0_y0", "x+3_y+4"):
        assert abs(by_name[name]["x_reconstructed_m"] - fresh[name]["x_reconstructed_m"]) < 1e-9
        assert abs(by_name[name]["y_reconstructed_m"] - fresh[name]["y_reconstructed_m"]) < 1e-9
    alias = document["phase_alias"]
    assert alias["wrap_arithmetic"] == "+10.0 cm - 16 cm = -6.0 cm"
    assert abs(alias["reconstructed_y_m"] - (-0.06)) < POSITION_TOLERANCE_M
    assert abs(alias["reconstructed_x_m"] - 0.02) < POSITION_TOLERANCE_M
    assert abs(alias["reconstructed_y_m"] - next(
        rod["y_reconstructed_m"] for rod in alias_run["objects"] if rod["name"] == "x+2_y+10"
    )) < 1e-9
    wrap = document["fov_compare"]["narrow_wrap"]
    assert wrap["wrap_arithmetic"] == "+6.0 cm - 8 cm = -2.0 cm"
    assert abs(wrap["reconstructed_y_m"] - (-0.02)) < POSITION_TOLERANCE_M
    assert abs(wrap["reconstructed_x_m"] - 0.03) < POSITION_TOLERANCE_M
    assert abs(document["fov_compare"]["fov_y_8cm"]["delta_ky_per_m"] - (-12.5)) < 1e-12
    assert abs(document["fov_compare"]["fov_y_8cm"]["max_abs_model_error"] - fov_narrow_run["max_abs_error"]) < 1e-8
    for name in (
        "phase_encoding_sequence.png",
        "phase_encoding_kspace_lines.png",
        "phase_encoding_fov_wrap.png",
        "phase_encoding_alias.png",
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
    assert "相位编码：k 空间怎样从一条线铺成一张面" in doc
    assert "no zero-fill" in source or "no zero-filling" in source
