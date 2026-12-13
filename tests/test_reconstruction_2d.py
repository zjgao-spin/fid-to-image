"""Tests for the two-dimensional reconstruction demo."""

from __future__ import annotations

import inspect
import json
import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import pytest

from fid_to_image.fid_spectrum import B0_TESLA, F0_HZ, GAMMA_BAR_1H_HZ_PER_T, WATER_PPM
from fid_to_image.frequency_encoding import READOUT_SIGN
from fid_to_image.phase_encoding import (
    FOV_X_M,
    FOV_Y_M,
    MAIN_REGIONS,
    MODEL_REL_ERROR_MAX,
    N_PHASE,
    N_READ,
    POSITION_TOLERANCE_M,
    run_phase_encode,
)
from fid_to_image.reconstruction_2d import (
    POINT,
    TITLE_ZH,
    ZERO_FILL_DISPLAY_FACTOR,
    centered_k_embed,
    dirichlet_fwhm_m,
    dirichlet_kernel,
    interpolation_error,
    kernel_factor,
    kernel_profile,
    zero_fill,
)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "demo_outputs" / "reconstruction_2d"


@pytest.fixture(scope="module")
def phantom16():
    return run_phase_encode(seed=42, regions=MAIN_REGIONS, n_read=16, n_phase=16)


@pytest.fixture(scope="module")
def phantom32():
    return run_phase_encode(seed=42, regions=MAIN_REGIONS, n_read=32, n_phase=32)


@pytest.fixture(scope="module")
def phantom64():
    return run_phase_encode(seed=42, regions=MAIN_REGIONS, n_read=64, n_phase=64)


@pytest.fixture(scope="module")
def point16():
    return run_phase_encode(seed=42, regions=(POINT,), n_read=16, n_phase=16)


@pytest.fixture(scope="module")
def point32():
    return run_phase_encode(seed=42, regions=(POINT,), n_read=32, n_phase=32)


@pytest.fixture(scope="module")
def point64():
    return run_phase_encode(seed=42, regions=(POINT,), n_read=64, n_phase=64)


def test_pixel_size_and_dirichlet_kernel():
    assert GAMMA_BAR_1H_HZ_PER_T == 42_576_000.0
    assert B0_TESLA == 3.0
    assert abs(F0_HZ - 127_728_000.0) < 1e-6
    assert WATER_PPM == 4.70
    assert READOUT_SIGN == -1.0
    assert abs(1.0 / FOV_Y_M - 6.25) < 1e-12
    for n, pixel in ((16, 0.010), (32, 0.005), (64, 0.0025)):
        assert abs(FOV_X_M / n - pixel) < 1e-12
        assert abs(FOV_Y_M / n - pixel) < 1e-12
        assert abs(float(dirichlet_kernel(0.0, n, FOV_Y_M)) - 1.0) < 1e-12
        assert abs(float(dirichlet_kernel(pixel, n, FOV_Y_M))) < 1e-12
        width = dirichlet_fwhm_m(n, FOV_Y_M)
        assert 1.15 * pixel < width < 1.25 * pixel
    # The half-maximum widths used in the article.
    assert abs(dirichlet_fwhm_m(16, FOV_Y_M) - 0.012084) < 2e-6
    assert abs(dirichlet_fwhm_m(32, FOV_Y_M) - 0.006036) < 2e-6
    assert abs(dirichlet_fwhm_m(64, FOV_Y_M) - 0.003017) < 2e-6


def test_zero_fill_reproduces_the_dft_samples():
    rng = np.random.default_rng(42)
    signal = rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8))
    native = np.fft.fftshift(np.fft.fft2(signal))
    filled = np.fft.fftshift(np.fft.fft2(zero_fill(signal, 4)))
    embedded = np.fft.fftshift(np.fft.fft2(centered_k_embed(signal, 4)))
    assert np.max(np.abs(filled[::4, ::4] - native)) < 1e-10
    assert np.max(np.abs(np.abs(embedded) - np.abs(filled))) < 1e-10
    with pytest.raises(ValueError):
        zero_fill(signal, 0)


def test_default_plane_is_the_phase_encoding_acquisition(phantom32):
    assert phantom32["seed"] == 42
    assert phantom32["signal"].shape == (N_PHASE, N_READ)
    assert phantom32["image"].shape == phantom32["signal"].shape
    assert phantom32["n_isochromats"] == 81 + 103 + 119
    assert phantom32["max_rel_error"] < MODEL_REL_ERROR_MAX
    direct = np.fft.fftshift(np.fft.fft2(phantom32["signal"]))
    assert np.allclose(phantom32["image"], direct)
    meta = phantom32["meta"]
    assert abs(meta["fov_x_m"] - 0.16) < 1e-12
    assert abs(meta["fov_y_m"] - 0.16) < 1e-12
    assert abs(meta["delta_x_m"] - 0.005) < 1e-12
    assert abs(meta["delta_y_m"] - 0.005) < 1e-12
    assert abs(meta["pixel_bandwidth_hz"] - 1562.5) < 1e-6
    assert abs(meta["ky_first_per_m"] - 96.875) < 1e-9
    assert abs(meta["g_abs_mT_per_m"] - 7.339815858699736) < 1e-9
    phase = json.loads((ROOT / "docs" / "demo_outputs" / "phase_encoding" / "phase_encoding.json").read_text())
    saved = {region["name"]: region for region in phase["main"]["regions"]}
    fresh = {region["name"]: region for region in phantom32["regions"]}
    for name, x_m, y_m in (("disk", -0.050, -0.020), ("ellipse", 0.040, 0.015), ("bar", 0.005, 0.060)):
        assert abs(fresh[name]["x_reconstructed_m"] - x_m) < POSITION_TOLERANCE_M
        assert abs(fresh[name]["y_reconstructed_m"] - y_m) < POSITION_TOLERANCE_M
        assert abs(fresh[name]["x_reconstructed_m"] - saved[name]["x_reconstructed_m"]) < 1e-9
        assert abs(fresh[name]["y_reconstructed_m"] - saved[name]["y_reconstructed_m"]) < 1e-9
        assert fresh[name]["mrzero_B0_Hz"] == 0.0


def test_matrix_changes_pixel_size_at_fixed_fov(phantom16, phantom32, phantom64):
    previous = None
    for result, n, pixel, ky_first, pixel_bw in (
        (phantom16, 16, 0.010, 46.875, 3125.0),
        (phantom32, 32, 0.005, 96.875, 1562.5),
        (phantom64, 64, 0.0025, 196.875, 781.25),
    ):
        meta = result["meta"]
        assert meta["n_read"] == n and meta["n_phase"] == n
        assert result["image"].shape == (n, n)
        assert abs(meta["fov_x_m"] - phantom32["meta"]["fov_x_m"]) < 1e-12
        assert abs(meta["fov_y_m"] - phantom32["meta"]["fov_y_m"]) < 1e-12
        assert abs(meta["g_abs_T_per_m"] - phantom32["meta"]["g_abs_T_per_m"]) < 1e-12
        assert abs(meta["dwell_s"] - phantom32["meta"]["dwell_s"]) < 1e-15
        assert abs(meta["delta_x_m"] - pixel) < 1e-12
        assert abs(meta["delta_y_m"] - pixel) < 1e-12
        assert abs(float(np.median(np.diff(result["x_m"]))) - pixel) < 1e-12
        assert abs(float(np.median(np.diff(result["y_m"]))) - pixel) < 1e-12
        assert abs(meta["ky_first_per_m"] - ky_first) < 1e-9
        assert abs(meta["pixel_bandwidth_hz"] - pixel_bw) < 1e-6
        assert abs(meta["delta_ky_per_m"] - (-6.25)) < 1e-12
        assert result["max_rel_error"] < MODEL_REL_ERROR_MAX
        for region in result["regions"]:
            assert abs(region["x_reconstructed_m"] - region["x_m"]) < POSITION_TOLERANCE_M
            assert abs(region["y_reconstructed_m"] - region["y_m"]) < POSITION_TOLERANCE_M
        if previous is not None:
            assert abs(meta["delta_x_m"] / previous - 0.5) < 1e-12
        previous = meta["delta_x_m"]
    assert abs(phantom64["meta"]["ky_first_per_m"] / phantom32["meta"]["ky_first_per_m"] - (31.5 / 15.5)) < 1e-12
    assert abs(phantom32["meta"]["ky_first_per_m"] / phantom16["meta"]["ky_first_per_m"] - (15.5 / 7.5)) < 1e-12


def _kernel(result):
    return kernel_profile(result, kernel_factor(int(result["meta"]["n_read"])))


def test_point_spread_null_is_one_acquired_pixel(point16, point32, point64):
    assert POINT.x_m == 0.0 and POINT.y_m == 0.0
    for result, pixel, fwhm in (
        (point16, 0.010, 0.012084),
        (point32, 0.005, 0.006036),
        (point64, 0.0025, 0.003017),
    ):
        assert result["n_isochromats"] == 1
        assert result["max_rel_error"] < MODEL_REL_ERROR_MAX
        fine = _kernel(result)
        for lobe in (fine["y"], fine["x"]):
            assert abs(lobe["peak_m"]) < 1e-9
            assert abs(lobe["null_pos_m"] - pixel) < 1e-9
            assert abs(lobe["null_neg_m"] + pixel) < 1e-9
            assert abs(lobe["fwhm_m"] - fwhm) < 2e-6
        assert abs(fine["y"]["fwhm_m"] - fine["x"]["fwhm_m"]) < 1e-6
        assert fine["y"]["null_pos_level"] < 1e-6
        predicted = np.abs(dirichlet_kernel(fine["y_m"], int(result["meta"]["n_read"]), FOV_Y_M))
        measured = np.abs(fine["profile_y"])
        measured = measured / measured.max()
        assert np.max(np.abs(measured - predicted)) < 1e-6
    fine32 = _kernel(point32)
    fine64 = _kernel(point64)
    # T2 during the readout lifts the x-null above the y-null and does not move it.
    assert fine32["x"]["null_pos_level"] > 1e-4
    assert fine32["x"]["null_pos_level"] < 2e-3
    assert abs(fine64["y"]["fwhm_m"] / fine32["y"]["fwhm_m"] - 0.5) < 1e-3


def test_zero_fill_interpolates_and_does_not_narrow_the_kernel(point32, point64, phantom32):
    shown = kernel_profile(point32, ZERO_FILL_DISPLAY_FACTOR)
    native = _kernel(point32)
    acquired64 = _kernel(point64)
    assert abs(shown["y"]["null_pos_m"] - 0.005) < 1e-9
    assert abs(float(np.median(np.diff(shown["y_m"]))) - 0.0025) < 1e-12
    assert abs(native["y"]["fwhm_m"] - 0.006036) < 2e-6
    # The factor-2 grid is coarse at the half-maximum. The null, which lands
    # on a sample, is the comparison that must not move.
    assert abs(shown["y"]["null_pos_m"] - native["y"]["null_pos_m"]) < 1e-9
    assert abs(acquired64["y"]["null_pos_m"] - 0.0025) < 1e-9
    assert acquired64["y"]["fwhm_m"] < 0.55 * native["y"]["fwhm_m"]
    half = 0.0025
    index = int(np.argmin(np.abs(shown["y_m"] - half)))
    level = float(shown["profile_y"][index] / shown["magnitude"].max())
    assert abs(level - 0.6369) < 2e-3
    index64 = int(np.argmin(np.abs(point64["y_m"] - half)))
    native64 = np.abs(point64["magnitude"][:, int(np.argmin(np.abs(point64["x_m"])))])
    assert float(native64[index64] / native64.max()) < 1e-4

    for result, factor in ((point32, 2), (point32, kernel_factor(32)), (phantom32, 2)):
        error = interpolation_error(result, factor)
        assert error["complex_max_rel_error"] < 1e-12
        assert error["magnitude_max_rel_error"] < 1e-12
        assert abs(error["display_pixel_m"] - result["meta"]["delta_x_m"] / factor) < 1e-12

    filled = np.fft.fftshift(np.fft.fft2(zero_fill(point32["signal"], 2)))
    embedded = np.fft.fftshift(np.fft.fft2(centered_k_embed(point32["signal"], 2)))
    assert np.max(np.abs(np.abs(filled) - np.abs(embedded))) / np.max(np.abs(filled)) < 1e-12


def test_committed_seed42_outputs(phantom32, point16, point32, point64):
    document = json.loads((OUT / "reconstruction_2d.json").read_text())
    assert document["seed"] == 42
    assert document["title_zh"] == TITLE_ZH
    assert document["fft"]["apodization"] == "none"
    assert document["fft"]["zero_filling_default"] == "none"
    assert document["fft"]["default_matrix"] == [32, 32]
    assert document["simulation"]["readout_sign"] == -1.0
    assert abs(document["simulation"]["g_abs_mT_per_m"] - 7.339815858699736) < 1e-9
    counts = {row["name"]: row["n_isochromats"] for row in document["phantom"]["regions"]}
    assert counts == {"disk": 81, "ellipse": 103, "bar": 119}
    assert document["phantom"]["point"]["n_isochromats"] == 1
    matrices = document["matrices"]
    for key, pixel, ky_first in (("16", 0.010, 46.875), ("32", 0.005, 96.875), ("64", 0.0025, 196.875)):
        assert matrices[key]["apodization"] == "none"
        assert matrices[key]["zero_filling"] == "none"
        assert matrices[key]["image_shape"] == [int(key), int(key)]
        assert abs(matrices[key]["delta_x_m"] - pixel) < 1e-12
        assert abs(matrices[key]["delta_y_m"] - pixel) < 1e-12
        assert abs(matrices[key]["ky_first_per_m"] - ky_first) < 1e-9
        assert abs(matrices[key]["fov_x_m"] - 0.16) < 1e-12
    fresh = {region["name"]: region for region in phantom32["regions"]}
    saved = {region["name"]: region for region in matrices["32"]["regions"]}
    for name in ("disk", "ellipse", "bar"):
        assert abs(saved[name]["x_reconstructed_m"] - fresh[name]["x_reconstructed_m"]) < 1e-9
        assert abs(saved[name]["y_reconstructed_m"] - fresh[name]["y_reconstructed_m"]) < 1e-9
    for result, key, fwhm in (
        (point16, "16", 0.012084),
        (point32, "32", 0.006036),
        (point64, "64", 0.003017),
    ):
        lobe = document["point_spread"][key]["y"]
        measured = _kernel(result)["y"]
        assert abs(lobe["fwhm_m"] - measured["fwhm_m"]) < 1e-12
        assert abs(lobe["null_pos_m"] - measured["null_pos_m"]) < 1e-12
        assert abs(lobe["fwhm_m"] - fwhm) < 2e-6
    zero = document["zero_fill"]
    assert zero["does_not"] == "Zero-filling does not increase spatial resolution."
    assert zero["display_matrix"] == [64, 64]
    assert abs(zero["display_pixel_m"] - 0.0025) < 1e-12
    assert abs(zero["acquired_pixel_m"] - 0.005) < 1e-12
    assert abs(zero["first_null_m"] - 0.005) < 1e-12
    assert abs(zero["display_grid_null_m"] - zero["first_null_m"]) < 1e-12
    assert "display_y" not in document["point_spread"]["32"]
    assert abs(zero["fwhm_m"] - 0.006036) < 2e-6
    assert abs(zero["fwhm_acquired_64_m"] - 0.003017) < 2e-6
    assert abs(zero["fwhm_acquired_64_m"] / zero["fwhm_m"] - 0.5) < 1e-3
    assert abs(zero["level_at_2_5_mm"] - 0.6369) < 2e-3
    assert zero["complex_match_max_rel_error"] < 1e-12
    assert zero["phantom_complex_match_max_rel_error"] < 1e-12
    assert zero["display_pixel_m"] < zero["first_null_m"]
    for name in (
        "reconstruction_2d_transform.png",
        "reconstruction_2d_matrix.png",
        "reconstruction_2d_zerofill.png",
        "reconstruction_2d.json",
    ):
        file = OUT / name
        assert file.is_file()
        assert file.stat().st_size > 1000


def test_figure_text_has_no_disclaimer_or_te_label():
    import fid_to_image.reconstruction_2d as mod

    source = Path(mod.__file__).read_text()
    assert "Educational simulation" not in source
    assert "not in-vivo" not in source
    assert "in vivo" not in source
    assert "literature values" not in source
    assert "已复现" not in source
    for name in ("render_f1_transform", "render_f2_matrix", "render_f3_zerofill"):
        body = inspect.getsource(getattr(mod, name))
        assert "TE" not in body
        assert "echo time" not in body.lower()
    doc = (ROOT / "docs" / "reconstruction-2d.md").read_text()
    readme = (ROOT / "README.md").read_text()
    for text in (doc, source, readme):
        assert "Educational simulation" not in text
        assert "not in-vivo" not in text
        assert "in vivo" not in text
        assert "literature values" not in text
        assert "已复现" not in text
    for text in (doc, source):
        assert "clinical" not in text.lower()
        assert "scanner-validated" not in text
        assert "patient" not in text.lower()
        assert "brain" not in text.lower()
        assert "pull request" not in text.lower()
    assert "reconstruction-2d.md" in readme
    assert "run_2d_reconstruction_demo.py" in readme
    assert TITLE_ZH in doc
    assert TITLE_ZH in readme
    assert "6.036 mm" in doc
    assert "3.017 mm" in doc
    assert "12.084 mm" in doc
    assert "5.0 mm" in doc and "2.5 mm" in doc and "10.0 mm" in doc
    assert "1562.5" in doc
    assert "7.3398" in doc
    assert "96.875" in doc and "196.875" in doc and "46.875" in doc
    assert "0.637" in doc
    assert "does not increase spatial resolution" in doc
    assert "no apodization" in doc.lower() or "No apodization" in doc
    assert "git clone" not in readme or "git clone https://github.com/zjgao-spin/fid-to-image.git" in readme
    assert "--branch" not in readme
