"""Tests for chemical-shift displacement along the readout."""

from __future__ import annotations

import inspect
import json
import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import pytest

from fid_to_image.chemical_shift_displacement import (
    DWELL_S,
    FOV_M,
    N_ADC,
    N_ADC_FINE,
    SHIFT_TOLERANCE_M,
    run_displacement,
    shift_m,
    shift_px,
    teaching_rods,
)
from fid_to_image.fid_spectrum import (
    B0_TESLA,
    GAMMA_BAR_1H_HZ_PER_T,
    TEACHING_PEAKS,
    fft_spectrum,
)
from fid_to_image.frequency_encoding import READOUT_SIGN
from fid_to_image.sequences import frequency_encode_readout

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "demo_outputs" / "chemical_shift_displacement"


@pytest.fixture(scope="module")
def main_run():
    return run_displacement(seed=42, n_adc=N_ADC, dwell_s=DWELL_S, fov_m=FOV_M)


@pytest.fixture(scope="module")
def fine_run():
    return run_displacement(seed=42, n_adc=N_ADC_FINE, dwell_s=DWELL_S, fov_m=FOV_M)


def _lipid_hz() -> float:
    return next(peak.chemical_shift_hz for peak in TEACHING_PEAKS if peak.name == "lipid_CH2")


def test_rods_are_colocated_water_and_lipid():
    rods = teaching_rods()
    assert [rod.name for rod in rods] == [
        "water_0cm",
        "lipid_0cm",
        "water_+3cm",
        "lipid_+3cm",
    ]
    by_site: dict[float, list[str]] = {}
    for rod in rods:
        by_site.setdefault(rod.x_m, []).append(rod.peak_name)
    assert by_site[0.0] == ["water", "lipid_CH2"]
    assert by_site[0.03] == ["water", "lipid_CH2"]
    lipid = next(peak for peak in TEACHING_PEAKS if peak.name == "lipid_CH2")
    assert lipid.ppm == 1.30
    assert lipid.pd == 0.25
    assert lipid.t2_s == 0.080
    assert abs(lipid.chemical_shift_hz - (-434.3)) < 0.05
    assert abs(lipid.mrzero_b0_hz - (-lipid.chemical_shift_hz)) < 1e-9


def test_shift_formulas_and_readout_sign():
    seq, meta = frequency_encode_readout(
        n_adc=N_ADC,
        dwell_s=DWELL_S,
        fov_m=FOV_M,
        gamma_hz_per_t=GAMMA_BAR_1H_HZ_PER_T,
        b0_tesla=B0_TESLA,
    )
    ok, _errors = seq.check_timing()
    assert ok
    assert meta["readout_sign"] == -1.0
    assert READOUT_SIGN == -1.0
    df = _lipid_hz()
    g_abs = meta["g_abs_T_per_m"]
    pixel_bw = meta["pixel_bandwidth_hz"]
    predicted = shift_m(df, g_abs)
    assert predicted < 0.0
    assert abs(predicted - df / (GAMMA_BAR_1H_HZ_PER_T * g_abs)) < 1e-12
    assert abs(predicted - df * DWELL_S * FOV_M) < 1e-12
    assert abs(shift_px(df, pixel_bw) - df / pixel_bw) < 1e-12
    assert abs(shift_px(df, pixel_bw) * meta["delta_x_m"] - predicted) < 1e-12
    keys = list(seq.block_events)
    read = seq.get_block(keys[2])
    pre = seq.get_block(keys[1])
    assert read.gx.amplitude < 0
    assert pre.gy is None and pre.gz is None
    assert read.gy is None and read.gz is None
    refocus = np.asarray(seq.calculate_kspace(output_as_dict=True)["t_refocusing"])
    assert refocus.size == 0
    assert abs(meta["kx_mid_adc_per_m"]) < 1e-6


def test_lipid_peak_matches_predicted_shift(main_run):
    assert main_run["seed"] == 42
    assert main_run["max_abs_error"] < 5e-4
    assert main_run["signal"].dtype == np.complex128
    by_name = {rod["name"]: rod for rod in main_run["rods"]}
    for name in ("water_0cm", "water_+3cm"):
        water = by_name[name]
        assert abs(water["observed_x_m"] - water["x_m"]) < 1e-5
        assert water["mrzero_B0_Hz"] == 0.0
    for name in ("lipid_0cm", "lipid_+3cm"):
        lipid = by_name[name]
        assert lipid["mrzero_B0_Hz"] == -lipid["chemical_shift_hz"]
        assert lipid["observed_shift_m"] < 0.0
        assert abs(lipid["shift_error_m"]) < SHIFT_TOLERANCE_M
        assert abs(lipid["observed_shift_m"] - lipid["predicted_shift_m"]) < SHIFT_TOLERANCE_M
        assert abs(lipid["observed_shift_px"] - (-5.0)) < 1e-3
        assert abs(lipid["predicted_shift_px"] - (-5.002850304)) < 1e-6
    # Same physical shift at both sites.
    assert abs(by_name["lipid_0cm"]["observed_shift_m"] - by_name["lipid_+3cm"]["observed_shift_m"]) < 1e-6
    freq, spec = fft_spectrum(main_run["signal"], main_run["time_s"])
    assert freq is not None and spec.shape == main_run["signal"].shape


def test_doubling_n_doubles_pixel_shift_at_fixed_gradient(main_run, fine_run):
    assert abs(main_run["meta"]["g_abs_T_per_m"] - fine_run["meta"]["g_abs_T_per_m"]) < 1e-12
    assert main_run["meta"]["fov_m"] == fine_run["meta"]["fov_m"] == FOV_M
    assert main_run["meta"]["dwell_s"] == fine_run["meta"]["dwell_s"] == DWELL_S
    assert abs(fine_run["meta"]["pixel_bandwidth_hz"] - 0.5 * main_run["meta"]["pixel_bandwidth_hz"]) < 1e-9
    coarse = next(rod for rod in main_run["rods"] if rod["name"] == "lipid_0cm")
    fine = next(rod for rod in fine_run["rods"] if rod["name"] == "lipid_0cm")
    assert abs(coarse["observed_shift_m"] - fine["observed_shift_m"]) < 1e-6
    assert abs(fine["shift_error_m"]) < SHIFT_TOLERANCE_M
    assert abs(fine["observed_shift_px"] / coarse["observed_shift_px"] - 2.0) < 1e-3
    assert abs(fine["observed_shift_px"] - (-10.0)) < 1e-3
    assert fine_run["max_abs_error"] < 5e-4


def test_committed_seed42_outputs():
    document = json.loads((OUT / "chemical_shift_displacement.json").read_text())
    assert document["seed"] == 42
    assert document["tolerance_m"] == 1e-5
    assert document["simulation"]["readout_sign"] == -1.0
    assert document["simulation"]["builder"] == "fid_to_image.sequences.frequency_encode_readout"
    assert abs(document["gradient"]["kx_mid_adc_per_m"]) < 1e-6
    lipids = [rod for rod in document["main"]["rods"] if rod["species"] == "lipid_CH2"]
    assert len(lipids) == 2
    for lipid in lipids:
        assert abs(lipid["shift_error_m"]) < 1e-5
        assert lipid["observed_shift_m"] < 0.0
        assert abs(lipid["observed_shift_px"] - (-5.0)) < 1e-3
    fine = next(
        rod for rod in document["pixel_bandwidth_compare"]["n_256"]["rods"] if rod["name"] == "lipid_0cm"
    )
    assert abs(fine["observed_shift_px"] - (-10.0)) < 1e-3
    assert abs(fine["observed_shift_m"] - lipids[0]["observed_shift_m"]) < 1e-6
    names = {row["name"] for row in document["predicted_at_main_gradient"]}
    assert names == {"water", "lipid_CH2", "NAA", "Cr"}
    for name in (
        "chemical_shift_sequence.png",
        "chemical_shift_projection.png",
        "chemical_shift_pixel_bw.png",
        "chemical_shift_displacement.json",
    ):
        file = OUT / name
        assert file.is_file()
        assert file.stat().st_size > 1000


def test_figure_text_has_no_disclaimer_or_te_label():
    import fid_to_image.chemical_shift_displacement as mod

    source = Path(mod.__file__).read_text()
    assert "Educational simulation" not in source
    assert "not in-vivo" not in source
    assert "literature values" not in source
    assert "已复现" not in source
    for name in (
        "render_f1_sequence",
        "render_f2_colocated",
        "render_f3_pixel_bandwidth",
    ):
        body = inspect.getsource(getattr(mod, name))
        assert "TE" not in body
        assert "echo time" not in body.lower()
    doc = (ROOT / "docs" / "chemical-shift-displacement.md").read_text()
    readme = (ROOT / "README.md").read_text()
    for text in (doc, readme):
        assert "Educational simulation" not in text
        assert "not in-vivo" not in text
        assert "literature values" not in text
        assert "已复现" not in text
    assert "chemical-shift-displacement.md" in readme
    assert "run_chemical_shift_displacement_demo.py" in readme
    assert "It is not an echo time" in doc
    assert "Δx" in doc or "delta_x" in doc
