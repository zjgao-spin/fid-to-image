"""Tests for the gradient-echo time and spin-echo comparison."""

from __future__ import annotations

import inspect
import json
import math
from pathlib import Path

import numpy as np
import pytest

from fid_to_image.fid_spectrum import B0_TESLA, F0_HZ, GAMMA_BAR_1H_HZ_PER_T, WATER_PPM
from fid_to_image.frequency_encoding import READOUT_SIGN
from fid_to_image.gradient_echo_te import (
    CONTRAST_REGIONS,
    CONTRAST_T2_S,
    DEMO_SEED,
    ECHO_FRACTION_EARLY,
    LATTICE_REPLICA_PER_M,
    MODEL_REL_ERROR_MAX,
    N_ECHO,
    N_PHASE,
    N_READ,
    TE_COMPARE_S,
    TE_IMAGES_S,
    TE_LINE_S,
    TITLE_ZH,
    run_echo_window,
    run_gradient_echo_image,
    run_reference_isochromat,
    run_spin_echo_image,
)
from fid_to_image.phase_encoding import POSITION_TOLERANCE_M, T2_S
from fid_to_image.sequences import (
    gradient_echo_cartesian,
    gradient_echo_line,
    spin_echo_cartesian,
)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "demo_outputs" / "gradient_echo_te"
# MRzero's isochromat sum shifts by about 1e-7 relative between machines.
# The committed JSON is one seed-42 run. A fresh run must match it inside
# this band, which is still far tighter than the model-error cap.
MRZERO_RTOL = 1e-5
MRZERO_ATOL = 1e-6


def _mrzero_close(saved: float, fresh: float) -> None:
    scale = max(abs(saved), abs(fresh), 1.0)
    assert abs(saved - fresh) <= MRZERO_ATOL + MRZERO_RTOL * scale


@pytest.fixture(scope="module")
def echo_window():
    return run_echo_window(seed=DEMO_SEED)


@pytest.fixture(scope="module")
def images():
    return {te: run_gradient_echo_image(seed=DEMO_SEED, te_s=te) for te in TE_IMAGES_S}


@pytest.fixture(scope="module")
def spin_echo(images):
    return run_spin_echo_image(seed=DEMO_SEED, te_s=TE_COMPARE_S)


@pytest.fixture(scope="module")
def reference():
    return run_reference_isochromat(seed=DEMO_SEED, te_s=TE_COMPARE_S)


def test_field_and_teaching_t2():
    assert GAMMA_BAR_1H_HZ_PER_T == 42_576_000.0
    assert B0_TESLA == 3.0
    assert abs(F0_HZ - 127_728_000.0) < 1e-6
    assert WATER_PPM == 4.70
    assert READOUT_SIGN == -1.0
    assert LATTICE_REPLICA_PER_M == 400.0
    assert N_ECHO == 48
    assert (N_READ, N_PHASE) == (32, 32)
    assert CONTRAST_T2_S == {"disk": 0.040, "ellipse": 0.080, "bar": 0.200}
    assert [region.t2_s for region in CONTRAST_REGIONS] == [0.040, 0.080, 0.200]
    assert [region.pd for region in CONTRAST_REGIONS] == [1.00, 0.55, 0.80]
    assert TE_IMAGES_S == (20e-3, 50e-3, 80e-3)
    assert TE_COMPARE_S == 50e-3
    assert TE_LINE_S == 20e-3
    assert ECHO_FRACTION_EARLY == 0.25


def test_sequence_separates_te_from_the_acquisition_delay():
    centered_seq, centered = gradient_echo_line(echo_fraction=0.5, te_s=TE_LINE_S)
    early_te = TE_LINE_S - 0.25 * float(centered["readout_flat_s"])
    _early_seq, early = gradient_echo_line(echo_fraction=0.25, te_s=early_te)
    _delay_seq, delay = gradient_echo_line(
        echo_fraction=None,
        te_s=None,
        adc_start_s=centered["adc_start_after_excitation_s"],
    )
    assert centered["refocusing_pulse"] is False
    assert early["refocusing_pulse"] is False
    assert delay["refocusing_pulse"] is False
    assert abs(centered["te_s"] - TE_LINE_S) < 1e-9
    assert centered["adc_start_after_excitation_s"] < centered["te_s"]
    assert abs(early["te_s"] - early_te) < 1e-9
    assert early["te_s"] < centered["te_s"]
    assert abs(early["adc_start_after_excitation_s"] - centered["adc_start_after_excitation_s"]) < 1e-9
    assert abs(delay["adc_start_after_excitation_s"] - centered["adc_start_after_excitation_s"]) < 1e-9
    assert delay["te_s"] is None
    assert delay["t_k0_s"] is None
    assert abs(delay["kx_adc_first_per_m"]) < abs(delay["kx_adc_last_per_m"])
    assert abs(early["prephaser_area_per_m"]) < abs(centered["prephaser_area_per_m"])
    assert math.copysign(1.0, centered["prephaser_area_per_m"]) != math.copysign(
        1.0, centered["readout_area_per_m"]
    )
    assert "It is not an echo time" in inspect.getsource(gradient_echo_line)
    assert centered_seq is not None

    _gre_seq, gre = gradient_echo_cartesian(te_s=TE_COMPARE_S)
    _se_seq, se = spin_echo_cartesian(te_s=TE_COMPARE_S)
    assert gre["refocusing_pulse"] is False
    assert abs(gre["te_s"] - TE_COMPARE_S) < 1e-9
    assert gre["adc_start_after_excitation_s"] < gre["te_s"]
    assert se["refocusing_pulse"] is True
    assert se["refocus_flip_deg"] == 180.0
    assert abs(se["te_s"] - TE_COMPARE_S) < 1e-9
    assert abs(se["tau_s"] - TE_COMPARE_S / 2.0) < 1e-9
    assert abs((se["t_k0_s"] - se["t_refocusing_s"]) - se["tau_s"]) < 1e-9


def test_echo_peak_follows_the_crossing_and_the_delay_has_none(echo_window):
    records = echo_window["records"]
    starts = {record["adc_start_after_excitation_s"] for record in records.values()}
    assert max(starts) - min(starts) < 1e-9
    centered = records["centered"]
    early = records["early"]
    delay = records["delay"]
    assert centered["n_isochromats"] == 303
    assert centered["n_adc"] == N_ECHO
    for record in (centered, early):
        assert record["kx_crosses_zero"] is True
        assert record["peak_index"] in record["samples_nearest_k0"]
        assert record["peak_magnitude"] > 1.5 * record["max_magnitude_away_from_k0"]
        assert record["max_abs_kx_per_m"] < LATTICE_REPLICA_PER_M
        assert record["max_rel_error"] < MODEL_REL_ERROR_MAX
        assert abs(record["kx_at_k0_per_m"]) < 1e-2
    assert centered["peak_index"] == 23
    assert early["peak_index"] == 11
    assert abs(centered["te_s"] - 0.020) < 1e-9
    assert abs(early["te_s"] - 0.01976) < 1e-9
    assert abs(centered["adc_start_after_excitation_s"] - 0.01953) < 1e-9
    assert delay["kx_crosses_zero"] is False
    assert delay["te_s"] is None
    assert delay["peak_index"] == 0
    assert delay["max_abs_kx_per_m"] < LATTICE_REPLICA_PER_M
    assert abs(delay["kx_first_per_m"] - (-12.5)) < 1e-6
    assert abs(delay["kx_last_per_m"] - (-306.25)) < 1e-6
    assert delay["max_rel_error"] < MODEL_REL_ERROR_MAX


def test_contrast_follows_teaching_t2(images):
    baseline = {}
    for te in TE_IMAGES_S:
        result = images[te]
        assert result["max_rel_error"] < MODEL_REL_ERROR_MAX
        assert result["signal"].shape == (N_PHASE, N_READ)
        assert abs(result["meta"]["te_s"] - te) < 1e-9
        assert result["meta"]["refocusing_pulse"] is False
        by_name = {row["name"]: row for row in result["regions"]}
        for region in CONTRAST_REGIONS:
            row = by_name[region.name]
            if te == TE_IMAGES_S[0]:
                baseline[region.name] = row["mean_magnitude"]
            ratio = row["mean_magnitude"] / baseline[region.name]
            predicted = math.exp(-(te - TE_IMAGES_S[0]) / region.t2_s)
            assert abs(ratio - predicted) < 1e-4
            assert abs(row["x_reconstructed_m"] - region.x_m) < POSITION_TOLERANCE_M
            assert abs(row["y_reconstructed_m"] - region.y_m) < POSITION_TOLERANCE_M
    disk = {te: next(row for row in images[te]["regions"] if row["name"] == "disk") for te in TE_IMAGES_S}
    bar = {te: next(row for row in images[te]["regions"] if row["name"] == "bar") for te in TE_IMAGES_S}
    short = disk[0.080]["mean_magnitude"] / disk[0.020]["mean_magnitude"]
    long = bar[0.080]["mean_magnitude"] / bar[0.020]["mean_magnitude"]
    assert short < 0.25
    assert long > 0.70


def test_spin_echo_matches_magnitude_and_flips_the_sign(images, spin_echo, reference):
    gre = images[TE_COMPARE_S]
    peak = float(np.max(np.abs(gre["signal"])))
    signed = float(np.max(np.abs(spin_echo["signal"] + gre["signal"])) / peak)
    assert signed < 1e-3
    assert abs(spin_echo["meta"]["tau_s"] - TE_COMPARE_S / 2.0) < 1e-9
    assert spin_echo["meta"]["refocusing_pulse"] is True
    gre_rows = {row["name"]: row for row in gre["regions"]}
    se_rows = {row["name"]: row for row in spin_echo["regions"]}
    for name in ("disk", "ellipse", "bar"):
        assert abs(se_rows[name]["mean_magnitude"] / gre_rows[name]["mean_magnitude"] - 1.0) < 1e-5
        assert abs(se_rows[name]["x_reconstructed_m"] - gre_rows[name]["x_reconstructed_m"]) < 1e-6
        assert abs(se_rows[name]["y_reconstructed_m"] - gre_rows[name]["y_reconstructed_m"]) < 1e-6
    predicted = math.exp(-TE_COMPARE_S / T2_S)
    assert abs(reference["predicted_magnitude"] - predicted) < 1e-15
    assert abs(reference["gre_mean_magnitude"] - predicted) < 1e-5
    assert abs(reference["se_mean_magnitude"] - predicted) < 1e-5
    assert abs(reference["gre_phase_rad"]) < 1e-3
    assert abs(reference["se_phase_rad"] - (-math.pi)) < 1e-4
    assert reference["mrzero_B0_Hz"] == 0.0
    assert reference["T2dash_s"] == 1.0e6


def test_committed_json_matches_the_simulation(echo_window, images, spin_echo, reference):
    document = json.loads((OUT / "gradient_echo_te.json").read_text())
    assert document["seed"] == DEMO_SEED
    assert document["title_zh"] == TITLE_ZH
    assert document["method"] == "gradient_echo_prephaser_and_spin_echo_image"
    assert document["images"]["apodization"] == "none"
    assert document["images"]["zero_filling"] == "none"
    assert document["images"]["matrix"] == [32, 32]
    assert abs(document["images"]["pixel_m"] - 0.005) < 1e-12
    assert abs(document["images"]["pixel_bandwidth_hz"] - 1562.5) < 1e-6
    assert abs(document["images"]["g_abs_mT_per_m"] - 7.339815858699736) < 1e-9
    assert document["field"]["mrzero_B0_Hz"] == 0.0
    assert document["field"]["readout_sign"] == -1.0
    saved = document["echo_window"]["cases"]
    for name, record in echo_window["records"].items():
        assert saved[name]["peak_index"] == record["peak_index"]
        _mrzero_close(saved[name]["peak_magnitude"], record["peak_magnitude"])
        assert saved[name]["te_s"] == record["te_s"] or (
            saved[name]["te_s"] is None and record["te_s"] is None
        )
        assert saved[name]["max_rel_error"] < MODEL_REL_ERROR_MAX
        assert record["max_rel_error"] < MODEL_REL_ERROR_MAX
    rows = {row["name"]: row for row in document["images"]["contrast"]}
    for te in TE_IMAGES_S:
        fresh = {row["name"]: row for row in images[te]["regions"]}
        key = f"{te:.3f}"
        for name in ("disk", "ellipse", "bar"):
            saved_echo = rows[name]["echoes"][key]
            _mrzero_close(saved_echo["mean_magnitude"], fresh[name]["mean_magnitude"])
            assert abs(saved_echo["ratio_minus_predicted"]) < 1e-4
            assert rows[name]["teaching_T2"] is True
    comparison = document["spin_echo"]["comparison"]
    assert abs(comparison["tau_s"] - 0.025) < 1e-12
    assert comparison["complex_sign_flip_max_rel_error"] < 1e-3
    gre_rows = {row["name"]: row for row in images[TE_COMPARE_S]["regions"]}
    se_rows = {row["name"]: row for row in spin_echo["regions"]}
    for row in comparison["regions"]:
        ratio = se_rows[row["name"]]["mean_magnitude"] / gre_rows[row["name"]]["mean_magnitude"]
        assert abs(row["se_over_gre"] - ratio) < 1e-5
    saved_ref = document["spin_echo"]["reference_isochromat"]
    assert abs(saved_ref["gre_phase_rad"] - reference["gre_phase_rad"]) < 1e-4
    assert abs(saved_ref["se_phase_rad"] - reference["se_phase_rad"]) < 1e-4
    _mrzero_close(saved_ref["gre_mean_magnitude"], reference["gre_mean_magnitude"])
    assert "T2* was not simulated" in " ".join(document["limits"])
    assert "not an echo time" in " ".join(document["limits"]).lower() or any(
        "not TE" in line for line in document["limits"]
    )
    for name in (
        "gradient_echo_te_sequence.png",
        "gradient_echo_te_echo_vs_delay.png",
        "gradient_echo_te_contrast.png",
        "gradient_echo_te_spin_echo.png",
        "gradient_echo_te.json",
    ):
        file = OUT / name
        assert file.is_file()
        assert file.stat().st_size > 1000


def test_text_states_what_was_simulated():
    import fid_to_image.gradient_echo_te as mod

    source = Path(mod.__file__).read_text()
    doc = (ROOT / "docs" / "gradient-echo-te.md").read_text()
    readme = (ROOT / "README.md").read_text()
    for text in (source, doc, readme):
        assert "Educational simulation" not in text
        assert "not in-vivo" not in text
        assert "in vivo" not in text
        assert "literature values" not in text
        assert "已复现" not in text
    for text in (source, doc):
        assert "clinical" not in text.lower()
        assert "patient" not in text.lower()
        assert "brain" not in text.lower()
        assert "scanner-validated" not in text
        assert "pull request" not in text.lower()
        assert "T2* was not simulated" in text or "T2* was not simulated" in doc
        assert "No field map" in text or "no field map" in text
    assert "It is not an echo time." in doc
    assert TITLE_ZH in doc
    assert TITLE_ZH in readme
    assert "gradient-echo-te.md" in readme
    assert "run_gradient_echo_te_demo.py" in readme
    assert "1562.5" in doc
    assert "7.3398" in doc
    assert "19.530" in doc
    assert "19.760" in doc
