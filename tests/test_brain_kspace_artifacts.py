"""Tests for the BrainWeb Cartesian k-space artifact demo."""

from __future__ import annotations

import inspect
import json
import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import pytest

from fid_to_image.brain_kspace_artifacts import (
    ALIAS_MATRIX,
    B0_TESLA,
    DATA_PATH,
    DEMO_SEED,
    DIRECTIONAL_KX,
    DIRECTIONAL_KY,
    GAMMA_BAR_1H_HZ_PER_T,
    TITLE_ZH,
    TRUNCATION_MILD,
    TRUNCATION_STRONG,
    cartesian_sequence,
    compute,
    explicit_sample,
    fourier_samples,
    load_phantom,
    one_spin_check,
    outer_k,
    played_ordinates,
    reconstruct,
    teaching_document,
    undersample_phase,
)
from fid_to_image.fid_spectrum import F0_HZ, WATER_PPM

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "demo_outputs" / "brain_kspace_artifacts"
JSON_PATH = OUT / "brain_kspace_artifacts.json"
SHA256 = "90965d06762aaaf0b4c0afafc2920af2dc55759358db81842ed654f906f79d17"


@pytest.fixture(scope="module")
def bundle():
    return compute(seed=DEMO_SEED, with_sequence=False)


@pytest.fixture(scope="module")
def fresh(bundle):
    return teaching_document(bundle)


def test_phantom_file_is_the_vendored_slice():
    phantom = load_phantom()
    assert phantom["sha256"] == SHA256
    assert tuple(phantom["npz_shape"]) == (181, 217)
    assert phantom["image"].shape == (217, 181)
    meta = phantom["meta"]
    assert int(meta["slice_idx"]) == 182
    assert int(meta["subsample"]) == 2
    with np.load(DATA_PATH) as archive:
        assert archive["pd_wm"].shape == (181, 217)
        assert archive["pd_gm"].shape == (181, 217)
        assert archive["pd_csf"].shape == (181, 217)
        assert int(archive["slice_idx"]) == 182
        assert int(archive["subsample"]) == 2
    assert phantom["channels"]["pd_wm"].shape == (217, 181)
    summed = phantom["channels"]["pd_wm"] + phantom["channels"]["pd_gm"] + phantom["channels"]["pd_csf"]
    assert np.max(np.abs(summed - phantom["image"])) < 1e-6
    assert phantom["fov_y_m"] == pytest.approx(0.217)
    assert phantom["fov_x_m"] == pytest.approx(0.181)
    assert DATA_PATH.is_file()


def test_fourier_samples_round_trip_and_are_not_an_adc(bundle, fresh):
    image = bundle["phantom"]["image"]
    samples = bundle["samples"]
    rebuilt = reconstruct(samples)
    assert samples.shape == image.shape
    assert np.max(np.abs(rebuilt - image)) < 1e-12
    assert np.max(np.abs(np.imag(rebuilt))) < 1e-12
    dc = explicit_sample(image, bundle["y_m"], bundle["x_m"], 0.0, 0.0)
    assert dc.real == pytest.approx(float(np.mean(image)))
    assert abs(dc.imag) < 1e-12
    assert abs(samples[0, 0] - dc) < 1e-12
    assert fresh["samples"]["kind"] == "discrete_fourier_transform"
    assert fresh["samples"]["not_simulated_adc"] is True
    assert fresh["reconstruction"]["transform"] == "numpy.fft.fftshift(numpy.fft.fft2)"
    assert fresh["reconstruction"]["apodization"] == "none"
    assert fresh["reconstruction"]["zero_filling"] == "none"
    assert "not a simulated ADC" in fresh["claim"]
    assert fresh["field"]["B0_tesla"] == B0_TESLA == 3.0
    assert fresh["field"]["gamma_bar_1H_Hz_per_T"] == GAMMA_BAR_1H_HZ_PER_T
    assert fresh["field"]["f0_Hz"] == F0_HZ
    assert fresh["field"]["water_ppm"] == WATER_PPM
    assert fresh["seed"] == 42


def test_truncation_rings_and_does_not_keep_the_full_matrix(bundle):
    image = bundle["phantom"]["image"]
    full_ky = outer_k(image.shape[0], bundle["phantom"]["fov_y_m"])
    full_kx = outer_k(image.shape[1], bundle["phantom"]["fov_x_m"])
    mild = bundle["truncations"][TRUNCATION_MILD]
    strong = bundle["truncations"][TRUNCATION_STRONG]
    assert mild["samples"].shape == (109, 91)
    assert strong["samples"].shape == (55, 45)
    assert mild["image"].shape == mild["samples"].shape
    assert strong["image"].shape == strong["samples"].shape
    for level, outer_max in ((mild, 260.0), (strong, 140.0)):
        coverage = level["coverage"]
        assert coverage["outer_ky_per_m"] < full_ky
        assert coverage["outer_kx_per_m"] < full_kx
        assert coverage["outer_ky_per_m"] < outer_max
        assert coverage["fov_y_m"] == pytest.approx(0.217)
        assert coverage["fov_x_m"] == pytest.approx(0.181)
        assert coverage["delta_ky_per_m"] == pytest.approx(-1.0 / 0.217)
        profile = level["profile"]
        assert profile["undershoot_value"] < 0.0
        assert profile["undershoot_fraction"] > 0.05
        assert profile["rise_10_90_m"] > 0.001
    assert mild["profile"]["overshoot_fraction"] > 0.05
    assert mild["profile"]["tissue_peak_value"] > 1.0
    # The coarse edge sample misses the Gibbs peak and stays below the plateau.
    assert strong["profile"]["overshoot_fraction"] < 0.0
    assert strong["profile"]["tissue_peak_value"] < 1.0
    assert strong["profile"]["rise_10_90_m"] > mild["profile"]["rise_10_90_m"]
    assert strong["profile"]["ripple"] > mild["profile"]["ripple"]
    assert mild["profile"]["undershoot_value"] == pytest.approx(-0.0854, abs=1e-3)
    assert strong["profile"]["rise_10_90_m"] == pytest.approx(0.00626, rel=1e-3)


def test_directional_blur_follows_the_truncated_axis(bundle):
    image = bundle["phantom"]["image"]
    fov_y = bundle["phantom"]["fov_y_m"]
    fov_x = bundle["phantom"]["fov_x_m"]
    ky = bundle["directional"]["ky"]
    kx = bundle["directional"]["kx"]
    assert ky["samples"].shape == DIRECTIONAL_KY == (55, 181)
    assert kx["samples"].shape == DIRECTIONAL_KX == (217, 45)
    assert ky["coverage"]["outer_kx_per_m"] == pytest.approx(outer_k(image.shape[1], fov_x))
    assert ky["coverage"]["outer_ky_per_m"] < outer_k(image.shape[0], fov_y)
    assert kx["coverage"]["outer_ky_per_m"] == pytest.approx(outer_k(image.shape[0], fov_y))
    assert kx["coverage"]["outer_kx_per_m"] < outer_k(image.shape[1], fov_x)
    assert ky["profile"]["rise_10_90_m"] > ky["full_profile"]["rise_10_90_m"] * 1.5
    assert kx["profile"]["rise_10_90_m"] > kx["full_profile"]["rise_10_90_m"] * 2.0
    assert ky["profile"]["rise_10_90_m"] == pytest.approx(0.003584, rel=1e-3)
    assert kx["profile"]["rise_10_90_m"] == pytest.approx(0.005325, rel=1e-3)


def test_alias_wraps_by_one_readout_field_of_view(bundle):
    alias = bundle["alias"]
    coverage = alias["coverage"]
    assert (coverage["n_phase"], coverage["n_read"]) == ALIAS_MATRIX == (217, 121)
    assert coverage["fov_x_m"] == pytest.approx(0.121)
    assert coverage["delta_x_m"] == pytest.approx(0.001)
    assert abs(coverage["delta_kx_per_m"]) == pytest.approx(1.0 / 0.121)
    assert abs(coverage["delta_kx_per_m"]) > 1.0 / bundle["phantom"]["fov_x_m"]
    assert alias["wrap_distance_x_m"] == pytest.approx(0.121)
    assert abs(alias["wrap_distance_y_m"]) < 1e-12
    assert alias["source_x_m"] == pytest.approx(-0.071)
    assert alias["wrapped_x_m"] == pytest.approx(0.050)
    assert alias["source_pd"] == pytest.approx(0.835, abs=1e-3)
    assert alias["wrapped_pd"] > alias["source_pd"] + 0.5
    assert alias["image"].shape == (217, 121)


def test_replica_keeps_the_full_matrix_and_skips_lines(bundle):
    samples = bundle["samples"]
    replica = bundle["replica"]
    kept, mask = undersample_phase(samples, 2)
    assert kept.shape == samples.shape == (217, 181)
    assert int(mask.sum()) == 109 * 181
    assert np.all(kept[~mask] == 0)
    assert replica["n_lines"] == 109
    assert replica["image"].shape == (217, 181)
    lag = replica["lag"]
    assert lag["lag_samples"] == 108
    assert lag["lag_m"] == pytest.approx(0.108)
    assert lag["correlation_ratio"] == pytest.approx(0.9927, abs=1e-3)
    assert abs(outer_k(217, 0.217) - 497.6958525345622) < 1e-9


def test_played_grid_includes_zero_for_the_odd_matrix():
    ky = played_ordinates(217, 0.217)
    kx = played_ordinates(181, 0.181)
    assert ky[0] == pytest.approx(497.6958525345622)
    assert kx[0] == pytest.approx(497.2375690607735)
    assert 0.0 in set(np.round(ky, decimals=12))
    assert 0.0 in set(np.round(kx, decimals=12))
    samples = fourier_samples(np.ones((5, 5)))
    assert reconstruct(samples).shape == (5, 5)
    assert np.max(np.abs(reconstruct(samples) - 1.0)) < 1e-12


def test_small_odd_sequence_matches_the_phase_model():
    fov_y, fov_x = 0.217, 0.181
    seq, meta, kx_adc, ky_adc = cartesian_sequence(
        n_read=11,
        n_phase=9,
        fov_x_m=fov_x,
        fov_y_m=fov_y,
    )
    assert meta["played_ky_max_abs_error_per_m"] < 1e-4
    assert abs(meta["kx_center_per_m"]) < 1e-6
    assert meta["ky_first_per_m"] == pytest.approx(played_ordinates(9, fov_y)[0])
    assert meta["b0_tesla"] == 3.0
    spin = one_spin_check(seq, kx_adc, ky_adc, seed=42)
    assert spin["kind"] == "simulated_adc"
    assert spin["max_rel_error"] < 1e-4
    assert spin["n_isochromats"] == 1


def test_committed_json_matches_a_fresh_fourier_run(bundle, fresh):
    saved = json.loads(JSON_PATH.read_text())
    assert saved["seed"] == 42
    assert saved["method"] == "brain_cartesian_fourier_samples"
    assert saved["samples"]["not_simulated_adc"] is True
    assert saved["samples"]["roundtrip_max_abs_error"] == pytest.approx(
        fresh["samples"]["roundtrip_max_abs_error"], abs=1e-18
    )
    assert saved["reference"]["n_phase"] == 217
    assert saved["reference"]["n_read"] == 181
    assert saved["reference"]["g_abs_mT_per_m"] == pytest.approx(6.488235, rel=1e-6)
    assert saved["reference"]["outer_ky_per_m"] == pytest.approx(fresh["reference"]["outer_ky_per_m"])
    assert saved["truncation"]["mild"]["profile"]["undershoot_value"] == pytest.approx(
        fresh["truncation"]["mild"]["profile"]["undershoot_value"]
    )
    assert saved["truncation"]["strong"]["profile"]["ripple"] == pytest.approx(
        fresh["truncation"]["strong"]["profile"]["ripple"]
    )
    assert saved["aliasing"]["wrap_distance_x_m"] == pytest.approx(0.121)
    assert saved["aliasing"]["wrapped_pd"] == pytest.approx(fresh["aliasing"]["wrapped_pd"])
    assert saved["replicas"]["lag_samples"] == 108
    assert saved["replicas"]["n_lines_acquired"] == 109
    assert saved["replicas"]["correlation_ratio"] == pytest.approx(0.992669, rel=1e-6)
    assert saved["partial_fourier"]["n_lines_acquired"] == 136
    assert saved["partial_fourier"]["zero_fill"]["profile"]["rise_10_90_m"] == pytest.approx(
        fresh["partial_fourier"]["zero_fill"]["profile"]["rise_10_90_m"]
    )
    assert saved["partial_fourier"]["homodyne"]["max_abs_error"] == pytest.approx(
        fresh["partial_fourier"]["homodyne"]["max_abs_error"], rel=1e-6
    )
    assert saved["window"]["windowed_ripple"] == pytest.approx(fresh["window"]["windowed_ripple"])
    assert saved["window"]["unwindowed_rise_10_90_m"] == pytest.approx(0.0026115417, rel=1e-6)
    assert saved["phase_wrap"]["wrap_distance_y_m"] == pytest.approx(-0.151)
    assert saved["phase_wrap"]["wrapped_pd"] == pytest.approx(fresh["phase_wrap"]["wrapped_pd"])
    assert saved["incoherent"]["n_lines_acquired"] == 93
    assert saved["incoherent"]["rms_tissue_pd_above_0.2"] == pytest.approx(
        fresh["incoherent"]["rms_tissue_pd_above_0.2"]
    )
    assert saved["motion"]["measured_lag_samples"] == 31
    assert saved["motion"]["measured_lag_m"] == pytest.approx(0.031)
    assert saved["spike"]["period_y_m"] == pytest.approx(0.031)
    assert saved["spike"]["period_x_m"] == pytest.approx(fresh["spike"]["period_x_m"])
    assert saved["zipper"]["line_x_m"] == pytest.approx(0.04)
    assert saved["zipper"]["rms_on_line"] == pytest.approx(fresh["zipper"]["rms_on_line"])
    assert saved["zipper"]["delta_f_Hz"] == pytest.approx(-11049.7237569, rel=1e-7)
    assert "no field map" in saved["omitted"]
    sequence = saved["sequence"]
    assert sequence["one_spin"]["kind"] == "simulated_adc"
    assert sequence["one_spin"]["max_rel_error"] == pytest.approx(1.4079845e-5, rel=1e-4)
    assert sequence["reference"]["played_ky_max_abs_error_per_m"] < 1e-6
    assert "brain samples are not" in sequence["note"]
    for name in saved["figures"]:
        file = OUT / name
        assert file.is_file()
        assert file.stat().st_size > 20_000


def test_partial_fourier_zero_fill_blurs_and_homodyne_restores(bundle, fresh):
    partial = bundle["partial_fourier"]
    assert partial["n_keep"] == 136
    assert partial["ky_missing_min_per_m"] > 100.0
    assert partial["ky_cut_per_m"] == pytest.approx(124.423963, rel=1e-6)
    zero = partial["profile"]["rise_10_90_m"]
    full = partial["full_profile"]["rise_10_90_m"]
    assert zero == pytest.approx(0.00272231, rel=1e-4)
    assert full == pytest.approx(0.00176838, rel=1e-4)
    assert zero > full
    assert partial["imag_peak"] == pytest.approx(0.120130, rel=1e-4)
    assert partial["imag_peak_y_m"] == pytest.approx(-0.077)
    assert partial["conjugate_max_abs_error"] < 1e-12
    assert partial["homodyne_max_abs_error"] < 1e-9
    weights = partial["weights"]
    assert int(np.sum(np.isclose(weights, 0.0))) == 81
    assert int(np.sum(np.isclose(weights, 1.0))) == 55
    assert int(np.sum(np.isclose(weights, 2.0))) == 81
    record = fresh["partial_fourier"]
    assert record["fraction"] == pytest.approx(136 / 217)
    assert record["missing_side"] == "positive ky"
    assert "zeros" in record["zero_fill"]["reconstruction"]
    assert "real part" in record["homodyne"]["reconstruction"]


def test_hamming_reduces_ripple_and_widens_the_same_edge(bundle):
    bare = bundle["truncations"][TRUNCATION_MILD]["profile"]
    apod = bundle["window"]["profile"]
    assert bare["ripple"] == pytest.approx(0.22233653, rel=1e-5)
    assert bare["rise_10_90_m"] == pytest.approx(0.00261154, rel=1e-4)
    assert apod["ripple"] == pytest.approx(0.114070, rel=1e-4)
    assert apod["rise_10_90_m"] == pytest.approx(0.00495391, rel=1e-4)
    assert apod["ripple"] < bare["ripple"]
    assert apod["rise_10_90_m"] > bare["rise_10_90_m"]
    assert apod["undershoot_value"] > bare["undershoot_value"]
    weights = bundle["window"]["weights_y"]
    assert weights[len(weights) // 2] == pytest.approx(1.0)
    assert weights[0] == pytest.approx(0.08)


def test_phase_wrap_folds_one_field_of_view_along_y(bundle):
    wrap = bundle["phase_wrap"]
    coverage = wrap["coverage"]
    assert (coverage["n_phase"], coverage["n_read"]) == (151, 181)
    assert coverage["fov_y_m"] == pytest.approx(0.151)
    assert coverage["delta_y_m"] == pytest.approx(0.001)
    assert abs(coverage["delta_ky_per_m"]) == pytest.approx(1.0 / 0.151)
    assert wrap["source_y_m"] == pytest.approx(0.091)
    assert wrap["source_x_m"] == pytest.approx(-0.016)
    assert wrap["wrapped_y_m"] == pytest.approx(-0.060)
    assert wrap["wrapped_x_m"] == pytest.approx(-0.016)
    assert wrap["wrap_distance_y_m"] == pytest.approx(-0.151)
    assert abs(wrap["wrap_distance_x_m"]) < 1e-12
    assert wrap["source_pd"] == pytest.approx(0.996078, rel=1e-5)
    assert wrap["wrapped_pd"] == pytest.approx(1.776078, rel=1e-5)
    assert wrap["wrapped_pd"] > wrap["source_pd"] + 0.5
    assert wrap["image"].shape == (151, 181)


def test_incoherent_mask_is_irregular_and_aliases(bundle):
    incoh = bundle["incoherent"]
    assert incoh["n_lines"] == 93
    assert incoh["central_lines"] == 31
    assert incoh["rms_tissue"] == pytest.approx(0.0520583, rel=1e-4)
    assert incoh["rms_background"] == pytest.approx(0.0432499, rel=1e-4)
    assert len(incoh["gap_values"]) >= 5
    assert 1 in incoh["gap_values"]
    assert max(incoh["gap_values"]) >= 8
    centered = np.fft.fftshift(incoh["mask"], axes=0)
    assert bool(centered[217 // 2, 0])
    assert incoh["mask"].shape == (217, 181)
    assert int(incoh["mask"].sum()) == 93 * 181
    assert not np.array_equal(incoh["mask"], bundle["replica"]["mask"])
    assert np.all(incoh["samples"][~incoh["mask"]] == 0)


def test_motion_ghosts_are_one_period_apart(bundle):
    motion = bundle["motion"]
    ghost = motion["ghost"]
    shifts = np.asarray(motion["shifts_m"])
    assert shifts.max() == pytest.approx(0.006)
    assert shifts.min() == pytest.approx(-0.005405813, rel=1e-5)
    assert ghost["lag_samples"] == 31
    assert ghost["lag_m"] == pytest.approx(0.031)
    assert ghost["lag_samples"] * 7 == 217
    phase = motion["phase"]
    assert np.max(np.abs(np.abs(motion["samples"]) - np.abs(bundle["samples"]))) < 1e-12
    assert np.max(np.abs(phase)) > 1.0


def test_spike_period_matches_the_corrupted_sample(bundle):
    spike = bundle["spike"]
    assert spike["ky_per_m"] == pytest.approx(-7.0 / 0.217)
    assert spike["kx_per_m"] == pytest.approx(-5.0 / 0.181)
    assert spike["period_x_m"] == pytest.approx(0.181 / 5.0, rel=1e-4)
    assert spike["period_y_m"] == pytest.approx(0.217 / 7.0, rel=1e-5)
    assert abs(spike["period_x_m"] - 1.0 / abs(spike["kx_per_m"])) < 1e-5
    assert abs(spike["period_y_m"] - 1.0 / abs(spike["ky_per_m"])) < 1e-6
    added = spike["samples"][7, 5] - bundle["samples"][7, 5]
    assert added.real == pytest.approx(0.16)
    assert abs(added.imag) < 1e-15


def test_zipper_is_one_readout_column(bundle, fresh):
    zipper = bundle["zipper"]
    assert zipper["x_m"] == pytest.approx(0.040)
    assert zipper["column"] == 130
    assert zipper["delta_f_Hz"] == pytest.approx(-11049.7237569, rel=1e-7)
    assert zipper["rms_line"] == pytest.approx(0.374702, rel=1e-4)
    assert zipper["rms_neighbor"] < 1e-12
    record = fresh["zipper"]
    assert record["x0_m"] == pytest.approx(0.040)
    assert record["apodization"] == "none"
    assert record["zero_filling"] == "none"
    assert record["not_simulated_adc"] is True


def test_docs_and_figures_state_the_split_and_the_citation():
    import fid_to_image.brain_kspace_artifacts as mod

    source = Path(mod.__file__).read_text()
    doc = (ROOT / "docs" / "brain-kspace-artifacts.md").read_text()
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
    for name in (
        "render_f1_reference",
        "render_f2_truncation",
        "render_f3_directional",
        "render_f4_alias",
        "render_f5_replicas",
        "render_f6_partial_fourier",
        "render_f7_window",
        "render_f8_phase_wrap",
        "render_f9_incoherent",
        "render_f10_motion",
        "render_f11_spike",
        "render_f12_zipper",
    ):
        body = inspect.getsource(getattr(mod, name))
        assert "TE" not in body
        assert "echo time" not in body.lower()
    assert "educational digital phantom" in doc
    assert "Collins et al., NeuroImage 1998" in doc
    assert "not a simulated ADC" in doc
    assert "10.80 cm" in doc
    assert "12.10 cm" in doc
    assert "2.722 mm" in doc
    assert "4.954 mm" in doc
    assert "15.10 cm" in doc
    assert "3.10 cm" in doc
    assert "36.200 mm" in doc
    assert "−11049.7 Hz" in doc
    assert "no field map" in doc
    assert "brain_kspace_partial_fourier.png" in doc
    assert "brain_kspace_zipper.png" in doc
    assert "6.4882" in doc
    assert TITLE_ZH in doc
    assert TITLE_ZH in readme
    assert "brain-kspace-artifacts.md" in readme
    assert "run_brain_kspace_artifacts_demo.py" in readme
    assert "run_brain_kspace_artifacts_demo.py" in doc
    assert "Collins et al., NeuroImage 1998" in readme
    assert "not a simulated ADC" in readme
    assert "not scanner data" in readme
