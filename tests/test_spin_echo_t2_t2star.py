"""Physical, timing, numerical-convergence and reproducibility checks."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import pytest
from matplotlib.ft2font import FT2Font

from fid_to_image.spin_echo_t2_t2star import (
    DEMO_SEED, FIGURE_NAMES, HWHM_HZ, N_POSITIONS, T2_S, T2_STAR_S,
    TE_MAIN_S, TE_SWEEP_S, _cjk_font, build_sequence, characteristic,
    ensemble, frequency_grid, run_experiment, teaching_document,
)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/demo_outputs/spin_echo_t2_t2star"


@pytest.fixture(scope="module")
def bundle():
    return run_experiment(seed=42)


@pytest.mark.parametrize("kind", ("gre", "se"))
@pytest.mark.parametrize("te", TE_SWEEP_S)
def test_actual_pulse_centers_and_echo_center(kind, te):
    seq = build_sequence(kind=kind, te_s=te)
    ok, errors = seq.check_timing()
    assert ok, errors
    absolute, pulses, sample_time, gradient_areas = 0.0, [], [], []
    for block_id in seq.block_events:
        block = seq.get_block(block_id)
        if block.rf is not None:
            pulses.append((absolute + block.rf.delay + block.rf.center, block.rf.use))
        if block.adc is not None:
            adc = block.adc
            assert adc.num_samples == 1
            sample_time.append(absolute + adc.delay + adc.dwell / 2)
        if block.gx is not None:
            gradient_areas.append(block.gx.area)
        absolute += seq.block_durations[block_id]
    assert sample_time[0] - pulses[0][0] == pytest.approx(te, abs=1e-12)
    if kind == "se":
        assert [p[1] for p in pulses] == ["excitation", "refocusing"]
        assert pulses[1][0] - pulses[0][0] == pytest.approx(te / 2, abs=1e-12)
        assert not gradient_areas
    else:
        assert len(pulses) == 1
        assert gradient_areas[0] + gradient_areas[1] / 2 == pytest.approx(0, abs=1e-10)
        kspace = seq.calculate_kspace(output_as_dict=True)
        np.testing.assert_allclose(kspace["k_traj_adc"], 0, atol=1e-7)


def test_control_changes_only_static_frequencies():
    x, b0, pd = ensemble(dispersed=True)
    xc, b0c, pdc = ensemble(dispersed=False)
    np.testing.assert_array_equal(x, xc)
    np.testing.assert_array_equal(pd, pdc)
    assert pd.sum() == pytest.approx(1)
    assert np.all(pd > 0)
    assert np.any(b0 != 0) and np.all(b0c == 0)
    assert len(np.unique(x)) == N_POSITIONS
    assert 0 in x
    frequency, weight = frequency_grid()
    np.testing.assert_allclose(frequency, -frequency[::-1])
    np.testing.assert_allclose(weight, weight[::-1])
    assert weight[len(weight) // 2] > weight[0]


def test_lorentzian_rate_relation_and_finite_grid_convergence(bundle):
    assert 1 / T2_STAR_S == pytest.approx(1 / T2_S + 2 * np.pi * HWHM_HZ)
    check = bundle["distribution_check"]
    assert check["max_abs_characteristic_error"] < 1.4e-3
    assert check["max_imaginary_residual"] < 1e-12
    assert check["refined_max_abs_characteristic_error"] < check["max_abs_characteristic_error"] * 0.6
    assert check["refined_vs_default_max_abs_diff"] < 8e-4
    assert characteristic([0])[0] == pytest.approx(1)
    np.testing.assert_allclose(characteristic(TE_SWEEP_S).real,
                               np.exp(-2 * np.pi * HWHM_HZ * np.array(TE_SWEEP_S)), atol=1.4e-3)


def test_engine_adc_matches_independent_complex_finite_ensemble(bundle):
    for row in bundle["traces"]:
        assert np.all(np.diff(row["time_s"]) > 0)
        assert row["checks"]["complex_finite_ensemble_max_abs_error"] < 1e-5
        assert abs(row["checks"]["echo_time_error_s"]) < 1e-8
        assert row["checks"]["echo_spatial_moment_per_m"] < 5e-4
        assert row["checks"]["pulseq_timing_ok"] is True
        index = row["echo_index"]
        assert row["echo_abs"] == abs(row["signal"][index])
        if row["kind"] == "gre":
            # This must be an actual spatial gradient echo, not an FID renamed
            # as a GRE: null spatial phase before readout and a recovered peak.
            early = (row["time_s"] > 0.003) & (row["time_s"] < 0.010)
            assert max(abs(row["signal"][early])) < 0.01
            near_echo = abs(row["time_s"] - TE_MAIN_S) < 0.0005
            assert row["echo_abs"] >= max(abs(row["signal"][near_echo])) - 2e-4


def test_no_spread_overlaps_and_static_spread_only_hurts_gre(bundle):
    records = {(r["kind"], r["dispersed"]): r for r in bundle["sweeps"]}
    expected = np.exp(-np.array(TE_SWEEP_S) / T2_S)
    for kind in ("gre", "se"):
        np.testing.assert_allclose(records[kind, False]["echo_abs"], expected, atol=2e-6)
    np.testing.assert_allclose(records["se", True]["echo_abs"], expected, atol=2e-6)
    spread = records["gre", True]["echo_abs"]
    np.testing.assert_allclose(spread, np.exp(-np.array(TE_SWEEP_S) / T2_STAR_S), rtol=0.002, atol=1e-6)
    assert np.all(spread < expected)
    assert np.all(np.diff(spread) < 0)
    assert records["gre", True]["fit"]["time_constant_s"] == pytest.approx(T2_STAR_S, rel=0.002)
    for key in (("gre", False), ("se", False), ("se", True)):
        assert records[key]["fit"]["time_constant_s"] == pytest.approx(T2_S, abs=2e-6)
    for record in records.values():
        for check in record["checks"]:
            assert abs(check["echo_time_error_s"]) < 1e-8
            assert check["complex_finite_ensemble_max_abs_error"] < 1e-5


def test_refocusing_is_phase_conjugation_not_restoration_of_t2(bundle):
    phase = bundle["phase"]
    gre, se = phase["gre"], phase["se"]
    frequency = phase["selected_frequency_hz"]
    time = phase["time_s"]
    np.testing.assert_allclose(gre["representative_xy"],
                               np.exp(-time[:, None] / T2_S) * np.exp(-2j * np.pi * time[:, None] * frequency), atol=3e-7)
    np.testing.assert_allclose(se["representative_xy"][2], se["representative_xy"][1].conj(), atol=3e-7)
    # After the reflection, the sign of frequency is unchanged, not reversed.
    np.testing.assert_allclose(se["representative_xy"][3] / se["representative_xy"][2],
                               np.exp(-0.015 / T2_S) * np.exp(-2j * np.pi * 0.015 * frequency), atol=4e-7)
    np.testing.assert_allclose(se["representative_xy"][-1], np.exp(-TE_MAIN_S / T2_S), atol=3e-7)
    assert se["coherence"][-1] == pytest.approx(1, abs=1e-6)
    assert gre["coherence"][-1] < 0.23
    np.testing.assert_allclose(gre["individual_mean_length"], se["individual_mean_length"], atol=3e-7)
    assert se["individual_mean_length"][-1] < 0.48


def test_font_and_committed_json_are_complete_and_match_fresh_run(bundle):
    face = FT2Font(_cjk_font())
    assert all(ord(char) in face.get_charmap() for char in "射频脉冲梯度回波相位散开收回静态频率分散合磁化幅度")
    saved = json.loads((OUT / "spin_echo_t2_t2star.json").read_text(encoding="utf-8"))
    fresh = teaching_document(bundle)
    assert saved["seed"] == DEMO_SEED == 42
    assert saved["figures"] == list(FIGURE_NAMES)
    assert saved["simulation"]["internal_T2dash"] == "infinity (disabled)"
    assert saved["simulation"]["isochromat_count"] == N_POSITIONS * len(frequency_grid()[0])
    assert "not a clinical tool" in saved["limits"][0]
    assert saved["teaching"]["note"] == "Teaching values, not measured tissue values."
    for actual, expected in zip(fresh["sweeps"], saved["sweeps"]):
        assert actual["kind"] == expected["kind"]
        np.testing.assert_allclose(actual["echo_abs"], expected["echo_abs"], atol=2e-6)
    for actual, expected in zip(bundle["traces"], saved["traces"]):
        np.testing.assert_allclose(abs(actual["signal"]),
                                   [np.hypot(s["real"], s["imag"]) for s in expected["signal"]], atol=2e-6)


def test_script_and_entry_are_reproducible_and_preserve_committed_files(tmp_path):
    original = {p.name: p.read_bytes() for p in OUT.iterdir() if p.is_file()}
    destinations = [tmp_path / "script", tmp_path / "entry"]
    commands = [
        [sys.executable, str(ROOT / "scripts/run_spin_echo_t2_t2star_demo.py")],
        [sys.executable, str(ROOT / "scripts/run_teaching_demos.py"), "run", "spin_echo_t2_t2star"],
    ]
    for command, destination in zip(commands, destinations):
        proc = subprocess.run(command + ["--seed", "42", "--out", str(destination)],
                              cwd=ROOT, env=dict(os.environ, PYTHONUTF8="1"),
                              capture_output=True, encoding="utf-8", check=False)
        assert proc.returncode == 0, proc.stderr
        assert "Glyph" not in proc.stderr
        assert sorted(p.name for p in destination.glob("*.png")) == sorted(FIGURE_NAMES)
        for name in FIGURE_NAMES:
            assert (destination / name).stat().st_size > 20_000
    for name in list(FIGURE_NAMES) + ["spin_echo_t2_t2star.json"]:
        assert (destinations[0] / name).read_bytes() == (destinations[1] / name).read_bytes()
    assert original == {p.name: p.read_bytes() for p in OUT.iterdir() if p.is_file()}


@pytest.mark.parametrize("args", [dict(kind="fid", te_s=.06), dict(kind="gre", te_s=.001),
                                  dict(kind="se", te_s=float("nan")), dict(kind="se", te_s=.01001)])
def test_invalid_sequence_request_fails_before_simulation(args):
    with pytest.raises(ValueError):
        build_sequence(**args)
