"""Physical and end-to-end checks for repeated spoiled gradient echoes."""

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

from fid_to_image.steady_state import (
    ADC_DWELL_S, DEMO_SEED, FIGURE_NAMES, FLIP_DEG, N_ADC, N_REPETITIONS,
    SWEEP_FLIPS_DEG, SWEEP_REPETITIONS, T1_S, T2_S, TAIL_COUNT, TE_S, TR_S,
    _cjk_font, build_sequence, run_steady_state, teaching_document,
)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/demo_outputs/steady_state"


@pytest.fixture(scope="module")
def bundle():
    return run_steady_state(seed=42)


@pytest.fixture(scope="module")
def document():
    return json.loads((OUT / "steady_state.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("tr", TR_S)
def test_sequence_repeats_identical_rf_and_places_real_gradient_echo(tr):
    seq = build_sequence(tr_s=tr, repetitions=4)
    ok, errors = seq.check_timing()
    assert ok, errors
    elapsed, rf_times, rf_signals, adc_times, areas = 0.0, [], [], [], []
    for block_id in seq.block_events:
        block = seq.get_block(block_id)
        if block.rf is not None:
            rf_times.append(elapsed + block.rf.delay + block.rf.center)
            rf_signals.append(block.rf.signal)
            assert block.rf.phase_offset == 0
            assert block.rf.use == "excitation"
        if block.adc is not None:
            adc = block.adc
            assert adc.num_samples == N_ADC
            assert adc.dwell == pytest.approx(ADC_DWELL_S)
            adc_times.append(elapsed + adc.delay + (N_ADC / 2) * adc.dwell)
        if block.gx is not None:
            areas.append(block.gx.area)
        elapsed += seq.block_durations[block_id]
    np.testing.assert_allclose(np.diff(rf_times), tr, atol=1e-12)
    np.testing.assert_allclose(np.asarray(adc_times) - rf_times, TE_S, atol=1e-12)
    for pulse in rf_signals[1:]:
        np.testing.assert_array_equal(pulse, rf_signals[0])
    # Each repetition has a negative prephaser, positive readout, then spoiler.
    gradient_areas = np.asarray(areas).reshape(4, 3)
    np.testing.assert_allclose(gradient_areas[:, 0] + gradient_areas[:, 1] / 2, 0, atol=1e-12)
    assert np.all(gradient_areas[:, 2] > gradient_areas[:, 1])
    assert elapsed == pytest.approx(4 * tr, abs=1e-12)


def test_imported_sequence_and_recorder_match_engine_adc(bundle):
    for train in bundle["trains"]:
        checks = train["checks"]
        assert checks["sequence_timing_ok"] is True
        assert checks["max_adc_recorder_abs_diff"] < 1e-7
        assert checks["max_te_abs_error_s"] < 1e-8
        assert checks["max_tr_abs_error_s"] < 1e-8
        assert checks["max_echo_gradient_moment_per_m"] < 5e-6
        rec = train["recorded"]
        samples = rec["adc"].reshape(N_REPETITIONS, N_ADC)
        np.testing.assert_allclose(abs(samples[:, N_ADC // 2]), train["echo_abs"], atol=1e-7)
        assert np.all(np.diff(rec["time_s"]) >= -1e-9)
        # Dephasing reduces the net amplitude without removing each spin's xy.
        assert np.all(rec["transverse_net_abs"] <= rec["transverse_individual_mean"] + 1e-6)
        late_first_tr = (rec["time_s"] > 0.012) & (rec["time_s"] < 0.030)
        assert rec["transverse_individual_mean"][late_first_tr].mean() > 0.5
        # The readout's remaining half-area is not an integer cycle. The
        # explicit spoiler leaves a small residual; ideal reset removes it
        # before the next RF, rather than claiming gradients erase xy.
        remaining = rec["transverse_net_abs"][late_first_tr] / rec["transverse_individual_mean"][late_first_tr]
        assert remaining.max() < 1e-3


def test_incomplete_recovery_causes_transient_and_tr_dependence(bundle):
    short, long = bundle["trains"]
    first = np.sin(np.deg2rad(FLIP_DEG)) * np.exp(-TE_S / T2_S)
    assert short["echo_abs"][0] == pytest.approx(first, abs=1e-6)
    assert long["echo_abs"][0] == pytest.approx(first, abs=1e-6)
    for train in (short, long):
        pre, post = train["recorded"]["mz_before_rf"], train["recorded"]["mz_after_rf"]
        assert pre[0] == pytest.approx(1)
        assert 0 < pre[1] < 1
        assert pre[1] > post[0]  # T1 recovery between RF pulses.
        np.testing.assert_allclose(post, pre * np.cos(np.deg2rad(FLIP_DEG)), atol=5e-7)
        expected_next = 1 - (1 - post[:-1]) * np.exp(-train["tr_s"] / T1_S)
        np.testing.assert_allclose(pre[1:], expected_next, atol=5e-7)
        assert np.all(np.diff(train["echo_abs"]) <= 1e-7)
        assert train["echo_abs"][1] < first
        assert train["tail_peak_to_peak"] < 1e-7
        assert train["checks"]["analytical_transient_max_abs_diff"] < 2e-6
        assert train["checks"]["analytical_mz_before_max_abs_diff"] < 2e-6
        stable_index = train["steady_from_repetition"] - 1
        relative = abs(train["echo_abs"] - train["steady_signal"]) / train["steady_signal"]
        assert np.all(relative[stable_index:] <= 0.01)
        assert relative[stable_index - 1] > 0.01
    assert short["recorded"]["mz_before_rf"][-1] < long["recorded"]["mz_before_rf"][-1]
    assert short["steady_signal"] < long["steady_signal"]
    assert [train["steady_from_repetition"] for train in (short, long)] == [11, 8]


def test_simulated_flip_sweep_converges_and_has_interior_maximum(bundle):
    for train, sweep in zip(bundle["trains"], bundle["sweeps"]):
        np.testing.assert_array_equal(sweep["flip_deg"], SWEEP_FLIPS_DEG)
        assert sweep["repetitions"] == SWEEP_REPETITIONS
        assert sweep["last_ten_signals"].shape == (TAIL_COUNT, 90)
        assert sweep["max_tail_relative_peak_to_peak"] < 1e-5
        assert sweep["analytical_signal_max_abs_diff"] < 2e-6
        peak = np.argmax(sweep["steady_signal"])
        assert 0 < peak < len(SWEEP_FLIPS_DEG) - 1
        assert sweep["best_sampled_signal"] == sweep["steady_signal"][peak]
        # Continuous Ernst angle is a separate formula check, not plot data.
        ernst = np.rad2deg(np.arccos(np.exp(-sweep["tr_s"] / T1_S)))
        assert abs(sweep["best_sampled_flip_deg"] - ernst) < 0.51
        assert sweep["steady_signal"][peak] > sweep["steady_signal"][-1]
        # Independent batched point experiment vs the 64-isochromat train.
        at_main_flip = np.flatnonzero(SWEEP_FLIPS_DEG == FLIP_DEG)[0]
        assert sweep["steady_signal"][at_main_flip] == pytest.approx(train["steady_signal"], abs=1e-6)
    assert [r["best_sampled_flip_deg"] for r in bundle["sweeps"]] == [16, 35]


def test_committed_numbers_and_scope_match_fresh_simulation(bundle, document):
    fresh = teaching_document(bundle)
    assert fresh["seed"] == document["seed"] == DEMO_SEED == 42
    assert document["field"]["B0_T"] == 3.0
    assert document["field"]["water_Hz"] == 0.0
    assert document["teaching"]["note"] == "Teaching values, not measured tissue values."
    assert document["simulation"]["perfect_spoiling"] is True
    assert "not a clinical tool" in document["limits"][0]
    assert document["figures"] == list(FIGURE_NAMES)
    for saved, current in zip(document["trains"], fresh["trains"]):
        np.testing.assert_allclose(saved["echo_abs"], current["echo_abs"], atol=2e-6)
        np.testing.assert_allclose(saved["recorded"]["mz_before_rf"], current["recorded"]["mz_before_rf"], atol=2e-6)
        np.testing.assert_allclose(saved["recorded"]["mz"], current["recorded"]["mz"], atol=2e-6)
        np.testing.assert_allclose(saved["recorded"]["transverse_net_abs"], current["recorded"]["transverse_net_abs"], atol=2e-6)
    for saved, current in zip(document["flip_sweeps"], fresh["flip_sweeps"]):
        np.testing.assert_allclose(saved["steady_signal"], current["steady_signal"], atol=2e-6)


def test_selected_font_covers_chinese_labels():
    face = FT2Font(_cjk_font())
    available = face.get_charmap()
    assert all(ord(char) in available for char in "射频脉冲纵向磁化采集位置扰相梯度回波稳态翻转角")


def test_entry_runs_in_new_directory_and_preserves_committed_outputs(tmp_path):
    original = {p.name: p.read_bytes() for p in OUT.iterdir() if p.is_file()}
    env = dict(os.environ, PYTHONUTF8="1")
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts/run_teaching_demos.py"), "run", "steady_state",
         "--seed", "42", "--out", str(tmp_path)],
        cwd=ROOT, env=env, capture_output=True, text=True, encoding="utf-8", check=False,
    )
    assert proc.returncode == 0, proc.stderr
    saved = json.loads((tmp_path / "steady_state.json").read_text(encoding="utf-8"))
    assert saved["seed"] == 42
    assert saved["rendering"]["chinese_font_family"]
    assert sorted(p.name for p in tmp_path.glob("*.png")) == sorted(FIGURE_NAMES)
    reference = json.loads(original["steady_state.json"])
    for fresh, committed in zip(saved["trains"], reference["trains"]):
        np.testing.assert_allclose(fresh["echo_abs"], committed["echo_abs"], atol=2e-6)
    for fresh, committed in zip(saved["flip_sweeps"], reference["flip_sweeps"]):
        np.testing.assert_allclose(fresh["steady_signal"], committed["steady_signal"], atol=2e-6)
    for name in FIGURE_NAMES:
        assert (tmp_path / name).read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
        assert (tmp_path / name).stat().st_size > 20_000
    assert {p.name: p.read_bytes() for p in OUT.iterdir() if p.is_file()} == original
