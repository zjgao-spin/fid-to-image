"""Tests for the multi-isochromat FID spectrum demo."""

from __future__ import annotations

import inspect
import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import pytest

from fid_to_image.fid_spectrum import (
    ACQ_DELAYS_S,
    B0_TESLA,
    F0_HZ,
    GAMMA_BAR_1H_HZ_PER_T,
    SET_A_ADC_DURATION_S,
    SET_A_N_ADC,
    SPIN_ECHO_TES_S,
    TEACHING_PEAKS,
    WATER_PPM,
    run_pulse_acquire,
    run_spin_echo,
)
from fid_to_image.sequences import (
    free_induction_decay,
    pulse_acquire,
    pulse_acquire_spin_echo,
)

ROOT = Path(__file__).resolve().parents[1]


def test_chemical_shift_locked_table():
    assert B0_TESLA == 3.0
    assert GAMMA_BAR_1H_HZ_PER_T == 42_576_000.0
    assert abs(F0_HZ - 127_728_000.0) < 1e-6
    assert WATER_PPM == 4.70
    by_name = {p.name: p for p in TEACHING_PEAKS}
    assert "Cho" not in by_name and "choline" not in by_name
    assert abs(by_name["lipid_CH2"].chemical_shift_hz - (-434.3)) < 0.05
    assert abs(by_name["NAA"].chemical_shift_hz - (-343.6)) < 0.05
    assert abs(by_name["Cr"].chemical_shift_hz - (-213.3)) < 0.05
    assert abs(by_name["water"].chemical_shift_hz) < 1e-9
    assert by_name["water"].pd == 1.00
    assert by_name["lipid_CH2"].pd == 0.25
    assert by_name["NAA"].pd == 0.12
    assert by_name["Cr"].pd == 0.08
    assert by_name["lipid_CH2"].t2_s == 0.080
    assert by_name["NAA"].t2_s == 0.200
    assert by_name["Cr"].t2_s == 0.150
    assert by_name["water"].t2_s == 0.150
    for peak in TEACHING_PEAKS:
        assert abs(peak.mrzero_b0_hz - (-peak.chemical_shift_hz)) < 1e-9


def test_alias_offsets_at_sw_250():
    by_name = {p.name: p for p in TEACHING_PEAKS}
    # SW ±250 Hz: frequencies below −250 Hz fold by +500 Hz.
    assert abs((by_name["lipid_CH2"].chemical_shift_hz + 500.0) - 65.7) < 0.1
    assert abs((by_name["NAA"].chemical_shift_hz + 500.0) - 156.4) < 0.1


def test_free_induction_decay_defaults():
    seq = free_induction_decay()
    assert len(seq.block_events) == 2
    keys = list(seq.block_events.keys())
    assert seq.get_block(keys[0]).rf is not None
    assert seq.get_block(keys[1]).adc is not None
    assert seq.get_block(keys[1]).adc.num_samples == 200


def test_fft_peak_at_minus_b0():
    result = run_pulse_acquire(seed=42, n_adc=512, adc_duration=0.256)
    freq, spec = result["freq_hz"], result["spectrum"]
    mag = np.abs(spec)
    lipid = next(p for p in TEACHING_PEAKS if p.name == "lipid_CH2")
    expected = lipid.chemical_shift_hz
    assert abs(expected - (-lipid.mrzero_b0_hz)) < 1e-9
    mask = np.abs(freq - expected) < 30
    peak_hz = float(freq[mask][int(np.argmax(mag[mask]))])
    assert abs(peak_hz - expected) < 5.0


def test_pulse_acquire_delay_is_not_named_te_in_module():
    import fid_to_image.fid_spectrum as mod

    source = Path(mod.__file__).read_text()
    assert "acquisition delay" in source.lower() or "Acquisition delay" in source
    assert (
        "not TE" in source
        or "not called TE" in source
        or "Never call this TE" in source
        or "not an echo time" in inspect.getsource(pulse_acquire)
    )
    assert "Educational simulation, not in-vivo" not in source
    assert "_footer" not in source


def test_f6_short_window_note():
    plot = (ROOT / "fid_to_image" / "fid_spectrum.py").read_text()
    doc = (ROOT / "docs" / "fid-spectrum.md").read_text()
    note = "Metabolite peaks are less resolved than set A."
    assert note in plot
    assert note in doc
    assert "n_adc=64" in plot
    assert "adc_duration=8 ms" in plot


def test_spin_echo_te_equals_two_tau():
    for te in SPIN_ECHO_TES_S:
        seq = pulse_acquire_spin_echo(te=te)
        ok, _ = seq.check_timing()
        assert ok
        out = seq.calculate_kspace(output_as_dict=True)
        t_adc = np.asarray(out["t_adc"])
        t_ex = float(np.asarray(out["t_excitation"])[0])
        t_ref = float(np.asarray(out["t_refocusing"])[0])
        mid = 0.5 * (float(t_adc[0]) + float(t_adc[-1]))
        assert abs((t_ref - t_ex) - te / 2) < 1e-6
        assert abs((mid - t_ref) - te / 2) < 1e-6
        assert abs((mid - t_ex) - te) < 1e-6


def test_run_pulse_acquire_model_check():
    result = run_pulse_acquire(seed=42)
    assert result["n_adc"] == SET_A_N_ADC
    assert abs(result["adc_duration_s"] - SET_A_ADC_DURATION_S) < 1e-12
    assert result["max_abs_error"] < 5e-3
    assert result["blocks"]["n_gradient_blocks"] == 0
    # Model is the sum of singlets. Do not conjugate the samples to force a match.
    assert result["signal"].dtype == np.complex128


def test_acq_delay_runs():
    result = run_pulse_acquire(seed=42, acq_delay=ACQ_DELAYS_S[1], use_free_induction_decay=False)
    assert result["acq_delay_s"] == ACQ_DELAYS_S[1]
    assert "te_s" not in result
    assert result["builder"].endswith("pulse_acquire")


def test_aliasing_neighborhood_at_narrow_sw():
    result = run_pulse_acquire(seed=42, n_adc=128, adc_duration=0.256)
    freq = result["freq_hz"]
    mag = np.abs(result["spectrum"])
    lipid = next(p for p in TEACHING_PEAKS if p.name == "lipid_CH2")
    aliased = lipid.chemical_shift_hz + 500.0  # ≈ +65.7
    mask = np.abs(freq - aliased) < 40
    assert mask.any()
    true_mask = np.abs(freq - lipid.chemical_shift_hz) < 40
    if true_mask.any():
        assert float(np.max(mag[mask])) >= float(np.max(mag[true_mask])) * 0.5


@pytest.mark.parametrize("te", list(SPIN_ECHO_TES_S))
def test_spin_echo_sim_runs(te):
    result = run_spin_echo(seed=42, te_s=te)
    assert result["te_s"] == te
    assert result["echo_magnitude"] > 0
    assert abs(result["pypulseq_te_check_s"]["te_s"] - te) < 1e-6
    assert len(result["pulse_angles_rad"]) == 2
