"""Tests for the EPG stimulated-echo and CPMG demo."""

from __future__ import annotations

import inspect
import json
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import pytest

from fid_to_image.epg_echo_train import (
    DEMO_SEED,
    ESP_S,
    FLIP_REF_DEG,
    FOV_M,
    HEADING,
    N_ECHOES,
    N_ISOCHROMATS,
    PD,
    SPOILER_AREA_PER_M,
    T1_COMPARE_S,
    T1_S,
    T2_S,
    TAU_S,
    TITLE_ZH,
    TM_MAIN_S,
    EPG,
    acquire_cpmg_bloch,
    acquire_stimulated_bloch,
    rf_matrix,
    run_epg,
    simulate_cpmg_epg,
    simulate_stimulated_epg,
)
from fid_to_image.fid_spectrum import B0_TESLA, F0_HZ, GAMMA_BAR_1H_HZ_PER_T, WATER_PPM

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "demo_outputs" / "epg_echo_train"
SCRIPT = ROOT / "scripts" / "run_epg_demo.py"


@pytest.fixture(scope="module")
def bundle():
    return run_epg(seed=42)


@pytest.fixture(scope="module")
def document():
    return json.loads((OUT / "epg_echo_train.json").read_text())


def test_field_title_and_teaching_values():
    assert DEMO_SEED == 42
    assert TITLE_ZH == "扩展相位图：受激回波、回波链和纵向存储"
    assert HEADING == "Extended phase graphs"
    assert GAMMA_BAR_1H_HZ_PER_T == 42_576_000.0
    assert B0_TESLA == 3.0
    assert abs(F0_HZ - 127_728_000.0) < 1e-6
    assert WATER_PPM == 4.70
    assert PD == 1.0
    assert T1_S == 1.0
    assert T2_S == 0.150
    assert T1_COMPARE_S == 0.400
    assert N_ISOCHROMATS == 64
    assert abs(SPOILER_AREA_PER_M - 1.0 / FOV_M) < 1e-15
    assert N_ECHOES == 16
    assert ESP_S == 0.020
    assert TAU_S == 0.020
    assert TM_MAIN_S == 0.200
    assert FLIP_REF_DEG == (180.0, 120.0, 90.0)


def test_epg_operators_from_equilibrium():
    operator = rf_matrix(0.5 * np.pi, 0.0)
    mixed = operator @ np.array([0.0, 0.0, 1.0], dtype=np.complex128)
    assert mixed[0] == pytest.approx(-1j, abs=1e-12)
    assert mixed[1] == pytest.approx(1j, abs=1e-12)
    assert mixed[2] == pytest.approx(0.0, abs=1e-12)

    epg = EPG()
    assert epg.z[0] == 1.0
    epg.apply_rf(0.5 * np.pi, 0.0)
    assert epg.echo() == pytest.approx(-1j, abs=1e-12)
    assert epg.fm[0] == pytest.approx(np.conjugate(epg.fp[0]))
    epg.apply_interval(0.010, dk=1)
    assert abs(epg.fp[0]) < 1e-15
    assert abs(epg.fp[1]) == pytest.approx(np.exp(-0.010 / T2_S), abs=1e-12)
    epg.apply_rf(np.pi, 0.5 * np.pi)
    epg.apply_interval(0.010, dk=1)
    assert epg.echo_abs() == pytest.approx(np.exp(-0.020 / T2_S), abs=1e-12)

    stored = EPG()
    stored.apply_rf(0.5 * np.pi, 0.0)
    stored.apply_interval(TAU_S, dk=1)
    stored.apply_rf(0.5 * np.pi, 0.0)
    z1 = stored.z[1]
    stored.apply_relax(TM_MAIN_S)
    assert stored.z[1] == pytest.approx(z1 * np.exp(-TM_MAIN_S / T1_S), abs=1e-12)
    before = EPG()
    before.apply_rf(0.5 * np.pi, 0.0)
    before.apply_interval(TAU_S, dk=1)
    before.apply_rf(0.5 * np.pi, 0.0)
    stored_f = EPG()
    stored_f.fp = before.fp.copy()
    stored_f.fm = before.fm.copy()
    stored_f.z = before.z.copy()
    stored_f.apply_relax(TM_MAIN_S)
    assert abs(stored_f.fp[1]) == pytest.approx(
        abs(before.fp[1]) * np.exp(-TM_MAIN_S / T2_S), abs=1e-12
    )


def test_cpmg_180_matches_t2_and_lower_flips_stay_alive(bundle):
    train_180 = bundle["cpmg_epg"][180.0]
    train_120 = bundle["cpmg_epg"][120.0]
    train_90 = bundle["cpmg_epg"][90.0]
    assert bundle["cpmg_180_t2_max_abs_diff"] < 1e-14
    np.testing.assert_allclose(train_180["echo_abs"], train_180["t2_curve"], atol=1e-14)
    assert train_120["echo_abs"][1] > train_120["echo_abs"][0]
    assert train_90["echo_abs"][1] > train_90["echo_abs"][0]
    assert train_120["echo_abs"][-1] > train_180["echo_abs"][-1]
    assert train_90["echo_abs"][-1] > train_180["echo_abs"][-1]
    fresh = simulate_cpmg_epg(180.0)
    np.testing.assert_allclose(fresh["echo_abs"], train_180["echo_abs"], atol=0.0)


def test_stimulated_echo_depends_on_t1(bundle):
    main = bundle["stimulated_epg"]
    compare = bundle["stimulated_epg_t1_compare"]
    mixing = bundle["mixing_main"]
    assert main["z1_before_third"] == pytest.approx(main["z1_t1_model"], abs=1e-12)
    assert main["f1_before_third"] == pytest.approx(main["f1_t2_model"], abs=1e-12)
    assert main["f1_before_third"] < main["z1_before_third"]
    np.testing.assert_allclose(mixing["z1"], mixing["z1_t1_model"], atol=1e-12)
    np.testing.assert_allclose(mixing["f1"], mixing["f1_t2_model"], atol=1e-12)
    assert compare["stimulated_echo_abs"] < main["stimulated_echo_abs"]
    late = simulate_stimulated_epg(tm_s=0.800, t1_s=T1_S)
    late_short = simulate_stimulated_epg(tm_s=0.800, t1_s=T1_COMPARE_S)
    assert late_short["stimulated_echo_abs"] < late["stimulated_echo_abs"]
    assert late["spin_echo_abs"] == pytest.approx(main["spin_echo_abs"], abs=1e-12)


def test_epg_matches_bloch_ensemble(bundle):
    assert bundle["stimulated_spin_echo_max_abs_diff"] < 5e-5
    assert bundle["stimulated_echo_max_abs_diff"] < 5e-5
    assert bundle["tm_sweep_max_abs_diff"] < 5e-5
    for flip in FLIP_REF_DEG:
        assert bundle["cpmg_max_abs_diff"][flip] < 5e-5
    bloch_ste = acquire_stimulated_bloch(seed=42)
    bloch_cpmg = acquire_cpmg_bloch(180.0, seed=42)
    assert abs(bloch_ste["spin_echo_abs"] - bundle["stimulated_bloch"]["spin_echo_abs"]) < 1e-12
    np.testing.assert_allclose(
        bloch_cpmg["echo_abs"], bundle["cpmg_bloch"][180.0]["echo_abs"], atol=1e-12
    )


def test_committed_seed42_outputs(bundle, document):
    assert document["seed"] == 42
    assert document["title_zh"] == TITLE_ZH
    assert document["heading"] == HEADING
    assert document["method"] == "epg_stimulated_echo_cpmg"
    assert document["ensemble"]["n_isochromats"] == 64
    assert document["ensemble"]["engine"] == "MRzeroCore.isochromat_sim"
    assert document["teaching"]["T1_s"] == 1.0
    assert document["teaching"]["T2_s"] == 0.15
    assert "Teaching values" in document["teaching"]["T1_T2_note"]
    assert abs(document["stimulated_echo"]["spin_echo_epg"] - bundle["stimulated_epg"]["spin_echo_abs"]) < 1e-12
    # The stored error includes a float32 Bloch sum. Windows and Linux can
    # differ by about one float32 ULP; retain the 5e-5 physics cap above.
    assert document["cpmg"]["flip_180"]["max_abs_diff"] == pytest.approx(
        bundle["cpmg_max_abs_diff"][180.0], rel=0, abs=1e-6
    )
    assert document["cpmg"]["cpmg_180_t2_max_abs_diff"] < 1e-14
    for name in (
        "epg_diagram_states.png",
        "epg_stimulated_echo.png",
        "epg_cpmg_echo_train.png",
        "epg_state_heatmap.png",
        "epg_echo_train.json",
    ):
        file = OUT / name
        assert file.is_file()
        assert file.stat().st_size > 1000


def test_cli_is_deterministic(tmp_path):
    first = tmp_path / "a"
    second = tmp_path / "b"
    for destination in (first, second):
        proc = subprocess.run(
            [sys.executable, str(SCRIPT), "--seed", "42", "--out", str(destination)],
            cwd=ROOT,
            check=False,
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, proc.stderr
    left = json.loads((first / "epg_echo_train.json").read_text())
    right = json.loads((second / "epg_echo_train.json").read_text())
    assert left == right
    assert left["seed"] == 42
    for name in (
        "epg_diagram_states.png",
        "epg_stimulated_echo.png",
        "epg_cpmg_echo_train.png",
        "epg_state_heatmap.png",
    ):
        assert (first / name).read_bytes() == (second / name).read_bytes()


def test_limits_are_stated_and_figures_are_named():
    import fid_to_image.epg_echo_train as mod

    source = Path(mod.__file__).read_text()
    doc = (ROOT / "docs" / "epg-echo-train.md").read_text()
    readme = (ROOT / "README.md").read_text()
    for text in (source, doc):
        assert "Educational simulation" not in text
        assert "not in-vivo" not in text
        assert "in vivo" not in text
        assert "literature values" not in text
        assert "已复现" not in text
        assert "clinical" not in text.lower()
        assert "patient" not in text.lower()
        assert "brain" not in text.lower()
        assert "scanner-validated" not in text
        assert "pull request" not in text.lower()
        assert "max_abs_diff" in text
    assert TITLE_ZH in doc
    assert TITLE_ZH in readme
    assert "epg-echo-train.md" in readme
    assert "run_epg_demo.py" in readme
    assert "teaching values" in doc
    assert "0.382964" in doc
    assert "0.263070" in doc
    assert "0.227084" in doc
    assert "0.248210" in doc
    assert "0.171152" in doc
    assert "rises and then falls" in doc
    assert "0.875173" in doc
    assert "0.118442" in doc
    assert "64 water isochromats" in doc
    f2 = inspect.getsource(mod.render_f2_stimulated)
    assert "The stimulated echo follows T1" not in f2
    assert "Z1 follows T1" in f2
    assert "rises, then falls" in f2
    f1 = inspect.getsource(mod.render_f1_diagram)
    assert "spoiler cycle" in f1
    assert "90° store" in f1
    assert "90° recall" in f1
    assert f"# {HEADING}" in doc
    for name in (
        "render_f1_diagram",
        "render_f2_stimulated",
        "render_f3_cpmg",
        "render_f4_heatmap",
    ):
        body = inspect.getsource(getattr(mod, name))
        assert "relative error" not in body.lower()
