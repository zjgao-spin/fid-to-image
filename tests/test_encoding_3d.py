"""Tests for the second phase-encode direction."""

from __future__ import annotations

import inspect
import json
import math
import os
import re
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import pypulseq as pp
import pytest

from fid_to_image.encoding_3d import (
    FOV_X_M,
    FOV_Y_M,
    FOV_Z_M,
    MODEL_REL_ERROR_MAX,
    N_PARTITION,
    N_PHASE,
    N_READ,
    NOT_THIS_ARTICLE,
    POSITION_TOLERANCE_M,
    SLAB_Z_M,
    TITLE_ZH,
    run_encoding,
    volume_spins,
)
from fid_to_image.fid_spectrum import B0_TESLA, F0_HZ, GAMMA_BAR_1H_HZ_PER_T, WATER_PPM
from fid_to_image.frequency_encoding import READOUT_SIGN
from fid_to_image.phase_encoding import MAIN_REGIONS, half_extents_m
from fid_to_image.sequences import phase_encode_cartesian, phase_encode_ordinates, phase_encode_volume

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "demo_outputs" / "encoding_3d"
NEXT_ARTICLE = "「第三方向上的分辨和混叠：多层二维与三维容积」"


@pytest.fixture(scope="module")
def bundle():
    return run_encoding(seed=42)


def _outside_every_shape(x_m: float, y_m: float) -> bool:
    for region in MAIN_REGIONS:
        hx, hy = half_extents_m(region)
        if region.kind == "disk":
            inside = (x_m - region.x_m) ** 2 + (y_m - region.y_m) ** 2 <= hx**2
        elif region.kind == "ellipse":
            inside = ((x_m - region.x_m) / hx) ** 2 + ((y_m - region.y_m) / hy) ** 2 <= 1.0
        else:
            inside = abs(x_m - region.x_m) <= hx and abs(y_m - region.y_m) <= hy
        if inside:
            return False
    return True


def test_field_and_volume_ordinates():
    assert GAMMA_BAR_1H_HZ_PER_T == 42_576_000.0
    assert B0_TESLA == 3.0
    assert abs(F0_HZ - 127_728_000.0) < 1e-6
    assert WATER_PPM == 4.70
    assert READOUT_SIGN == -1.0
    ky = phase_encode_ordinates(N_PHASE, FOV_Y_M)
    kz = phase_encode_ordinates(N_PARTITION, FOV_Z_M)
    assert abs(ky[0] - 96.875) < 1e-12
    assert abs(ky[1] - ky[0] - (-1.0 / FOV_Y_M)) < 1e-12
    assert abs(kz[0] - 21.875) < 1e-12
    assert abs(kz[1] - kz[0] - (-1.0 / FOV_Z_M)) < 1e-12
    assert abs(FOV_Z_M / N_PARTITION - 0.02) < 1e-12
    assert abs(FOV_X_M / N_READ - 0.005) < 1e-12
    with pytest.raises(ValueError):
        phase_encode_ordinates(7, FOV_Z_M)


def test_phantom_continues_the_2d_shapes_at_one_z_each():
    spins = volume_spins()
    assert len(spins) == 303
    by_z = {}
    for spin in spins:
        by_z.setdefault(spin.z_m, 0)
        by_z[spin.z_m] += 1
        assert spin.t2_s == 0.15
    assert by_z == {-0.04: 81, 0.0: 103, 0.04: 119}
    assert SLAB_Z_M == {"disk": -0.04, "ellipse": 0.0, "bar": 0.04}
    names = {region.name for region in MAIN_REGIONS}
    assert names == set(SLAB_Z_M)


def test_both_blips_share_one_block_and_the_readout_stays_put():
    seq, meta = phase_encode_volume()
    plane, plane_meta = phase_encode_cartesian()
    assert meta["kind"] == "phase_encode_volume"
    assert meta["slice_select"] is False
    assert meta["n_excitations"] == 256
    assert meta["loop_order"] == "kz outer, ky inner, kx readout"
    assert len(list(seq.block_events)) == 5 * 256
    assert meta["block_durations_s"] == plane_meta["block_durations_s"]
    assert abs(meta["g_abs_mT_per_m"] - 7.339815858699736) < 1e-12
    assert abs(meta["gy_steps"][0]["amplitude_mT_per_m"] - 16.252449401406558) < 1e-9
    assert abs(meta["gz_steps"][0]["amplitude_mT_per_m"] - 2.4466052862332455) < 1e-9
    assert abs(meta["gz_steps"][0]["area_per_m"] - 21.875) < 1e-9
    assert abs(meta["blip_duration_s"] - 280e-6) < 1e-12
    assert meta["gy_duration_natural_s"] >= meta["gz_duration_natural_s"]
    assert abs(meta["kx_mid_adc_per_m"]) < 1e-6
    assert meta["delta_z_m"] == pytest.approx(0.02)
    keys = list(seq.block_events)
    first = seq.get_block(keys[0])
    blips = seq.get_block(keys[1])
    readout = seq.get_block(keys[3])
    assert first.rf is not None
    assert first.gz is None
    assert blips.gy is not None and blips.gz is not None
    assert readout.adc is not None and readout.gx is not None
    assert readout.gy is None and readout.gz is None
    assert float(blips.gy.amplitude) > 0
    assert float(blips.gz.amplitude) > 0
    assert abs(pp.calc_duration(blips.gy) - pp.calc_duration(blips.gz)) < 1e-12
    assert np.asarray(seq.calculate_kspace(output_as_dict=True)["t_refocusing"]).size == 0
    del plane


def test_volume_puts_each_shape_on_its_z(bundle):
    volume = bundle["volume"]
    assert volume["signal"].shape == (8, 32, 32)
    assert volume["max_rel_error"] < MODEL_REL_ERROR_MAX
    assert volume["n_isochromats"] == 303
    assert volume["ky_area_max_abs_error"] < 1e-3
    assert volume["kz_area_max_abs_error"] < 1e-3
    scale = volume["dft_scale"]
    assert abs(scale["peak_ratio"] - 8.0) < 1e-4
    z_m = volume["z_m"]
    assert abs(z_m[0] - (-0.08)) < 1e-12
    assert abs(z_m[-1] - 0.06) < 1e-12
    expected_index = {"disk": 2, "ellipse": 4, "bar": 6}
    for region in volume["regions"]:
        name = region["name"]
        assert region["partition_index"] == expected_index[name]
        assert region["partition_index"] == region["expected_partition_index"]
        assert abs(region["partition_z_m"] - SLAB_Z_M[name]) < 1e-12
        assert abs(region["x_reconstructed_m"] - region["x_m"]) < POSITION_TOLERANCE_M
        assert abs(region["y_reconstructed_m"] - region["y_m"]) < POSITION_TOLERANCE_M
        assert region["energy_fraction_on_partition"] > 0.99
        assert region["other_window_mean_over_own"] < 2e-3
    span = volume["within_volume"]
    assert span["max_rel_magnitude_difference"] < 1e-2
    assert span["outer_planes_max_rel_difference"] < 1e-3
    assert _outside_every_shape(span["worst_x_m"], span["worst_y_m"])
    for value in span["max_rel_inside_shape"].values():
        assert value < 2e-3
    kz = volume["kz_adc_per_m"]
    assert float(np.max(kz.max(axis=2) - kz.min(axis=2))) < 1e-6


def test_one_plane_still_shows_every_shape(bundle):
    plane = bundle["plane"]
    assert plane["signal"].shape == (32, 32)
    assert plane["max_rel_error"] < MODEL_REL_ERROR_MAX
    assert plane["block_durations_s"] == bundle["volume"]["meta"]["block_durations_s"]
    for region in plane["regions"]:
        assert abs(region["x_reconstructed_m"] - next(
            row["x_m"] for row in bundle["volume"]["regions"] if row["name"] == region["name"]
        )) < POSITION_TOLERANCE_M
        assert abs(region["y_reconstructed_m"] - next(
            row["y_m"] for row in bundle["volume"]["regions"] if row["name"] == region["name"]
        )) < POSITION_TOLERANCE_M
    agreement = bundle["agreement"]
    assert agreement["max_rel_difference"] < 1e-2


def test_kz_phase_is_independent_of_ky(bundle):
    for probe in bundle["probes"]:
        assert probe["max_abs_phase_error_rad"] < 1e-4
        assert probe["ky_phase_span_rad"] < 1e-5
        assert abs(probe["slope_rad_m"] - probe["expected_slope_rad_m"]) < 1e-5
        assert abs(probe["expected_slope_rad_m"] - (-2.0 * math.pi * probe["z_m"])) < 1e-12
        assert probe["max_rel_error"] < MODEL_REL_ERROR_MAX
        assert abs(probe["kx_sample_per_m"] - 3.125) < 1e-6


def test_committed_seed42_outputs(bundle):
    document = json.loads((OUT / "encoding_3d.json").read_text())
    assert document["seed"] == 42
    assert document["title_zh"] == TITLE_ZH
    assert document["method"] == "phase_encode_volume_mrzero_fft3"
    assert document["simulation"]["backend"] == "pulseq_rs"
    assert document["simulation"]["slice_select"] is False
    assert document["simulation"]["readout_sign"] == -1.0
    assert document["fft"]["apodization"] == "none"
    assert document["fft"]["zero_filling"] == "none"
    assert document["fft"]["signal_shape"] == [8, 32, 32]
    assert abs(document["gradient"]["delta_kz_per_m"] - (-6.25)) < 1e-12
    assert abs(document["gradient"]["delta_z_m"] - 0.02) < 1e-12
    assert abs(document["gradient"]["g_abs_mT_per_m"] - 7.339815858699736) < 1e-12
    assert document["gradient"]["readout_does_not_move"] is True
    assert document["gradient"]["n_excitations"] == 256
    assert abs(document["fft"]["dft_scale"]["peak_ratio"] - bundle["volume"]["dft_scale"]["peak_ratio"]) < 1e-6
    saved = {row["name"]: row for row in document["volume_regions"]}
    for region in bundle["volume"]["regions"]:
        row = saved[region["name"]]
        assert row["partition_index"] == region["partition_index"]
        # A fresh run on another CPU differs in the 9th digit. The quoted
        # fraction is 0.999956.
        assert abs(row["energy_fraction_on_partition"] - region["energy_fraction_on_partition"]) < 1e-7
        assert abs(row["x_reconstructed_m"] - region["x_reconstructed_m"]) < 1e-6
        assert abs(row["y_reconstructed_m"] - region["y_reconstructed_m"]) < 1e-6
    probes = {row["name"]: row for row in document["phase_probes"]}
    for probe in bundle["probes"]:
        saved_probe = probes[probe["name"]]
        # The article quotes the phase residual to 1e-5 rad and the slope to 5e-7.
        assert abs(saved_probe["max_abs_phase_error_rad"] - probe["max_abs_phase_error_rad"]) < 1e-8
        assert abs(saved_probe["slope_rad_m"] - probe["slope_rad_m"]) < 1e-8
    span = document["fft"]["within_volume_plane_magnitudes"]
    fresh_span = bundle["volume"]["within_volume"]
    # GitHub's CPU shifts this 0.006226 relative difference by about 1e-7.
    # The article quotes 6.2e-3. The worst pixel must stay on the same sample.
    assert abs(span["max_rel_magnitude_difference"] - fresh_span["max_rel_magnitude_difference"]) < 1e-6
    assert abs(span["worst_x_m"] - fresh_span["worst_x_m"]) < 1e-6
    assert abs(span["worst_y_m"] - fresh_span["worst_y_m"]) < 1e-6
    assert NEXT_ARTICLE in document["not_this_article"]
    for name in (
        "encoding_3d_sequence.png",
        "encoding_3d_kspace.png",
        "encoding_3d_slices.png",
        "encoding_3d_plane_is_not_a_slice.png",
        "encoding_3d.json",
    ):
        file = OUT / name
        assert file.is_file()
        assert file.stat().st_size > 1000


def test_limits_are_stated_and_figures_do_not_say_echo_time():
    import fid_to_image.encoding_3d as mod

    source = Path(mod.__file__).read_text()
    doc = (ROOT / "docs" / "encoding-3d.md").read_text()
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
    for name in (
        "render_f1_sequence",
        "render_f2_kspace",
        "render_f3_slices",
        "render_f4_not_a_slice",
    ):
        body = inspect.getsource(getattr(mod, name))
        assert re.search(r"\bTE\b", body) is None
        assert "echo time" not in body.lower()
    assert "It is not an echo time." in doc
    assert TITLE_ZH in doc
    assert TITLE_ZH in readme
    assert "encoding-3d.md" in readme
    assert "run_3d_encoding_demo.py" in readme
    assert "7.3398" in doc
    assert "16.2524" in doc
    assert "2.4466" in doc
    assert "1562.5" in doc
    assert "2.0 cm" in doc
    for text in (doc, readme, NOT_THIS_ARTICLE):
        assert "slice thickness" in text
        assert "slice gap" in text
        assert NEXT_ARTICLE in text
    assert "Aliasing along z is not measured" in doc
    assert "Fourier pixel" in doc
