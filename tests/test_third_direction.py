"""Tests for slice thickness, slice gap, and aliasing along z."""

from __future__ import annotations

import inspect
import json
import os
import re
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import pytest

from fid_to_image.encoding_3d import SLAB_Z_M
from fid_to_image.fid_spectrum import B0_TESLA, F0_HZ, GAMMA_BAR_1H_HZ_PER_T, WATER_PPM
from fid_to_image.frequency_encoding import READOUT_SIGN
from fid_to_image.phase_encoding import COM_MARGIN_M, half_extents_m
from fid_to_image.sequences import phase_encode_volume, slice_selective_cartesian
from fid_to_image.third_direction import (
    FOV_Z_M,
    MODEL_REL_ERROR_MAX,
    N_PARTITION,
    N_PHASE,
    N_READ,
    PREVIOUS_TITLE_ZH,
    SLICE_THICKNESS_M,
    TITLE_ZH,
    assert_prescription,
    fourier_pixel_m,
    phantom_spins,
    run_comparison,
    slab_table,
    slice_gap_m,
)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "demo_outputs" / "third_direction"


@pytest.fixture(scope="module")
def bundle():
    return run_comparison(seed=42)


def _box(row: dict) -> tuple[float, float, float, float]:
    hx, hy = half_extents_m(row["region"])
    margin = COM_MARGIN_M
    return (
        row["x_m"] - hx - margin,
        row["x_m"] + hx + margin,
        row["y_m"] - hy - margin,
        row["y_m"] + hy + margin,
    )


def _overlaps(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> bool:
    return a[0] < b[1] and b[0] < a[1] and a[2] < b[3] and b[2] < a[3]


def test_field_and_two_different_ten_millimetre_lengths():
    assert GAMMA_BAR_1H_HZ_PER_T == 42_576_000.0
    assert B0_TESLA == 3.0
    assert abs(F0_HZ - 127_728_000.0) < 1e-6
    assert WATER_PPM == 4.70
    assert READOUT_SIGN == -1.0
    assert abs(slice_gap_m() - 0.010) < 1e-15
    assert abs(fourier_pixel_m() - 0.010) < 1e-15
    assert abs(fourier_pixel_m() - SLICE_THICKNESS_M) < 1e-15
    source = (ROOT / "fid_to_image" / "third_direction.py").read_text()
    assert "They are not the same quantity." in source
    assert "not an empty partition" in source
    prescription = assert_prescription()
    assert prescription["lengths_equal_m"] is True
    assert prescription["lengths_are_different_quantities"] is True
    assert abs(prescription["wrapped_z_m"] - 0.030) < 1e-12
    assert prescription["wrapped_partition_index"] == 7
    assert prescription["fov_shift_phase"] == -1.0
    assert abs(prescription["outside_z_m"] - (-0.050)) < 1e-12
    partitions = prescription["partition_z_m"]
    assert any(abs(value - 0.010) < 1e-12 for value in partitions)
    assert 0.010 not in prescription["slice_centers_m"]


def test_phantom_has_extent_and_does_not_repeat_the_previous_planes():
    table = slab_table()
    by_name = {row["name"]: row for row in table}
    assert by_name["disk"]["z_m"] != SLAB_Z_M["disk"]
    assert by_name["bar"]["z_m"] != SLAB_Z_M["bar"]
    assert abs(by_name["disk"]["z_m"] - (-0.020)) < 1e-15
    assert abs(by_name["bar"]["z_m"] - 0.010) < 1e-15
    assert abs(by_name["bar"]["extent_m"] - 0.005) < 1e-12
    assert by_name["outside_disk"]["extent_m"] == 0.0
    assert by_name["outside_disk"]["planes_m"] == (-0.050,)
    for plane in by_name["bar"]["planes_m"]:
        assert plane > 0.005 and plane < 0.015
    spins = phantom_spins()
    assert len(spins) == 81 * 3 + 103 * 3 + 119 * 3 + 49
    assert {spin.t2_s for spin in spins} == {0.15}
    boxes = [_box(row) for row in table]
    for index, left in enumerate(boxes):
        for right in boxes[index + 1 :]:
            assert not _overlaps(left, right)
    assert FOV_Z_M == 0.080
    assert N_PARTITION == 8


def test_multislice_selects_and_the_volume_does_not():
    seq, meta = slice_selective_cartesian(slice_offsets_m=(-0.020, 0.0, 0.020), n_phase=4, n_read=8)
    assert meta["kind"] == "slice_selective_cartesian"
    assert meta["slice_select"] is True
    assert meta["kz_phase_encode"] is False
    assert abs(meta["rephaser_over_slice_select_area"] + 0.5) < 1e-12
    assert abs(meta["predicted_thickness_m"] - 0.010) < 1e-12
    assert abs(meta["g_slice_mT_per_m"] - 3.669907929349868) < 1e-9
    assert np.allclose(meta["rf_freq_offset_hz"], [-3125.0, 0.0, 3125.0])
    assert abs(meta["kx_mid_adc_per_m"]) < 1e-3
    assert abs(meta["kz_adc_per_m"]) < 1e-6
    keys = list(seq.block_events)
    assert len(keys) == 6 * meta["n_excitations"]
    first = seq.get_block(keys[0])
    assert first.rf is not None and first.gz is not None
    assert abs(float(first.rf.freq_offset) - (-3125.0)) < 1e-6
    assert abs(float(first.rf.phase_offset)) < 1e-9
    for key in keys:
        block = seq.get_block(key)
        assert block.rf is None or block.rf.use == "excitation"
    volume, volume_meta = phase_encode_volume(fov_z_m=FOV_Z_M, n_partition=N_PARTITION)
    assert volume_meta["slice_select"] is False
    assert volume_meta["n_excitations"] == N_PARTITION * N_PHASE
    assert abs(volume_meta["delta_z_m"] - 0.010) < 1e-12
    assert abs(volume_meta["gz_steps"][0]["area_per_m"] - 43.75) < 1e-9
    assert abs(volume_meta["delta_kz_per_m"] - (-12.5)) < 1e-12
    assert volume.get_block(list(volume.block_events)[0]).gz is None


def test_profile_leakage_and_where_each_shape_lands(bundle):
    profile = bundle["metrics"]["profile"]
    assert abs(profile["fwhm_m"] - 0.010041625568271557) < 1e-6
    assert 0.10 < profile["sidelobe_peak_relative"] < 0.30
    assert abs(profile["sidelobe_peak_z_m"] - 0.00725) < 2e-4
    assert profile["shift_max_abs"] < 1e-4
    assert profile["adjacent_gap_integral_fraction"] > 0.05
    assert profile["nominal_integral_fraction"] > 0.7
    shapes = {row["name"]: row for row in profile["shapes"]}
    disk_own = shapes["disk"]["slices"][0]["mean_over_center"]
    assert disk_own > 0.90
    bar = shapes["bar"]["slices"]
    assert bar[0]["mean_over_center"] < 0.02
    assert 0.02 < bar[1]["mean_over_center"] < 0.25
    assert 0.02 < bar[2]["mean_over_center"] < 0.25
    outside = shapes["outside_disk"]["slices"]
    assert max(row["mean_over_center"] for row in outside) < 0.02
    assert bundle["multislice"]["max_rel_error"] < MODEL_REL_ERROR_MAX
    assert bundle["volume"]["max_rel_error"] < MODEL_REL_ERROR_MAX
    multi = {row["name"]: row for row in bundle["metrics"]["multislice"]}
    volume = {row["name"]: row for row in bundle["metrics"]["volume"]}
    assert multi["disk"]["peak_z_m"] == pytest.approx(-0.020)
    assert multi["ellipse"]["peak_z_m"] == pytest.approx(0.0)
    assert multi["disk"]["peak_fraction"] > 0.95
    assert multi["bar"]["peak_fraction"] < 0.60
    assert multi["outside_disk"]["efficiency"] < 0.02 * multi["disk"]["efficiency"]
    assert multi["bar"]["efficiency"] < 0.10 * multi["disk"]["efficiency"]
    assert volume["bar"]["peak_z_m"] == pytest.approx(0.010)
    assert volume["bar"]["peak_fraction"] > 0.85
    assert volume["outside_disk"]["peak_z_m"] == pytest.approx(0.030)
    assert volume["outside_disk"]["peak_fraction"] > 0.95
    assert abs(volume["outside_disk"]["x_reconstructed_m"] - 0.060) < 1e-4
    assert abs(volume["outside_disk"]["y_reconstructed_m"] - (-0.050)) < 1e-4
    # Neighbor-partition signal of an in-FOV slab is not the wrap.
    disk_windows = volume["disk"]["window_sum"]
    home = disk_windows[volume["disk"]["peak_index"]]
    assert disk_windows[volume["disk"]["peak_index"] - 1] / home < 0.1
    assert volume["outside_disk"]["window_sum"][volume["outside_disk"]["peak_index"]] > 1000.0 * max(
        value
        for index, value in enumerate(volume["outside_disk"]["window_sum"])
        if index != volume["outside_disk"]["peak_index"]
    )


def test_committed_seed42_outputs(bundle):
    document = json.loads((OUT / "third_direction.json").read_text())
    assert document["seed"] == 42
    assert document["title_zh"] == TITLE_ZH
    assert document["previous_title_zh"] == PREVIOUS_TITLE_ZH
    assert document["method"] == "multislice_sinc_versus_3d_fourier_pixel"
    assert document["simulation"]["backend"] == "pulseq_rs"
    assert document["simulation"]["volume_slice_select"] is False
    assert document["simulation"]["multislice_kz_blip"] is False
    assert document["simulation"]["samples_offres"] == 256
    assert document["simulation"]["readout_sign"] == -1.0
    assert abs(document["profile"]["fwhm_m"] - bundle["metrics"]["profile"]["fwhm_m"]) < 1e-9
    # The max residual is a reduction over every sample. It stays under the
    # teaching bound on another CPU, and it is not bit-identical.
    for key, fresh in (
        ("multislice_max_rel_model_error", bundle["multislice"]["max_rel_error"]),
        ("volume_max_rel_model_error", bundle["volume"]["max_rel_error"]),
    ):
        saved_error = document["errors"][key]
        assert saved_error < MODEL_REL_ERROR_MAX
        assert fresh < MODEL_REL_ERROR_MAX
        assert fresh < 5.0 * saved_error
        assert saved_error < 5.0 * fresh
    saved = {row["name"]: row for row in document["volume_shapes"]}
    for row in bundle["metrics"]["volume"]:
        assert saved[row["name"]]["peak_index"] == row["peak_index"]
        assert abs(saved[row["name"]]["peak_fraction"] - row["peak_fraction"]) < 1e-6
        assert abs(saved[row["name"]]["efficiency"] - row["efficiency"]) < 1e-3
    saved_slices = {row["name"]: row for row in document["multislice_shapes"]}
    for row in bundle["metrics"]["multislice"]:
        assert saved_slices[row["name"]]["peak_index"] == row["peak_index"]
        assert abs(saved_slices[row["name"]]["peak_fraction"] - row["peak_fraction"]) < 1e-6
    for name in (
        "third_direction_sequence.png",
        "third_direction_profile_gap.png",
        "third_direction_slices_vs_partitions.png",
        "third_direction_alias_z.png",
        "third_direction.json",
    ):
        file = OUT / name
        assert file.is_file()
        assert file.stat().st_size > 1000


def test_limits_are_stated_and_figures_do_not_say_echo_time():
    import fid_to_image.third_direction as mod

    source = Path(mod.__file__).read_text()
    doc = (ROOT / "docs" / "third-direction.md").read_text()
    readme = (ROOT / "README.md").read_text()
    workflow = (ROOT / ".github" / "workflows" / "tests.yml").read_text()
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
        "render_f2_profile",
        "render_f3_compare",
        "render_f4_alias",
    ):
        body = inspect.getsource(getattr(mod, name))
        assert re.search(r"\bTE\b", body) is None
        assert "echo time" not in body.lower()
    assert "It is not an echo time." in doc
    assert TITLE_ZH in doc
    assert TITLE_ZH in readme
    assert "third-direction.md" in readme
    assert "run_third_direction_demo.py" in readme
    assert "run_third_direction_demo.py" in workflow
    assert "10.042" in doc
    assert "0.1725" in doc
    assert "1.22" in doc
    assert "0.9034" in doc
    assert "Fourier pixel" in doc
    assert "not an empty partition" in doc
    assert "not a wrap" in doc
    assert "not a filled continuum" in doc
    assert "samples_offres" in doc
    assert PREVIOUS_TITLE_ZH in doc
    assert N_READ == 32
    assert N_PHASE == 32
