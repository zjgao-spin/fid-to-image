"""Tests for one spin list shown as a spectrum, a projection, and images."""

from __future__ import annotations

import inspect
import json
import os
import re
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import pytest

from fid_to_image.encoding_3d import N_PARTITION, N_PHASE, N_READ, SLAB_Z_M
from fid_to_image.fid_spectrum import B0_TESLA, F0_HZ, GAMMA_BAR_1H_HZ_PER_T, WATER_PPM
from fid_to_image.frequency_encoding import READOUT_SIGN
from fid_to_image.phase_encoding import MAIN_REGIONS
from fid_to_image.same_spins import (
    DEMO_SEED,
    DWELL_S,
    FOV_M,
    QUIET_HZ,
    TITLE_ZH,
    VIEW_IMAGE_2D,
    VIEW_PARTITIONS,
    VIEW_PROJECTION,
    VIEW_SPECTRUM,
    projection_windows,
    readout_x_axis,
    run_views,
    shared_spins,
)
from fid_to_image.sequences import phase_encode_ordinates

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "demo_outputs" / "same_spins"


@pytest.fixture(scope="module")
def views():
    return run_views(seed=42)


@pytest.fixture(scope="module")
def document():
    return json.loads((OUT / "same_spins.json").read_text())


def test_field_title_and_one_spin_list():
    assert DEMO_SEED == 42
    assert TITLE_ZH == "同一组自旋：从频谱、投影到图像"
    assert GAMMA_BAR_1H_HZ_PER_T == 42_576_000.0
    assert B0_TESLA == 3.0
    assert abs(F0_HZ - 127_728_000.0) < 1e-6
    assert WATER_PPM == 4.70
    assert READOUT_SIGN == -1.0
    assert abs(QUIET_HZ - (-434.2752)) < 1e-3
    spins = shared_spins()
    assert len(spins) == 303
    assert {region.name for region in MAIN_REGIONS} == set(SLAB_Z_M)
    assert abs(sum(spin.pd for spin in spins) - 232.85) < 1e-9
    z_counts = {}
    for spin in spins:
        assert spin.t2_s == 0.15
        z_counts[spin.z_m] = z_counts.get(spin.z_m, 0) + 1
    assert z_counts == {-0.04: 81, 0.0: 103, 0.04: 119}
    ky = phase_encode_ordinates(N_PHASE, FOV_M)
    assert abs(ky[0] - 96.875) < 1e-12
    assert min(abs(float(value)) for value in ky) == pytest.approx(3.125)


def test_projection_windows_match_the_image_x_axis():
    x_m = readout_x_axis()
    masks = projection_windows(x_m)
    assert set(masks) == {"disk", "ellipse", "bar"}
    covered = np.zeros(x_m.shape, dtype=bool)
    for mask in masks.values():
        assert not np.any(covered & mask)
        covered |= mask
    # The prescribed centers are samples. The windows do not share one.
    for x_expected in (-0.05, 0.005, 0.04):
        assert np.min(np.abs(x_m - x_expected)) < 1e-12


def test_four_views_keep_the_spins_and_the_readout(views):
    fingerprints = {
        views["spectrum"]["fingerprint"],
        views["projection"]["fingerprint"],
        views["plane"]["fingerprint"],
        views["volume"]["fingerprint"],
    }
    assert fingerprints == {views["spins_fingerprint"]}
    assert views["n_isochromats"] == 303
    spectrum = views["spectrum"]
    assert spectrum["gradients"] is False
    assert spectrum["gradient_moment_max_abs"] == 0.0
    assert spectrum["n_adc"] == 512
    assert spectrum["peak_hz"] == 0.0
    assert abs(spectrum["dwell_s"] - 0.5e-3) < 1e-7
    assert spectrum["resolution_hz"] == pytest.approx(3.90625)
    assert spectrum["n_bins_above_1_percent"] == 55
    assert spectrum["above_1_percent_min_hz"] == pytest.approx(-105.46875, abs=1e-3)
    assert spectrum["above_1_percent_max_hz"] == pytest.approx(105.46875, abs=1e-3)
    assert spectrum["quiet_over_peak"] < 0.01
    assert spectrum["neighbor_over_peak"] == pytest.approx(0.262, abs=1e-3)
    assert spectrum["max_rel_error"] < 1e-4
    assert abs(spectrum["first_sample_imag"]) < 1e-3
    projection = views["projection"]
    plane = views["plane"]
    volume = views["volume"]
    for meta in (projection["meta"], plane["meta"], volume["meta"]):
        assert abs(meta["g_abs_mT_per_m"] - 7.339815858699736) < 1e-12
        assert abs(meta["dwell_s"] - DWELL_S) < 1e-15
        assert meta["readout_sign"] == -1.0
    assert projection["ky_max_abs_per_m"] < 1e-4
    assert projection["kz_max_abs_per_m"] < 1e-4
    assert projection["max_rel_error"] < 1e-4
    assert plane["max_rel_error"] < 1e-4
    assert volume["max_rel_error"] < 1e-4
    assert plane["signal"].shape == (N_PHASE, N_READ)
    assert volume["signal"].shape == (N_PARTITION, N_PHASE, N_READ)
    np.testing.assert_allclose(projection["x_m"], plane["x_m"], atol=1e-12)
    np.testing.assert_allclose(projection["x_m"], volume["x_m"], atol=1e-12)
    by_name = {row["name"]: row for row in views["agreement"]}
    assert abs(by_name["disk"]["projection_minus_prescribed_m"]) < 2e-5
    assert abs(by_name["ellipse"]["projection_minus_prescribed_m"]) < 1.2e-4
    assert abs(by_name["bar"]["projection_minus_prescribed_m"]) < 1.2e-4
    assert abs(by_name["ellipse"]["projection_minus_image_2d_x_m"]) < 1.2e-4
    assert abs(by_name["disk"]["image_2d_minus_prescribed_y_m"]) < 5e-4
    expected_index = {"disk": 2, "ellipse": 4, "bar": 6}
    for region in volume["regions"]:
        assert region["partition_index"] == expected_index[region["name"]]
        assert region["partition_index"] == region["expected_partition_index"]
        assert abs(region["partition_z_m"] - SLAB_Z_M[region["name"]]) < 1e-12
        assert region["energy_fraction_on_partition"] > 0.99


def test_committed_seed42_outputs(views, document):
    assert document["seed"] == 42
    assert document["title_zh"] == TITLE_ZH
    assert document["method"] == "shared_water_spins_spectrum_projection_image"
    assert document["views"] == [VIEW_SPECTRUM, VIEW_PROJECTION, VIEW_IMAGE_2D, VIEW_PARTITIONS]
    assert document["simulation"]["backend"] == "pulseq_rs"
    assert document["simulation"]["slice_select"] is False
    assert document["phantom"]["n_isochromats"] == 303
    assert abs(document["phantom"]["pd_sum"] - 232.85) < 1e-9
    assert document["phantom"]["spins_sha256"] == views["spins_fingerprint"]
    assert document["spectrum"]["peak_hz"] == 0.0
    assert document["spectrum"]["apodization"] == "none"
    assert document["spectrum"]["zero_filling"] == "none"
    assert document["image_2d"]["signal_shape"] == [32, 32]
    assert document["image_3d"]["signal_shape"] == [8, 32, 32]
    assert abs(document["image_3d"]["delta_z_m"] - 0.02) < 1e-12
    assert abs(document["readout_shared_by_projection_2d_3d"]["pixel_bandwidth_hz"] - 1562.5) < 1e-9
    # A fresh CPU run can move the last digits. The article quotes these.
    assert abs(document["spectrum"]["max_rel_error"] - views["spectrum"]["max_rel_error"]) < 1e-8
    assert abs(document["spectrum"]["quiet_over_peak"] - views["spectrum"]["quiet_over_peak"]) < 1e-8
    assert abs(document["spectrum"]["first_sample_real"] - views["spectrum"]["first_sample_real"]) < 1e-4
    # The max residual is a reduction over the ADC. GitHub's CPU moves the
    # projection residual from 7.27e-7 to 7.86e-7. Both stay under 1e-4.
    # The article quotes the committed 7.27e-7.
    for saved_error, fresh in (
        (document["projection"]["max_rel_error"], views["projection"]["max_rel_error"]),
        (document["image_2d"]["max_rel_error"], views["plane"]["max_rel_error"]),
        (document["image_3d"]["max_rel_error"], views["volume"]["max_rel_error"]),
    ):
        assert saved_error < 1e-4
        assert fresh < 1e-4
        assert abs(saved_error - fresh) < 1e-6
    saved_x = {row["name"]: row for row in document["x_agreement"]}
    for row in views["agreement"]:
        saved = saved_x[row["name"]]
        assert abs(saved["projection_x_com_m"] - row["projection_x_com_m"]) < 1e-6
        assert abs(saved["image_2d_x_m"] - row["image_2d_x_m"]) < 1e-6
        assert abs(saved["image_2d_y_m"] - row["image_2d_y_m"]) < 1e-6
    saved_z = {row["name"]: row for row in document["image_3d"]["regions"]}
    previous = json.loads((ROOT / "docs" / "demo_outputs" / "encoding_3d" / "encoding_3d.json").read_text())
    previous_z = {row["name"]: row for row in previous["volume_regions"]}
    for region in views["volume"]["regions"]:
        saved = saved_z[region["name"]]
        assert saved["partition_index"] == region["partition_index"]
        assert abs(saved["energy_fraction_on_partition"] - region["energy_fraction_on_partition"]) < 1e-7
        assert abs(saved["energy_fraction_on_partition"] - previous_z[region["name"]]["energy_fraction_on_partition"]) < 1e-7
    for name in (
        "same_spins_four_views.png",
        "same_spins_object.png",
        "same_spins_spectrum.png",
        "same_spins_projection.png",
        "same_spins_images.png",
        "same_spins.json",
    ):
        file = OUT / name
        assert file.is_file()
        assert file.stat().st_size > 1000


def test_limits_are_stated_and_figures_name_the_four_views():
    import fid_to_image.same_spins as mod

    source = Path(mod.__file__).read_text()
    doc = (ROOT / "docs" / "same-spins.md").read_text()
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
    for name in (
        "render_f1_four_views",
        "render_f2_object",
        "render_f3_spectrum",
        "render_f4_projection",
        "render_f5_images",
    ):
        body = inspect.getsource(getattr(mod, name))
        assert re.search(r"\bTE\b", body) is None
        assert "echo time" not in body.lower()
    assert all(label in source for label in (VIEW_SPECTRUM, VIEW_PROJECTION, VIEW_IMAGE_2D, VIEW_PARTITIONS))
    f1 = inspect.getsource(mod.render_f1_four_views)
    f2 = inspect.getsource(mod.render_f2_object)
    for label in ("VIEW_SPECTRUM", "VIEW_PROJECTION", "VIEW_IMAGE_2D", "VIEW_PARTITIONS"):
        assert label in f1
        assert label in f2
    assert "VIEW_SPECTRUM" in inspect.getsource(mod.render_f3_spectrum)
    assert "VIEW_PROJECTION" in inspect.getsource(mod.render_f4_projection)
    assert "VIEW_IMAGE_2D" in inspect.getsource(mod.render_f5_images)
    assert "VIEW_PARTITIONS" in inspect.getsource(mod.render_f5_images)
    assert "It is not an echo time." in doc
    assert TITLE_ZH in doc
    assert TITLE_ZH in readme
    assert "same-spins.md" in readme
    assert "run_same_spins_demo.py" in readme
    assert "232.85" in doc
    assert "0.999956" in doc
    assert "0.997890" in doc
    assert "0.999897" in doc
    assert "7.3398" in doc
    assert "1562.5" in doc
    assert "87.5" in doc
    assert "3.52×10⁻⁵" in doc or "3.52×10^{-5}" in doc
    assert "not a tour" in doc
    assert VIEW_SPECTRUM in doc
    assert VIEW_PROJECTION in doc
    assert VIEW_IMAGE_2D in doc
    assert VIEW_PARTITIONS in doc
