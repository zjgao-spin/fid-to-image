"""The teaching-demo entry lists every demo and runs the existing simulations."""

from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import pytest

from fid_to_image.teaching_demos import (
    UnknownDemoError,
    format_listing,
    get_demo,
    list_demos,
    main,
    run_all,
    run_demo,
)

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "run_teaching_demos.py"
SKILL = ROOT / ".cursor" / "skills" / "teaching-demos" / "SKILL.md"
REFERENCE = ROOT / ".cursor" / "skills" / "teaching-demos" / "references" / "demos.md"
# A fresh MRzero run can move the last digits. This is the band the
# gradient-echo tests use for a committed JSON versus a new CPU run.
MRZERO_ATOL = 1e-6
MRZERO_RTOL = 1e-5


def _demo_scripts() -> set[str]:
    return {
        path.relative_to(ROOT).as_posix()
        for path in (ROOT / "scripts").glob("run_*_demo.py")
    }


def test_catalog_covers_every_demo_script():
    demos = list_demos()
    names = [demo.name for demo in demos]
    assert len(names) == len(set(names)) == 15
    assert {demo.script for demo in demos} == _demo_scripts()
    for demo in demos:
        assert (ROOT / demo.script).is_file()
        assert (ROOT / demo.docs_page).is_file()
        output = ROOT / demo.output_dir
        assert output.is_dir()
        assert (output / demo.json_name).is_file()
        assert demo.json_name.endswith(".json")
        assert demo.seed == 42
        assert demo.command == f"python {demo.script} --seed {demo.seed}"
        assert demo.topic
        assert demo.article_title
        if demo.article_url:
            assert demo.article_url.startswith("https://zhuanlan.zhihu.com/")
        assert demo.heading
        saved = json.loads((output / demo.json_name).read_text())
        assert saved["seed"] == demo.seed


# Publication order. Titles are the published column titles, including the two
# that differ from older wording still present in the docs pages.
PUBLISHED = (
    (
        "fid_spectrum",
        "自由感应衰减里的频率：采样、混叠和化学位移",
        "https://zhuanlan.zhihu.com/p/2112682855742678448",
    ),
    (
        "frequency_encoding",
        "频率编码：读出梯度、投影和空间混叠",
        "https://zhuanlan.zhihu.com/p/2113704146549335067",
    ),
    (
        "chemical_shift_displacement",
        "化学位移在图像上会沿频率编码方向错位",
        "https://zhuanlan.zhihu.com/p/2114033263190853528",
    ),
    (
        "slice_selection",
        "层面选择：射频脉冲和层面轮廓",
        "https://zhuanlan.zhihu.com/p/2114712673053054624",
    ),
    (
        "phase_encoding",
        "相位编码：k 空间怎样从一条线铺成一张面",
        "https://zhuanlan.zhihu.com/p/2115213005386536952",
    ),
    (
        "reconstruction_2d",
        "二维重建：k 空间平面怎样变成图像",
        "https://zhuanlan.zhihu.com/p/2115419383623325057",
    ),
    (
        "brain_kspace_artifacts",
        "脑组织上的伪影：截断、部分傅里叶、卷折、重影和拉链",
        "https://zhuanlan.zhihu.com/p/2115445258058216263",
    ),
    (
        "gradient_echo_te",
        "预相位和梯度回波：图像里的回波时间",
        "https://zhuanlan.zhihu.com/p/2116652514779185393",
    ),
    (
        "encoding_3d",
        "三维编码：两个相位编码方向上的体积",
        "https://zhuanlan.zhihu.com/p/2116927519932823048",
    ),
    (
        "third_direction",
        "第三方向上的分辨和混叠：多层二维与三维容积",
        "https://zhuanlan.zhihu.com/p/2116942881520992878",
    ),
    (
        "same_spins",
        "同一组自旋：从频谱、投影到图像",
        "https://zhuanlan.zhihu.com/p/2116961187325859253",
    ),
)


def test_headings_match_the_docs_pages():
    for demo in list_demos():
        text = (ROOT / demo.docs_page).read_text()
        assert f"# {demo.heading}" in text


def test_catalog_uses_published_titles_urls_and_order():
    demos = list_demos()
    published = [demo for demo in demos if demo.article_url]
    assert [(demo.name, demo.article_title, demo.article_url) for demo in published] == list(PUBLISHED)
    bloch = get_demo("bloch_equation")
    assert bloch.article_title == "Bloch 方程：射频翻转、弛豫和自由感应衰减"
    assert bloch.article_url == ""
    assert bloch.heading == "Bloch equation"
    epg = get_demo("epg_echo_train")
    assert demos[-3] is epg
    assert epg.article_title == "扩展相位图：受激回波、回波链和纵向存储"
    assert epg.article_url == ""
    assert epg.heading == "Extended phase graphs"
    steady = get_demo("steady_state")
    assert demos[-2] is steady
    assert steady.article_title == "稳态：重复激发后信号怎样稳定下来"
    assert steady.article_url == ""
    assert steady.heading == "Steady state under repeated excitation"
    echo = get_demo("spin_echo_t2_t2star")
    assert demos[-1] is echo
    assert echo.article_title == "自旋回波和梯度回波：T2 和 T2*"
    assert echo.article_url == ""
    assert echo.heading == "Spin echoes and gradient echoes: T2 and T2*"
    encoding = get_demo("encoding_3d")
    assert encoding.topic == "kz phase encoding: a volume of kx–ky planes and a 3D FFT"
    assert not encoding.topic.startswith("This article")
    listing = format_listing()
    page = (ROOT / "docs" / "teaching-demos.md").read_text()
    skill = SKILL.read_text()
    reference = REFERENCE.read_text()
    retired = (
        "频率编码：一维投影、视野和空间混叠",
        "k 空间伪影：截断、部分傅里叶、加窗、卷褶、鬼影、尖峰和拉链",
        "This article adds a kz blip",
        "does not record published",
        "Published article URLs are not",
    )
    for text in (listing, page, skill, reference):
        for phrase in retired:
            assert phrase not in text
    for name, title, url in PUBLISHED:
        for text in (listing, page, skill, reference):
            assert title in text
            assert url in text
        assert f"url: {url}" in listing


def test_listing_names_command_output_and_topic():
    listing = format_listing()
    for demo in list_demos():
        assert demo.name in listing
        assert f"topic: {demo.topic}" in listing
        assert f"command: {demo.command}" in listing
        assert f"output: {demo.output_dir}" in listing
        assert f"article: {demo.article_title}" in listing
        assert f"url: {demo.article_url}" in listing


def test_listing_is_in_the_docs_and_the_skill_reference():
    listing = format_listing().strip()
    assert listing in (ROOT / "docs" / "teaching-demos.md").read_text()
    assert listing in REFERENCE.read_text()


def test_readme_points_at_the_entry_and_the_skill():
    readme = (ROOT / "README.md").read_text()
    assert "python scripts/run_teaching_demos.py list" in readme
    assert "python scripts/run_teaching_demos.py run fid_spectrum --seed 42" in readme
    assert "docs/teaching-demos.md" in readme
    assert ".cursor/skills/teaching-demos/SKILL.md" in readme


def test_skill_is_about_running_and_checking():
    skill = SKILL.read_text()
    reference = REFERENCE.read_text()
    assert skill.startswith("---\n")
    assert "name: teaching-demos\n" in skill
    for phrase in (
        "torch==2.15.0+cpu",
        "requirements.txt",
        "run_teaching_demos.py list",
        "run_teaching_demos.py run",
        "--out",
        "docs/demo_outputs",
        "seed 42",
        "references/demos.md",
    ):
        assert phrase in skill
    for demo in list_demos():
        assert demo.article_title in skill
        assert demo.article_title in reference
        assert demo.command in reference
        if demo.article_url:
            assert demo.article_url in skill
            assert demo.article_url in reference
    assert "pull request" not in (skill + reference).lower()


def test_cli_list_and_json(capsys):
    assert main(["list"]) == 0
    listed = capsys.readouterr().out
    assert listed == format_listing()

    assert main(["list", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert [row["name"] for row in payload] == [demo.name for demo in list_demos()]
    for row, demo in zip(payload, list_demos()):
        assert row["command"] == demo.command
        assert row["output_dir"] == demo.output_dir
        assert row["topic"] == demo.topic
        assert row["article_title"] == demo.article_title
        assert row["article_url"] == demo.article_url
        assert row["seed"] == 42


def test_script_list_exits_zero():
    proc = subprocess.run(
        [sys.executable, str(SCRIPT), "list"],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout == format_listing()


def test_unknown_demo_is_rejected(tmp_path, capsys):
    destination = tmp_path / "not-written"
    with pytest.raises(UnknownDemoError) as caught:
        get_demo("not-a-demo")
    assert "not-a-demo" in str(caught.value)
    assert "fid_spectrum" in str(caught.value)

    with pytest.raises(UnknownDemoError):
        run_demo("not-a-demo", out_dir=destination)
    assert not destination.exists()

    assert main(["run", "not-a-demo", "--out", str(destination)]) == 2
    error = capsys.readouterr().err
    assert "unknown demo 'not-a-demo'" in error
    assert "known demos:" in error
    assert not destination.exists()

    assert main(["run", "all"]) == 2
    assert "pass --all" in capsys.readouterr().err

    proc = subprocess.run(
        [sys.executable, str(SCRIPT), "run", "not-a-demo", "--out", str(destination)],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 2
    assert "unknown demo 'not-a-demo'" in proc.stderr
    assert not destination.exists()


def test_run_all_names_every_demo(monkeypatch, tmp_path):
    import fid_to_image.teaching_demos as mod

    seen: list[tuple[str, int | None, Path | None]] = []

    def fake(name, *, seed=None, out_dir=None):
        seen.append((name, seed, out_dir))
        return mod.DemoRun(name, 42, Path(out_dir), ())

    monkeypatch.setattr(mod, "run_demo", fake)
    results = run_all(out_dir=tmp_path)
    assert [result.name for result in results] == [demo.name for demo in list_demos()]
    assert [name for name, _, _ in seen] == [demo.name for demo in list_demos()]
    assert all(seed is None for _, seed, _ in seen)
    assert [path.name for _, _, path in seen] == [
        Path(demo.output_dir).name for demo in list_demos()
    ]


def test_run_calls_existing_run_all_figures(monkeypatch, tmp_path):
    import fid_to_image.chemical_shift_displacement as chemical

    called: dict[str, object] = {}

    def fake(*, seed, out_dir):
        called["seed"] = seed
        called["out_dir"] = Path(out_dir)
        return {"figure_names": ["chemical_shift_sequence.png"]}

    monkeypatch.setattr(chemical, "run_all_figures", fake)
    result = run_demo("chemical_shift_displacement", out_dir=tmp_path)
    assert called == {"seed": 42, "out_dir": tmp_path}
    assert result.files == (
        tmp_path / "chemical_shift_sequence.png",
        tmp_path / "chemical_shift_displacement.json",
    )
    assert result.seed == 42


def test_omitted_out_dir_is_the_committed_directory(monkeypatch):
    import fid_to_image.fid_spectrum as fid

    called: dict[str, object] = {}

    def fake(*, seed, out_dir):
        called["seed"] = seed
        called["out_dir"] = Path(out_dir)
        return {"figure_names": []}

    monkeypatch.setattr(fid, "run_all_figures", fake)
    result = run_demo("fid_spectrum")
    assert called["seed"] == 42
    assert called["out_dir"] == ROOT / "docs" / "demo_outputs" / "fid_spectrum"
    assert result.output_dir == ROOT / "docs" / "demo_outputs" / "fid_spectrum"
    assert result.files[-1].name == "fid_spectrum.json"


def test_catalog_seed_matches_each_module():
    for demo in list_demos():
        module = importlib.import_module(demo.module)
        assert module.DEMO_SEED == demo.seed == 42
        assert callable(module.run_all_figures)


def _assert_same_document(saved, fresh, path="$"):
    if isinstance(saved, dict):
        assert isinstance(fresh, dict), path
        assert saved.keys() == fresh.keys(), path
        for key in saved:
            _assert_same_document(saved[key], fresh[key], f"{path}.{key}")
        return
    if isinstance(saved, list):
        assert isinstance(fresh, list) and len(saved) == len(fresh), path
        for index, (left, right) in enumerate(zip(saved, fresh)):
            _assert_same_document(left, right, f"{path}[{index}]")
        return
    if isinstance(saved, bool) or saved is None or isinstance(saved, str):
        assert fresh == saved, f"{path}: {saved!r} vs {fresh!r}"
        return
    if isinstance(saved, (int, float)):
        assert isinstance(fresh, (int, float)) and not isinstance(fresh, bool), path
        scale = max(abs(float(saved)), abs(float(fresh)), 1.0)
        delta = abs(float(saved) - float(fresh))
        assert delta <= MRZERO_ATOL + MRZERO_RTOL * scale, f"{path}: {saved!r} vs {fresh!r}"
        return
    raise AssertionError(f"unexpected JSON type at {path}: {type(saved)}")


def _png_pixels(path: Path):
    import matplotlib.image as mpimg

    return mpimg.imread(path)


def test_chemical_shift_entry_matches_the_existing_demo(tmp_path):
    committed_dir = ROOT / "docs" / "demo_outputs" / "chemical_shift_displacement"
    committed_bytes = {
        path.name: path.read_bytes() for path in committed_dir.iterdir() if path.is_file()
    }
    via_entry = tmp_path / "entry"
    via_script = tmp_path / "script"
    entry = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "run",
            "chemical_shift_displacement",
            "--seed",
            "42",
            "--out",
            str(via_entry),
        ],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    assert entry.returncode == 0, entry.stderr
    script = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "run_chemical_shift_displacement_demo.py"),
            "--seed",
            "42",
            "--out",
            str(via_script),
        ],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    assert script.returncode == 0, script.stderr

    for name, data in committed_bytes.items():
        assert (committed_dir / name).read_bytes() == data

    entry_names = sorted(path.name for path in via_entry.iterdir() if path.is_file())
    script_names = sorted(path.name for path in via_script.iterdir() if path.is_file())
    assert entry_names == script_names
    committed_pngs = sorted(name for name in committed_bytes if name.endswith(".png"))
    assert sorted(name for name in entry_names if name.endswith(".png")) == committed_pngs
    assert "chemical_shift_displacement.json" in entry_names

    entry_json = json.loads((via_entry / "chemical_shift_displacement.json").read_text())
    script_json = json.loads((via_script / "chemical_shift_displacement.json").read_text())
    committed_json = json.loads(committed_bytes["chemical_shift_displacement.json"])
    assert entry_json == script_json
    assert entry_json["seed"] == 42
    assert entry_json["figures"] == committed_json["figures"]
    _assert_same_document(committed_json, entry_json)

    import numpy as np

    for name in committed_pngs:
        assert np.array_equal(_png_pixels(via_entry / name), _png_pixels(via_script / name))
        assert (via_entry / name).stat().st_size > 1000
