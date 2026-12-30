---
name: teaching-demos
description: >-
  Lists and reruns the fid-to-image teaching simulations and checks their
  figures and JSON. Use when installing this repository, listing the demos,
  running one or all of them at seed 42, or comparing a fresh run with the
  committed outputs under docs/demo_outputs.
---

# Teaching demos

The simulations in this repository run from one entry. That entry calls each demo's existing `run_all_figures`. Read [references/demos.md](references/demos.md) for every demo's name, command, output directory, JSON file, seed, teaching topic, and article title.

Work from the repository root.

## Install

Python 3.12. Install the CPU build of PyTorch first. The PyPI `torch==2.15.0` wheel depends on CUDA libraries, and these demos run on CPU. Then install the remaining pins:

```bash
python -m venv .venv
source .venv/bin/activate
pip install "torch==2.15.0+cpu" --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

This repository is MIT. MRzero-Core, which the demos import, is AGPL-3.0.

## List

```bash
python scripts/run_teaching_demos.py list
```

Each block names the demo, its teaching topic, the command, the output directory, the JSON file, the seed, the published article title, and the published URL. The blocks are in publication order. `list --json` prints the same fields, with the URL as `article_url`, plus the English heading and the Python module.

The command in the listing is that demo's existing script. The entry runs the same simulation.

## Run

Run the demo you need. Pass `--out` so the committed copies under `docs/demo_outputs/` stay in place:

```bash
python scripts/run_teaching_demos.py run chemical_shift_displacement --seed 42 --out /tmp/chemical_shift_check
```

Every demo documents seed 42. Omit `--seed` to use that seed. The committed figures and JSON are the seed-42 outputs.

An unknown name exits with status 2 and prints the known names. Nothing is written.

To run every demo into a new directory:

```bash
python scripts/run_teaching_demos.py run --all --seed 42 --out /tmp/teaching_demos
```

With `--all` and `--out`, each demo is written to a subdirectory of that path. The subdirectory name is the last component of the demo's output directory, for example `/tmp/teaching_demos/fid_spectrum`.

Without `--out`, a run writes that demo's committed output directory. Use that only when you mean to replace those working copies.

The same script command from the listing also runs one demo:

```bash
python scripts/run_chemical_shift_displacement_demo.py --seed 42 --out /tmp/chemical_shift_check
```

## Where the files land

Figures and one JSON file per demo are under `docs/demo_outputs/<demo>/`. The listing names the directory and the JSON file. A `.seq` file, when a demo writes one, is gitignored.

## Check

1. List the demos and use the block for the demo you ran.
2. Diff the fresh JSON against the committed JSON in that output directory. Seed, method, figure names, and other strings should match. Floating-point fields from MRzero can differ in the last digits from the committed file. The docs page named in the listing states the quantities that define the result.
3. On this machine, a second run of the demo's own script at seed 42 should match the entry's JSON.
4. The PNG file names in the fresh directory should be the PNG file names in the committed directory.

## Articles

`list` follows publication order. The `article` line is the published title, and the `url` line is the column page. `list --json` records that page as `article_url`. The docs page named in the listing is where the checked quantities are written. The English heading in the JSON is that page's title.

1. `fid_spectrum` — 自由感应衰减里的频率：采样、混叠和化学位移 — https://zhuanlan.zhihu.com/p/2112682855742678448
2. `frequency_encoding` — 频率编码：读出梯度、投影和空间混叠 — https://zhuanlan.zhihu.com/p/2113704146549335067
3. `chemical_shift_displacement` — 化学位移在图像上会沿频率编码方向错位 — https://zhuanlan.zhihu.com/p/2114033263190853528
4. `slice_selection` — 层面选择：射频脉冲和层面轮廓 — https://zhuanlan.zhihu.com/p/2114712673053054624
5. `phase_encoding` — 相位编码：k 空间怎样从一条线铺成一张面 — https://zhuanlan.zhihu.com/p/2115213005386536952
6. `reconstruction_2d` — 二维重建：k 空间平面怎样变成图像 — https://zhuanlan.zhihu.com/p/2115419383623325057
7. `brain_kspace_artifacts` — 脑组织上的伪影：截断、部分傅里叶、卷折、重影和拉链 — https://zhuanlan.zhihu.com/p/2115445258058216263
8. `gradient_echo_te` — 预相位和梯度回波：图像里的回波时间 — https://zhuanlan.zhihu.com/p/2116652514779185393
9. `encoding_3d` — 三维编码：两个相位编码方向上的体积 — https://zhuanlan.zhihu.com/p/2116927519932823048
10. `third_direction` — 第三方向上的分辨和混叠：多层二维与三维容积 — https://zhuanlan.zhihu.com/p/2116942881520992878
11. `same_spins` — 同一组自旋：从频谱、投影到图像 — https://zhuanlan.zhihu.com/p/2116961187325859253
12. `bloch_equation` — Bloch 方程：射频翻转、弛豫和自由感应衰减
13. `epg_echo_train` — 扩展相位图：受激回波、回波链和纵向存储
14. `steady_state` — 稳态：重复激发后信号怎样稳定下来
15. `spin_echo_t2_t2star` — 自旋回波和梯度回波：T2 和 T2*

The steady-state and T2/T2* figures require a Chinese font. Microsoft YaHei works on
Windows; install `fonts-noto-cjk` on Ubuntu. These demos fail with an actionable
message if no supported CJK font is found, instead of dropping Chinese labels.
