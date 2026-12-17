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

Each block names the demo, its teaching topic, the command, the output directory, the JSON file, and the seed. `list --json` prints the same fields as JSON, plus the English heading and the Python module.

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

The article title is the `article` line in the listing. The English heading is in `list --json` and is the title of the docs page. This repository and the README do not record published URLs for these articles. Use the titles in the listing and the docs pages.
