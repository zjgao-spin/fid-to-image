"""List and run the teaching demos.

Each demo is an existing ``run_all_figures``. This module records the command,
the output directory, and the teaching topic, then calls that function.
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DESCRIPTION = """\
List and run the teaching demos.

Each run calls that demo's existing simulation. Every demo documents seed 42.
The files under docs/demo_outputs/ are that seed.

  python scripts/run_teaching_demos.py list
  python scripts/run_teaching_demos.py run fid_spectrum --seed 42
  python scripts/run_teaching_demos.py run chemical_shift_displacement --seed 42 --out /tmp/chemical_shift_check
  python scripts/run_teaching_demos.py run --all --out /tmp/teaching_demos

Without --out, a run writes that demo's directory under docs/demo_outputs/.
With --all and --out, each demo is written to a subdirectory of --out.
An unknown name exits with status 2.
"""


class UnknownDemoError(Exception):
    """The name is not one of the teaching demos."""

    def __init__(self, name: str, known: tuple[str, ...]):
        self.name = name
        self.known = known
        text = f"unknown demo {name!r}; known demos: {', '.join(known)}"
        if name == "all":
            text += "\npass --all to run every demo"
        super().__init__(text)


@dataclass(frozen=True)
class TeachingDemo:
    """One teaching simulation and the command that already runs it."""

    name: str
    topic: str
    article_title: str
    article_url: str
    heading: str
    docs_page: str
    script: str
    output_dir: str
    json_name: str
    seed: int
    module: str

    @property
    def command(self) -> str:
        return f"python {self.script} --seed {self.seed}"


@dataclass(frozen=True)
class DemoRun:
    """Files written by one demo."""

    name: str
    seed: int
    output_dir: Path
    files: tuple[Path, ...]


def _demo(
    name: str,
    topic: str,
    article_title: str,
    article_url: str,
    heading: str,
    docs_page: str,
    script: str,
    output_dir: str,
    module: str,
    *,
    seed: int = 42,
) -> TeachingDemo:
    return TeachingDemo(
        name=name,
        topic=topic,
        article_title=article_title,
        article_url=article_url,
        heading=heading,
        docs_page=docs_page,
        script=script,
        output_dir=output_dir,
        json_name=f"{Path(output_dir).name}.json",
        seed=seed,
        module=module,
    )


# Publication order of the column 从序列到定量图.
TEACHING_DEMOS: tuple[TeachingDemo, ...] = (
    _demo(
        "fid_spectrum",
        "Sampling, aliasing, chemical shift, acquisition delay, spin echo, and flip angle.",
        "自由感应衰减里的频率：采样、混叠和化学位移",
        "https://zhuanlan.zhihu.com/p/2112682855742678448",
        "Frequencies in a free-induction decay",
        "docs/fid-spectrum.md",
        "scripts/run_fid_spectrum_demo.py",
        "docs/demo_outputs/fid_spectrum",
        "fid_to_image.fid_spectrum",
    ),
    _demo(
        "frequency_encoding",
        "A readout gradient, field of view, pixel bandwidth, and spatial aliasing.",
        "频率编码：读出梯度、投影和空间混叠",
        "https://zhuanlan.zhihu.com/p/2113704146549335067",
        "Frequency encoding: a 1D projection",
        "docs/frequency-encoding.md",
        "scripts/run_frequency_encoding_demo.py",
        "docs/demo_outputs/frequency_encoding",
        "fid_to_image.frequency_encoding",
    ),
    _demo(
        "chemical_shift_displacement",
        "Water and lipid at one position, and the shift in pixels when the pixel bandwidth changes.",
        "化学位移在图像上会沿频率编码方向错位",
        "https://zhuanlan.zhihu.com/p/2114033263190853528",
        "Chemical-shift displacement along the readout",
        "docs/chemical-shift-displacement.md",
        "scripts/run_chemical_shift_displacement_demo.py",
        "docs/demo_outputs/chemical_shift_displacement",
        "fid_to_image.chemical_shift_displacement",
    ),
    _demo(
        "slice_selection",
        "A sinc played with a slice-select gradient, the nominal thickness, and the simulated profile along z.",
        "层面选择：射频脉冲和层面轮廓",
        "https://zhuanlan.zhihu.com/p/2114712673053054624",
        "Slice selection: RF pulse and slice profile",
        "docs/slice-selection.md",
        "scripts/run_slice_selection_demo.py",
        "docs/demo_outputs/slice_selection",
        "fid_to_image.slice_selection",
    ),
    _demo(
        "phase_encoding",
        "A phase-encode blip before the readout, Cartesian lines of a small water phantom, the phase a spin carries, and wrap along y.",
        "相位编码：k 空间怎样从一条线铺成一张面",
        "https://zhuanlan.zhihu.com/p/2115213005386536952",
        "Phase encoding: from one line to a plane",
        "docs/phase-encoding.md",
        "scripts/run_phase_encoding_demo.py",
        "docs/demo_outputs/phase_encoding",
        "fid_to_image.phase_encoding",
    ),
    _demo(
        "reconstruction_2d",
        "The filled Cartesian k-space plane, the two-dimensional Fourier transform, and the separate roles of matrix size, field of view, and zero-filling.",
        "二维重建：k 空间平面怎样变成图像",
        "https://zhuanlan.zhihu.com/p/2115419383623325057",
        "Two-dimensional reconstruction",
        "docs/reconstruction-2d.md",
        "scripts/run_2d_reconstruction_demo.py",
        "docs/demo_outputs/reconstruction_2d",
        "fid_to_image.reconstruction_2d",
    ),
    _demo(
        "brain_kspace_artifacts",
        "Truncation, a one-axis cut, fields of view smaller than the head, a partial-Fourier block, a Hamming window, regular and irregular phase-encode masks, periodic motion, one corrupted sample, and a narrowband zipper.",
        "脑组织上的伪影：截断、部分傅里叶、卷折、重影和拉链",
        "https://zhuanlan.zhihu.com/p/2115445258058216263",
        "Cartesian k-space artifacts on one digital slice",
        "docs/brain-kspace-artifacts.md",
        "scripts/run_brain_kspace_artifacts_demo.py",
        "docs/demo_outputs/brain_kspace_artifacts",
        "fid_to_image.brain_kspace_artifacts",
    ),
    _demo(
        "gradient_echo_te",
        "The readout prephaser places the gradient echo at a designed echo time.",
        "预相位和梯度回波：图像里的回波时间",
        "https://zhuanlan.zhihu.com/p/2116652514779185393",
        "Prephasing and the gradient echo",
        "docs/gradient-echo-te.md",
        "scripts/run_gradient_echo_te_demo.py",
        "docs/demo_outputs/gradient_echo_te",
        "fid_to_image.gradient_echo_te",
    ),
    _demo(
        "encoding_3d",
        "kz phase encoding: a volume of kx–ky planes and a 3D FFT",
        "三维编码：两个相位编码方向上的体积",
        "https://zhuanlan.zhihu.com/p/2116927519932823048",
        "Three-dimensional encoding",
        "docs/encoding-3d.md",
        "scripts/run_3d_encoding_demo.py",
        "docs/demo_outputs/encoding_3d",
        "fid_to_image.encoding_3d",
    ),
    _demo(
        "third_direction",
        "Resolution and aliasing along the third direction",
        "第三方向上的分辨和混叠：多层二维与三维容积",
        "https://zhuanlan.zhihu.com/p/2116942881520992878",
        "Resolution and aliasing along the third direction",
        "docs/third-direction.md",
        "scripts/run_third_direction_demo.py",
        "docs/demo_outputs/third_direction",
        "fid_to_image.third_direction",
    ),
    _demo(
        "same_spins",
        "One list of water isochromats, acquired four ways.",
        "同一组自旋：从频谱、投影到图像",
        "https://zhuanlan.zhihu.com/p/2116961187325859253",
        "Same spins",
        "docs/same-spins.md",
        "scripts/run_same_spins_demo.py",
        "docs/demo_outputs/same_spins",
        "fid_to_image.same_spins",
    ),
    _demo(
        "bloch_equation",
        "RF flip, T1 recovery, T2 decay, and the FID of one water isochromat.",
        "Bloch 方程：射频翻转、弛豫和自由感应衰减",
        "",
        "Bloch equation",
        "docs/bloch-equation.md",
        "scripts/run_bloch_equation_demo.py",
        "docs/demo_outputs/bloch_equation",
        "fid_to_image.bloch_equation",
    ),
    _demo(
        "epg_echo_train",
        "EPG states, a stimulated echo stored in Z, and CPMG trains at 180°, 120°, and 90°.",
        "扩展相位图：受激回波、回波链和纵向存储",
        "",
        "Extended phase graphs",
        "docs/epg-echo-train.md",
        "scripts/run_epg_demo.py",
        "docs/demo_outputs/epg_echo_train",
        "fid_to_image.epg_echo_train",
    ),
    _demo(
        "steady_state",
        "Repeated spoiled gradient echoes, incomplete recovery, and the steady-state flip-angle optimum.",
        "稳态：重复激发后信号怎样稳定下来",
        "",
        "Steady state under repeated excitation",
        "docs/steady-state.md",
        "scripts/run_steady_state_demo.py",
        "docs/demo_outputs/steady_state",
        "fid_to_image.steady_state",
    ),
    _demo(
        "spin_echo_t2_t2star",
        "Static frequency dispersion, phase refocusing, and T2 versus T2* echo envelopes.",
        "自旋回波和梯度回波：T2 和 T2*",
        "",
        "Spin echoes and gradient echoes: T2 and T2*",
        "docs/spin-echo-t2-t2star.md",
        "scripts/run_spin_echo_t2_t2star_demo.py",
        "docs/demo_outputs/spin_echo_t2_t2star",
        "fid_to_image.spin_echo_t2_t2star",
    ),
)


def list_demos() -> tuple[TeachingDemo, ...]:
    return TEACHING_DEMOS


def get_demo(name: str) -> TeachingDemo:
    for demo in TEACHING_DEMOS:
        if demo.name == name:
            return demo
    raise UnknownDemoError(name, tuple(demo.name for demo in TEACHING_DEMOS))


def demo_record(demo: TeachingDemo) -> dict[str, object]:
    return {
        "name": demo.name,
        "topic": demo.topic,
        "command": demo.command,
        "output_dir": demo.output_dir,
        "json_name": demo.json_name,
        "seed": demo.seed,
        "article_title": demo.article_title,
        "article_url": demo.article_url,
        "heading": demo.heading,
        "docs": demo.docs_page,
        "module": demo.module,
    }


def format_listing(demos: tuple[TeachingDemo, ...] | None = None) -> str:
    """Text listing: name, topic, command, output directory, and the article."""
    rows = TEACHING_DEMOS if demos is None else demos
    blocks = []
    for demo in rows:
        blocks.append(
            "\n".join(
                (
                    demo.name,
                    f"  topic: {demo.topic}",
                    f"  command: {demo.command}",
                    f"  output: {demo.output_dir}",
                    f"  json: {demo.json_name}",
                    f"  seed: {demo.seed}",
                    f"  article: {demo.article_title}",
                    f"  url: {demo.article_url}" if demo.article_url else "  url:",
                    f"  docs: {demo.docs_page}",
                )
            )
        )
    return "\n\n".join(blocks) + "\n"


def _load_runner(module_name: str):
    import matplotlib

    matplotlib.use("Agg")
    module = importlib.import_module(module_name)
    runner = getattr(module, "run_all_figures", None)
    if not callable(runner):
        raise RuntimeError(f"{module_name} has no run_all_figures")
    return runner


def run_demo(
    name: str,
    *,
    seed: int | None = None,
    out_dir: Path | None = None,
) -> DemoRun:
    """Run one existing demo.

    ``seed`` defaults to the seed that demo documents. ``out_dir`` defaults
    to its directory under ``docs/demo_outputs/``.
    """
    demo = get_demo(name)
    used_seed = demo.seed if seed is None else seed
    destination = ROOT / demo.output_dir if out_dir is None else Path(out_dir)
    bundle = _load_runner(demo.module)(seed=used_seed, out_dir=destination)
    figure_names: list[str] = []
    if isinstance(bundle, dict):
        figure_names.extend(str(item) for item in bundle.get("figure_names", []))
    files = tuple(destination / item for item in (*figure_names, demo.json_name))
    return DemoRun(name=demo.name, seed=used_seed, output_dir=destination, files=files)


def run_all(*, seed: int | None = None, out_dir: Path | None = None) -> list[DemoRun]:
    """Run every demo.

    With ``out_dir``, each demo is written to a subdirectory named from its
    own output directory. Without it, each demo writes its committed directory.
    """
    results: list[DemoRun] = []
    for demo in TEACHING_DEMOS:
        destination = None if out_dir is None else Path(out_dir) / Path(demo.output_dir).name
        results.append(run_demo(demo.name, seed=seed, out_dir=destination))
    return results


def _print_run(result: DemoRun) -> None:
    print(f"{result.name} seed {result.seed}")
    for path in result.files:
        print(f"wrote {path}")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python scripts/run_teaching_demos.py",
        description=DESCRIPTION,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="action", required=True)

    list_parser = sub.add_parser("list", help="List the teaching demos")
    list_parser.add_argument(
        "--json",
        action="store_true",
        help="Print the listing as JSON",
    )

    run_parser = sub.add_parser("run", help="Run one demo, or every demo with --all")
    run_parser.add_argument(
        "name",
        nargs="?",
        default=None,
        help="Demo name from list",
    )
    run_parser.add_argument(
        "--all",
        action="store_true",
        help="Run every teaching demo",
    )
    run_parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Seed passed to the demo. The default is that demo's own seed (42).",
    )
    run_parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help=(
            "Directory for this demo. With --all, each demo is written to a "
            "subdirectory of this path. The default is that demo's directory "
            "under docs/demo_outputs/."
        ),
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    if args.action == "list":
        if args.json:
            payload = [demo_record(demo) for demo in list_demos()]
            print(json.dumps(payload, indent=2, ensure_ascii=False))
        else:
            print(format_listing(), end="")
        return 0

    if args.all and args.name is not None:
        parser.error("pass a demo name or --all, not both")
    if not args.all and args.name is None:
        parser.error("pass a demo name or --all")

    try:
        if args.all:
            results = run_all(seed=args.seed, out_dir=args.out)
        else:
            results = [run_demo(args.name, seed=args.seed, out_dir=args.out)]
    except UnknownDemoError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    for index, result in enumerate(results):
        if index:
            print()
        _print_run(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
