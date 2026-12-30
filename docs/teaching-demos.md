# Teaching demos

One entry lists the teaching simulations and runs them. `run` calls that demo's existing `run_all_figures` with the seed the demo documents. Every demo documents seed 42. The copies under `docs/demo_outputs/` are that seed.

```bash
python scripts/run_teaching_demos.py list
python scripts/run_teaching_demos.py run fid_spectrum --seed 42
python scripts/run_teaching_demos.py run chemical_shift_displacement --seed 42 --out /tmp/chemical_shift_check
python scripts/run_teaching_demos.py run --all --seed 42 --out /tmp/teaching_demos
```

`list` prints each demo, its teaching topic, its command, and its output directory. The command is the existing script. An unknown name exits with status 2 and prints the known names.

Without `--out`, a run writes that demo's directory under `docs/demo_outputs/`. A check run passes `--out` and leaves those copies in place. With `--all` and `--out`, each demo is written to a subdirectory of `--out`.

The agent skill for installing, listing, rerunning, and checking these simulations is [../.cursor/skills/teaching-demos/SKILL.md](../.cursor/skills/teaching-demos/SKILL.md). The catalog is [../.cursor/skills/teaching-demos/references/demos.md](../.cursor/skills/teaching-demos/references/demos.md).

The listing is in publication order. `article` is the published title, and `url` is the column page. A demo whose article is not yet published keeps the working title and an empty `url`.

## Listing

```
fid_spectrum
  topic: Sampling, aliasing, chemical shift, acquisition delay, spin echo, and flip angle.
  command: python scripts/run_fid_spectrum_demo.py --seed 42
  output: docs/demo_outputs/fid_spectrum
  json: fid_spectrum.json
  seed: 42
  article: 自由感应衰减里的频率：采样、混叠和化学位移
  url: https://zhuanlan.zhihu.com/p/2112682855742678448
  docs: docs/fid-spectrum.md

frequency_encoding
  topic: A readout gradient, field of view, pixel bandwidth, and spatial aliasing.
  command: python scripts/run_frequency_encoding_demo.py --seed 42
  output: docs/demo_outputs/frequency_encoding
  json: frequency_encoding.json
  seed: 42
  article: 频率编码：读出梯度、投影和空间混叠
  url: https://zhuanlan.zhihu.com/p/2113704146549335067
  docs: docs/frequency-encoding.md

chemical_shift_displacement
  topic: Water and lipid at one position, and the shift in pixels when the pixel bandwidth changes.
  command: python scripts/run_chemical_shift_displacement_demo.py --seed 42
  output: docs/demo_outputs/chemical_shift_displacement
  json: chemical_shift_displacement.json
  seed: 42
  article: 化学位移在图像上会沿频率编码方向错位
  url: https://zhuanlan.zhihu.com/p/2114033263190853528
  docs: docs/chemical-shift-displacement.md

slice_selection
  topic: A sinc played with a slice-select gradient, the nominal thickness, and the simulated profile along z.
  command: python scripts/run_slice_selection_demo.py --seed 42
  output: docs/demo_outputs/slice_selection
  json: slice_selection.json
  seed: 42
  article: 层面选择：射频脉冲和层面轮廓
  url: https://zhuanlan.zhihu.com/p/2114712673053054624
  docs: docs/slice-selection.md

phase_encoding
  topic: A phase-encode blip before the readout, Cartesian lines of a small water phantom, the phase a spin carries, and wrap along y.
  command: python scripts/run_phase_encoding_demo.py --seed 42
  output: docs/demo_outputs/phase_encoding
  json: phase_encoding.json
  seed: 42
  article: 相位编码：k 空间怎样从一条线铺成一张面
  url: https://zhuanlan.zhihu.com/p/2115213005386536952
  docs: docs/phase-encoding.md

reconstruction_2d
  topic: The filled Cartesian k-space plane, the two-dimensional Fourier transform, and the separate roles of matrix size, field of view, and zero-filling.
  command: python scripts/run_2d_reconstruction_demo.py --seed 42
  output: docs/demo_outputs/reconstruction_2d
  json: reconstruction_2d.json
  seed: 42
  article: 二维重建：k 空间平面怎样变成图像
  url: https://zhuanlan.zhihu.com/p/2115419383623325057
  docs: docs/reconstruction-2d.md

brain_kspace_artifacts
  topic: Truncation, a one-axis cut, fields of view smaller than the head, a partial-Fourier block, a Hamming window, regular and irregular phase-encode masks, periodic motion, one corrupted sample, and a narrowband zipper.
  command: python scripts/run_brain_kspace_artifacts_demo.py --seed 42
  output: docs/demo_outputs/brain_kspace_artifacts
  json: brain_kspace_artifacts.json
  seed: 42
  article: 脑组织上的伪影：截断、部分傅里叶、卷折、重影和拉链
  url: https://zhuanlan.zhihu.com/p/2115445258058216263
  docs: docs/brain-kspace-artifacts.md

gradient_echo_te
  topic: The readout prephaser places the gradient echo at a designed echo time.
  command: python scripts/run_gradient_echo_te_demo.py --seed 42
  output: docs/demo_outputs/gradient_echo_te
  json: gradient_echo_te.json
  seed: 42
  article: 预相位和梯度回波：图像里的回波时间
  url: https://zhuanlan.zhihu.com/p/2116652514779185393
  docs: docs/gradient-echo-te.md

encoding_3d
  topic: kz phase encoding: a volume of kx–ky planes and a 3D FFT
  command: python scripts/run_3d_encoding_demo.py --seed 42
  output: docs/demo_outputs/encoding_3d
  json: encoding_3d.json
  seed: 42
  article: 三维编码：两个相位编码方向上的体积
  url: https://zhuanlan.zhihu.com/p/2116927519932823048
  docs: docs/encoding-3d.md

third_direction
  topic: Resolution and aliasing along the third direction
  command: python scripts/run_third_direction_demo.py --seed 42
  output: docs/demo_outputs/third_direction
  json: third_direction.json
  seed: 42
  article: 第三方向上的分辨和混叠：多层二维与三维容积
  url: https://zhuanlan.zhihu.com/p/2116942881520992878
  docs: docs/third-direction.md

same_spins
  topic: One list of water isochromats, acquired four ways.
  command: python scripts/run_same_spins_demo.py --seed 42
  output: docs/demo_outputs/same_spins
  json: same_spins.json
  seed: 42
  article: 同一组自旋：从频谱、投影到图像
  url: https://zhuanlan.zhihu.com/p/2116961187325859253
  docs: docs/same-spins.md

bloch_equation
  topic: RF flip, T1 recovery, T2 decay, and the FID of one water isochromat.
  command: python scripts/run_bloch_equation_demo.py --seed 42
  output: docs/demo_outputs/bloch_equation
  json: bloch_equation.json
  seed: 42
  article: Bloch 方程：射频翻转、弛豫和自由感应衰减
  url:
  docs: docs/bloch-equation.md

epg_echo_train
  topic: EPG states, a stimulated echo stored in Z, and CPMG trains at 180°, 120°, and 90°.
  command: python scripts/run_epg_demo.py --seed 42
  output: docs/demo_outputs/epg_echo_train
  json: epg_echo_train.json
  seed: 42
  article: 扩展相位图：受激回波、回波链和纵向存储
  url:
  docs: docs/epg-echo-train.md

steady_state
  topic: Repeated spoiled gradient echoes, incomplete recovery, and the steady-state flip-angle optimum.
  command: python scripts/run_steady_state_demo.py --seed 42
  output: docs/demo_outputs/steady_state
  json: steady_state.json
  seed: 42
  article: 稳态：重复激发后信号怎样稳定下来
  url:
  docs: docs/steady-state.md

spin_echo_t2_t2star
  topic: Static frequency dispersion, phase refocusing, and T2 versus T2* echo envelopes.
  command: python scripts/run_spin_echo_t2_t2star_demo.py --seed 42
  output: docs/demo_outputs/spin_echo_t2_t2star
  json: spin_echo_t2_t2star.json
  seed: 42
  article: 自旋回波和梯度回波：T2 和 T2*
  url:
  docs: docs/spin-echo-t2-t2star.md
```
