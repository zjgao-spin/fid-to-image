# Extended phase graphs

Stimulated echoes, CPMG trains, and longitudinal storage.

扩展相位图：受激回波、回波链和纵向存储

## What is plotted

The Bloch demo drew one isochromat with no gradient. This demo adds dephasing. A matrix EPG follows Weigel 2015: states F+, F−, and Z, an RF rotation, a gradient shift of the dephasing order, and T1/T2 relaxation. The echo is F+_0 after an integer number of spoiler cycles.

- Diagram: RF splits one state into F+, F−, and Z. One spoiler cycle shifts F+ up and F− down. The right panel labels each arrow with the operation that connects the two states: Z0 to F+_0 by the first 90°, F+_0 to F+_1 by one spoiler cycle, F+_1 to Z1 by the second 90°, Z1 through TM with T1, Z1 to F−_1 by the third 90°, and F−_1 to the echo by one spoiler cycle. The plotted echo is F+_0, and F+_0 = conj(F−_0).
- Three-pulse train: 90°–90°–90°, τ = 20 ms, TM = 200 ms. The spin echo is at 40 ms. The stimulated echo is at 240 ms.
- During the mixing time, |Z1| follows exp(−TM/T1) and |F+_1| follows exp(−TM/T2). A second teaching T1 of 0.4 s is drawn only as a comparison.
- The stimulated-echo amplitude versus TM is not a pure T1 decay. At TM = 50, 100, 200, 400, and 800 ms it is 0.227084, 0.248210, 0.263070, 0.243404, and 0.171152. It rises and then falls.
- CPMG: 90° excitation, then 16 refocusing pulses at 180°, 120°, and 90°, ESP = 20 ms, CPMG phase. The 180° train follows exp(−t/T2). The 120° and 90° trains oscillate in the early echoes and then decay slower than T2.
- Heat map: |F+_k| and |Z_k| of the 120° train at each echo.
- Open circles are the multi-isochromat Bloch ensemble. Solid curves are the EPG. The dashed curve is exp(−t/T2).

## Field and teaching values

B0 = 3.0 T, γ/(2π) = 42.576 MHz/T, f₀ = 127.728 MHz. Water at 4.70 ppm is 0 Hz. PD = 1. Each run starts from equilibrium, Mz = 1. Seed 42.

T1 = 1.0 s and T2 = 150 ms are teaching values, not measured tissue values. T2′ = 1e6 s.

The verification ensemble is 64 water isochromats placed uniformly on 16 cm. Each isochromat has PD = 1/64. Each interval plays one spoiler of area 6.25 1/m, one cycle across that field. The hard pulse is 200 µs. The Bloch import uses `samples_onres = 1`. `spin_count` = 1. Nyquist is set to 1e6 1/m so intra-voxel dephasing stays negligible. `perfect_spoiling` is false.

## Committed numbers, seed 42

The spin echo of the three-pulse train is 0.382964 in the EPG and 0.382977 in the Bloch ensemble. The stimulated echo at TM = 200 ms is 0.263070 and 0.263079. Those two `max_abs_diff` values are 1.257×10⁻⁵ and 9.081×10⁻⁶. Across TM = 50, 100, 200, 400, and 800 ms, the stimulated-echo `max_abs_diff` is 9.081×10⁻⁶.

After the second 90°, |Z1| = 0.437587. At TM = 200 ms, |Z1| = 0.358266, equal to 0.437587 × exp(−0.200/1.0). |F+_1| at that time is 0.115347, equal to the T2 model. With the comparison T1 = 0.4 s, the stimulated echo at TM = 200 ms is 0.181805 in the EPG and 0.181812 in the Bloch ensemble.

The stimulated echo at short TM is the sum of two contributions with opposite phase. The stored Z1 pathway, taken alone, is 0.364287, 0.346520, 0.313545, 0.256709, and 0.172077 at those five mixing times, and that part falls as T1. Leftover transverse states, taken alone, contribute 0.137203, 0.098310, 0.050474, 0.013305, and 0.000924, and that part falls as T2. The transverse term cancels part of the stored echo. As TM grows, the T2 term dies faster than the T1 store, so the net echo rises from 0.227084 to 0.263070. After the transverse term is small, T1 decay of Z1 makes the echo fall. The Bloch ensemble follows the same rise and fall. This is not a sampling offset: the echo is F+_0 at 2τ + TM, and the Bloch max_abs_diff stays 9.081×10⁻⁶.

The 180° CPMG train matches exp(−t/T2) to 2.776×10⁻¹⁶. The first echo is 0.875173. The last echo is 0.118442. The Bloch first and last echoes are 0.875202 and 0.118446. The 180° `max_abs_diff` against Bloch is 2.892×10⁻⁵.

The 120° train starts at 0.656380, rises to 0.752526 on the second echo, and ends at 0.133789. The 90° train starts at 0.437587, rises to 0.620404, and ends at 0.140177. Both last echoes sit above the 180° last echo 0.118442. The 120° and 90° `max_abs_diff` values against Bloch are 2.571×10⁻⁵ and 2.074×10⁻⁵.

## What this article does not do

This article does not refit the FID, sampling, or encoding. It does not use a B1+ map, a slice profile, diffusion, or a steady-state fit. A later article should not treat these teaching T1 and T2 as measured tissue values, and should not treat this hard-pulse ensemble as a slice profile.

## Figures

- F1 `epg_diagram_states.png` — RF mixing, the gradient shift, and the stored stimulated-echo pathway, with each arrow labeled by its operation.
- F2 `epg_stimulated_echo.png` — |Z1| with T1, |F+_1| with T2, and the stimulated echo versus TM, which rises and then falls.
- F3 `epg_cpmg_echo_train.png` — CPMG trains at 180°, 120°, and 90°, with Bloch points and exp(−t/T2).
- F4 `epg_state_heatmap.png` — |F+_k| and |Z_k| of the 120° train.

Chinese labels are drawn with WenQuanYi Micro Hei when that face is installed.

```bash
python scripts/run_epg_demo.py --seed 42
```

Writes the figures and `epg_echo_train.json` to `docs/demo_outputs/epg_echo_train/`.
