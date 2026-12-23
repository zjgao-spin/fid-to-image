# Bloch equation

RF flip, T1 recovery, T2 decay, and the free-induction decay.

Bloch 方程：射频翻转、弛豫和自由感应衰减

## What is plotted

The earlier articles used the FID, then encoding, without drawing the Bloch steps that produce the samples. This demo draws those steps for one water isochromat.

- Sequence: pypulseq 200 µs hard pulse, then the set-A ADC. No gradient. The 90° pulse is 1250 Hz. The 30° pulse is 416.667 Hz.
- Samples: MRzero-Core `isochromat_sim` ADC points. Those samples are the transverse magnetization. The FID figure is that ADC.
- `Mx`, `My`, and `Mz` are the isochromat state of the same Bloch operators. The recorder matches the `isochromat_sim` ADC to 0.
- The FID import uses `samples_onres = 1`: one instantaneous rotation at the pulse center. The RF figure splits the same hard pulse into 40 sub-pulses so the rotation can be drawn.
- Dashed curves on the T1 panel are the analytical Bloch solution. They are a comparison. The solid curves are the simulation.
- ADC means the sampled signal points, not an apparent diffusion coefficient.

## Field and teaching values

B0 = 3.0 T, γ/(2π) = 42.576 MHz/T, f₀ = 127.728 MHz. Water at 4.70 ppm is 0 Hz. One isochromat at the origin, PD = 1, MRzero `B0` = 0 Hz.

T1 = 1.0 s and T2 = 150 ms are teaching values, not measured tissue values. T2′ = 1e6 s and `spin_count` = 1, so T2* was not simulated. Each run starts from equilibrium. Seed 42.

The FID window is set A: N = 512, dwell 0.5 ms, Tacq = 256 ms. The T1 window is N = 200, dwell 20 ms, 4.0 s.

## Committed numbers, seed 42

With `samples_onres = 1`, the 90° pulse leaves Mz = −4.37×10⁻⁸ and My = −1. The 30° pulse leaves Mz = 0.866025 and |Mxy| = 0.500000.

The 40-sub-pulse drawing of the same hard pulse ends at Mz = 0.000485 and |Mxy| = 0.999377 for 90°, and at Mz = 0.866093 and |Mxy| = 0.499677 for 30°. Relaxation during the 200 µs pulse is included. The largest path difference from an instantaneous rotation with no relaxation is 6.23×10⁻⁴.

The first 90° ADC sample is 0.997536, real, 0.370 ms after the RF center. The imaginary part is −1.91×10⁻⁷. The first 30° sample is 0.498769. The model error is 3.51×10⁻⁵ for 90° and 1.76×10⁻⁵ for 30°. The spectrum peaks at 0 Hz. No apodization and no zero-filling.

The sample nearest T2 is at 149.870 ms. |ADC| there is 0.368198, and 0.369108 of the first sample. The sample nearest T1 is at 0.990120 s. After 90°, Mz there is 0.628468. After 30°, Mz there is 0.950224. Both match the analytical recovery at that sample to 2.11×10⁻⁷. At 4.0 s, Mz after 90° is 0.981503.

## What this article does not do

This article does not refit sampling, aliasing, chemical shift, frequency encoding, slice selection, phase encoding, reconstruction, or echo time. It does not use EPG, an echo train, a stimulated echo, or a steady state. A later article should not treat these teaching T1 and T2 as measured tissue values, and should not treat this one isochromat as a spectrum of several peaks.

## Figures

- F1 `bloch_sequence.png` — the hard pulse, the 90° and 30° amplitudes, and the set-A ADC window. No gradient.
- F2 `bloch_rf_flip.png` — the My–Mz path of the 90° and 30° pulses, and Mz falling as |Mxy| rises.
- F3 `bloch_relaxation.png` — T1 recovery of Mz over 4 s, and T2 decay of |ADC| over the FID window.
- F4 `bloch_fid_spectrum.png` — the 90° FID and the line at 0 Hz.

Chinese labels are drawn with WenQuanYi Micro Hei when that face is installed.

```bash
python scripts/run_bloch_equation_demo.py --seed 42
```

Writes the figures and `bloch_equation.json` to `docs/demo_outputs/bloch_equation/`.
