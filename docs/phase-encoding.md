# Phase encoding: from one line to a plane

A phase-encode blip before the readout, Cartesian lines, the phase-encode field of view, and wrap along y.

相位编码：k 空间怎样从一条线铺成一张面

## What is plotted

- Sequence: pypulseq 90° hard pulse (200 µs), a phase-encode trapezoid, the readout prephaser, then the readout plateau with the ADC. The blip is finished before the prephaser. No slice-select and no 180°.
- The same excitation is repeated. Each repetition uses the next ky. A 15 s wait after the readout returns the next excitation to equilibrium. That wait is not an echo time.
- The prephaser has the opposite sign to the plateau and half the plateau's area, so kx = 0 at mid-ADC. That interval centers kx. It is not an echo time.
- Samples: MRzero-Core `isochromat_sim` ADC points, one isochromat per water object. The phantom nyquist is 10^9 m⁻¹, so the spin stays on the prescribed (x, y).
- The k-space figure is those samples. Unacquired lines are left blank.
- The position figures are the magnitude of a NumPy 2D FFT of the full set of lines. No apodization and no zero-filling. The image has the same shape as the acquisition.
- The sum of discrete objects along the played trajectory is a check only. It is not drawn.
- ADC means the sampled signal points, not an apparent diffusion coefficient.

## Field and object

B0 = 3.0 T, γ/(2π) = 42.576 MHz/T, f₀ = 127.728 MHz. Water at 4.70 ppm is 0 Hz. Every object is water, so each MRzero `B0` is 0 Hz.

Positions and PD are prescribed teaching values. T2 = 150 ms. T1 = 1.0 s is a placeholder. Each excitation starts from thermal equilibrium.

| Object | x (cm) | y (cm) | PD | Where it is used |
|--------|--------|--------|----|------------------|
| 1 | −4.0 | −2.0 | 1.00 | main plane |
| 2 | 0.0 | 0.0 | 0.70 | main plane |
| 3 | +3.0 | +4.0 | 0.40 | main plane |
| 4 | +2.0 | +10.0 | 0.85 | aliasing at FOV_y = 16 cm |
| 5 | −4.0 | −3.0 | 1.00 | FOV comparison |
| 6 | 0.0 | +3.0 | 0.70 | FOV comparison |
| 7 | +3.0 | +6.0 | 0.55 | inside 16 cm, outside 8 cm |

x and y differ, so a shift along y cannot be mistaken for a shift along x. None of the wrapped coordinates lands on another object.

## Gradient and field of view

Readout, same rule as the [frequency-encoding demo](frequency-encoding.md):

\[
\mathrm{FOV}_x = \mathrm{BW} / ((\gamma/2\pi)\,|G_x|), \qquad \mathrm{BW} = 1/\mathrm{dwell}.
\]

The plateau is \(G_x = -|G_x|\). MRzero's gradient rotation is \(\exp(-i 2\pi (k_x x + k_y y))\), with \(k = \int (\gamma/2\pi)\, G\, dt\). A negative plateau puts a positive x on positive `fftfreq`. `fftfreq` is not reversed. Position is \(x = f_{\mathrm{fft}} / ((\gamma/2\pi)\,|G_x|)\).

Phase encode:

\[
k_y[n] = (N_y/2 - 1/2 - n) / \mathrm{FOV}_y, \qquad n = 0 \ldots N_y-1,
\]

\[
\Delta k_y = -1/\mathrm{FOV}_y, \qquad \mathrm{FOV}_y = 1/|\Delta k_y|.
\]

The first line is the most positive ky, and the first Gy is positive. For even \(N_y\) the samples straddle ky = 0. The encoding moment is the moment after that line's excitation. It equals the blip area. Gy is not rewound; the next excitation starts its own moment from zero.

Main acquisition: dwell 20 µs, \(N_x = N_y = 32\), FOV 16 cm by 16 cm. |Gx| = 7.3398 mT/m. Readout pixel bandwidth = BW / \(N_x\) = 1562.5 Hz/pixel. Pixel size 5 mm.

|ky| of the first and last lines is 96.875 1/m. Δky = −6.25 1/m. The first blip is a 280 µs triangle, Gy = +16.2524 mT/m. The last blip is −16.2524 mT/m.

Halving FOV_y to 8 cm doubles the area step. Δky = −12.5 1/m and the end lines sit at ±193.75 1/m. The blip duration becomes 380 µs and the peak |Gy| is 23.9510 mT/m. |Gx|, the dwell, and FOV_x stay put, so the pixel size along x stays 5 mm and the pixel size along y becomes 2.5 mm.

## Aliasing

A y coordinate outside the phase-encode FOV folds by one FOV_y. x is unchanged.

At 16 cm, \(+10.0 - 16 = -6.0\) cm, at x = +2.0 cm. At 8 cm, \(+6.0 - 8 = -2.0\) cm, at x = +3.0 cm. The arithmetic is the same wrap as a readout coordinate outside FOV_x. Here the axis that wraps is y.

One line does not resolve y. The magnitude of a 2D FFT that keeps only the first line is flat along y. The full plane peaks at the prescribed y: at x = +3.0 cm, y = +4.0 cm the peak is about 4800 times the next bin in that column.

The check on every prescribed coordinate is |observed − predicted| < 1e-5 m (10 µm). On this grid the predicted bin is the coordinate itself, or the folded coordinate.

## Figures (seed 42)

```bash
python scripts/run_phase_encoding_demo.py --seed 42
```

Outputs under `docs/demo_outputs/phase_encoding/`:

- **F1** `phase_encoding_sequence.png` — RF, the family of Gy steps, Gx (prephaser and readout), ADC, and kx(t), ky(t). ky is constant during the ADC. kx = 0 at mid-ADC. The 15 s wait is not drawn.
- **F2** `phase_encoding_kspace_lines.png` — the same acquisition after 1 line, 8 lines, and 32 lines. Lines are added from +ky toward −ky.
- **F3** `phase_encoding_fov_wrap.png` — FOV_y = 16 cm (Δky = −6.25 1/m) and FOV_y = 8 cm (Δky = −12.5 1/m). The rod at y = +6.0 cm stays at +6.0 cm, then wraps to −2.0 cm. x stays +3.0 cm. FOV_x stays 16 cm.
- **F4** `phase_encoding_alias.png` — the rod at y = +10.0 cm appears at y = −6.0 cm. x stays +2.0 cm.

`phase_encoding.json` stores Δky, |Gx|, the blip amplitudes, and the prescribed and reconstructed coordinates.

## Builders

`phase_encode_cartesian` in `fid_to_image/sequences.py` builds the sequence. `run_phase_encode` writes it, imports it with `exact_trajectories=True`, backend `pulseq_rs`, `samples_onres=1`, and simulates with `isochromat_sim` (`spin_count=1`, `perfect_spoiling=False`).

## Limits

`samples_onres=1` imports the hard pulse as one instantaneous rotation at the pulse center. `spin_count=1`, T2′ = 1e6 s, and the phantom nyquist of 10^9 m⁻¹ keep the spin on the prescribed coordinate. There is no slice profile, no 180°, and no chemical shift. The 2D FFT is only the magnitude used to read the y coordinate. It has no apodization and no zero-filling.
