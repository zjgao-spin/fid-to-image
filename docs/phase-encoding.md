# Phase encoding: from one line to a plane

A phase-encode blip before the readout, Cartesian lines of a small water phantom, the phase a spin carries, and wrap along y.

相位编码：k 空间怎样从一条线铺成一张面

## What is plotted

- Sequence: pypulseq 90° hard pulse (200 µs), a phase-encode trapezoid, the readout prephaser, then the readout plateau with the ADC. The blip is finished before the prephaser. No slice-select and no 180°.
- The same excitation is repeated. Each repetition uses the next ky. A 15 s wait after the readout returns the next excitation to equilibrium. That wait is not an echo time.
- The prephaser has the opposite sign to the plateau and half the plateau's area, so kx = 0 at mid-ADC. That interval centers kx. It is not an echo time.
- ky of a line is the blip area, ky = (γ/2π) ∫ Gy dt, taken after that line's excitation. Gy is off during the ADC and is not rewound.
- Samples: MRzero-Core `isochromat_sim` ADC points. The phantom nyquist is 10^9 m⁻¹, so each spin stays on its lattice coordinate.
- The k-space figure is those samples. Unacquired lines are hatched. The three panels share one square-root scale, so the early lines stay visible and can be compared. That display scale is not applied to the FFT. Position figures draw each of the 32 by 32 samples as its own pixel.
- The position figures are the magnitude of a NumPy 2D FFT of the full set of lines. No apodization and no zero-filling. The image has the same shape as the acquisition, 32 × 32. Alternating brightness inside a shape is in those samples: the 2.5 mm lattice is half the 5.0 mm pixel, so the object has energy at the Nyquist frequency of the reconstruction. The display does not smooth it.
- Two extra water isochromats, at x = 0, are simulated only to read phase versus ky. They are not part of the shape phantom.
- The sum of the lattice isochromats along the played trajectory is a check only. It is not drawn.
- ADC means the sampled signal points, not an apparent diffusion coefficient.

## Phantom

B0 = 3.0 T, γ/(2π) = 42.576 MHz/T, f₀ = 127.728 MHz. Water at 4.70 ppm is 0 Hz. Every isochromat is water, so each MRzero `B0` is 0 Hz.

Positions, sizes, and PD are prescribed teaching values. T2 = 150 ms. T1 = 1.0 s is a placeholder. Each isochromat carries its region's PD. The lattice spacing is 2.5 mm, centered on the region, and a point is kept when it lies inside the shape. The sample center of mass is the prescribed center.

| Region | Shape | Center (cm) | Size | PD | Isochromats |
|--------|--------|-------------|------|----|-------------|
| disk | disk | (−5.0, −2.0) | radius 1.25 cm | 1.00 | 81 |
| ellipse | ellipse | (+4.0, +1.5) | semi-axes 1.20 cm (x), 1.75 cm (y) | 0.55 | 103 |
| bar | rectangle | (+0.5, +6.0) | 4.0 cm (x) by 1.5 cm (y) | 0.80 | 119 |
| alias disk | disk | (+6.5, +10.0) | radius 1.0 cm | 0.70 | 49 |

The disk and the ellipse are inside both a 16 cm and an 8 cm field of view. The bar is inside 16 cm and outside 8 cm. The alias disk is outside 16 cm. x and y differ, so a shift along y cannot be mistaken for a shift along x. The long axis of the ellipse is y. The long axis of the bar is x.

## Gradient, phase, and pixel size

Readout, same rule as the [frequency-encoding demo](frequency-encoding.md):

\[
\mathrm{FOV}_x = \mathrm{BW} / ((\gamma/2\pi)\,|G_x|), \qquad \mathrm{BW} = 1/\mathrm{dwell}.
\]

The plateau is \(G_x = -|G_x|\). MRzero's gradient rotation is \(\exp(-i 2\pi (k_x x + k_y y))\), with \(k = \int (\gamma/2\pi)\, G\, dt\). A negative plateau puts a positive x on positive `fftfreq`. `fftfreq` is not reversed. Position is \(x = f_{\mathrm{fft}} / ((\gamma/2\pi)\,|G_x|)\).

Phase encode:

\[
k_y = (\gamma/2\pi) \int G_y \, dt = (N_y/2 - 1/2 - n) / \mathrm{FOV}_y,
\]

\[
\Delta k_y = -1/\mathrm{FOV}_y, \qquad \mathrm{FOV}_y = 1/|\Delta k_y|, \qquad \Delta y = \mathrm{FOV}_y / N_y.
\]

The first line is the most positive ky, and the first Gy is positive. For even \(N_y\) the samples straddle ky = 0. The phase of a spin is \(-2\pi (k_x x + k_y y)\). At \(x = 0\) that is \(-2\pi k_y y\), so the slope versus ky is the position y.

Main acquisition: dwell 20 µs, \(N_x = N_y = 32\), FOV 16 cm by 16 cm. |Gx| = 7.3398 mT/m. Readout pixel bandwidth = BW / \(N_x\) = 1562.5 Hz/pixel. Δx = FOV_x / Nx = 5.0 mm. Δy = FOV_y / Ny = 5.0 mm.

|ky| of the first and last lines is 96.875 1/m. Δky = −6.25 1/m. The first blip is a 280 µs triangle, Gy = +16.2524 mT/m, area +96.875 1/m. The last blip is −16.2524 mT/m. The played ky matches that area to about 7×10⁻⁵ 1/m.

Halving FOV_y to 8 cm doubles the area step. Δky = −12.5 1/m and the end lines sit at ±193.75 1/m. Δy becomes 2.5 mm. Δx stays 5.0 mm. The blip duration becomes 380 µs and the peak |Gy| is 23.9510 mT/m. The area doubles. The amplitude does not: the triangle is longer as well as taller.

## One line, and aliasing

One line does not resolve y. The magnitude of a 2D FFT that keeps only the first line is flat along y (maximum / minimum = 1 along the disk's x column). The full plane is not flat along that column: the maximum sits at the disk's y = −2.0 cm.

A y coordinate outside the phase-encode FOV folds by one FOV_y. x is unchanged. The whole shape moves, because every isochromat in it shifts by the same FOV_y.

At 16 cm the bar stays at y = +6.0 cm, x = +0.5 cm. At 8 cm, \(+6.0 - 8 = -2.0\) cm, and x stays +0.5 cm. The alias disk, \(+10.0 - 16 = -6.0\) cm, appears at x = +6.5 cm.

The position check is the magnitude-weighted center of mass inside a window around the shape (the shape, expanded by 4 mm). On this phantom that center of mass lands within 0.5 mm of the prescribed center, or of the folded center.

## Figures (seed 42)

```bash
python scripts/run_phase_encoding_demo.py --seed 42
```

Outputs under `docs/demo_outputs/phase_encoding/`:

- **F1** `phase_encoding_sequence.png` — RF, the family of Gy steps, Gx, ADC, and kx(t), ky(t). ky = (γ/2π) ∫ Gy dt is constant during the ADC. kx = 0 at mid-ADC. The 15 s wait is not drawn.
- **F2** `phase_encoding_kspace_lines.png` — the same acquisition after 1 line, 8 lines, and 32 lines. Lines are added from +ky toward −ky.
- **F3** `phase_encoding_fov_wrap.png` — FOV_y = 16 cm (Δky = −6.25 1/m, Δy = 5.0 mm) and FOV_y = 8 cm (Δky = −12.5 1/m, Δy = 2.5 mm). The bar stays, then wraps. The disk and the ellipse stay. FOV_x stays 16 cm.
- **F4** `phase_encoding_alias.png` — the disk at y = +10.0 cm appears at y = −6.0 cm. x stays +6.5 cm.
- **F5** `phase_encoding_phase.png` — phase of one isochromat at y = +4.0 cm and one at y = −2.5 cm, both at x = 0, against −2π ky y. The other panel is played ky against the blip area, for both fields of view.

`phase_encoding.json` stores Δky, Δy, |Gx|, the blip areas, the phase slopes, and the prescribed and reconstructed centers.

## Builders

`phase_encode_cartesian` in `fid_to_image/sequences.py` builds the sequence. `run_phase_encode` writes it, imports it with `exact_trajectories=True`, backend `pulseq_rs`, `samples_onres=1`, and simulates with `isochromat_sim` (`spin_count=1`, `perfect_spoiling=False`).

## Limits

`samples_onres=1` imports the hard pulse as one instantaneous rotation at the pulse center. `spin_count=1`, T2′ = 1e6 s, and the phantom nyquist of 10^9 m⁻¹ keep each spin on its lattice coordinate. There is no slice profile, no 180°, and no chemical shift. The 2D FFT is only the magnitude used to read where a shape lands. It has no apodization and no zero-filling. The phase figure is two single isochromats, not the phase of the shape image: the shape signal is a sum, so its phase is not ky · y of one point. Image brightness follows PD and the number of isochromats in the region. The figure does not claim that the brightest pixel equals PD.
