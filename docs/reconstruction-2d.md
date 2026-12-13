# Two-dimensional reconstruction

The filled Cartesian k-space plane, the two-dimensional Fourier transform, and the separate roles of matrix size, field of view, and zero-filling.

二维重建：k 空间平面怎样变成图像

## What is plotted

- The acquisition is the [phase-encoding](phase-encoding.md) loop: a 90° hard pulse, a phase-encode blip, the readout prephaser, and the readout plateau with the ADC. This article starts from the filled plane. It does not rebuild that loop, and it does not repeat slice selection or a gradient-echo echo time.
- The default image is `fftshift(fft2)` of the 32×32 ADC matrix. No apodization and no zero-filling. The image has the same shape as the acquisition.
- The k-space panel uses a square-root display scale so the outer lines stay visible. That scale is not applied to the FFT.
- The middle panel is the FFT along the readout only. x is position. ky is still the line index of the acquisition.
- Two further acquisitions keep the 16 cm field of view, the 20 µs dwell, and |Gx|. The matrix is 16×16 and 64×64. Each one is a full acquisition, not a partially filled 32×32 plane.
- One water isochromat at the origin is simulated only for the point-spread function. It is not part of the shape phantom.
- Zero-filling appends zeros after the acquired samples and repeats the same FFT. The complex value at every original pixel is unchanged. New samples lie between those pixels. A centered placement of the same samples, with zeros at higher |k|, has the same magnitude. Neither placement adds a measured sample.
- The Dirichlet kernel of N unapodized samples is a check. It is not drawn. The sum of the lattice isochromats along the played trajectory is a check and is not drawn.
- ADC means the sampled signal points, not an apparent diffusion coefficient.

## Phantom

Same water phantom as the phase-encoding demo. B0 = 3.0 T, γ/(2π) = 42.576 MHz/T, f₀ = 127.728 MHz. Water at 4.70 ppm is 0 Hz. Every isochromat is water, so each MRzero `B0` is 0 Hz.

Positions, sizes, and PD are prescribed teaching values. T2 = 150 ms. T1 = 1.0 s is a placeholder. The lattice spacing is 2.5 mm.

| Region | Shape | Center (cm) | Size | PD | Isochromats |
|--------|--------|-------------|------|----|-------------|
| disk | disk | (−5.0, −2.0) | radius 1.25 cm | 1.00 | 81 |
| ellipse | ellipse | (+4.0, +1.5) | semi-axes 1.20 cm (x), 1.75 cm (y) | 0.55 | 103 |
| bar | rectangle | (+0.5, +6.0) | 4.0 cm (x) by 1.5 cm (y) | 0.80 | 119 |

The point used for the kernel is one isochromat at (0, 0), PD 1.

## Matrix, field of view, and pixel size

\[
\mathrm{FOV} = 1/|\Delta k|, \qquad \Delta = \mathrm{FOV}/N.
\]

FOV_x stays 16 cm because the dwell and |Gx| stay fixed: FOV_x = BW / ((γ/2π)|Gx|), BW = 1/dwell. |Gx| = 7.3398 mT/m. FOV_y stays 16 cm because |Δky| stays 6.25 1/m. The readout pixel bandwidth is BW/N, so it scales as 1/N together with the pixel.

The samples of an even N straddle k = 0. The outer sample is at (N/2 − 1/2)/FOV.

| Matrix | \|k\| of the outer sample | Pixel | Pixel bandwidth | PSF null | PSF FWHM |
|--------|---------------------------|-------|-----------------|----------|----------|
| 16×16 | 46.875 1/m | 10.0 mm | 3125 Hz | 10.0 mm | 12.084 mm |
| 32×32 | 96.875 1/m | 5.0 mm | 1562.5 Hz | 5.0 mm | 6.036 mm |
| 64×64 | 196.875 1/m | 2.5 mm | 781.25 Hz | 2.5 mm | 3.017 mm |

With no apodization the point-spread function is the Dirichlet kernel of the N acquired samples,

\[
D(x) = \frac{\sin(\pi N x / \mathrm{FOV})}{N \sin(\pi x / \mathrm{FOV})}.
\]

Its first null is at Δ = FOV/N. The measured null of the simulated point sits on that location along x and along y. The measured profile along y agrees with D to about 10⁻⁷. The full width at half maximum is 12.084 mm, 6.036 mm, and 3.017 mm. Along x the width agrees with the y width to 0.001 mm. The ratio of the 64-sample width to the 32-sample width is 0.500.

The y-null of the simulated point is about 10⁻⁸ of the peak: every phase-encode line has the same echo amplitude. The x-null is higher, 3.4×10⁻⁴, 6.8×10⁻⁴, and 1.4×10⁻³ of the peak at N = 16, 32, and 64, because T2 = 150 ms decays across the readout (0.32 ms, 0.64 ms, and 1.28 ms). The null does not leave the acquired-pixel spacing.

The played ky of the first line differs from (N/2 − 1/2)/FOV by 4×10⁻⁵ 1/m at 32 lines and by 8×10⁻⁴ 1/m at 64 lines. That is the float32 moment stored by MRzero, the same limit as the phase-encoding demo.

Alternating brightness inside the 32×32 shapes is the 2.5 mm lattice against the 5.0 mm pixel, the same samples as the phase-encoding image. At 2.5 mm pixels the lattice sits on the grid and each shape is smooth. At 10 mm pixels the shapes are a few pixels across. The magnitude-weighted center of each shape stays within 0.5 mm of the prescribed center at all three matrices.

## Zero-filling

Zero-filling the 32×32 point onto a 64×64 grid makes the displayed pixel 2.5 mm, the same number as the pixel of the 64×64 acquisition. The acquired samples are unchanged. |k| of the outer sample stays 96.875 1/m.

The first null stays at 5.0 mm. The half-maximum width stays 6.036 mm. At y = 2.5 mm the 32-sample kernel is still 0.637 of its peak, and the 64-sample kernel is at its null. The complex image on the original 32×32 centers matches the native reconstruction to roundoff: about 10⁻¹⁹ of the peak for the point and about 10⁻¹⁶ for the phantom.

The displayed pixel size is FOV/N_display. The null is FOV/N_acquired. Zero-filling does not increase spatial resolution.

## Figures (seed 42)

```bash
python scripts/run_2d_reconstruction_demo.py --seed 42
```

Outputs under `docs/demo_outputs/reconstruction_2d/`:

- **F1** `reconstruction_2d_transform.png` — the 32×32 plane, the FFT along the readout, and the 2D FFT. Δx = Δy = 5.0 mm. No apodization and no zero-fill.
- **F2** `reconstruction_2d_matrix.png` — 16×16, 32×32, and 64×64 at one 16 cm field of view. |k| of the outer sample is 46.875, 96.875, and 196.875 1/m. The pixel is 10.0, 5.0, and 2.5 mm. The bracket in each image is one pixel.
- **F3** `reconstruction_2d_zerofill.png` — the point at the origin. Acquired 32×32 (pixel and null 5.0 mm), the same samples zero-filled to 64×64 (display pixel 2.5 mm, null still 5.0 mm), and an acquired 64×64 (pixel and null 2.5 mm). The curves are those kernels. FWHM 6.036 mm and 3.017 mm. Open markers are the acquired samples.

`reconstruction_2d.json` stores the matrix, the field of view, the pixel, the null, the half-maximum width, and the zero-fill comparison.

## Builders

`run_phase_encode` in `fid_to_image/phase_encoding.py` runs `phase_encode_cartesian` and the same MRzero import as the phase-encoding demo (`exact_trajectories=True`, backend `pulseq_rs`, `samples_onres=1`, `isochromat_sim` with `spin_count=1`). `reconstruct` is `fftshift(fft2)` of the ADC matrix. Zero-filling uses that function on the longer matrix.

## Limits

`samples_onres=1` imports the hard pulse as one instantaneous rotation at the pulse center. `spin_count=1`, T2′ = 1e6 s, and the phantom nyquist of 10^9 m⁻¹ keep each spin on its lattice coordinate. There is no slice profile, no 180°, and no chemical shift. No window is applied. The point-spread figure is one isochromat, not the shape image. Image brightness follows PD and the number of isochromats in the region. The figure does not claim that the brightest pixel equals PD. The 15 s wait and the prephaser belong to the phase-encoding acquisition; they are not re-derived here.
