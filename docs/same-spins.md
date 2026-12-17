# Same spins

One list of water isochromats, acquired four ways.

同一组自旋：从频谱、投影到图像

## What is the same

The spins are the disk, the ellipse, and the bar. Centers, sizes, PD, and T2 are the phase-encoding phantom. Each shape sits at the z used by the 3D encoding demo. The in-plane lattice is 2.5 mm. Every isochromat is water at 4.70 ppm = 0 Hz.

B0 = 3.0 T, γ/(2π) = 42.576 MHz/T, f₀ = 127.728 MHz. T2 = 150 ms. T1 = 1.0 s is a placeholder. The flip is 90°. Seed 42. 303 isochromats. The PD sum is 232.85.

| Region | (x, y) cm | z | PD | Isochromats |
|--------|-----------|---|----|-------------|
| disk | (−5.0, −2.0) | −4.0 cm | 1.00 | 81 |
| ellipse | (+4.0, +1.5) | 0 | 0.55 | 103 |
| bar | (+0.5, +6.0) | +4.0 cm | 0.80 | 119 |

That list is passed to all four simulations. The spectrum does not move the spins to the origin.

## What changes

| View | Gradients | ADC |
|------|-----------|-----|
| 频谱 | none | N = 512, dwell 0.5 ms, SW ±1000 Hz |
| 一维投影 | Gx only | N = 32, dwell 20 µs, FOV 16 cm |
| 二维图像 | Gx and ky | the same readout, Ny = 32 |
| 三维分区 | Gx, ky, and kz | the same readout, Nz = 8 |

The spectrum window is the FID set-A ADC, built with `pulse_acquire` so the sequence `Opts.B0` is 3.0 T. It is not the imaging dwell. A 0.64 ms window does not show the line.

The projection, the 2D image, and the 3D partitions share one readout. |Gx| = 7.3398 mT/m. The pixel is 5.0 mm. The readout pixel bandwidth is 1562.5 Hz. Gx on the plateau is −|Gx|. N = 32 has no ky = 0 sample, so the projection is its own excitation, with no Gy and no Gz.

The prephaser centers kx. It is not an echo time. The 15 s wait between the 2D and 3D lines is a recovery. It is not an echo time. ADC means the sampled signal points, not an apparent diffusion coefficient.

Δz = FOV_z / Nz = 2.0 cm labels the partitions. It is not a slice thickness.

## Committed numbers, seed 42

The spectrum peaks at 0 Hz. The frequency step is 3.90625 Hz. With no apodization and no zero-filling, the bins above 1% of the peak run from −105.5 Hz to +105.5 Hz, 55 bins. The next bin is 0.262 of the peak. The bin at −433.6 Hz, nearest −434.3 Hz, is 2.65×10⁻³ of the peak. There is no second line.

The first ADC sample is 232.277, real, 0.370 ms after the RF center. Its imaginary part is −4.46×10⁻⁵. The relative error against one on-resonance singlet of PD 232.85 is 3.52×10⁻⁵.

| Check | Result |
|--------|--------|
| Projection, max relative model error | 7.27×10⁻⁷ |
| 2D image, max relative model error | 1.30×10⁻⁶ |
| 3D partitions, max relative model error | 1.66×10⁻⁶ |
| Disk, projection x / 2D x | −5.0005 cm / −5.0000 cm |
| Ellipse, projection x / 2D x | +4.0079 cm / +3.9992 cm |
| Bar, projection x / 2D x | +0.4920 cm / +0.5000 cm |
| Largest \|projection x − 2D x\| | 87.5 µm, ellipse |
| Largest 2D center-of-mass offset | 12 µm, ellipse in y |
| Disk, partition z = −4.0 cm, energy on that partition | 0.999956 |
| Ellipse, partition z = 0, energy on that partition | 0.997890 |
| Bar, partition z = +4.0 cm, energy on that partition | 0.999897 |

The projection center of mass is the magnitude inside each shape's x extent. The bar and the ellipse are 3 mm apart, less than the 5 mm pixel, so their projections meet. The brightest sample is not the center: the disk's is at −4.5 cm, the ellipse's at +3.5 cm, and the bar's at +2.0 cm. The 2D image is what separates them in y. The partition energies are this run of the same volume.

## What this article does not do

This is not a tour of the earlier articles and it does not refit them. Spectral aliasing, acquisition delay, flip angle, spatial wrap, pixel bandwidth, chemical-shift displacement, the point-spread function, zero-filling, slice selection, the slice gap, aliasing along z, and echo-time contrast stay where they were measured.

## Figures

- F1 `same_spins_four_views.png` — 频谱, 一维投影, 二维图像, and the three occupied 三维分区. One scale for the images. Partitions are divided by Nz.
- F2 `same_spins_object.png` — the 303 isochromats and the parameters that stay fixed.
- F3 `same_spins_spectrum.png` — the decay, the line at 0 Hz, and the bins above 1% of the peak.
- F4 `same_spins_projection.png` — the three x extents. Dashed lines are the prescribed centers.
- F5 `same_spins_images.png` — the 2D plane and all eight partitions. Empty panels have no water.

Chinese labels are drawn with WenQuanYi Micro Hei when that face is installed. The English view names stay either way.

```bash
python scripts/run_same_spins_demo.py --seed 42
```

Writes the figures and `same_spins.json` to `docs/demo_outputs/same_spins/`.
