# Three-dimensional encoding

The second phase-encode direction. The [phase-encoding](phase-encoding.md) loop fills one kx–ky plane. [Two-dimensional reconstruction](reconstruction-2d.md) turns that plane into an image. This article adds a kz blip, stacks those planes into a volume, and reconstructs the volume with a 3D FFT.

三维编码：两个相位编码方向上的体积

## What is plotted

- One excitation is a 90° hard pulse, then Gy and Gz together, then the readout prephaser and the readout plateau. The ADC sits on the plateau. The inner loop steps ky. The outer loop steps kz. One excitation writes one kx line at one (ky, kz).
- The ky-only acquisition is `phase_encode_cartesian`, the sequence from the 2D chain, with the same three shapes at their z. Its image is `fftshift(fft2)`. z is not resolved.
- The volume is `fftshift(fftn)` of the ADC array in acquisition order (kz, ky, kx). No apodization and no zero-filling. Displayed partition magnitude is divided by Nz, so a shape matches the brightness of the kz = 0 image. The 3D FFT itself is not divided.
- k-space panels use a square-root display scale so the outer planes stay visible. That scale is not applied to the FFT.
- Two water isochromats at x = y = 0, one at z = −4 cm and one at z = +4 cm, are used only to read phase versus kz. They are not part of the shape phantom.
- The sum of the isochromats along the played trajectory is a check and is not drawn.
- ADC means the sampled signal points, not an apparent diffusion coefficient.

## What this article does not show

Δz = FOV_z / Nz is the Fourier pixel of this acquisition. The shapes have no thickness. No slice-select gradient is played, so Δz is not a slice thickness. The partitions are adjacent samples of one 3D Fourier transform. There is no slice gap: an empty image is a z where the phantom has no water. Every shape lies inside FOV_z. Aliasing along z is not measured, and this is not a stack of slice-selective 2D slices. Resolution and aliasing along the third direction, and the comparison with multislice 2D, belong to the following article 「第三方向上的分辨和混叠：多层二维与三维容积」.

## Phantom

Same disk, ellipse, and bar as the phase-encoding demo, on the same 2.5 mm lattice. Each shape keeps its x, y, PD, and T2, and every isochromat of that shape is given one z. The shape is a plane. It has no thickness along z.

B0 = 3.0 T, γ/(2π) = 42.576 MHz/T, f₀ = 127.728 MHz. Water at 4.70 ppm is 0 Hz, so each MRzero `B0` is 0 Hz. T2 = 150 ms. T1 = 1.0 s is a placeholder. Centers, sizes, PD, and the three z values are prescribed teaching values.

| Region | Shape | (x, y) cm | z | Size | PD | Isochromats |
|--------|--------|-----------|---|------|----|-------------|
| disk | disk | (−5.0, −2.0) | −4.0 cm | radius 1.25 cm | 1.00 | 81 |
| ellipse | ellipse | (+4.0, +1.5) | 0 | semi-axes 1.20 cm (x), 1.75 cm (y) | 0.55 | 103 |
| bar | rectangle | (+0.5, +6.0) | +4.0 cm | 4.0 cm (x) by 1.5 cm (y) | 0.80 | 119 |

303 isochromats. The three z values are Fourier bins of Nz = 8 and FOV_z = 16 cm. The partition centers after `fftshift` are −8, −6, −4, −2, 0, +2, +4, and +6 cm. The shapes do not overlap in x–y, so a window around one shape does not contain another.

## The second phase-encode direction

\[
k = \int \frac{\gamma}{2\pi} G\,dt, \qquad
k_y = \frac{N_y/2 - 1/2 - n}{\mathrm{FOV}_y}, \qquad
k_z = \frac{N_z/2 - 1/2 - p}{\mathrm{FOV}_z}.
\]

The first ordinate is the most positive. Δky = Δkz = −1/FOV = −6.25 1/m. The outer |ky| is 96.875 1/m. With Nz = 8 the outer |kz| is 21.875 1/m.

The readout is the phase-encoding readout. FOV_x = BW / ((γ/2π)|Gx|), BW = 1/dwell. Dwell is 20 µs, FOV_x = FOV_y = FOV_z = 16 cm, N = 32 along x and y, so |Gx| = 7.3398 mT/m and the pixel bandwidth is 1562.5 Hz. Gx on the plateau is −|Gx|. The prephaser has the opposite sign and half the plateau area, so kx = 0 at mid-ADC. That interval centers kx. It is not an echo time. The 15 s wait after the readout is a recovery. It is not an echo time.

Gy and Gz are finished before the prephaser and are constant during the ADC. They share one block. The shared duration is the longer of the two natural blips, 280 µs, so the readout stays where it is in the 2D sequence. The first block durations match: RF 300 µs, blips 280 µs, prephaser 410 µs, readout 760 µs, recovery 15 s. Gy at the first ky is a triangle, 16.2524 mT/m, rise and fall 140 µs, no flat top. The natural Gz blip would be 140 µs. Stretched to 280 µs it is a trapezoid, 2.4466 mT/m, rise 70 µs, flat 140 µs, fall 70 µs, area 21.875 1/m. There is no slice-select gradient and no 180°. Moments start again at each excitation, so the blips are not rewound. 8 × 32 = 256 excitations.

\[
\mathrm{FOV}_z = 1/|\Delta k_z|, \qquad \Delta z = \mathrm{FOV}_z / N_z = 2.0\ \mathrm{cm}.
\]

Δx = Δy = 5.0 mm. Δz = 2.0 cm is the Fourier pixel along z.

MRzero applies exp(−i 2π (kx x + ky y + kz z)). A kz blip multiplies every isochromat of one shape by the same factor exp(−i 2π kz z), because that shape has one z. The 2D FFT of a single kz plane therefore still shows the disk, the ellipse, and the bar. The third FFT is what separates them.

## Numerical check

Seed 42. `isochromat_sim`, one isochromat per spin, `exact_trajectories=True`, backend `pulseq_rs`, on-resonance and off-resonance samples 1, `T2′ = 1e6 s`, Nyquist 1e9 m⁻¹, no diffusion, `B1 = 1`, `perfect_spoiling=False`. The discrete sum along the played k is the model. Played ky and kz are the gradient moments MRzero records. They are float32, so they differ from the prescribed ordinates by at most 7.2×10⁻⁵ 1/m in ky and 7.0×10⁻⁵ 1/m in kz. The model uses the played k.

| Check | Result |
|--------|--------|
| Volume, max relative model error | 1.66×10⁻⁶ |
| kz = 0 plane, max relative model error | 1.30×10⁻⁶ |
| Peak \|3D FFT\| / peak \|2D FFT of one plane\| | 8.000003 (Nz = 8) |
| Disk, partition z = −4.0 cm, energy on that partition | 0.999956 |
| Ellipse, partition z = 0, energy on that partition | 0.997890 |
| Bar, partition z = +4.0 cm, energy on that partition | 0.999897 |
| Largest other-window mean / own window, on that partition | 9.0×10⁻⁴ (bar) |
| Largest center-of-mass offset | 12 µm, ellipse in the kz = 0 image |
| Phase versus kz, max \|Δφ\| at the ADC sample nearest kx = 0 | 1.87×10⁻⁵ rad |
| Phase change across ky, at fixed kz | 7.7×10⁻⁷ rad |
| Slope of φ versus kz | −2π z, to 5×10⁻⁷ rad·m |

The sample used for the phase is kx = +3.125 1/m. With even N there is no sample at exactly 0. Both probes sit at x = y = 0, so that sample does not add a position phase. The slope for z = −4 cm is +0.251328 rad·m. −2πz is +0.251327 rad·m.

Inside a shape, the largest change in \|2D FFT\| from one kz plane to another, relative to that shape's own peak, is 2.5×10⁻⁵ (disk), 9.2×10⁻⁴ (ellipse), and 3.2×10⁻⁴ (bar). The two outer planes, kz = +21.875 and −21.875 1/m, differ by 8.0×10⁻⁵ of the global peak. The largest plane-to-plane difference anywhere is 6.2×10⁻³ of that peak, at x = +2.0 cm, y = +2.5 cm. That pixel is outside every shape. It is where unapodized sidelobes overlap, so the relative phase between shapes changes the magnitude. The kz = 0 acquisition and one plane of the volume differ by 3.3×10⁻³ of the peak for the same reason: two simulations, and the sidelobes of three shapes that the 2D FFT has not separated.

Brightness follows PD times the number of isochromats. The bar has more isochromats than the disk, so its energy can exceed the disk. The checkerboard inside a shape is the 2.5 mm lattice sampled on the 5 mm pixel, the same pattern as the phase-encoding image.

## Figures

- F1 `encoding_3d_sequence.png` — one excitation. RF, the Gy family, the Gz family, Gx, the ADC, and k(t) for the outer ky and kz steps. The right side is the chain this article continues: one kx line, ky filling one plane, kz stacking those planes.
- F2 `encoding_3d_kspace.png` — the kz = 0 plane, and the eight measured kx–ky planes of the volume from +kz to −kz. Square-root magnitude, one scale.
- F3 `encoding_3d_slices.png` — the 2D FFT of the kz = 0 acquisition, the peak of each partition against z, and the eight partitions. Δz = 2.0 cm is labeled as the Fourier pixel.
- F4 `encoding_3d_plane_is_not_a_slice.png` — the 2D FFT of the first and last kz planes and their difference, on one scale, then the three partitions that hold water.

## Builders

`phase_encode_volume` writes the volume. `phase_encode_cartesian` writes the kz = 0 comparison. `run_volume`, `run_plane`, and `run_probe` simulate them. `python scripts/run_3d_encoding_demo.py --seed 42` writes the figures and `encoding_3d.json` to `docs/demo_outputs/encoding_3d/`.
