# Cartesian k-space artifacts on one digital slice

Truncation, a one-axis cut, fields of view smaller than the head, a partial-Fourier block, a Hamming window, regular and irregular phase-encode masks, periodic motion, one corrupted sample, and a narrowband zipper. Each is drawn as the k-space next to the tissue image.

Candidate title: k 空间伪影：截断、部分傅里叶、加窗、卷褶、鬼影、尖峰和拉链

## What is plotted

The object is one axial slice of an educational digital phantom. A pypulseq phase-encode loop sets the Cartesian grid: a 90° hard pulse, a ky blip, the readout prephaser, and the readout plateau with the ADC. The brain samples on that grid are the discrete Fourier transform of the proton-density map,

\[
S(k_x, k_y) = \frac{1}{N}\sum_r \mathrm{PD}(r)\, e^{-i 2\pi (k_x x + k_y y)}.
\]

They are not a simulated ADC. One on-resonance water isochromat is simulated with MRzero-Core only to check the sequence against that phase. That trace is not the brain image.

The default picture is `fftshift(fft2)` of the complex samples. No apodization. No zero-filling. No phase correction. A truncated panel is the FFT of the kept block alone, so the matrix shrinks and the pixel grows. Skipped phase-encode lines in the replica figure and in the irregular mask are zeros at those ky locations. Those zeros are absent samples. They are not the zero-fill that interpolates a fully sampled plane onto a finer grid. The Hamming figure is the exception that apodizes: the window is applied to the 109×91 block, and the FFT is of that block. The partial-Fourier figure states two further reconstructions. Zero-fill keeps the 217×181 matrix and sets the missing ky lines to zero. Homodyne weights that matrix and takes the real part after a low-resolution phase correction.

k-space panels use \(\log_{10}(|S|/\mathrm{peak})\), with a floor at \(10^{-4}\) of the peak. That scale is display only. It is not applied to the FFT. Unacquired lines are left blank. ADC in this repository means sampled signal points, not an apparent diffusion coefficient.

## Phantom

BrainWeb subject 04, axial slice 182, in-plane subsample 2. The file is `fid_to_image/data/brainweb_subj04_slice182_sub2.npz` (sha256 `90965d06762aaaf0b4c0afafc2920af2dc55759358db81842ed654f906f79d17`). It is the public slice at <https://github.com/zjgao-spin/auto-qMRI-Agent/blob/main/data/brainweb/brainweb_subj04_slice182_sub2.npz>. The folder note there describes regeneration with MRzeroCore. This repository vendors that compact npz only.

The slice export cites Collins et al., NeuroImage 1998. The anatomical model is Collins et al., IEEE Transactions on Medical Imaging 1998;17(3):463–468, doi:10.1109/42.712135. The BrainWeb interface is Cocosco et al., NeuroImage 1997;5(4):S425. It is an educational digital phantom, not scanner data.

The file stores `pd_wm`, `pd_gm`, and `pd_csf`, each 181×217. The object is their sum. Nominal channel peaks in the export are 0.70, 0.80, and 1.00. The sum peaks at 0.996. Skull, scalp, and fat are not in the file. 19872 voxels are above PD 0.05.

The export describes a 0.5 mm grid (`original_size` 362×434×362) and an in-plane subsample of 2, so the stored pixel is 1 mm. The npz does not carry a millimetre field. Slice index 182 is the index on that 0.5 mm grid. The file axes are (X, Y) = (left–right, posterior–anterior). The acquisition image is the transpose, 217×181: rows are phase encode (posterior–anterior, +y anterior) and columns are readout (left–right).

Above PD 0.05 the head runs from x = −7.1 cm to +7.1 cm and from y = −8.5 cm to +9.1 cm.

## Reference plane

B0 = 3.0 T, γ/(2π) = 42.576 MHz/T, f₀ = 127.728 MHz. Water at 4.70 ppm is 0 Hz. Seed 42.

The native matrix is odd, so the grid is the integer DFT grid and includes k = 0. Samples are stored with index (0, 0) at k = 0, and `fftshift(fft2)` returns the proton-density map. The maximum absolute round-trip error is 1.45×10⁻¹⁵. The imaginary part is the same size. S(0, 0) equals the mean of the map, 0.395184, to 6×10⁻¹⁷. An explicit sum at the outer ky sample and at the outer kx sample matches the stored sample to 4×10⁻¹⁶.

| | Phase encode | Readout |
|--|--------------|---------|
| Samples | 217 | 181 |
| Field of view | 21.7 cm | 18.1 cm |
| Pixel | 1.00 mm | 1.00 mm |
| Δk | −4.608 1/m | −5.525 1/m |
| Outer \|k\| | 497.696 1/m | 497.238 1/m |

Dwell 20 µs. |Gx| = 6.4882 mT/m. Readout pixel bandwidth is 276.243 Hz/pixel. The plateau is Gx = −|Gx|. ky runs from +(N/2)/FOV_y down to the opposite sign. For this odd N the middle readout sample sits at kx = 0 (the measured center is 10⁻¹³ 1/m).

## Truncation of the outer k-space

The kept samples are the central odd block. Δk is unchanged, so the field of view is unchanged and the pixel is FOV/N. k = 0 stays in the block. The dashed frame in the figure is the full plane.

The profile is the row at y = +2.6 cm, across the left tissue boundary. The phantom step is at x = −6.54 cm, from background 0 to a plateau near 0.995. Open circles are the reconstructed samples. The real part is shown, so an undershoot stays negative.

| Matrix | Pixel (x × y) | Outer \|ky\|, \|kx\| | Undershoot | Edge sample | 10–90% width | Ripple in the first 12 mm inside |
|--------|---------------|----------------------|------------|-------------|--------------|-----------------------------------|
| 109×91 | 1.99 × 1.99 mm | 248.8, 248.6 1/m | −0.085 at x = −6.76 cm (8.59% of the step) | 1.064 (+6.91% above the plateau) | 2.612 mm | 0.222 |
| 55×45 | 4.02 × 3.95 mm | 124.4, 121.5 1/m | −0.071 at x = −6.84 cm (7.18% of the step) | 0.963 (below the plateau) | 6.260 mm | 0.458 |

The 55×45 edge sample does not sit on the Gibbs peak. The ringing on that coarser grid is the undershoot and the ripple inside the tissue, and the boundary is wider.

## One encoding direction

One axis keeps every sample of the full plane. The other keeps only its central samples. The FFT is of that rectangle alone.

Cutting ky to 55 lines leaves outer |ky| at 124.424 1/m and outer |kx| at the full-plane 497.238 1/m. The pixel along y becomes 3.95 mm. Along the posterior edge at x = +0.2 cm, the 10–90% width is 3.584 mm, against 1.768 mm on the full plane. The undershoot on that profile is only −0.012. The visible change is blur along y.

Cutting kx to 45 samples leaves outer |kx| at 121.547 1/m and outer |ky| at 497.696 1/m. The pixel along x becomes 4.02 mm. On the same y = +2.6 cm boundary, the 10–90% width is 5.325 mm, against 1.107 mm on the full plane. The undershoot is −0.054 and the edge sample is 1.035.

## Field of view smaller than the head

FOV_x becomes 12.1 cm (121 samples). The pixel stays 1.00 mm, so |Δkx| grows from 5.525 1/m to 8.264 1/m and |Gx| from 6.4882 mT/m to 9.7055 mT/m. Outer |kx| stays near the 1 mm Nyquist frequency, 495.868 1/m against 497.238 1/m on the full plane. FOV_y and Δky are unchanged.

The samples are the DFT of the head after it has been folded into that field of view. That is the Fourier transform of the original map on the coarser kx grid. The head extends to x = ±7.1 cm, and half of 12.1 cm is 6.05 cm, so both sides wrap.

The leftmost voxel with PD above 0.5 is at x = −7.10 cm, y = −2.00 cm, PD 0.835. It lands at x = +5.00 cm, y = −2.00 cm. The shift is +12.10 cm, one FOV_x. The value at the landing site is 1.537, the wrapped voxel added to tissue that was already there. The inset on the k-space panel is one patch of that coarser grid, with one cell per sample.

## Every other phase-encode line

Centered ky lines with even index are kept, including ky = 0: 109 of 217 lines. The gap between kept lines is 9.217 1/m. Outer |ky| is still 497.696 1/m. Unacquired lines are zeros in the 217×181 matrix passed to `fftshift(fft2)`.

The circular correlation of the real image along y peaks again at a lag of 108 samples, 10.80 cm. Half of FOV_y is 10.85 cm. The ratio of the replica peak to the primary peak is 0.993. N is odd, so the second copy is one sample short of exactly half the field of view. The image shows two copies of the slice, shifted along y.

## Partial Fourier along phase encode

136 of 217 ky lines are kept, fraction 0.627, the integer nearest to 5/8. The block is contiguous and includes ky = 0 and every negative ky line. The missing side is positive ky: the 81 lines from ky = +129.032 1/m through ky = +497.696 1/m. The most positive kept line is ky = +124.424 1/m.

Zero-fill leaves those 81 lines as zeros in the 217×181 matrix and takes `fftshift(fft2)`. No apodization and no phase correction. On the posterior edge at x = +0.2 cm, the same edge used for the ky cut, the real-part 10–90% width is 2.722 mm, against 1.768 mm on the full plane. The imaginary part of that reconstruction peaks at +0.120 at y = −7.70 cm, beside the edge. That is the dispersive part of the asymmetric point-spread function.

The proton-density map is real, so Hermitian symmetry holds. Replacing each missing sample by the conjugate of the sample at the opposite (ky, kx), then `fftshift(fft2)`, returns the map. The maximum absolute error is 1.57×10⁻¹⁵.

Homodyne uses the same acquired lines. Lines with no acquired partner are weighted by 2 (81 lines), the symmetric band |ky| ≤ 124.424 1/m is weighted by 1 (55 lines), and the missing lines stay at weight 0 (81 lines). The low-resolution phase is the angle of the symmetric band. The image is the real part after multiplying by exp(−i phase). The maximum absolute error against the map is 1.58×10⁻¹². On this slice the phase is flat, so the weight-and-real-part step is what restores the edge. The zero-filled image is the one that blurs.

## Hamming window on the truncated plane

The window is applied to the same 109×91 block as the mild truncation. It is the separable Hamming window 0.54 − 0.46 cos(2π i / (N − 1)). The center sample, k = 0, has weight 1. Each endpoint has weight 0.08. The FFT is of that windowed block alone. The field of view is unchanged. There is no zero-fill. This is the apodized reconstruction.

On the same y = +2.6 cm boundary, the ripple in the first 12 mm inside the edge falls from 0.222 to 0.114. The 10–90% width rises from 2.612 mm to 4.954 mm. The undershoot falls from −0.085 to −0.002. The ringing is smaller and the tissue edge is wider.

## Phase-encode field of view smaller than the head

FOV_y becomes 15.1 cm (151 samples). The pixel stays 1.00 mm, so |Δky| grows from 4.608 1/m to 6.623 1/m. Outer |ky| stays near the 1 mm Nyquist frequency, 496.689 1/m against 497.696 1/m on the full plane. FOV_x, Δkx, and |Gx| are unchanged.

The samples are the DFT of the head after it has been folded into that field of view. The head runs from y = −8.5 cm to y = +9.1 cm, and half of 15.1 cm is 7.55 cm, so both ends wrap along y.

The most anterior voxel with PD above 0.5 is at y = +9.10 cm, x = −1.60 cm, PD 0.996. It lands at y = −6.00 cm, x = −1.60 cm. The shift is −15.10 cm, one FOV_y. The value at the landing site is 1.776, the wrapped voxel added to tissue that was already there.

## Irregular phase-encode mask

The mask is variable density, seed 42. The central 31 ky lines, including ky = 0, are kept. Each remaining line is kept with probability 0.55 (1 − |ky|/ky_max)^1.2 + 0.12. The draw keeps 93 of 217 lines. The gaps between kept lines take more than one value, so the mask is not the every-other-line pattern. Unacquired lines are zeros in the 217×181 matrix passed to `fftshift(fft2)`. No apodization.

The real-part difference from the fully sampled map has RMS 0.052 inside voxels with PD above 0.2, and RMS 0.043 where PD is below 0.05. The tissue image carries that residual as grain and edge aliasing, spread along y, rather than one shifted copy of the slice.

## Motion ghosts

Between phase-encode steps the object is translated along the readout. Step n, counted in acquisition order from the most positive ky, shifts by dx = 6.0 mm · cos(2π n / 7). The period is 7 line spacings. Because 217 is divisible by 7, a ghost of that period lands on a pixel. The sampled shifts run from −5.41 mm to +6.00 mm. The shift theorem multiplies ky line n by exp(−i 2π kx dx). The magnitude of every sample is unchanged. The picture is `fftshift(fft2)` of the phased samples. No apodization. No zero-fill.

The ghost spacing is the positive y lag that maximizes the circular cross-correlation of the still image with (motion − still). At each y lag the best readout lag is kept. That lag is 31 samples, 3.10 cm. FOV_y / 7 is 3.10 cm. The ghosts are stacked along the phase-encode direction.

## One corrupted sample

The stored sample at index (ky, kx) = (7, 5) is increased by 0.16. That sample is ky = −32.258 1/m, kx = −27.624 1/m, seven cycles across FOV_y and five cycles across FOV_x. Its original real part is 0.00348. The picture is `fftshift(fft2)` of the corrupted plane. No apodization. No zero-fill.

The difference from the fully sampled image is one Fourier component. On the central row, the median spacing of the positive peaks is 36.200 mm, which is 1/|kx|. On the central column it is 31.000 mm, which is 1/|ky|. Those two periods are the diagonal stripe spacing.

## Zipper

A narrowband term is added to every Fourier sample,

\[
A\, e^{-i 2\pi k_x x_0}\, e^{i \phi(k_y)},
\]

with A = 2.0×10⁻⁴ and x₀ = +4.00 cm. φ is drawn independently for each ky line from `Generator(42)`, uniform on [0, 2π). The readout gradient is the reference plateau, Gx = −|Gx|, so this x₀ is the frequency offset Δf = (γ/2π) Gx x₀ = −11049.7 Hz, forty pixels times the 276.243 Hz/pixel bandwidth. The picture is `fftshift(fft2)` of the sum. No apodization. No zero-fill.

The line lies along y at x = +4.00 cm, column 130. The RMS of the difference from the fully sampled map, taken along that column, is 0.375. The neighboring columns are at roundoff, 4×10⁻¹⁶.

## Sequence check

The reference plane, the 12.1 cm field of view, and the 109×91 truncation are pypulseq sequences. `calculate_kspace` matches `played_ordinates` to 3.86×10⁻⁷ 1/m on the reference ky lines. The 15 s wait after each readout returns the next excitation to equilibrium. That wait is not an echo time.

One water isochromat at (x, y) = (+2.0 cm, −1.5 cm), PD 1, T2 = 150 ms, is simulated with MRzero-Core (`exact_trajectories=True`, backend `pulseq_rs`, `samples_onres=1`, `isochromat_sim` with `spin_count=1`). Its ADC matches the discrete phase model to a relative error of 1.41×10⁻⁵. MRzero stores the first ky in float32 as 497.6946 1/m. The prescribed ordinate is 497.6959 1/m.

## Figures (seed 42)

```bash
python scripts/run_brain_kspace_artifacts_demo.py --seed 42
```

Outputs under `docs/demo_outputs/brain_kspace_artifacts/`:

- **F1** `brain_kspace_reference.png` — white matter, gray matter, CSF, their sum, the fully sampled k-space, and `fftshift(fft2)`. 217×181, pixel 1.00 mm.
- **F2** `brain_kspace_truncation.png` — 109×91 and 55×45 inside the full-plane frame, the real images, and the profile at y = +2.6 cm.
- **F3** `brain_kspace_directional.png` — ky cut to 55 lines, and kx cut to 45 samples. The profile follows the truncated axis.
- **F4** `brain_kspace_aliasing.png` — the 12.1 cm frame on the head, the coarser kx grid, and the wrapped tissue. The marked voxel moves from x = −7.1 cm to x = +5.0 cm.
- **F5** `brain_kspace_replicas.png` — 109 of 217 ky lines, and the second copy 10.8 cm away.
- **F6** `brain_kspace_partial_fourier.png` — 136 of 217 ky lines, the zero-filled real part, the homodyne image, and the posterior edge.
- **F7** `brain_kspace_window.png` — the 109×91 block with and without the Hamming window, and the boundary profile.
- **F8** `brain_kspace_phase_wrap.png` — the 15.1 cm frame on the head, the coarser ky grid, and the wrapped tissue. The marked voxel moves from y = +9.1 cm to y = −6.0 cm.
- **F9** `brain_kspace_incoherent.png` — the variable-density ky mask, 93 of 217 lines, and the aliasing on the tissue.
- **F10** `brain_kspace_motion.png` — the phase added to each ky line, and the ghosts 3.10 cm apart along y.
- **F11** `brain_kspace_spike.png` — the corrupted sample, the diagonal stripes, and the central-row difference.
- **F12** `brain_kspace_zipper.png` — the added readout-frequency term, and the line at x = +4.00 cm.

`brain_kspace_artifacts.json` stores the matrix sizes, the fields of view, the pixel sizes, the outer |k|, the profile samples, the wrap distances, the partial-Fourier widths, the window ripple, the ghost lag, the stripe periods, the zipper offset, and the one-spin check.

## Limits

The brain samples include no T2 decay, no noise, no off-resonance, and no slice profile. Only white matter, gray matter, and CSF are in the file. The per-voxel signal is a Fourier sample of that map. It is not a simulated ADC. The one-spin trace is the only simulated ADC, and it is a sequence check. The replica lag is 10.80 cm because N is odd. `samples_onres=1` imports the hard pulse as one instantaneous rotation at the pulse center.

The Hamming window is the apodized reconstruction, and it is applied only to the 109×91 block. Partial-Fourier zero-fill sets the missing ky lines to zero in the full matrix. Homodyne and conjugate fill are separate reconstructions of those acquired lines. On this real-valued map both return the proton density, and the zero-filled image is the one that widens the edge. Chemical shift, opposed-phase cancellation, and susceptibility are not computed. This slice has no fat and no field map.
