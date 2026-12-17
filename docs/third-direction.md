# Resolution and aliasing along the third direction

The previous article, 三维编码：两个相位编码方向上的体积, stacked kx–ky planes with a second phase-encode blip and separated the disk, the ellipse, and the bar by z. Those shapes were planes. Every one of them sat inside FOV_z. This article starts from that volume and asks a different question: what a slice thickness is, what a slice gap is, and what aliasing along z does when the object extends outside FOV_z.

第三方向上的分辨和混叠：多层二维与三维容积

## What is plotted

- Multislice 2D plays the slice-selection sinc at three centers. One excitation is the sinc with its slice-select gradient, the rephaser, one ky blip, the readout prephaser, and the readout. There is no kz blip. The outer loop is the slice. The inner loop is ky.
- The profile of each slice is the first ADC sample of `slice_select_excitation`, after the rephaser, with one coil on each isochromat. `samples_slicesel` and `samples_offres` are both 256. MRzero's importer uses `samples_offres` when the RF frequency offset is not zero, and that phase ramp is what moves the slice. The plotted curve is |Mxy|.
- The 3D volume is `phase_encode_volume`: a non-selective 90° hard pulse, then Gy and Gz together, then the same readout. No slab-selective pulse is played. The image is `fftshift(fftn)` of the ADC array in order (kz, ky, kx). Displayed partitions, and the window sums taken from them, are divided by Nz. The 3D FFT itself is not divided.
- The sum of the isochromats along the played trajectory is a check and is not drawn. For the multislice check, each spin is weighted by the complex profile at its z. That profile already includes the rephaser. For the volume check, the weight is the hard-pulse transverse magnitude.
- ADC means the sampled signal points, not an apparent diffusion coefficient.

## What this article does not show

The previous article's result was a 3D FFT separating three zero-thickness planes. That separation is not repeated here as the result. Δz = FOV_z / Nz is the Fourier pixel. It is not a slice-selective slice thickness, even though both numbers are 10.0 mm in this prescription. Changing Nz would change the Fourier pixel and would leave the sinc thickness where it is. A slice gap is the interval between nominal slice edges. It is not an empty partition. Signal on a neighboring partition from planes that are not exactly on a bin is the Fourier kernel of those planes, not a wrap. A small multislice signal from a spin far from every slice is the tail of the profile, not a replica. The 15 s wait returns each excitation to equilibrium, so one slice does not saturate the next. The three planes are the object. They are not a filled continuum. This is not a scanner measurement.

## Phantom

The disk, the ellipse, and the bar keep the x, y, size, and PD of the phase-encoding phantom, on the same 2.5 mm lattice. Each of those shapes is given three planes: its center and ±2.5 mm. The extent, from the first plane to the last, is 5.0 mm. The outside disk is new. It is one plane, with no extent along z.

B0 = 3.0 T, γ/(2π) = 42.576 MHz/T, f₀ = 127.728 MHz. Water at 4.70 ppm is 0 Hz, so each MRzero `B0` is 0 Hz. T2 = 150 ms. T1 = 1.0 s is a placeholder. Centers, sizes, PD, the slice centers, the 5.0 mm extent, and the outside disk's z are prescribed teaching values.

| Region | Shape | (x, y) cm | z center | Planes along z | Size | PD | Isochromats |
|--------|--------|-----------|----------|----------------|------|----|-------------|
| disk | disk | (−5.0, −2.0) | −20 mm | −22.5, −20, −17.5 mm | radius 1.25 cm | 1.00 | 243 |
| ellipse | ellipse | (+4.0, +1.5) | 0 | −2.5, 0, +2.5 mm | semi-axes 1.20 cm (x), 1.75 cm (y) | 0.55 | 309 |
| bar | rectangle | (+0.5, +6.0) | +10 mm | +7.5, +10, +12.5 mm | 4.0 cm (x) by 1.5 cm (y) | 0.80 | 357 |
| outside disk | disk | (+6.0, −5.0) | −50 mm | −50 mm | radius 1.0 cm | 0.70 | 49 |

958 isochromats. The disk and the ellipse lie inside a nominal slice. Every bar plane lies in the gap between the slices at 0 and +20 mm. None of them lies inside a nominal slice. The outside disk is 10 mm beyond FOV_z / 2.

The in-plane windows do not overlap. A window is the shape plus a 4 mm margin.

## Two different 10 mm lengths

The sinc is the slice-selection pulse: 90°, time–bandwidth product 4, duration 2.56 ms, apodization 0, `center_pos` 0.5. The envelope is `numpy.sinc(BW_rf (t − T/2))`, and `numpy.sinc(x) = sin(πx)/(πx)`. BW_rf = 4 / 2.56 ms = 1562.5 Hz. The plateau is Gz = +|Gz|, with |Gz| = 3.6699 mT/m, so

\[
\Delta z_{\mathrm{slice}} = \frac{\mathrm{BW_{rf}}}{(\gamma/2\pi)|G_z|} = 10.0\ \mathrm{mm}.
\]

The rephaser area is −½ the slice-select area. Slice centers are −20, 0, and +20 mm, so the spacing is 20.0 mm. The gap is spacing minus the nominal thickness:

\[
\mathrm{gap} = 20.0\ \mathrm{mm} - 10.0\ \mathrm{mm} = 10.0\ \mathrm{mm}.
\]

Nominal intervals are [−25, −15], [−5, +5], and [+15, +25] mm. The gaps are (−15, −5) and (+5, +15) mm. A slice at z_s sets `rf.freq_offset = Gz · z_s`. The offsets are −3125, 0, and +3125 Hz. The phase offset stays 0. An offset profile's |Mxy| matches the centered profile shifted onto that center. The largest absolute difference on the 0.25 mm grid, from −60 mm to +60 mm, is 8.0×10⁻⁶.

The centered profile has FWHM 10.042 mm. |Mxy| at the center is 0.9884. The first sidelobe peaks at 7.25 mm from the center, at 0.1725 of that center value. Of the |Mxy| integral, 0.831 lies inside the nominal 10 mm and 0.118 lies inside the two adjacent gaps. An ideal rectangle of width 10 mm would put none of its integral in the gap. The mean |Mxy| on the disk's own planes is 0.968 of the center. On the bar's planes it is 0.0819 from the slice at 0 and 0.0819 from the slice at +20 mm, and 0.0050 from the slice at −20 mm. On the outside disk, 30 mm from the nearest slice center, it is 0.00495 of the center.

The volume uses FOV_z = 80 mm and Nz = 8.

\[
\Delta k_z = -1/\mathrm{FOV}_z = -12.5\ \mathrm{m^{-1}}, \qquad
\Delta z = \mathrm{FOV}_z / N_z = 10.0\ \mathrm{mm}.
\]

The first kz ordinate is (Nz/2 − 1/2) / FOV_z = 43.75 1/m. The first Gz step is 5.4083 mT/m. Partition centers after `fftshift` are −40, −30, −20, −10, 0, +10, +20, and +30 mm. The partition at +10 mm sits inside the gap. It is the bar's prescribed center. The Fourier pixel and the nominal slice thickness are equal millimetres. They are not the same quantity.

The readout is the phase-encoding readout. FOV_x = FOV_y = 16 cm, N = 32, dwell 20 µs, |Gx| = 7.3398 mT/m, pixel 5.0 mm, pixel bandwidth 1562.5 Hz. Gx on the plateau is −|Gx|. The prephaser has the opposite sign and half the plateau area, so kx = 0 at mid-ADC. That interval centers kx. It is not an echo time. The 15 s wait after the readout is a recovery. It is not an echo time. There is no 180°.

pypulseq's `calculate_kspace` reports kz ≈ 0 at every multislice ADC sample. That trajectory is referenced to the excitation. The rephaser still has −½ the slice-select area, so the gradient moment from the start of the block to the ADC equals the moment at the RF center, as in the slice-selection sequence. kz does not step from line to line.

On an even-N kz grid, kz · FOV_z is a half-integer at every sample, so a shift of exactly one FOV_z multiplies every kz sample by −1. The magnitude image of a wrapped object is the object. x and y do not move.

## Numerical check

Seed 42. `isochromat_sim`, one isochromat per spin, `exact_trajectories=True`, backend `pulseq_rs`. The multislice and profile simulations use 256 samples through the RF. The volume uses one sample on the hard pulse. `T2′ = 1e6 s`, Nyquist 1e9 m⁻¹, no diffusion, `B1 = 1`, `perfect_spoiling=False`.

A window sum is the sum of |image| inside that shape's window. For the volume, the image is |FFT| / Nz before the sum. Efficiency is that peak window sum divided by PD times the number of isochromats. The in-plane FFT is unnormalized, so a fully captured object lands near N_x N_y = 1024, before the profile weight and before absolute-value ringing inside the window.

| Check | Result |
|--------|--------|
| Centered profile, FWHM | 10.042 mm |
| First sidelobe | 0.1725 of center, at 7.25 mm |
| Shifted profile, max \|Δ\| versus a spatial shift | 8.0×10⁻⁶ |
| Nominal integral / adjacent-gap integral | 0.831 / 0.118 |
| Multislice, max relative model error | 1.22×10⁻⁶ |
| Volume, max relative model error | 9.69×10⁻⁷ |
| Disk, multislice, fraction on z = −20 mm | 0.9945 |
| Ellipse, multislice, fraction on z = 0 | 0.9910 |
| Bar, multislice, fraction on the larger neighbor (z = 0) | 0.4916 |
| Bar, multislice efficiency / disk efficiency | 0.051 |
| Outside disk, multislice efficiency / disk efficiency | 0.0052 |
| Disk, volume, fraction on z = −20 mm | 0.9034 |
| Bar, volume, fraction on z = +10 mm | 0.9034 |
| Outside disk, volume, fraction on z = +30 mm | 0.9994 |
| Disk, volume, one-pixel-away window sum / home window sum | 0.0417 |

The bar's two multislice neighbors hold window sums 14848 and 14846. The far slice holds 511. The peak fraction near one half is the split between those neighbors. It is not a slice that contains the bar. The volume's home window sum for the bar is on the partition inside the gap.

The disk's volume window sum on each adjacent partition is 0.0417 of the home sum. Those planes are inside FOV_z. The spread is the Fourier transform of three planes spaced by 2.5 mm, one of them on the bin and two of them a quarter of a Fourier pixel off it. The outside disk is the wrap: prescribed z = −50 mm, reconstructed z = +30 mm, one FOV_z away, with 0.9994 of its window sum on that partition. Its center of mass on that partition is the prescribed (x, y) within a micrometre. On the bright landings, disk, ellipse, and bar, the center of mass stays within 3 µm of the prescribed (x, y).

## Figures

- F1 `third_direction_sequence.png` — one multislice excitation and one volume excitation. The sinc, the rephaser, and the absence of a kz blip are on the left. The hard pulse and the kz blip are on the right. Both Δz labels are 10.0 mm, and the caption says they are different quantities. The lower panel places the slabs, the nominal slices, the gaps, the partition ticks, and the outside disk's wrap from −50 mm to +30 mm.
- F2 `third_direction_profile_gap.png` — |Mxy| of the three slices, the nominal bands, the gaps, and the bar's planes. The bars are the mean |Mxy| on each shape's planes, divided by the center of the z = 0 profile.
- F3 `third_direction_slices_vs_partitions.png` — three multislice images and the partitions at −20, 0, and +10 mm, on one scale. The disk and the ellipse are bright on their slices. The bar is bright on the partition inside the gap. The slice at +20 mm has no prescribed slab. The bar's sidelobes are below this shared scale; F2 holds that measurement.
- F4 `third_direction_alias_z.png` — the +30 mm partition, with the outside disk at its prescribed x and y, and the outside-disk window sum against reconstructed z. The squares are the three slice centers. They are not samples of the 3D grid.

## Builders

`slice_selective_cartesian` writes the multislice loop. `slice_select_excitation` writes one profile, including a nonzero slice offset. `phase_encode_volume` writes the volume. `run_profiles`, `run_multislice`, and `run_volume` simulate them. `python scripts/run_third_direction_demo.py --seed 42` writes the figures and `third_direction.json` to `docs/demo_outputs/third_direction/`.
