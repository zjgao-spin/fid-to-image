# Slice selection: RF pulse and slice profile

A sinc played with a slice-select gradient, the nominal thickness, and the simulated profile along z.

层面选择：射频脉冲和层面轮廓

## What is plotted

- Sequence: pypulseq 90° sinc (time–bandwidth product 4, duration 2.56 ms, no apodization window), a slice-select gradient on the same block, a rephaser, then a short ADC. No phase-encode, no readout gradient, and no 180°.
- The rephaser area is −½ the slice-select area, so \(k_z\) at the ADC equals \(k_z\) at the RF center. That interval is the time from the RF center to the sample. It is not an echo time.
- Samples: MRzero-Core `isochromat_sim` ADC points. The chain is 201 water isochromats along z. Each isochromat is read on its own coil, so the coils are not summed.
- The profile is the magnitude of the first ADC sample. Later samples in the window differ by T2 decay over a few hundred microseconds, with the gradients off.
- ADC means the sampled signal points, not an apparent diffusion coefficient.

## Field and object

B0 = 3.0 T, γ/(2π) = 42.576 MHz/T, f₀ = 127.728 MHz. Water at 4.70 ppm is 0 Hz. Every isochromat is water, so each MRzero `B0` is 0 Hz. The RF frequency offset is 0. The plateau is \(G_z = +|G_z|\), and the slice is centered at z = 0.

Positions, PD, and T2 are prescribed teaching values. T1 = 1.0 s is a placeholder. Each run starts from thermal equilibrium.

| Chain | z | spacing | PD | T2 (ms) |
|-------|---|---------|----|---------|
| water | −25 mm to +25 mm | 0.25 mm (201 points) | 1.00 | 150 |

## RF bandwidth and thickness

The envelope is an unapodized sinc,

\[
\mathrm{numpy.sinc}(\mathrm{BW_{rf}}\,(t - T/2)), \qquad \mathrm{numpy.sinc}(x) = \sin(\pi x)/(\pi x),
\]

with \(T = 2.56\,\mathrm{ms}\) and time–bandwidth product 4. The bandwidth used here is

\[
\mathrm{BW_{rf}} = 4 / T = 1562.5\,\mathrm{Hz}.
\]

That is the full width of the rectangular spectrum of the infinite sinc. The pulse is truncated at the second zero on each side (256 samples, RF raster 10 µs), so the played waveform has negative outer lobes. The peak \(B_1\) is 432.6 Hz (10.16 µT).

The plateau amplitude is \(\mathrm{BW_{rf}} / \Delta z\) in Hz/m:

\[
\Delta z = \mathrm{BW_{rf}} / ((\gamma/2\pi)\,|G_z|).
\]

\(|G_z| = 3.6699\,\mathrm{mT/m}\) gives \(\Delta z = 10.00\,\mathrm{mm}\).

The simulated profile is \(|M_{xy}|(z)\) after the rephaser. Its full width at half the central value is 10.042 mm, 0.042 mm above \(\Delta z\). The check is \(|\mathrm{FWHM} - \Delta z| \le 0.15\,\mathrm{mm}\).

The shape is the truncated, 90° profile. \(|M_{xy}|\) is 0.988 at z = 0, 0.940 at 2.5 mm, and 0.986 at a local peak at 3.5 mm. At the nominal edge, z = ±5.00 mm, it is 0.505. The +z drop from 90% of the center to 10% of the center spans 1.74 mm. The first sidelobe peaks at +7.25 mm with \(|M_{xy}| = 0.170\), 17.2% of the center. The dashed rectangle on the profile figure has width \(\Delta z\) and height equal to the central sample. It marks that width.

At z = 0 the sample is 0.988425. The time from the RF center to that sample is 1.740 ms, and \(\exp(-t/T_2) = 0.988467\). The difference is \(4\times 10^{-5}\).

## Rephaser

For `center_pos = 0.5` the rephaser area is −½ the slice-select area, ramps included. The rising and falling ramps are equal and the RF center is the middle of the plateau, so that area is the moment from the RF center through the falling ramp. Both \(k_z\) values are 202.34375 1/m. The lobe is a triangle, amplitude −23.763 mT/m, rise and fall 0.200 ms.

Inside the half-maximum width the phase relative to the center isochromat has an rms of 16.5° and a peak of 25.6°. The figures show \(|M_{xy}|\).

## Two gradients

The second acquisition uses the same sinc and the same \(\mathrm{BW_{rf}}\). The plateau is \(2|G_z| = 7.3398\,\mathrm{mT/m}\), so the nominal thickness is 5.00 mm. The simulated FWHM is 5.021 mm. The ratio of the two FWHMs is 1.9998.

The 5 mm rephaser is longer: rise 0.230 ms, flat 0.100 ms, fall 0.230 ms. The moment is larger and the amplitude stays within 30 mT/m. The area is still −½ the slice-select area. Its first sidelobe peaks at +3.50 mm, 16.7% of its center.

## Figures (seed 42)

```bash
python scripts/run_slice_selection_demo.py --seed 42
```

Outputs under `docs/demo_outputs/slice_selection/`:

- **F1** `slice_selection_sequence.png` — sinc \(B_1\), \(G_z\) (plateau and rephaser), ADC, and \(k_z(t)\). The ADC sits on \(k_z\) at the RF center.
- **F2** `slice_selection_profile.png` — \(|M_{xy}|(z)\) for \(|G_z| = 3.6699\,\mathrm{mT/m}\), with the nominal width \(\Delta z = 10.00\,\mathrm{mm}\).
- **F3** `slice_selection_thickness.png` — the same sinc at \(|G_z|\) and at \(2|G_z|\). Dashed lines mark \(\pm\Delta z/2\).

`slice_selection.json` stores \(\mathrm{BW_{rf}}\), \(|G_z|\), the nominal thickness, the FWHM, the sidelobe, and the landmark magnitudes.

## Builders

`slice_select_excitation` in `fid_to_image/sequences.py` builds the sequence. `run_slice_profile` writes it, imports it with `exact_trajectories=True`, backend `pulseq_rs`, `samples_slicesel=256`, and simulates with `isochromat_sim` (`spin_count=1`, `perfect_spoiling=False`).

`samples_slicesel` is the number of RF samples. Each sample is one instantaneous rotation. The slice-select moment between those rotations is one RF dwell of the plateau, 1.5625 1/m.

## Limits

`spin_count=1` and T2′ = 1e6 s. The phantom nyquist is \(10^9\,\mathrm{m}^{-1}\), so the intravoxel cloud stays below a nanometre and the spin sits on the prescribed z. There is no phase-encode, no readout gradient, and no 180°. The rotation axis of each sub-pulse is the RF phase axis; off-resonance during a sample enters as the gradient moment between samples.
