# Prephasing and the gradient echo

The readout prephaser places the gradient echo at a designed echo time. That time then sets T2 contrast. A 180° pulse forms a spin echo at the same TE.

预相位和梯度回波：图像里的回波时间

## What is plotted

The [FID spectrum](fid-spectrum.md) demo showed that a delay between a 90° pulse and the ADC is not an echo time. This demo does not repeat that experiment. Every sequence here has a readout gradient.

- Sequence: pypulseq 90° hard pulse (200 µs), then either a readout prephaser and a readout plateau, or the plateau alone. The images add a phase-encode blip before the prephaser. The spin echo adds a 180° hard pulse at TE/2. No slice select and no crushers.
- TE is the time from the RF center to the instant kx returns to 0. The ADC window opens before that instant. The first sample is not TE.
- The echo-timing line is one excitation, N = 48, dwell 20 µs, FOV 16 cm. Three cases share the same ADC start: a centered prephaser, a shorter prephaser, and no prephaser.
- The images are 32×32 gradient echoes at TE = 20, 50, and 80 ms. The spin echo is the same matrix at TE = 50 ms.
- Samples: MRzero-Core `isochromat_sim` ADC points. The image is `fftshift(fft2)` of that matrix. No apodization and no zero-filling.
- The sum of the lattice isochromats along the played trajectory is a check. It is not drawn.
- ADC means the sampled signal points, not an apparent diffusion coefficient.

## Relaxation

Transverse decay is T2, counted from the excitation center. T2′ = 1e6 s and `spin_count` = 1, so there is no intravoxel frequency spread. T2* was not simulated. Diffusion is 0. No field map and no susceptibility shift are applied. T1 = 1.0 s is a placeholder. A 15 s wait after each readout returns the next excitation to equilibrium, so the images are not T1-weighted.

## Phantom

Same water shapes as the [phase-encoding](phase-encoding.md) demo, on a 2.5 mm lattice. B0 = 3.0 T, γ/(2π) = 42.576 MHz/T, f₀ = 127.728 MHz. Water at 4.70 ppm is 0 Hz, so every MRzero `B0` is 0 Hz.

Centers, sizes, and PD are the phase-encoding values. The T2 values on the contrast images are prescribed teaching values, not measured tissue T2. The echo-timing line keeps every region at T2 = 150 ms, so the peak is a gradient echo rather than a mix of three decay rates.

| Region | Shape | Center (cm) | Size | PD | T2 on the line (ms) | T2 on the images (ms) | Isochromats |
|--------|--------|-------------|------|----|---------------------|-----------------------|-------------|
| disk | disk | (−5.0, −2.0) | radius 1.25 cm | 1.00 | 150 | 40 | 81 |
| ellipse | ellipse | (+4.0, +1.5) | semi-axes 1.20 cm (x), 1.75 cm (y) | 0.55 | 150 | 80 | 103 |
| bar | rectangle | (+0.5, +6.0) | 4.0 cm (x) by 1.5 cm (y) | 0.80 | 150 | 200 | 119 |

One extra isochromat at (0, 0), PD 1, T2 = 150 ms, is simulated only for the sign of the echo. It is not part of the image phantom. At the origin the gradients add no phase, so that trace has no magnitude echo.

## Gradient and echo time

|Gx| = BW / ((γ/2π) · FOV), with BW = 1/dwell. Dwell 20 µs and FOV 16 cm give |Gx| = 7.3398 mT/m, the same plateau magnitude as the frequency-encoding and phase-encoding demos. The plateau is played at Gx = −|Gx|. The prephaser has the opposite sign.

For a centered echo, the prephaser area cancels the readout moment halfway along the plateau. With an even N, kx = 0 then lies between the two central ADC samples. TE is that crossing. The larger of the two samples is slightly earlier, because T2 continues through the readout. The peak-sample time is not TE.

The echo-timing readout uses N = 48 so that |kx| stays below 400 1/m. The 2.5 mm lattice rephases when k is a multiple of 1/0.0025 m, and a longer readout would put a second full echo at the window edge. The images stay 32×32. Their pixel is 5.0 mm and their readout pixel bandwidth is 1562.5 Hz/pixel. Outer |kx| on that matrix is 96.875 1/m.

Seed 42, centered prephaser, TE = 20.000 ms:

| | ADC start | kx = 0 | peak sample | \|S\| at the peak | largest \|S\| away from the two samples nearest kx = 0 | kx at the first sample (1/m) | kx at the last sample (1/m) |
|--|-----------|--------|-------------|-------------------|--------------------------------------------------------|-------------------------------|------------------------------|
| centered | 19.530 ms | 20.000 ms | 23 | 155.255 | 83.491 | +146.875 | −146.875 |
| shorter prephaser | 19.530 ms | 19.760 ms | 11 | 155.505 | 83.625 | +71.875 | −221.875 |
| delay, no prephaser | 19.530 ms | none | 0 | 76.494 | — | −12.500 | −306.250 |

The shorter prephaser uses one quarter of the plateau flat time instead of one half. The ADC start is unchanged. The crossing moves from between samples 23 and 24 to between samples 11 and 12. Sample indices are 0-based. The peak is the earlier neighbor (samples 23 and 11), 10 µs before the crossing.

The delay keeps that same ADC start and removes the prephaser. kx does not cross 0. |kx| grows from 12.5 1/m to 306.25 1/m, so the object is already partly dephased at the first sample and keeps dephasing. The maximum is the first sample. That interval is an acquisition delay. It is not an echo time.

The relative error of the line against the sum of the 303 isochromats is 1.29×10⁻⁵, 1.26×10⁻⁵, and 1.28×10⁻⁵.

## Contrast

Region-window means of the magnitude image, divided by the mean at TE = 20 ms. The predicted ratio is exp(−ΔTE / T2).

| Region | T2 (ms) | mean at 20 ms | ratio at 50 ms | predicted | ratio at 80 ms | predicted |
|--------|---------|---------------|----------------|-----------|----------------|-----------|
| disk | 40 | 2031.76 | 0.472366 | 0.472367 | 0.223130 | 0.223130 |
| ellipse | 80 | 1310.22 | 0.687287 | 0.687289 | 0.472362 | 0.472367 |
| bar | 200 | 2933.50 | 0.860707 | 0.860708 | 0.740817 | 0.740818 |

The largest |ratio − predicted| is 4.3×10⁻⁶, on the ellipse at 80 ms. The disk, which has the shortest teaching T2, falls the most. The bar stays the brightest at 80 ms. Reconstructed centers stay on the prescribed centers: the largest offset in this run is 0.25 µm. The checkerboard inside each shape is the 2.5 mm lattice on the 5.0 mm pixel. It is the same sampling as the phase-encoding image. It is not a TE effect.

The relative error of each gradient-echo matrix against the same sum is 1.28×10⁻⁵, 3.17×10⁻⁵, and 5.09×10⁻⁵.

## Spin echo

The spin echo uses the same phantom, the same 32×32 grid, and TE = 50.000 ms. A non-selective 180° hard pulse is played at τ = TE/2 = 25.000 ms. The phase-encode blip and the readout prephaser come after that pulse, so the played gradient area is the kx that the image uses. kx = 0 is one τ after the 180°, at the same instant as the gradient echo.

| Region | SE mean / GRE mean |
|--------|--------------------|
| disk | 1.00000003 |
| ellipse | 0.99999997 |
| bar | 0.99999998 |

Sample by sample, the spin-echo matrix is the negative of the gradient-echo matrix. The maximum of |SE + GRE|, divided by the maximum of |GRE|, is 3.18×10⁻⁵.

The origin isochromat (T2 = 150 ms) has mean magnitude 0.716531 on the two central samples of both echoes. exp(−0.050 / 0.150) = 0.716531. The gradient-echo phase is −3.18×10⁻⁵ rad. The spin-echo phase is −π.

Every MRzero `B0` is 0 Hz and T2′ is 1e6 s. The 180° does not undo off-resonance dephasing, because none was present. It does not restore T2: the decay before the 180° and the decay after it both remain, and the magnitude is exp(−TE / T2), the same as the gradient echo. What the 180° changes in this simulation is the sign.

## Builders

`gradient_echo_line`, `gradient_echo_cartesian`, and `spin_echo_cartesian` in `fid_to_image/sequences.py` build the sequences. The demo writes each one, imports it with `exact_trajectories=True`, backend `pulseq_rs`, `samples_onres=1`, `samples_offres=1`, `samples_slicesel=1`, and simulates with `isochromat_sim` (`spin_count=1`, `perfect_spoiling=False`).

## Limits

- T2 is included. T2* was not simulated.
- No field map and no susceptibility shift. Do not describe local-field dephasing.
- The spin echo does not recover dephasing that was never present. The magnitudes match the gradient echo. The 180° reverses the sign.
- The contrast T2 values are a teaching assignment, not measured tissue T2.
- The delay with no prephaser is an acquisition delay. It is not an echo time.
- The echo-timing readout stays below the lattice replica at 400 1/m. The peak is not that replica.
- Hard pulses are one instantaneous rotation. There is no slice profile and no crusher.
- ADC means the sampled signal points, not an apparent diffusion coefficient.

## Figures (seed 42)

```bash
python scripts/run_gradient_echo_te_demo.py --seed 42
```

Outputs under `docs/demo_outputs/gradient_echo_te/`:

- **F1** `gradient_echo_te_sequence.png` — the centered line. The star is kx = 0 at 20.000 ms. The ADC is already open.
- **F2** `gradient_echo_te_echo_vs_delay.png` — the same ADC start with a centered prephaser, a shorter prephaser, and no prephaser.
- **F3** `gradient_echo_te_contrast.png` — TE = 20, 50, and 80 ms, and the region means against exp(−ΔTE / T2).
- **F4** `gradient_echo_te_spin_echo.png` — the 180° at TE/2, the shared kx = 0 crossing, and the two magnitude images.

The measured times, ratios, and the sign check are in `gradient_echo_te.json`.
