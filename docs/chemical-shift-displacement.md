# Chemical-shift displacement along the readout

Water and lipid at one position, and the shift in pixels when the pixel bandwidth changes.

化学位移在图像上会沿频率编码方向错位

## What is plotted

- Sequence: the frequency-encoding readout. A 90° hard pulse (200 µs), a readout prephaser, then a readout plateau with the ADC. No slice-select, no phase-encode, and no 180°.
- The prephaser has the opposite sign to the plateau and half the plateau's area, so k-space is centered in the ADC window. That interval centers k-space. It is not an echo time. It does not refocus chemical shift.
- Samples: MRzero-Core `isochromat_sim` ADC points. Water and lipid –CH₂ that share an x are two isochromats at that x.
- Projections: NumPy FFT of those ADC samples. No apodization and no zero-filling.
- The sum of discrete isochromats along the pypulseq k-space trajectory is a check only. It is not drawn.
- ADC means the sampled signal points, not an apparent diffusion coefficient.

## Field and object

B0 = 3.0 T, γ/(2π) = 42.576 MHz/T, f₀ = 127.728 MHz. Water at 4.70 ppm is 0 Hz. ppm→Hz is the same 3.0 T conversion as the FID spectrum demo.

Lipid –CH₂ is 1.30 ppm, Δf = −434.2752 Hz (the −434.3 Hz line in that demo). MRzero `B0` is the rotating-frame offset in Hz. A term exp(−i 2π B0 t) peaks at −B0 on `fftfreq`, so each isochromat's MRzero `B0` is set to −Δf. Water's MRzero `B0` is 0 Hz.

Positions, PD, and T2 are prescribed teaching values. PD and T2 are the FID spectrum table. T1 = 1.0 s is a placeholder. Each run starts from thermal equilibrium.

| Species | x (cm) | ppm | Δf (Hz) | PD | T2 (ms) |
|---------|--------|-----|---------|----|---------|
| water | 0.0 and +3.0 | 4.70 | 0 | 1.00 | 150 |
| lipid –CH₂ | 0.0 and +3.0 | 1.30 | −434.2752 | 0.25 | 80 |

The same Δf table gives a predicted shift for the other FID singlets at this gradient: Cr (3.03 ppm, −213.3058 Hz) moves −0.3072 cm (−2.457 pixels), and NAA (2.01 ppm, −343.5883 Hz) moves −0.4948 cm (−3.958 pixels). The figures reconstruct water and lipid.

## Gradient and position axis

Dwell 90 µs, FOV = 16 cm. Two sample counts share that dwell and that FOV.

| Acquisition | N | receiver BW | pixel bandwidth | pixel size |
|-------------|---|-------------|-----------------|------------|
| main, and the coarse panel | 128 | 11.111 kHz | 86.806 Hz/pixel | 1.25 mm |
| fine panel | 256 | 11.111 kHz | 43.403 Hz/pixel | 0.625 mm |

|G| = BW / ((γ/2π) · FOV), with BW = 1/dwell. Both acquisitions use |G| = 1.6311 mT/m. The plateau is played at Gx = −|G|.

MRzero's gradient rotation is the same one it uses for B0: exp(−i 2π k x) with k = ∫ (γ/2π) G dt. With a negative plateau and MRzero B0 = −Δf, the FFT peak is at

f_fft = Δf + (γ/2π) |G| x_true.

`fftfreq` is not reversed. Position is

x = f_fft / ((γ/2π) |G|) = x_true + Δf / ((γ/2π) |G|).

That is the same peak-at−B0 rule as the FID spectrum demo, and the same Gx = −|G| rule as the frequency-encoding demo. Lipid Δf is negative, so the lipid peak lies toward −x from the water peak at the same prescribed x.

The shift in metres is also Δx = Δf · dwell · FOV, because |G| = 1 / (dwell · (γ/2π) · FOV). The shift in pixels is Δf / pixel bandwidth, with pixel bandwidth = BW / N.

At this |G|, lipid Δx = −0.6254 cm = −5.003 pixels on the 128-sample grid. The reconstructed peak is the nearest FFT sample, at −0.6250 cm (−5 pixels). The difference is 3.6 µm. The check is |observed − predicted| < 1e-5 m (10 µm).

## Pixel bandwidth

Doubling N from 128 to 256 at the same dwell and the same FOV keeps |G| fixed, so the shift in cm stays −0.625 cm. Pixel bandwidth halves, and the shift in pixels doubles from −5 to −10.

Doubling the dwell and halving the FOV, which is the comparison in the frequency-encoding demo, also keeps |G| fixed. The pixel count changes for the same reason: pixel bandwidth changes, and the shift in pixels is Δf / pixel bandwidth.

## Figures (seed 42)

```bash
python scripts/run_chemical_shift_displacement_demo.py --seed 42
```

Outputs under `docs/demo_outputs/chemical_shift_displacement/`:

- **F1** `chemical_shift_sequence.png` — RF, Gx = −|G| (prephaser and readout), ADC, and k_x(t). k_x = 0 at mid-ADC.
- **F2** `chemical_shift_projection.png` — water and lipid at 0.0 cm and at +3.0 cm. Each lipid peak is 5 pixels toward −x from the water peak at that x.
- **F3** `chemical_shift_pixel_bw.png` — same |G|, same 16 cm FOV, same 90 µs dwell. N = 128 (86.806 Hz/pixel, −5 pixels) and N = 256 (43.403 Hz/pixel, −10 pixels). The centimetre shift is the same.

`chemical_shift_displacement.json` stores Δf, |G|, pixel bandwidth, and the predicted and reconstructed shifts.

## Builders

`frequency_encode_readout` in `fid_to_image/sequences.py` builds the sequence. `run_displacement` writes it, imports it with `exact_trajectories=True`, backend `pulseq_rs`, `samples_onres=1`, and simulates with `isochromat_sim` (`spin_count=1`, `perfect_spoiling=False`).

## Limits

`samples_onres=1` imports the hard pulse as one instantaneous rotation at the pulse center. `spin_count=1` and T2′ = 1e6 s put one isochromat at each species and position, with no intravoxel dephasing. There is no slice profile, no phase-encode, and no 180°.
