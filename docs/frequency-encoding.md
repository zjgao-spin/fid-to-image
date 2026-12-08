# Frequency encoding: a 1D projection

A readout gradient, field of view, pixel bandwidth, and spatial aliasing.

频率编码：一维投影、视野和空间混叠

## What is plotted

- Sequence: pypulseq 90° hard pulse (200 µs), a readout prephaser, then a readout plateau with the ADC. No slice-select, no phase-encode, and no 180°.
- The prephaser has the opposite sign to the plateau and half the plateau's area, so the echo sits at the middle of the ADC window. That interval centers k-space. It is not an echo time.
- Samples: MRzero-Core `isochromat_sim` ADC points, one isochromat per water rod.
- Projections: NumPy FFT of those ADC samples. No apodization and no zero-filling.
- The sum of discrete rods along the pypulseq k-space trajectory is a check only. It is not drawn.
- ADC means the sampled signal points, not an apparent diffusion coefficient.

## Field and object

B0 = 3.0 T, γ/(2π) = 42.576 MHz/T, f₀ = 127.728 MHz. Water at 4.70 ppm is 0 Hz. Every rod is water, so each MRzero `B0` is 0 Hz.

Positions and PD are prescribed teaching values.

| Rod | x (cm) | PD | T2 (ms) | Where it is used |
|-----|--------|----|---------|------------------|
| 1 | −4.0 | 1.00 | 150 | main object, 16 cm FOV |
| 2 | 0.0 | 0.70 | 150 | main object and the FOV comparison |
| 3 | +3.0 | 0.40 | 150 | main object and the FOV comparison |
| 4 | +10.0 | 0.85 | 150 | spatial aliasing at 16 cm FOV |
| 5 | +6.0 | 0.55 | 150 | FOV comparison (inside 16 cm, outside 8 cm) |

T1 = 1.0 s is a placeholder. Each run starts from thermal equilibrium.

## Gradient and position axis

Main acquisition: dwell 20 µs, N = 128, receiver BW = 50 kHz, FOV = 16 cm, pixel bandwidth = BW / N = 390.625 Hz/pixel, Δx = 1.25 mm.

|G| = BW / ((γ/2π) · FOV), with BW = 1/dwell.

The plateau is played at Gx = −|G|. MRzero's gradient rotation is the same one it uses for B0: exp(−i 2π k x) with k = ∫ (γ/2π) G dt. A term exp(−i 2π f t) peaks at −f on `fftfreq`. With a negative plateau, a rod at +x has rotating-frame frequency f = −(γ/2π)|G| x, so the FFT peak is at +(γ/2π)|G| x. Position is x = f_fft / ((γ/2π) |G|).

`fftfreq` is not reversed. This is the same peak-at−B0 rule as the FID spectrum demo. There the isochromat's MRzero `B0` is set to −Δf. Here the chemical shift is already 0, and the plateau sign does that job for position.

Doubling the dwell to 40 µs at the same |G| sets BW = 25 kHz and FOV = 8 cm. Pixel bandwidth becomes 195.3125 Hz/pixel.

## Aliasing

A coordinate outside the FOV folds by one FOV. At 16 cm, \(+10.0 - 16 = -6.0\) cm. At 8 cm, \(+6.0 - 8 = -2.0\) cm. The FID spectrum demo folds a line that falls outside the spectral width (lipid at −434.3 Hz appears at +65.7 Hz when SW = ±250 Hz). The arithmetic is the same kind of wrap. Here the axis is position, and every spin is water.

## Figures (seed 42)

```bash
python scripts/run_frequency_encoding_demo.py --seed 42
```

Outputs under `docs/demo_outputs/frequency_encoding/`:

- **F1** `frequency_encoding_sequence.png` — RF, Gx (prephaser and readout), ADC, and k_x(t). The echo is at mid-ADC.
- **F2** `frequency_encoding_freq_to_position.png` — f = (γ/2π)|G| x for the main rods, and the reconstructed 16 cm projection.
- **F3** `frequency_encoding_kspace.png` — real and imaginary k-space, and the FFT projection with rods at −4, 0, and +3 cm.
- **F4** `frequency_encoding_fov_pixel_bw.png` — same |G|, dwell 20 µs (FOV 16 cm, 390.625 Hz/pixel) and 40 µs (FOV 8 cm, 195.3125 Hz/pixel). The rod at +6.0 cm wraps to −2.0 cm.
- **F5** `frequency_encoding_spatial_alias.png` — the extra rod at +10.0 cm appears at −6.0 cm.

## Builders

`frequency_encode_readout` in `fid_to_image/sequences.py` builds the sequence. `run_frequency_encode` writes it, imports it with `exact_trajectories=True`, backend `pulseq_rs`, `samples_onres=1`, and simulates with `isochromat_sim` (`spin_count=1`, `perfect_spoiling=False`).

## Limits

`samples_onres=1` imports the hard pulse as one instantaneous rotation at the pulse center. `spin_count=1` and T2′ = 1e6 s put one isochromat at each rod, with no intravoxel dephasing. There is no slice profile, no phase-encode, and no 180°. Every rod in this demo is water. Lipid displaced along this readout is in [chemical-shift displacement](chemical-shift-displacement.md).
