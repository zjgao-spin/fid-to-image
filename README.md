# fid-to-image

Teaching simulations that start from a free-induction decay and move toward an image. The FID demo is the frequencies in an FID: sampling, aliasing, chemical shift, acquisition delay, a spin echo, and flip angle, without spatial encoding. The frequency-encoding demo adds a readout gradient and reconstructs a 1D projection of water rods: frequency becomes position, with field of view, pixel bandwidth, and spatial aliasing. The chemical-shift demo puts water and lipid at the same position on that readout. Lipid is shifted along the frequency-encode axis, and the shift in pixels follows the pixel bandwidth. The slice-selection demo plays a truncated sinc with a slice-select gradient on a line of water isochromats along z. The excited |Mxy|(z) has rounded edges, passband ripple, and sidelobes, and the thickness follows BW_rf / ((γ/2π)|Gz|). The phase-encoding demo steps a gradient before that readout and repeats the readout. Each step writes one line of Cartesian k-space of a small water phantom (a disk, an ellipse, and a bar). The phase-encode field of view is 1/|Δky|, and a shape outside it wraps along y. The two-dimensional reconstruction demo takes that filled plane and reconstructs it with a 2D FFT. At one field of view the pixel is FOV/N. Zero-filling changes the displayed pixel size and leaves the point-spread null where it was. The three-dimensional encoding demo keeps that disk, ellipse, and bar and gives each shape one z. The ky loop is still one plane. A second phase-encode blip steps kz, those planes become a volume, and a 3D FFT puts each shape on its own partition. Δz = FOV_z / Nz is the Fourier pixel along z. Slice thickness, a slice gap, and aliasing along z are left to the following article 「第三方向上的分辨和混叠：多层二维与三维容积」. That comparison gives the same disk, ellipse, and bar a 5.0 mm extent along z. Three sinc slices have a nominal thickness of 10.0 mm and a gap of 10.0 mm. A non-selective volume with FOV_z = 80 mm and Nz = 8 has a Fourier pixel of 10.0 mm as well. Those two 10.0 mm lengths are not the same quantity. The bar sits in the gap and on the +10 mm partition. A disk at z = −50 mm wraps to +30 mm in the volume. The multislice images do not wrap it. The gradient-echo demo places the readout prephaser so that kx = 0, and the on-resonance signal peak, fall at a designed echo time inside the ADC rather than at the first sample. The same ADC start with no prephaser does not form an echo. Teaching T2 values of 40 ms, 80 ms, and 200 ms change the relative contrast from TE = 20 ms to 80 ms. A 180° pulse at TE/2 forms a spin echo at the same TE; with every isochromat on resonance the magnitudes match and the echo changes sign. The brain k-space demo uses one axial slice of an educational digital phantom and ties truncation, a one-axis cut, a smaller field of view, skipped and irregular phase-encode lines, partial Fourier, a Hamming window, periodic motion, one corrupted sample, and a zipper to the Cartesian samples that produce them. The same-spins demo keeps the disk, the ellipse, and the bar at the z values from the 3D encoding demo and acquires that one list four ways: a spectrum with no gradient, a 1D projection, a 2D image, and 3D partitions. The Bloch-equation demo returns to one water isochromat and draws the steps those earlier samples already used: a hard pulse tips the magnetization, T1 returns Mz toward equilibrium, T2 decays the transverse magnetization, and the ADC of that transverse magnetization is the FID. The EPG demo adds dephasing. A matrix of F+, F−, and Z states follows RF mixing, a spoiler shift, and relaxation. A 90°–90°–90° train forms a spin echo and a stimulated echo. During the mixing time the stored Z1 decays with T1, while leftover transverse F1 decays with T2. A CPMG train with 180° refocusing follows exp(−t/T2). The same train with 120° or 90° refocusing keeps stimulated-echo pathways, so the later echoes stay above that T2 curve.

In the FID demo, the sampled signal is a pypulseq pulse-acquire sequence simulated with MRzero-Core `isochromat_sim`, one isochromat per singlet. Spectra are NumPy FFTs of those ADC samples. Here ADC means the sampled signal points, not an apparent diffusion coefficient. Analytical singlets are a numerical check and are not drawn.

## Run

Python 3.12. Install the CPU build of PyTorch first so pip does not pull the CUDA wheel, then the remaining pins:

```bash
python -m venv .venv
source .venv/bin/activate
pip install "torch==2.15.0+cpu" --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python scripts/run_fid_spectrum_demo.py --seed 42
python scripts/run_frequency_encoding_demo.py --seed 42
python scripts/run_chemical_shift_displacement_demo.py --seed 42
python scripts/run_slice_selection_demo.py --seed 42
python scripts/run_phase_encoding_demo.py --seed 42
python scripts/run_2d_reconstruction_demo.py --seed 42
python scripts/run_3d_encoding_demo.py --seed 42
python scripts/run_third_direction_demo.py --seed 42
python scripts/run_gradient_echo_te_demo.py --seed 42
python scripts/run_brain_kspace_artifacts_demo.py --seed 42
python scripts/run_same_spins_demo.py --seed 42
python scripts/run_bloch_equation_demo.py --seed 42
python scripts/run_epg_demo.py --seed 42
python scripts/run_steady_state_demo.py --seed 42
python scripts/run_spin_echo_t2_t2star_demo.py --seed 42
```

One entry lists these demos and runs them. `list` prints each demo, its command, its output directory, and its teaching topic. `run` calls that demo's existing simulation with seed 42. An unknown name exits with status 2 and prints the known names. `--out` writes a check copy. Without `--out`, `run` writes the directories below.

```bash
python scripts/run_teaching_demos.py list
python scripts/run_teaching_demos.py run fid_spectrum --seed 42
python scripts/run_teaching_demos.py run --all --seed 42
```

The notes are in [docs/teaching-demos.md](docs/teaching-demos.md). The agent skill is [.cursor/skills/teaching-demos/SKILL.md](.cursor/skills/teaching-demos/SKILL.md).

Figures and `fid_spectrum.json` are written to `docs/demo_outputs/fid_spectrum/`. The copies in that directory are the seed-42 outputs of that command.

Figures and `frequency_encoding.json` are written to `docs/demo_outputs/frequency_encoding/`. The copies in that directory are the seed-42 outputs of that command.

Figures and `chemical_shift_displacement.json` are written to `docs/demo_outputs/chemical_shift_displacement/`. The copies in that directory are the seed-42 outputs of that command.

Figures and `slice_selection.json` are written to `docs/demo_outputs/slice_selection/`. The copies in that directory are the seed-42 outputs of that command.

Figures and `phase_encoding.json` are written to `docs/demo_outputs/phase_encoding/`. The copies in that directory are the seed-42 outputs of that command.

Figures and `reconstruction_2d.json` are written to `docs/demo_outputs/reconstruction_2d/`. The copies in that directory are the seed-42 outputs of that command.

Figures and `encoding_3d.json` are written to `docs/demo_outputs/encoding_3d/`. The copies in that directory are the seed-42 outputs of that command.

Figures and `third_direction.json` are written to `docs/demo_outputs/third_direction/`. The copies in that directory are the seed-42 outputs of that command.

Figures and `gradient_echo_te.json` are written to `docs/demo_outputs/gradient_echo_te/`. The copies in that directory are the seed-42 outputs of that command.

Figures and `brain_kspace_artifacts.json` are written to `docs/demo_outputs/brain_kspace_artifacts/`. The copies in that directory are the seed-42 outputs of that command.

Figures and `same_spins.json` are written to `docs/demo_outputs/same_spins/`. The copies in that directory are the seed-42 outputs of that command.

Figures and `bloch_equation.json` are written to `docs/demo_outputs/bloch_equation/`. The copies in that directory are the seed-42 outputs of that command.

Figures and `epg_echo_train.json` are written to `docs/demo_outputs/epg_echo_train/`. The copies in that directory are the seed-42 outputs of that command.

```bash
pip install pytest
pytest tests/ -q
```

## Field and peaks

B0 = 3.0 T, γ/(2π) = 42.576 MHz/T, f0 = 127.728 MHz. Water at 4.70 ppm is 0 Hz.

| Peak | ppm | Δf (Hz) | PD | T2 (ms) |
|------|-----|---------|----|---------|
| water | 4.70 | 0 | 1.00 | 150 |
| lipid –CH₂ | 1.30 | −434.3 | 0.25 | 80 |
| NAA | 2.01 | −343.6 | 0.12 | 200 |
| Cr | 3.03 | −213.3 | 0.08 | 150 |

Choline (~3.22 ppm) is omitted. At 3 T, Cr and Cho are only about 24 Hz apart and would look like a fake clinical brain spectrum.

PD and T2 in the table are the values used by the simulation.

## Frequency axis

MRzero's per-isochromat `B0` is an off-resonance in Hz, not tesla. The FFT uses `exp(−i 2π B0 t)`, which peaks at −B0 on `fftfreq`. Each isochromat's MRzero `B0` is set to `−Δf`, so the line appears at the chemical-shift offset from water. The axis is not flipped to match a scanner display. ppm→Hz uses the 3.0 T field above. Default spectra have no apodization and no zero-filling.

## Figures

Set A uses dwell 0.5 ms, N = 512, Tacq = 256 ms, SW = ±1000 Hz.

- F1 `fid_time_multipeak_setA.png` — real, imaginary, and magnitude FID
- F2 `fid_spectrum_setA.png` — FFT of that FID
- F3 `fid_spectrum_sw_compare.png` — SW ±1000 / ±500 / ±250 Hz on a shared ±1000 Hz axis. At ±250 Hz, lipid aliases from −434.3 Hz to +65.7 Hz and NAA from −343.6 Hz to +156.4 Hz
- F4 `fid_spectrum_acqdelay.png` — acquisition delay 0.5 / 5 / 20 ms after a 90°-only pulse. This interval is not TE. Real and imaginary parts are uncorrected phase; the magnitude changes much less. Y-axis scales are not shared
- F5 `fid_spectrum_flipangle.png` — flip 30 / 60 / 90° from thermal equilibrium. Peak height scales with sin α
- F6 `fid_spectrum_spin_echo.png` — spin echo at TE = 2τ = 20 / 40 / 80 ms, with both the 90° and the 180° pulse. The ADC window is short (n_adc = 64, 8 ms) so TE = 20 ms can be centered. Metabolite peaks are less resolved than set A

Notes on the builders and the simulation limits are in [docs/fid-spectrum.md](docs/fid-spectrum.md).

## Frequency encoding

Same field as the FID demo. Every rod is water at 4.70 ppm = 0 Hz. A 90° hard pulse is followed by a readout prephaser and a readout plateau. The prephaser centers the echo in the ADC window. The main acquisition uses FOV = 16 cm, N = 128, dwell = 20 µs (pixel bandwidth 390.625 Hz/pixel). Doubling the dwell to 40 µs keeps the same gradient and halves the FOV to 8 cm.

- F1 `frequency_encoding_sequence.png` — RF, readout prephaser, readout plateau, ADC, and k_x(t)
- F2 `frequency_encoding_freq_to_position.png` — f = (γ/2π)|G| x, prescribed rods and the 16 cm projection
- F3 `frequency_encoding_kspace.png` — 1D k-space and the FFT projection, rods at −4, 0, and +3 cm
- F4 `frequency_encoding_fov_pixel_bw.png` — same |G|, dwell 20 µs (FOV 16 cm, 390.625 Hz/pixel) and 40 µs (FOV 8 cm, 195.3125 Hz/pixel). A rod at +6.0 cm wraps to −2.0 cm
- F5 `frequency_encoding_spatial_alias.png` — a rod at +10.0 cm appears at −6.0 cm

Notes on the gradient sign, the FOV formula, and how this wrap compares with spectral aliasing are in [docs/frequency-encoding.md](docs/frequency-encoding.md).

## Chemical-shift displacement

Same field and the same readout as the frequency-encoding demo. Water (4.70 ppm = 0 Hz) and lipid –CH₂ (1.30 ppm, Δf = −434.2752 Hz) share a prescribed x. The plateau is Gx = −|G|, and each isochromat's MRzero B0 is −Δf, so the reconstructed position is x = x_true + Δf / ((γ/2π)|G|). Lipid Δf is negative, so the lipid peak lies toward −x.

The main acquisition uses FOV = 16 cm, dwell = 90 µs, N = 128 (|G| = 1.6311 mT/m, pixel bandwidth 86.806 Hz/pixel). Lipid is reconstructed 5 pixels, −0.625 cm, from the water peak at the same x. Doubling N to 256 at the same dwell and the same FOV keeps |G| and that shift in cm, and doubles the shift to 10 pixels.

- F1 `chemical_shift_sequence.png` — RF, readout prephaser, readout plateau, ADC, and k_x(t)
- F2 `chemical_shift_projection.png` — water and lipid at 0.0 cm and at +3.0 cm
- F3 `chemical_shift_pixel_bw.png` — N = 128 and N = 256, same |G|. The centimetre shift is unchanged; the pixel count doubles

The prephaser centers k-space in the ADC window. That interval is not an echo time. Notes on the sign, the two formulas, and the 10 µm peak check are in [docs/chemical-shift-displacement.md](docs/chemical-shift-displacement.md).

## Slice selection

Same field. A line of water isochromats runs from −25 mm to +25 mm along z, PD = 1, T2 = 150 ms. A 90° truncated sinc (time–bandwidth product 4, duration 2.56 ms) is played with a slice-select gradient. BW_rf = 4 / 2.56 ms = 1562.5 Hz is the full width of the rectangular spectrum of the infinite sinc the pulse samples (`numpy.sinc`). The plateau is |Gz| = 3.6699 mT/m, and the nominal thickness is Δz = BW_rf / ((γ/2π)|Gz|) = 10 mm. The simulated full width at half the central |Mxy| is 10.042 mm. A second acquisition uses the same sinc and twice that |Gz|, and the FWHM falls to 5.021 mm.

The lobe after the plateau is the slice-select rephaser. Its area is −½ the slice-select area, which is the moment from the RF center through the falling ramp. k_z at the ADC equals k_z at the RF center. That interval is not an echo time.

- F1 `slice_selection_sequence.png` — sinc, Gz, ADC, and k_z(t)
- F2 `slice_selection_profile.png` — |Mxy| along z, nominal width 10 mm
- F3 `slice_selection_thickness.png` — the same sinc at |Gz| and at 2|Gz|

The bandwidth definition, the 0.15 mm FWHM check, and the rephaser moment are in [docs/slice-selection.md](docs/slice-selection.md).

## Phase encoding

Same field. The phantom is water on a 2.5 mm lattice: a disk (center −5.0 cm, −2.0 cm, radius 1.25 cm, PD 1.00, 81 isochromats), an ellipse (center +4.0 cm, +1.5 cm, semi-axes 1.20 cm and 1.75 cm, PD 0.55, 103 isochromats), and a bar (center +0.5 cm, +6.0 cm, 4.0 cm by 1.5 cm, PD 0.80, 119 isochromats). A second disk (center +6.5 cm, +10.0 cm, radius 1.0 cm, PD 0.70, 49 isochromats) sits outside the phase-encode field of view. Every isochromat is water at 4.70 ppm = 0 Hz. T2 = 150 ms. T1 = 1.0 s is a placeholder.

A 90° hard pulse is followed by a phase-encode blip, the readout prephaser, and the readout plateau. The blip area is ky = (γ/2π) ∫ Gy dt, and the next excitation uses the next ky. The acquisition is 32 lines by 32 samples, FOV 16 cm by 16 cm, dwell 20 µs. |Gx| = 7.3398 mT/m, the same plateau magnitude as the frequency-encoding demo, because the dwell and FOV_x match. Readout pixel bandwidth is 1562.5 Hz/pixel. Δx = FOV_x / Nx = 5.0 mm. Δy = FOV_y / Ny = 5.0 mm. Δky = −6.25 1/m, so the first blip is Gy = +16.2524 mT/m at ky = +96.875 1/m and the last is the opposite sign.

The plateau is Gx = −|Gx|. ky runs from +(Ny/2 − 1/2)/FOV_y down to the opposite sign, so a positive y lands on positive y with the same fftfreq axis as the readout. FOV_y = 1/|Δky|. One ky line does not resolve y. The phase of a water isochromat at x = 0 is −2π ky y. A 15 s wait after each readout returns the next excitation to equilibrium. That wait is not an echo time, and the prephaser only centers kx.

Halving FOV_y to 8 cm doubles |Δky| to 12.5 1/m and halves Δy to 2.5 mm. |Gx| is unchanged. The bar at y = +6.0 cm then wraps to y = −2.0 cm and stays at x = +0.5 cm. The disk at y = +10.0 cm wraps to y = −6.0 cm and stays at x = +6.5 cm.

- F1 `phase_encoding_sequence.png` — RF, the phase-encode steps, readout prephaser and plateau, ADC, and kx, ky. The flat ky is the blip area.
- F2 `phase_encoding_kspace_lines.png` — 1 line, 8 lines, and all 32 lines, from +ky toward −ky
- F3 `phase_encoding_fov_wrap.png` — FOV_y = 16 cm and 8 cm. The bar wraps; Δy goes from 5.0 mm to 2.5 mm
- F4 `phase_encoding_alias.png` — y = +10.0 cm wraps to −6.0 cm; x stays +6.5 cm
- F5 `phase_encoding_phase.png` — phase = −2π ky y for two isochromats, and played ky against the blip area

The magnitude images are the 2D FFT of the Cartesian samples, with no apodization and no zero-filling. The sign, the FOV formula, and the position check are in [docs/phase-encoding.md](docs/phase-encoding.md).

## Two-dimensional reconstruction

Same field and the same 32×32 Cartesian plane. The image is `fftshift(fft2)` of that ADC matrix, with no apodization and no zero-filling. Δx = Δy = FOV/N = 5.0 mm.

Two more acquisitions keep the 16 cm field of view, the 20 µs dwell, and |Gx| = 7.3398 mT/m, and change the matrix. 16×16 has a 10.0 mm pixel and the outer sample at 46.875 1/m. 64×64 has a 2.5 mm pixel and the outer sample at 196.875 1/m. Readout pixel bandwidth is 3125, 1562.5, and 781.25 Hz/pixel. The unapodized point-spread function of one water isochromat at the origin has its first null at one acquired pixel. The half-maximum widths are 12.084 mm, 6.036 mm, and 3.017 mm.

Zero-filling the 32×32 samples onto a 64×64 grid makes the displayed pixel 2.5 mm and leaves the null at 5.0 mm. At 2.5 mm that kernel is still 0.637 of its peak, where the 64×64 acquisition is already at its null. The complex values on the original pixels match the native image to roundoff. Zero-filling does not increase spatial resolution.

二维重建：k 空间平面怎样变成图像

- F1 `reconstruction_2d_transform.png` — k-space, the readout FFT, and the 2D FFT of the 32×32 plane
- F2 `reconstruction_2d_matrix.png` — 16×16, 32×32, and 64×64 at one field of view. The bracket is one pixel
- F3 `reconstruction_2d_zerofill.png` — acquired 32×32, the same samples zero-filled to 64×64, and an acquired 64×64. FWHM 6.036 mm and 3.017 mm

The phantom, the null, and the zero-fill check are in [docs/reconstruction-2d.md](docs/reconstruction-2d.md).

## Three-dimensional encoding

Same field, the same readout, and the same disk, ellipse, and bar. Each shape keeps its x and y. Every isochromat of a shape sits at one z: the disk at −4 cm, the ellipse at 0, the bar at +4 cm. The shape has no thickness. A ky loop with no Gz blip is the plane from the two-dimensional chain. Its 2D FFT shows all three shapes. z is not resolved.

Gy and Gz play in one block before the prephaser. The shared blip is 280 µs, so the readout stays where it is in the 2D sequence. |Gx| = 7.3398 mT/m. The first Gy step is 16.2524 mT/m. The first Gz step is 2.4466 mT/m, a 140 µs blip stretched to 280 µs. Δky = Δkz = −6.25 1/m. Nz = 8, so the outer |kz| is 21.875 1/m and Δz = FOV_z / Nz = 2.0 cm. That is the Fourier pixel along z. 256 excitations fill the volume. The image is `fftshift(fftn)`, with no apodization and no zero-filling. Displayed partitions are divided by Nz.

The volume model error is 1.66×10⁻⁶. The peak of the 3D FFT is 8.000003 times the peak of one plane's 2D FFT. The disk, ellipse, and bar land on z = −4, 0, and +4 cm, with 0.999956, 0.997890, and 0.999897 of their window energy on that partition. Phase versus kz at x = y = 0 follows −2π kz z to 1.87×10⁻⁵ rad, and it does not change with ky.

Δz is not a slice thickness. There is no slice gap: an empty partition is a z with no water. Aliasing along z is not measured. Those questions belong to the following article 「第三方向上的分辨和混叠：多层二维与三维容积」.

三维编码：两个相位编码方向上的体积

- F1 `encoding_3d_sequence.png` — one excitation, and the line, the plane, and the volume
- F2 `encoding_3d_kspace.png` — the kz = 0 plane and the eight measured kx–ky planes
- F3 `encoding_3d_slices.png` — the unresolved plane, the partition peaks, and the eight partitions
- F4 `encoding_3d_plane_is_not_a_slice.png` — two kz planes still show every shape; the 3D FFT separates z

The phantom, the blips, and the limits are in [docs/encoding-3d.md](docs/encoding-3d.md).

## Third direction: slice gap and aliasing

The previous volume had no thickness, no slice gap, and no spin outside FOV_z. This demo keeps the disk, the ellipse, and the bar in x and y and gives each three planes, at its center and at ±2.5 mm. The extent is 5.0 mm from the first plane to the last. It is not a filled slab. A fourth disk, radius 1.0 cm, PD 0.70, sits at (x, y) = (+6.0, −5.0) cm on one plane at z = −50 mm.

Multislice 2D plays the slice-selection sinc, time–bandwidth product 4, duration 2.56 ms, no apodization. |Gz| = 3.6699 mT/m, so the nominal thickness is BW_rf / ((γ/2π)|Gz|) = 10.0 mm. Slice centers are −20, 0, and +20 mm. The gap, spacing minus that thickness, is 10.0 mm. A slice at z_s sets the RF frequency offset to Gz · z_s. The phase offset stays 0. The profile is the first ADC sample after the rephaser, one coil per isochromat. Its FWHM is 10.042 mm. The first sidelobe is 0.1725 of the center at 7.25 mm from the slice center. The bar's three planes lie in the gap between 0 and +20 mm. Their mean |Mxy| is 0.082 of the profile center on each neighboring slice. The 3D acquisition is the non-selective hard pulse and kz blip from the previous article, with FOV_z = 80 mm and Nz = 8. Δkz = −12.5 1/m. The first Gz step is 5.4083 mT/m. Δz = FOV_z / Nz = 10.0 mm is the Fourier pixel. The partition at +10 mm is inside the gap.

The centered profile puts 0.831 of its |Mxy| integral inside the nominal 10 mm and 0.118 inside the two adjacent gaps. On the images, the disk and the ellipse land on their slices with 0.995 and 0.991 of their window sums. The bar's multislice window sums split 14848 and 14846 between the slices at 0 and +20 mm. Its efficiency is 0.051 of the disk's. The volume puts the bar on the +10 mm partition, with 0.903 of its window sum there. The outside disk's 3D window sum is 0.999 of the way onto +30 mm, and its x and y stay at the prescription. Its multislice efficiency is 0.005 of the disk's, on the tail of the nearest slice. A neighbor-partition window sum from the thick disk is the Fourier kernel of planes that are not exactly on a bin. It is not a wrap. The multislice model error is 1.22×10⁻⁶. The volume model error is 9.69×10⁻⁷.

The prephaser centers kx. It is not an echo time. The 15 s wait is a recovery. It is not an echo time.

第三方向上的分辨和混叠：多层二维与三维容积

- F1 `third_direction_sequence.png` — the sinc and the hard-pulse kz blip, and where the slabs, the gap, and the wrap sit
- F2 `third_direction_profile_gap.png` — three shifted profiles, the gap, and |Mxy| on the prescribed planes
- F3 `third_direction_slices_vs_partitions.png` — the disk and the ellipse on their slices; the bar on the partition inside the gap
- F4 `third_direction_alias_z.png` — the outside disk at the +30 mm partition, and the multislice tail

The pulse, the gap, and the limits are in [docs/third-direction.md](docs/third-direction.md).

## Gradient echo and echo time

Same field and the same three water regions. The echo-timing line is one excitation, N = 48, dwell 20 µs, FOV 16 cm, |Gx| = 7.3398 mT/m, with every region at T2 = 150 ms. A centered prephaser puts kx = 0 at TE = 20.000 ms, between ADC samples 23 and 24. The ADC opens at 19.530 ms. The signal peak is sample 23. A shorter prephaser keeps that ADC start and moves the crossing to 19.760 ms, sample 11. The same ADC start with no prephaser has no kx = 0 crossing. |kx| grows from 12.5 1/m to 306.25 1/m, and the maximum is the first sample. That interval is an acquisition delay. It is not an echo time.

The images are 32×32, pixel 5.0 mm, readout pixel bandwidth 1562.5 Hz. Teaching T2 is 40 ms (disk), 80 ms (ellipse), and 200 ms (bar). From TE = 20 ms to 80 ms the region-mean ratios are 0.223130, 0.472362, and 0.740817, against exp(−ΔTE / T2). T2′ = 1e6 s and `spin_count` = 1. T2* was not simulated. There is no field map.

The spin echo plays a 180° hard pulse at TE/2 = 25 ms and returns kx to 0 at TE = 50 ms. Region means match the gradient echo to 1.000000. The spin-echo matrix is the negative of the gradient-echo matrix. An on-resonance isochromat at the origin has phase −π after the 180° and magnitude exp(−TE / T2). No off-resonance was present, so the 180° does not recover dephasing.

预相位和梯度回波：图像里的回波时间

- F1 `gradient_echo_te_sequence.png` — prephaser, readout, and kx. The star is kx = 0 at 20.000 ms
- F2 `gradient_echo_te_echo_vs_delay.png` — centered prephaser, shorter prephaser, and a delay with no prephaser
- F3 `gradient_echo_te_contrast.png` — TE = 20, 50, and 80 ms, and the region means
- F4 `gradient_echo_te_spin_echo.png` — the 180° at TE/2 and the two magnitude images

The times, the ratios, and the sign check are in [docs/gradient-echo-te.md](docs/gradient-echo-te.md).

## Brain k-space artifacts

Same field. The object is BrainWeb subject 04, axial slice 182, in-plane subsample 2: an educational digital phantom (Collins et al., NeuroImage 1998), not scanner data. The proton-density map is the sum of the white-matter, gray-matter, and CSF channels, on a 1 mm pixel. The acquisition image is 217×181, FOV 21.7 cm by 18.1 cm. |Gx| = 6.4882 mT/m. Outer |ky| and |kx| are 497.696 1/m and 497.238 1/m.

The brain samples are the discrete Fourier transform of that map on the pypulseq grid. They are not a simulated ADC. The image is `fftshift(fft2)` of those samples, with no apodization and no zero-filling. One water isochromat is simulated only to check the sequence. Its relative error against the phase model is 1.41×10⁻⁵.

Keeping the central 109×91 block leaves an undershoot of −0.085 (8.59% of the tissue step) at the left boundary, y = +2.6 cm, and a 10–90% width of 2.612 mm. The central 55×45 block widens that edge to 6.260 mm, with an undershoot of −0.071. Cutting only ky (55×181) widens the posterior edge from 1.768 mm to 3.584 mm. Cutting only kx (217×45) widens the left edge from 1.107 mm to 5.325 mm.

A 12.1 cm FOV_x keeps the 1.00 mm pixel and raises |Δkx| from 5.525 1/m to 8.264 1/m. The voxel at x = −7.10 cm wraps to x = +5.00 cm, a shift of 12.10 cm. Keeping every other ky line (109 of 217, including ky = 0) leaves a second copy 10.80 cm along y. Half of FOV_y is 10.85 cm.

Partial Fourier keeps 136 of 217 ky lines (fraction 0.627), dropping the high positive ky. Zero-fill widens the posterior edge from 1.768 mm to 2.722 mm. Conjugate fill and homodyne return this real-valued map, with maximum absolute errors 1.57×10⁻¹⁵ and 1.58×10⁻¹². A Hamming window on the 109×91 block lowers the ripple from 0.222 to 0.114 and widens the 10–90% edge from 2.612 mm to 4.954 mm. A 15.1 cm FOV_y keeps the 1.00 mm pixel and raises |Δky| from 4.608 1/m to 6.623 1/m. The voxel at y = +9.10 cm wraps to y = −6.00 cm, a shift of −15.10 cm. A variable-density ky mask (seed 42, 93 of 217 lines) leaves an RMS of 0.052 on tissue with PD above 0.2. Readout translation of amplitude 6.0 mm and period 7 line spacings puts ghosts 3.10 cm apart along y. One sample, at ky = −32.258 1/m and kx = −27.624 1/m, increased by 0.16, makes diagonal stripes with periods 36.200 mm along x and 31.000 mm along y. Interference at Δf = −11049.7 Hz, with a phase that changes across ky, makes a line at x = +4.00 cm.

k 空间伪影：截断、部分傅里叶、加窗、卷褶、鬼影、尖峰和拉链

- F1 `brain_kspace_reference.png` — the three channels, the proton-density map, the full k-space, and the reconstruction
- F2 `brain_kspace_truncation.png` — 109×91 and 55×45, with the boundary profile
- F3 `brain_kspace_directional.png` — ky only, and kx only
- F4 `brain_kspace_aliasing.png` — FOV_x = 12.1 cm, and the wrapped voxel
- F5 `brain_kspace_replicas.png` — 109 of 217 ky lines, and the second copy
- F6 `brain_kspace_partial_fourier.png` — 136 of 217 ky lines, zero-fill, and homodyne
- F7 `brain_kspace_window.png` — Hamming window on the 109×91 block
- F8 `brain_kspace_phase_wrap.png` — FOV_y = 15.1 cm, and the wrapped voxel
- F9 `brain_kspace_incoherent.png` — variable-density ky mask, 93 of 217 lines
- F10 `brain_kspace_motion.png` — periodic readout translation, ghosts 3.10 cm apart
- F11 `brain_kspace_spike.png` — one corrupted sample, and the diagonal stripes
- F12 `brain_kspace_zipper.png` — one readout frequency, and the line at x = +4.00 cm

The measured matrix sizes, fields of view, outer |k|, profile values, and wrap distances are in [docs/brain-kspace-artifacts.md](docs/brain-kspace-artifacts.md).

## Same spins: spectrum, projection, image

One list of spins. The disk, ellipse, and bar keep their phase-encoding positions, PD, and T2, and the z values from the 3D encoding demo. Every isochromat is water at 4.70 ppm = 0 Hz. 303 isochromats, PD sum 232.85. The spectrum, the 1D projection, the 2D image, and the 3D partitions are four acquisitions of that list.

The spectrum has no gradient. Its ADC is the FID set-A window, N = 512, dwell 0.5 ms, so the line can be seen. The peak is at 0 Hz. The bins above 1% of the peak run from −105.5 Hz to +105.5 Hz. The bin nearest −434.3 Hz is 2.65×10⁻³ of the peak. That dwell is not the imaging dwell.

The projection, the 2D image, and the 3D partitions share the imaging readout: dwell 20 µs, FOV 16 cm, N = 32, |Gx| = 7.3398 mT/m, pixel bandwidth 1562.5 Hz. The projection has no Gy and no Gz. The 2D image adds ky and does not resolve z. The 3D partitions add kz. Δz = 2.0 cm. The disk, ellipse, and bar land on −4, 0, and +4 cm, with 0.999956, 0.997890, and 0.999897 of their window energy on that partition. Projection and 2D centers of mass agree in x to 87.5 µm. The prephaser centers kx. It is not an echo time.

同一组自旋：从频谱、投影到图像

- F1 `same_spins_four_views.png` — 频谱, 一维投影, 二维图像, 三维分区
- F2 `same_spins_object.png` — the shared spins and the parameters that stay fixed
- F3 `same_spins_spectrum.png` — the decay and the line at 0 Hz
- F4 `same_spins_projection.png` — Gx only, the three shapes on the x axis
- F5 `same_spins_images.png` — the plane and the eight partitions

The parameters, the shared readout, and the committed numbers are in [docs/same-spins.md](docs/same-spins.md).

## Bloch equation: RF flip, relaxation, and the FID

Same field. One water isochromat at the origin, PD = 1. T1 = 1.0 s and T2 = 150 ms are teaching values, not measured tissue values. A 200 µs hard pulse is followed by the set-A ADC, with no gradient. The 90° pulse is 1250 Hz. The 30° pulse is 416.667 Hz.

With one instantaneous rotation at the pulse center, 90° leaves Mz = 0 and |Mxy| = 1. 30° leaves Mz = 0.866025 and |Mxy| = 0.500000. The RF figure splits the same hard pulse into 40 sub-pulses so the My–Mz path can be drawn. After that drawing, 90° ends at Mz = 0.000485 and |Mxy| = 0.999377.

The first 90° ADC sample is 0.997536, 0.370 ms after the RF center. The spectrum peaks at 0 Hz. The sample nearest T2 = 150 ms has |ADC| = 0.368198. Over 4.0 s, Mz after 90° returns toward 1. The sample nearest T1 = 1.0 s has Mz = 0.628468. T2* was not simulated. This demo does not use EPG, an echo train, a stimulated echo, or a steady state.

Bloch 方程：射频翻转、弛豫和自由感应衰减

- F1 `bloch_sequence.png` — the hard pulse and the FID window
- F2 `bloch_rf_flip.png` — 90° and 30° in the My–Mz plane
- F3 `bloch_relaxation.png` — T1 recovery of Mz and T2 decay of |ADC|
- F4 `bloch_fid_spectrum.png` — the 90° FID and the line at 0 Hz

The teaching values, the committed numbers, and the limits are in [docs/bloch-equation.md](docs/bloch-equation.md).

## Extended phase graphs: stimulated echoes and CPMG trains

Same field. Teaching T1 = 1.0 s and T2 = 150 ms, not measured tissue values. PD = 1. Starts from equilibrium. Seed 42. The EPG uses the Weigel 2015 F+, F−, Z convention. The Bloch check uses 64 water isochromats on 16 cm. Each interval plays one spoiler cycle.

A 90°–90°–90° train with τ = 20 ms and TM = 200 ms forms a spin echo of 0.382964 and a stimulated echo of 0.263070. The Bloch ensemble matches those amplitudes with max_abs_diff 1.257×10⁻⁵ and 9.081×10⁻⁶. During TM, |Z1| follows T1 and |F+_1| follows T2.

A CPMG train of 16 echoes, ESP = 20 ms, with 180° refocusing matches exp(−t/T2) to 2.776×10⁻¹⁶. The first echo is 0.875173 and the last is 0.118442. With 120° or 90° refocusing the early echoes oscillate, and the last echoes are 0.133789 and 0.140177. This demo does not use a B1+ map, a slice profile, or diffusion.

扩展相位图：受激回波、回波链和纵向存储

- F1 `epg_diagram_states.png` — RF mixing, the gradient shift, and the stored pathway
- F2 `epg_stimulated_echo.png` — T1 storage, T2 decay, and the two echoes
- F3 `epg_cpmg_echo_train.png` — 180°, 120°, and 90° trains against exp(−t/T2)
- F4 `epg_state_heatmap.png` — |F+_k| and |Z_k| of the 120° train

The ensemble, the committed numbers, and the limits are in [docs/epg-echo-train.md](docs/epg-echo-train.md).

## Steady state under repeated excitation

The next demo uses pypulseq and MRzero-Core to repeat an ideally spoiled
gradient echo. With the same 60° pulse, TR = 40 ms and 200 ms leave different
amounts of longitudinal recovery. Both echo trains fall from the first echo
and settle. A simulated 1° flip-angle sweep marks its maximum at 16° and 35°,
respectively. Chinese labels identify RF pulses, TR, acquisition, recovery,
and the curves to follow. A supported Chinese font is required (Microsoft
YaHei on Windows, or `fonts-noto-cjk` on Ubuntu).

Figures and `steady_state.json` are written to `docs/demo_outputs/steady_state/`.
The teaching values, simulation assumptions, checked numbers, and Windows
commands are in [docs/steady-state.md](docs/steady-state.md). This is a teaching
simulation, not a clinical tool or scanner measurement. The article URL is
empty until an article is published.

## Spin echoes and gradient echoes: T2 and T2*

The same weighted isochromats are acquired with a gradient echo and a spin
echo. Turning on a static Lorentzian frequency spread makes the gradient-echo
envelope follow T2*, while an ideal 180° refocuses the reversible phase spread
at TE. Without that spread both echo amplitudes follow T2. Three Chinese-labeled
figures show the sequence and magnetization on one timeline, the phase vectors,
and independent acquisitions at several TEs. Finite-ensemble and continuous
distribution checks accompany the figures in JSON.

Figures and `spin_echo_t2_t2star.json` are in
`docs/demo_outputs/spin_echo_t2_t2star/`. See
[the demo notes](docs/spin-echo-t2-t2star.md) for reproduction, checked numbers
and teaching limits. This is a teaching simulation, not a scanner measurement.

## References

- Pulseq: Layton et al., Magnetic Resonance in Medicine, 2017. https://doi.org/10.1002/mrm.26235
- PyPulseq: Ravi et al., Journal of Open Source Software, 2019. https://doi.org/10.21105/joss.01725
- MRzero: Loktyushin et al., Magnetic Resonance in Medicine, 2021. https://doi.org/10.1002/mrm.28727
- BrainWeb phantom: Collins et al., IEEE Transactions on Medical Imaging, 1998. https://doi.org/10.1109/42.712135
- Extended phase graphs: Weigel, Journal of Magnetic Resonance Imaging, 2015. https://doi.org/10.1002/jmri.24619

## License

This repository is MIT. See [LICENSE](LICENSE).

The MRzero-Core dependency is AGPL-3.0. Using or distributing this demo together with MRzero-Core is subject to that license.
