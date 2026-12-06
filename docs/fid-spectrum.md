# Frequencies in a free-induction decay

Sampling, aliasing, chemical shift, acquisition delay, spin echo, and flip angle.

自由感应衰减里的频率：采样、混叠和化学位移

## What is plotted

- Sequence: pypulseq hard-pulse pulse-acquire, and a hard-pulse spin echo for the TE figure. No imaging gradients.
- Samples: MRzero-Core `isochromat_sim` ADC points, one isochromat per singlet (water, lipid –CH₂, NAA, Cr).
- Spectra: NumPy FFT of those ADC samples. No apodization and no zero-filling.
- The sum of analytical singlets is a check only. It is not drawn, conjugated, or used to flip the frequency axis.
- ADC means the sampled signal points, not an apparent diffusion coefficient.

## Field and peaks (3.0 T)

B0 = 3.0 T, γ/(2π) = 42.576 MHz/T, f₀ = 127.728 MHz. Water at 4.70 ppm is 0 Hz.

MRzero `B0` is the rotating-frame offset in Hz, not tesla. A term `exp(−i 2π B0 t)` peaks at −B0 on the `fftfreq` axis. Each isochromat's MRzero `B0` is set to `−Δf`, so the line appears at the chemical-shift offset Δf from water. The axis is not flipped to look like a scanner display. ppm→Hz uses this 3.0 T field; it does not use a 1.5 T system default.

| Peak | ppm | Δf (Hz) | relative PD | T2 (ms) |
|------|-----|---------|-------------|---------|
| water | 4.70 | 0 | 1.00 | 150 |
| lipid –CH₂ | 1.30 | −434.3 | 0.25 | 80 |
| NAA | 2.01 | −343.6 | 0.12 | 200 |
| Cr | 3.03 | −213.3 | 0.08 | 150 |

Choline (~3.22 ppm) is omitted. At 3 T, Cr and Cho are only about 24 Hz apart and would look like a fake clinical brain spectrum. PD and T2 above are the prescribed values used by the simulation.

## Figures (seed 42)

```bash
python scripts/run_fid_spectrum_demo.py --seed 42
```

Outputs under `docs/demo_outputs/fid_spectrum/`:

- **F1** `fid_time_multipeak_setA.png` — set A FID (dwell 0.5 ms, N=512, Tacq=256 ms, SW=±1000 Hz), real / imaginary / magnitude
- **F2** `fid_spectrum_setA.png` — FFT of the same FID
- **F3** `fid_spectrum_sw_compare.png` — SW ±1000 / ±500 / ±250 Hz on a shared ±1000 Hz axis. At ±250 Hz, lipid aliases from −434.3 Hz to +65.7 Hz and NAA from −343.6 Hz to +156.4 Hz
- **F4** `fid_spectrum_acqdelay.png` — acquisition delays 0.5 / 5 / 20 ms after a 90°-only pulse (not TE). Real and imaginary parts are uncorrected phase. Magnitude changes much less. Y-axis scales are not shared
- **F5** `fid_spectrum_flipangle.png` — 30° / 60° / 90° from thermal equilibrium; water-peak height scales with sin α
- **F6** `fid_spectrum_spin_echo.png` — 90° and 180°, TE=2τ at 20 / 40 / 80 ms. The ADC window is short (n_adc=64, adc_duration=8 ms) so TE=20 ms can be centered. Metabolite peaks are less resolved than set A.

## Builders

- No-delay cases call `free_induction_decay`.
- Acquisition delay calls `pulse_acquire`. That delay is the RF-to-ADC interval. It is not TE.
- The spin echo calls `pulse_acquire_spin_echo` (hard pulses, TE=2τ).

## Limits

`samples_onres=1` imports each RF as an instantaneous rotation at the pulse center. `spin_count=1` and T2′ = 1e6 s mean each line is broadened only by its T2 and the finite ADC window. This demo has no spatial encoding.
