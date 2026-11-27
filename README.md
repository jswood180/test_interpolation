# test_interpolation: tremor-driven super-resolution for the MLX90640 and FLIR Lepton (simulation)

A Python simulation prototype that asks one question: **can small motion of a
handheld MLX90640 (32 x 24 thermopile array) be used for multi-frame
super-resolution, the "move the sensor while shooting" trick behind FLIR
UltraMax?** It simulates the sensor, the hand motion and a gyro, registers the
frames, reconstructs a 2x image and measures how much of any improvement is real
super-resolution rather than noise averaging or a sharpening prior.

Simulation only: no hardware I/O, no deep learning, no OpenCV. The research
behind the design, with sources, is in [docs/RESEARCH.md](docs/RESEARCH.md). All
numbers below come from [docs/results/results.md](docs/results/results.md).

![Demo montage](docs/results/demo_montage.png)

## How the technique works

1. **Sub-pixel diversity.** If the camera moves by a fraction of a pixel between
   frames, each frame samples the scene at slightly different positions. Many
   such frames together sample the scene more densely than one frame.
2. **Registration.** The shift of every frame must be known to a small fraction
   of a pixel. Here it comes from the images (upsampled phase correlation, then
   masked Gauss-Newton), from an integrated gyro, or from a hybrid of both, which
   also estimates the gyro bias and the camera-gyro time offset.
3. **Reconstruction.** A forward model `y_k = D_k B S_k x + n` (shift, optics
   blur and pixel box, then the MLX90640 chess-pattern subpage mask) is inverted
   on a 2x grid. The main method is robust MAP with a bilateral-total-variation
   prior (Farsiu et al. 2004) solved with L-BFGS-B. Baselines: single-frame
   bicubic, the registered multi-frame average (denoising only), normalized
   convolution and iterative back-projection.
4. **The catch.** The MLX90640 has huge pixels: about 0.54 px/deg (BAB, 55 deg)
   or 0.20 px/deg (BAA, 110 deg) horizontally. Physiological tremor is about
   0.1 deg at 8-12 Hz. If every pixel integrates over the full subpage period
   (125 ms at 8 Hz), the tremor averages out into blur inside each exposure.
   The datasheet does not say how the pixels are timed, so the simulator also
   has a "staggered" mode in which each pixel samples its own instant (see
   below).

### What is simulated

- **Scenes** on an 8x canvas in deg C: a resolution chart (slanted edge, bar
  groups at 0.4-0.9 cycles per LR pixel, hot spots), two people with a mug, a
  smooth random texture and text.
- **Motion**: tremor (8-12 Hz) plus slow drift (default 0.2 deg RMS), optional
  deliberate circular wobble, converted to pixel shift with `f_px tan(theta)`.
  A vibration motor (tens to hundreds of Hz) is not modeled; under the
  full-exposure model it would act like large fast tremor (blur), not like the
  slow wobble.
- **Sensor**: exact box integration plus a Gaussian PSF (sigma 0.4 px by
  default; the real PSF is unpublished), motion within each exposure, chess
  subpages exposed at alternating times, NETD from the datasheet scaled by the
  square root of the refresh rate, fixed-pattern offsets, dead pixels (4, the
  datasheet maximum, in the benchmark) and quantization.
- **Exposure timing** (`SensorConfig.exposure`, an assumption either way):
  `"full"` (default), every pixel integrates over the whole subpage period, so
  fast motion becomes blur; or `"staggered"`, the pixels are converted one after
  another in readout order over 1/384 of the period each, so each pixel sees its
  own pose (per-pixel jitter, like a rolling shutter).
- **Gyro**: 400 Hz, 0.007 deg/s/sqrt(Hz) white noise, a random 0.05-1 deg/s bias
  and a 10 ms camera-gyro offset (typical consumer-IMU assumptions).
- **Inverse-crime guard**: the simulator (8x canvas, integral image) and the
  reconstruction operator (separable erf weights on the 2x grid) are separate
  implementations, and the PSF sweep runs with a deliberately wrong assumed PSF.

### How the gain is measured

Every reconstruction is scored against the box-averaged ground truth on the same
grid. PSNR, SSIM, slanted-edge MTF and bar-group resolvability are reported, but
BTV's edge-preserving prior raises all of them even with no motion at all, so the
conclusions rest on paired controls:

- **Registered average**: multi-frame averaging at the native resolution. The
  step from bicubic to this baseline is pure denoising.
- **Still twin**: the same BTV reconstruction run on a twin capture with the
  same seed, noise and fixed pattern but **no motion**. With no motion there is
  no sub-pixel information, so whatever BTV gains here comes from its prior and
  from deconvolving the PSF. `motion dB` = BTV minus the still twin: the total
  effect of the motion, including blur.
- **No-spread twin**: a twin with the same motion *within* every exposure (the
  same blur or jitter) but with each subpage's mean pose removed, so there is no
  sub-pixel spread between subpages. `spread dB` = BTV minus this twin: the
  effect of the spread, the only part that can be super-resolution. BTV runs on
  the *estimated* shifts while the twin needs no registration, so `spread dB`
  also contains the (small) registration error; results.md also lists the
  like-for-like version with BTV on the true shifts (`spread dB true`,
  `ΔHF spread true`).
- **High-band fidelity** (`HF`): `1 - |H(x - truth)|^2 / |H truth|^2` where `H`
  keeps only frequencies above the sensor's Nyquist (1 = that detail recovered
  exactly, 0 = none, negative = wrong detail). Misplaced or aliased detail lowers
  it, but a prior that suits the scene already scores above 0 with no motion
  (the still twin reaches 0.13-0.14 on the chart and 0.63-0.68 on the people
  scene), so it is used only as a difference: `ΔHF spread` = HF(BTV) minus
  HF(no-spread twin). PSNR can rise without any gain in HF (see below), so a
  result counts as super-resolution here only when `ΔHF spread` is
  significantly positive.
- **Significance** (one criterion everywhere): every difference above is
  computed per seed against the twin with the same seed, and it is called
  significant (marked † here and in results.md) when its mean exceeds two
  standard errors, |mean| > 2 std / √n with n = 5 seeds. Significant is not the
  same as large: some significant HF changes are only a few hundredths, against
  0.44 for the best case, and the sizes are given with each claim.

## Results and conclusions

From [docs/results/results.md](docs/results/results.md): 690 simulated cases,
5 seeds each, K = 16 subpages at 8 Hz (2 s), 2x output, gyro-hybrid
registration, full-exposure model unless stated otherwise. Values are mean ± std
over seeds. **BTV is given the true PSF, NETD and fixed-pattern sigma** (except
in the PSF sweep), and its regularization defaults were tuned on the chart, so
these are best-case numbers for the reconstruction.

Chart scene, full-exposure model:

| variant | motion | spread px | blur px | PSNR BTV still | PSNR BTV no-spread | PSNR BTV | motion dB | spread dB | ΔHF spread | ΔHF spread true | HF still → BTV |
|---|---|---|---|---|---|---|---|---|---|---|---|
| BAB | tremor 0.1 deg, no drift | 0.01 | 0.08 | 26.15 | 26.19 | 26.32 | 0.16 ± 0.19 | 0.13 ± 0.18 | -0.03 ± 0.02† | -0.03 ± 0.02† | 0.13 → 0.10 |
| BAB | tremor 0.1 deg (+ drift) | 0.17 | 0.08 | 26.15 | 26.19 | 26.84 | 0.68 ± 0.45† | 0.64 ± 0.47† | 0.04 ± 0.07 | 0.04 ± 0.06 | 0.13 → 0.17 |
| BAB | tremor 1 deg | 0.22 | 0.80 | 26.15 | 23.11 | 23.74 | -2.42 ± 0.38† | 0.62 ± 0.21† | -0.01 ± 0.04 | -0.01 ± 0.05 | 0.13 → 0.02 |
| BAB | wobble ±1 deg 0.5 Hz | 0.64 | 0.11 | 26.15 | 26.20 | 28.18 | 2.02 ± 0.90† | 1.98 ± 0.92† | 0.10 ± 0.12 | 0.11 ± 0.12† | 0.13 → 0.23 |
| BAB | wobble ±2 deg 1 Hz | 1.19 | 0.28 | 26.15 | 26.08 | 27.53 | 1.38 ± 0.43† | 1.45 ± 0.50† | 0.02 ± 0.08 | 0.02 ± 0.08 | 0.13 → 0.12 |
| BAA | tremor 0.1 deg (+ drift) | 0.07 | 0.03 | 26.25 | 26.29 | 26.54 | 0.29 ± 0.24† | 0.25 ± 0.24† | 0.03 ± 0.01† | 0.03 ± 0.01† | 0.14 → 0.17 |
| BAA | wobble ±2 deg 1 Hz | 0.47 | 0.11 | 26.25 | 26.37 | 28.78 | 2.53 ± 1.11† | 2.40 ± 1.08† | 0.44 ± 0.02† | 0.45 ± 0.03† | 0.14 → 0.58 |

Full versus staggered exposure timing (chart, from the exposure sweep):

| variant | motion | motion dB full | motion dB staggered | ΔHF spread full | ΔHF spread staggered |
|---|---|---|---|---|---|
| BAB | tremor 0.1 deg, no drift | 0.16 ± 0.19 | -0.00 ± 0.21 | -0.03 ± 0.02† | -0.03 ± 0.02† |
| BAB | tremor 0.1 deg (+ drift) | 0.68 ± 0.45† | 0.42 ± 0.55 | 0.04 ± 0.07 | 0.03 ± 0.06 |
| BAB | tremor 0.3 deg (+ drift) | 1.44 ± 0.68† | -0.12 ± 1.01 | 0.01 ± 0.04 | -0.05 ± 0.04† |
| BAB | wobble ±1 deg 0.5 Hz | 2.02 ± 0.90† | 1.68 ± 0.82† | 0.10 ± 0.12 | 0.09 ± 0.12 |
| BAB | wobble ±2 deg 1 Hz | 1.38 ± 0.43† | -1.66 ± 1.18† | 0.02 ± 0.08 | -0.10 ± 0.10† |
| BAA | tremor 0.1 deg, no drift | 0.17 ± 0.14† | 0.14 ± 0.14† | -0.01 ± 0.01† | -0.02 ± 0.01† |
| BAA | tremor 0.3 deg (+ drift) | 0.37 ± 0.12† | 0.01 ± 0.23 | 0.01 ± 0.03 | -0.03 ± 0.03† |
| BAA | wobble ±2 deg 1 Hz | 2.53 ± 1.11† | 2.06 ± 0.97† | 0.44 ± 0.02† | 0.42 ± 0.04† |

† = significant: |mean| > 2 standard errors over the 5 paired seeds.

`spread px` is the RMS sub-pixel diversity of the true subpage shifts, `blur px`
the RMS motion within one exposure (per-pixel jitter in the staggered mode).
Plots: [PSNR vs motion](docs/results/psnr_vs_motion_chart.png),
[MTF curves](docs/results/mtf_curves.png),
[gain vs K](docs/results/gain_vs_k.png),
[PSNR vs refresh rate](docs/results/psnr_vs_refresh.png),
[PSNR vs PSF](docs/results/psnr_vs_psf.png),
[registration vs contrast](docs/results/reg_rms_vs_contrast.png).

**Does natural tremor alone help on the MLX90640? No super-resolution, under
either exposure model.** Tremor by itself (no drift) leaves 0.01 px of spread
between subpages. Its PSNR effect on the chart is small: not significant on the
BAB (0.16 ± 0.19 dB full, -0.00 ± 0.21 dB staggered) and a significant but small
gain on the BAA (0.17 ± 0.14† and 0.14 ± 0.14† dB). Its high-band fidelity
change is significantly *negative* in all four cases (-0.01 to -0.03). The
assumed 0.2 deg drift adds 0.17 px of spread on the BAB and significantly raises
PSNR (spread dB 0.64 ± 0.47†), but the high-band fidelity gain is not
significant (0.04 ± 0.07). On the BAA the drift (0.07 px of spread) gives a
significant but small HF gain, 0.03 ± 0.01†, a fifteenth of the deliberate
wobble's. On the people and smooth-texture scenes natural motion gives no gain
at all. Larger tremor hurts:
at 1 deg on the BAB the blur alone takes the no-spread twin from 26.15 to
23.11 dB. Under the staggered model, 0.3 deg tremor on the BAB turns a
1.44 ± 0.68 dB PSNR gain into -0.12 ± 1.01 dB, because the per-pixel jitter is
not modeled by the reconstruction.

**How much does deliberate wobble help? Clearly on the BAA chart; on the BAB
mostly in PSNR.** A ±2 deg circular wobble at 1 Hz on the BAA gives a spread gain
of 2.40 ± 1.08† dB with ΔHF spread 0.44 ± 0.02† (HF 0.14 → 0.58). This is the
clearest super-resolution in the benchmark, and it holds under the staggered
model (motion dB 2.06 ± 0.97†, ΔHF spread 0.42 ± 0.04†). The ±1 deg 0.5 Hz
(ΔHF spread 0.26 ± 0.10†) and ±2 deg 2 Hz (0.24 ± 0.17†) BAA wobbles also show
it. On the BAB at 8 Hz the wobble significantly raises PSNR (spread dB
1.45 ± 0.50† at ±2 deg 1 Hz, 1.98 ± 0.92† at ±1 deg 0.5 Hz), but the HF gain is
not significant with estimated shifts (0.02 ± 0.08 and 0.10 ± 0.12); with true
shifts the 0.5 Hz case is significant but modest (0.11 ± 0.12†). Under the
staggered model the BAB 1 Hz wobble becomes a significant loss
(-1.66 ± 1.18† dB). The BAB shows a significant HF gain with more or faster
frames: ΔHF spread 0.15 ± 0.11† at a 16 Hz subpage rate (same 2 s) and
0.14 ± 0.07† with K = 32. The frame-count sweep holds the spread constant by
construction (the motion RMS is normalized per capture), so it shows more frames
with the same spread: the BAA wobble's ΔHF spread rises from 0.02 ± 0.11 (not
significant) at K = 4 to 0.51 ± 0.06† at K = 32, while for 0.3 deg tremor on
the BAB it is never significant (at most 0.04 ± 0.06) even though spread dB
rises from 1.01 ± 0.51† to 1.94 ± 0.61†. **None of this carries over to the people or smooth-texture
scenes**, where wobble gains nothing over the still twin (people BAB
0.36 ± 0.86 dB, BAA -1.77 ± 2.33 dB; texture BAB 0.00 ± 0.29 dB, BAA
-1.45 ± 0.28 dB at ±2 deg 1 Hz).

**How much of the gain is denoising versus super-resolution? Most of the
headline gain is neither.** On the chart with natural tremor (BAB):
- bicubic to registered average (denoising): PSNR 23.28 to 23.32 dB, while the
  flat-region noise falls from 0.585 to 0.251 K. Averaging cleans the noise but
  does not sharpen.
- average to BTV on the still twin (prior plus PSF deconvolution, no motion):
  23.32 to 26.15 dB.
- still twin to the real capture: 26.15 to 26.84 dB, of which the spread
  accounts for 0.64 ± 0.47† dB without a significant HF gain (0.04 ± 0.07).

The slanted-edge "effective gain" (MTF50 of BTV over bicubic) is 3.3-4.0 for
most chart cases, but **it is not evidence of super-resolution**: BTV on the
still twin already reaches MTF50 = 1.02 cycles per LR pixel against 0.33 for
bicubic. The same prior helps the piecewise-constant people scene (still twin
34.20 dB against 28.19 dB for the average) and hurts the smooth texture, where
the registered average is the best method (27.84 against 25.81 dB for BTV on
the BAB with natural tremor). That scene has almost no detail above the sensor's
Nyquist, and the chart-tuned regularization is too weak for it.

**Oracle versus estimated shifts: registration is not the bottleneck.** The
hybrid registration error on the chart is 0.014-0.064 px RMS for every motion
except 3 deg tremor, and BTV on the true shifts is between -0.06 and 0.39 dB
better; only one of these gaps is significant (0.11 ± 0.08†, BAA 1 deg
tremor). Image-only Gauss-Newton is close on the chart (`gn - hybrid` between
-0.98 and +0.23 dB; significantly worse than the hybrid in 4 of 18 chart
cases, most at -0.12 to -0.18 dB and -0.98 ± 0.71† for the BAA 2 Hz wobble). The gyro matters at low contrast: on a 1 K texture the
hybrid reaches 0.108 px against 0.238 px image-only, and at 0.3 K image-only
registration fails (2.862 px) while the hybrid falls back to the bias-limited
gyro (0.526 px). At 3 deg of tremor on the BAB the hybrid falls back to the gyro
for 15 of 15 subpages (0.237 px).

**BAA versus BAB.** The wide BAA turns the same hand motion into less shift
(0.07 vs 0.17 px of spread for natural motion), but also into less blur and
jitter, and it has lower noise (0.40 vs 0.71 K per subpage at 8 Hz). With
deliberate wobble it is the only variant with a large, significant HF gain at
8 Hz (HF 0.58 vs 0.12 at ±2 deg 1 Hz). Its lens distortion is not modeled (the shift
grows toward the corners), so BAA results are optimistic.

**Other findings.**
- **The PSF assumption is critical.** Assuming 0.4 px when the true PSF is
  0.2 px makes BTV worse than the registered average even without motion
  (still twin 21.99 dB against 24.38 dB on the BAB); with a wider true PSF
  (0.6-0.8 px) the spread gain is 0.12-0.97 dB and the ΔHF spread at most 0.02
  (a few hundredths even where significant).
- **3x output: about the same super-resolution as 2x.** Compared like for like,
  as the gain over the still twin on the same grid, the BAA wobble's ΔHF is
  0.48 ± 0.04† at 3x against 0.44 ± 0.02† at 2x (ΔHF spread 0.49 ± 0.04† vs
  0.44 ± 0.02†), slightly higher. The absolute HF values (0.52 vs 0.58) are not
  comparable because the 3x band reaches higher frequencies. For 0.3 deg tremor
  on the BAB the 3x ΔHF spread is small (0.06 ± 0.05†).
- **Expected gain**: the research estimate of 1.3-1.8x effective linear
  resolution (docs/RESEARCH.md, unverified) cannot be tested with MTF50 here
  because of the prior effect. Measurable recovery of detail above the sensor's
  Nyquist appears only with deliberate wobble on the BAA at 8 Hz (or the BAB with
  more frames), and only on scenes that contain such detail.

## Limitations

- **Simulation only.** Nothing here has been validated on hardware; every
  conclusion depends on the sensor and motion models.
- **Exposure timing is unsourced.** Whether each pixel integrates over the whole
  subpage period (`full`) or is converted in a short staggered window
  (`staggered`) is not in the datasheet. Both are simulated and the conclusions
  above give both; the truth may be in between.
- **Translation-only model.** Reconstruction assumes one uniform shift per
  subpage. Roll, the BAA lens distortion (shift growing toward the corners),
  motion blur within an exposure and per-pixel jitter in the staggered mode are
  simulated or possible but not modeled by the reconstruction.
- **Known noise and PSF.** BTV is given the true PSF, NETD and FPN sigma (except
  in the PSF sweep), and its defaults were tuned on the chart. Real use would
  have to estimate them.
- **Unpublished PSF.** The 0.4 px Gaussian PSF is an assumption; the PSF sweep
  shows how sensitive the results are to it.
- **sqrt(rate) noise scaling.** Per-subpage noise is the datasheet 1 Hz NETD
  times the square root of the refresh rate, which is an assumption, as is the
  flat noise across the array.
- **Motion statistics.** Tremor and drift RMS are normalized per capture, so
  longer captures do not drift further; the gyro and drift parameters are
  typical values, not measurements.
- **Synthetic scenes and tuning.** Piecewise-constant synthetic scenes flatter
  edge-preserving priors; a stronger regularization would likely suit smooth
  scenes better (not benchmarked).
- **Static scene.** Moving objects are not modeled.
- **Image borders.** The outermost LR pixel of the reconstruction can show
  artifacts where shifted samples do not cover the grid; the metrics crop a
  2 LR px border.

## Next steps for hardware

1. **Measure the per-pixel exposure timing** first (for example with a fast pan
   across a sharp edge): it decides whether hand motion blurs or jitters each
   subpage, and whether a per-pixel-shift forward model is needed.
2. **Add a gyro.** A 6-axis MEMS IMU with a gyro data rate of at least 400 Hz,
   a FIFO and a data-ready interrupt (for example the TDK ICM-42688-P, ST
   LSM6DSO or Bosch BMI270 class). Check its noise density against the
   0.007 deg/s/sqrt(Hz) assumed here, and calibrate its bias from a still period
   before each burst. Use the gyro, not the accelerometer: shake is rotation.
3. **Log per-subpage timestamps.** Record each subpage with its subpage ID and
   the host time its data-ready bit was seen, and log the gyro alongside, so the
   camera-gyro offset can be estimated (the hybrid does this by
   cross-correlation).
4. **Avoid Adafruit `getFrame()` merging.** It merges two subpages exposed at
   different times and poses into one frame. With a 1-2 Hz wobble on the BAB
   chart the merged-bicubic baseline is 1.49 ± 0.16 dB (1 Hz) and
   2.63 ± 0.19 dB (2 Hz) below the registered average (0.12 ± 0.11 dB at
   0.5 Hz). Keep each subpage as its own sparse observation, using the Melexis C
   library or raw logging.
5. **Measure the PSF** (for example from a slanted-edge target with the sensor
   stepped on a turntable) and calibrate px/deg the same way; the PSF sweep
   shows a wrong PSF can erase the gain.
6. **Design the motion.** The simulation favors a slow, deliberate, circular
   wobble (about ±1-2 deg at 0.5-1 Hz), the wide BAA lens, and the fastest
   subpage rate the noise allows, rather than relying on natural tremor.

## FLIR Lepton 3.5 and 2.5

`SensorConfig.lepton35()` models a FLIR Lepton 3.5 with the same pipeline,
controls and significance rule, and `SensorConfig.lepton25()` the Lepton
2.5 (see "Lepton 2.5" below). Results are in
[docs/results/lepton/results.md](docs/results/lepton/results.md) (3.5) and
[docs/results/lepton25/results.md](docs/results/lepton25/results.md) (2.5),
360 cases each, 5 seeds (`scripts/run_lepton_benchmark.py`). The sensor
facts and their sources are in [docs/RESEARCH.md](docs/RESEARCH.md)
section 10.

### What is modeled

- **A 24 x 32 window at the array center.** Every scene and metric is
  defined in sensor pixels, so the window reuses them unchanged. Its pixels
  have the Lepton's angular pitch: 2.57 px/deg at the center (160 px over
  57 deg), about 5 times the BAB's. The scenes are therefore physically about
  5 times smaller, but they have the same detail relative to each sensor's
  Nyquist.
- **Full frames at 8.7 Hz.** Every frame reads every pixel (`readout="full"`),
  so K = 16 frames take 1.84 s. Output frame k is every third frame of the
  26.1 Hz internal stream.
- **Bolometer response** (`exposure="bolometer"`). There is no integration
  window. Each pixel sees the scene through the detector's first-order
  thermal response (12 ms per the datasheet, truncated at 3 τ), sampled
  when its row is read. Rows are read in order over one internal frame
  period, so motion also shears the frame (rolling readout). The
  reconstruction models neither the smear nor the shear.
- **Noise and optics.** 0.05 K per frame (the datasheet NETD maximum; 35 mK
  typical), FPN 0.05 K (assumption), 0.01 K TLinear quantization, 7 dead
  pixels (1 % of the window, the datasheet's worst case) and a Gaussian PSF
  of σ 0.55 px. That PSF sits between the f/1.1 diffraction estimate (about
  0.4-0.55 px) and the datasheet bound "MTF at Nyquist/2 ≥ 51 %", which
  gives σ ≤ 0.68 px for a Gaussian.
- **On-chip filters**, off by default (they can be turned off over the
  control interface, see below). The undocumented temporal filter is
  approximated by an IIR filter (`temporal_filter_alpha`) running over the
  internal frames. The undocumented pixel noise filter is approximated by a
  Gaussian of σ in LR px (`spatial_filter_sigma_px`). Both are stand-ins.
- **Registration is image-only** (`gn`). On the Lepton it reaches
  0.02-0.04 px RMS on all three scenes for tremor up to 0.1 deg and for the
  wobbles (0.04-0.27 px at 0.3-0.5 deg). The MLX-tuned gyro hybrid reaches
  0.06-0.27 px. Its BTV result is significantly worse than image-only in
  13 of the 21 central cases (by up to 2.9 dB) and significantly better in
  one (+0.09 dB). Its gyro path treats each frame's exposure as one box
  window and ignores the rolling readout, and it trusts the gyro too much
  for pixels this small. The hybrid is reported as the alternative column.

### On-chip processing (from the datasheet and software IDD)

The Lepton pipeline includes noise filters and a scene-based
non-uniformity correction (SBNUC) that "relies on motion within the
scene". The software IDD documents OEM commands that switch off, on the
3.5, the temporal filter (OEM 0x0800, set 0x71), the column noise filter
SCNR (0x75), the pixel noise filter SPNR (0x79) and bad-pixel replacement
(0x6D). All four are enabled by default, and OEM commands need the 0x4000
protection bit. No command to disable SBNUC is documented. Automatic FFC
runs every 3 minutes or after a 1.5 K temperature change, freezes the video
for under a second and re-estimates the fixed pattern; it can be set to
manual. AGC off with TLinear Raw14 gives temperatures in 0.01 K steps.

### Results (chart scene, 5 seeds, filters off unless stated)

| motion | spread px | blur px | PSNR BTV still | PSNR BTV no-spread | PSNR BTV | spread dB | ΔHF spread | HF still → BTV |
|---|---|---|---|---|---|---|---|---|
| tremor 0.1 deg, no drift | 0.30 | 0.17 | 26.42 | 26.64 | 30.06 | 3.42 ± 0.48† | 0.52 ± 0.10† | 0.06 → 0.58 |
| tremor 0.1 deg (+ drift) | 0.80 | 0.17 | 26.42 | 26.63 | 30.75 | 4.12 ± 0.60† | 0.52 ± 0.07† | 0.06 → 0.58 |
| tremor 0.3 deg (+ drift) | 1.19 | 0.51 | 26.42 | 26.14 | 28.36 | 2.21 ± 0.64† | 0.19 ± 0.08† | 0.06 → 0.23 |
| tremor 0.5 deg (+ drift) | 1.71 | 0.84 | 26.42 | 24.21 | 25.11 | 0.90 ± 0.81† | -0.01 ± 0.07 | 0.06 → 0.03 |
| wobble ±0.25 deg 0.5 Hz | 1.04 | 0.17 | 26.42 | 26.64 | 30.71 | 4.08 ± 0.78† | 0.55 ± 0.05† | 0.06 → 0.61 |
| wobble ±0.5 deg 1 Hz | 1.56 | 0.19 | 26.42 | 26.62 | 30.75 | 4.13 ± 0.53† | 0.53 ± 0.06† | 0.06 → 0.58 |

Side sweeps (chart, tremor 0.1 deg with drift unless stated):

| sweep | setting | motion dB | ΔHF still |
|---|---|---|---|
| on-chip filters | none | 4.33 ± 0.62† | 0.52 ± 0.07† |
| | temporal (IIR α 0.5) | 3.61 ± 0.80† | 0.28 ± 0.05† |
| | spatial (σ 0.5 px) | 2.64 ± 0.40† | 0.35 ± 0.02† |
| | both | 0.67 ± 0.52† | 0.13 ± 0.03† |
| true PSF (assumed 0.55 px) | 0.40 px | 0.37 ± 0.32† | -1.64 ± 0.20† |
| | 0.55 px | 4.33 ± 0.62† | 0.52 ± 0.07† |
| | 0.68 px | 1.68 ± 0.40† | 0.17 ± 0.03† |
| | 0.85 px | 0.52 ± 0.24† | -0.00 ± 0.03 |
| noise per frame | 0.035 / 0.05 / 0.1 / 0.2 K | 4.44 / 4.33 / 3.97 / 3.08 (all †) | 0.54 / 0.52 / 0.47 / 0.34 (all †) |
| time constant (tremor 0.3 deg) | 6 / 12 / 24 ms | 3.34† / 1.94† / -2.17† | 0.40† / 0.17† / -0.03 |

**Does natural tremor help on the Lepton? Yes, on the chart, by the same
criterion that rejected it on the MLX90640.** Tremor of 0.1 deg alone leaves
0.30 px of spread between frames, against 0.01 px on the BAB. Three things
cause that: 4.8 times more pixels per degree, a 12 ms response instead of a
125 ms exposure (so the tremor is sampled rather than averaged into blur),
and 8-14 times less noise per frame. With natural motion, ΔHF spread is
0.52-0.55† in every case up to 0.1 deg of tremor. The MLX90640 had
-0.03 to 0.04 for natural motion, and its best case was 0.44†, which needed
a deliberate ±2 deg wobble on the BAA. A deliberate wobble adds nothing on
top (0.53-0.55†). Larger tremor hurts again: at 0.3 deg the in-frame smear
reaches 0.51 px and ΔHF falls to 0.19†; at 0.5 deg it is gone.

**The other scenes behave as on the MLX90640.** On the people scene the prior
already scores HF 0.80 with no motion, so the spread adds no significant HF
except with the ±0.5 deg wobble (0.08 ± 0.08†). The smooth texture has
almost no detail above Nyquist (HF n/a), but its PSNR rises: spread dB is
3.1-4.8† with drift or wobble up to 0.3 deg of tremor, 1.87† at 0.5 deg
and 0.57† without drift. That is in-band
de-aliasing and deblurring, not super-resolution by this README's criterion.
Unlike on the MLX90640, BTV beats the registered average on this scene
(33.39 against 28.99 dB at 0.1 deg tremor).

**What can erase the gain:**
- **The on-chip filters.** In this model the temporal filter halves the HF
  gain and the spatial filter cuts it by a third; together they leave a
  quarter. Turn them off.
- **The PSF.** A wrong PSF assumption is as damaging as on the MLX90640:
  assuming 0.55 px when the truth is 0.40 px makes BTV worse than the
  registered average. A real PSF wider than the datasheet bound (0.85 px)
  leaves no HF gain at all. Measure the PSF.
- **Unfiltered noise.** The datasheet NETD is measured with the filters on.
  Even at 0.2 K per frame (4 times the specification) ΔHF is 0.34†.
- **The time constant.** A slower detector (24 ms) turns 0.3 deg of tremor
  into a loss. The datasheet's "order of 12 msec" is approximate.

### Limitations specific to the Lepton model

- **The filters are stand-ins.** FLIR does not document what its filters
  do, and SBNUC, the column filter and FFC are not modeled. Turning the
  filters off is the safe assumption to test first.
- **Row timing is an assumption.** The model reads the rows in order over
  one internal frame period.
- **Center window only.** Lens distortion (under 13 % barrel) grows toward
  the edges of the full array and is not modeled. Neither is roll, which
  matters more over a 160-px-wide frame than over a 32-px window.
- **The PSF is a Gaussian stand-in.** The real one is closer to an Airy
  pattern plus aberrations and pixel crosstalk.
- **Wide wobble does not fit the simulated scene.** The scene canvas has a
  6 LR px margin, so wobbles on the MLX scale (±1-2 deg, which is ±2.6-5 px
  here) cannot be simulated. On the Lepton they would only add blur anyway.
- **The gyro hybrid was not retuned.** A version that models the bolometer
  response and the row timing might match image-only registration. It is
  not needed on these scenes.

### Lepton 2.5

`SensorConfig.lepton25()` models the 80 x 60 Lepton 2.5 (17 µm, 50 deg HFOV)
the same way: a 24 x 32 window at the array center, 1.50 px/deg (58 % of
the 3.5), PSF σ 0.4 px, and everything else as for the 3.5. The PSF sits
between diffraction (about 0.3-0.4 px of the bigger pixel) and the
datasheet bound "MTF at Nyquist/2 ≥ 63 %", which gives σ ≤ 0.54 px.
Results are in
[docs/results/lepton25/results.md](docs/results/lepton25/results.md) (280
cases, 5 seeds). The window covers 40 % of the 2.5's rows, against 20 % of
the 3.5's, so the rolling-readout shear across it is twice as long.

Chart scene, filters off:

| motion | spread px | blur px | PSNR BTV still | PSNR BTV no-spread | PSNR BTV | spread dB | ΔHF spread | HF still → BTV |
|---|---|---|---|---|---|---|---|---|
| tremor 0.1 deg, no drift | 0.17 | 0.11 | 26.47 | 26.59 | 30.05 | 3.46 ± 0.63† | 0.55 ± 0.10† | 0.15 → 0.71 |
| tremor 0.1 deg (+ drift) | 0.46 | 0.11 | 26.47 | 26.58 | 30.50 | 3.92 ± 0.63† | 0.62 ± 0.05† | 0.15 → 0.77 |
| tremor 0.3 deg (+ drift) | 0.68 | 0.32 | 26.47 | 26.61 | 29.91 | 3.30 ± 1.33† | 0.59 ± 0.10† | 0.15 → 0.73 |
| tremor 0.5 deg (+ drift) | 0.97 | 0.53 | 26.47 | 25.90 | 27.12 | 1.22 ± 1.01† | 0.43 ± 0.26† | 0.15 → 0.53 |
| wobble ±0.5 deg 1 Hz | 0.91 | 0.12 | 26.47 | 26.55 | 30.47 | 3.91 ± 0.31† | 0.66 ± 0.06† | 0.15 → 0.81 |

**The 2.5 does at least as well as the 3.5 on the chart, relative to its
own pixel.** Natural tremor gives ΔHF spread 0.55-0.62†. Because its pixels
span more angle, the same hand motion smears less of a pixel, so it
tolerates more tremor: 0.59† at 0.3 deg (3.5: 0.19†) and 0.43† at 0.5 deg
(3.5: none). A 24 ms time constant still leaves 0.36† at 0.3 deg (3.5:
none). In absolute terms the 3.5 still resolves finer detail: its pixel spans
0.39 deg against the 2.5's 0.67 deg at the array center. Super-resolving
the 2.5 2x gives a 160 x 120 grid over 50 deg, comparable to the 3.5's
native 160 x 120 over 57 deg, not to the 3.5 super-resolved.

As on the other sensors, there is no HF gain on the people scene
(-0.02 to 0.05). On the smooth texture the PSNR gain is smaller than on
the 3.5 (2.40† with the ±0.5 deg wobble, 0.26-0.76† or not significant
otherwise). The PSF assumption is again decisive. Assuming 0.4 px when the
truth is 0.3 px makes BTV worse than the registered average (22.25 against
24.45 dB). A true 0.54 px leaves ΔHF 0.43†, and 0.7 px leaves 0.05†.

**On-chip filters are the open risk on the 2.5.** The software IDD lists
the temporal filter, pixel noise filter (SPNR) and bad-pixel replacement
controls for the 3.0/3.5 only. On the 2.5 only the column noise filter
(SCNR) can be switched off. Whether the 2.5 applies temporal or pixel
filtering that cannot be disabled is not documented. In this model the
stand-in filters did *not* reduce the 2.5's gain (ΔHF still 0.68†
temporal, 0.73† spatial, 0.64† both, against 0.62† off), whereas on the
3.5 they cut it to 0.13-0.35. The spatial stand-in even raises the 2.5's
absolute HF, which the PSF sweep would not predict. I have no explanation
for that, and the stand-ins are guesses at undocumented filters. Treat
the 2.5's filter behavior as unknown until it is measured: compare
consecutive frames of a static scene, and a still burst against a burst
with motion.

### Does the Lepton need a gyro?

Not on the benchmark scenes, but yes on low-contrast ones. Registration
error (LR px RMS, median of 5 seeds, textured scene) from the
`lepton_reg` sweeps. "Calibrated" means a 0.01 deg/s residual bias, as
after measuring the bias during a still second before the burst.

| scene contrast | tremor | 3.5 image-only | 3.5 gyro, calibrated | 3.5 hybrid, calibrated | 2.5 image-only | 2.5 gyro, calibrated | 2.5 hybrid, calibrated |
|---|---|---|---|---|---|---|---|
| 3 K | 0.1 deg | **0.022** | 0.223 | 0.100 | **0.022** | 0.127 | 0.088 |
| 1 K | 0.1 deg | **0.025** | 0.223 | 0.101 | **0.021** | 0.127 | 0.092 |
| 0.3 K | 0.1 deg | **0.086** | 0.223 | 0.098 | **0.096** | 0.127 | 0.098 |
| 0.1 K | 0.1 deg | 1.155 | 0.223 | **0.206** | 0.672 | **0.127** | 0.167 |
| 0.1 K | 0.3 deg | 1.694 | **0.649** | 0.795 | 0.944 | **0.367** | 0.437 |
| 0.03 K | 0.1 deg | 1.357 | **0.223** | 0.427 | 0.787 | **0.127** | 0.387 |

- **From about 0.3 K of contrast up**, image-only registration is the most
  accurate on both Leptons, and the gyro is not needed.
- **At 0.1 K and below**, image-only registration fails on both (0.67-1.9
  px). Only the gyro keeps the shifts within a fraction of a pixel. With
  the default *uncalibrated* bias the hybrid still recovers at 0.1 K,
  because it fits the bias from the images (3.5: 0.23 px; 2.5: 0.15 px at
  0.1 deg). At 0.03 K nothing works without calibration: every method
  is 0.5 px or worse, and the gyro alone is 1.3-2.4 px off.
- **The gyro errors are larger on the 3.5**, because the same angular
  error covers 1.7 times more of its pixels.
- **The calibrated gyro is limited by this code, not the sensor.** Its
  0.13-0.65 px error grows with tremor speed. It comes from the
  registration code averaging the gyro over a box window instead of the
  bolometer response with per-row timing. Gyro noise alone would give
  about 0.02 px. That is a lot of error against the 0.2-0.8 px of
  sub-pixel spread natural motion provides, so super-resolution of
  low-contrast scenes would need a Lepton-aware gyro model. Reconstruction
  at these contrasts was not benchmarked.

The current hybrid is also worse than image-only on high-contrast scenes
(0.09-0.12 px against 0.02-0.04), so a real system should use image-only
registration when the scene allows and fall back to the gyro when it
doesn't.

### Moving objects and window length

The `lepton_moving` sweep (both Leptons) reconstructs the *latest* frame,
as a live display would, from windows of 8 / 16 / 32 / 48 frames (0.9-5.5
s at 8.7 Hz). The chart has a warm person-like figure (6 K, about 3 x 9
px) crossing it at 0.5, 2 or 8 LR px/s, at the center of the window in the
latest frame. On the 3.5 those speeds are 0.2, 0.8 and 3.1 deg/s: about
someone fidgeting nearby, walking about 100 m away (1.4 m/s) and walking
about 25 m away. Someone walking across the view a few meters away (about
16 deg/s, 40 px/s) would cross the 32 px window in under a second and was
not simulated. The simulator renders the
figure as a separate layer, so each row of each frame sees it where it was
at that row's sample time; the truth has it where it is at the latest
frame. PSNR is split three ways: over the figure's footprint now
(`figure`), everywhere it was during the window (figure plus ghosts,
`trail`), and the rest (`background`). Chart scene, tremor 0.1 deg plus
drift, 5 seeds, image-only registration.

| sensor | figure speed | frames | PSNR BTV | figure: BTV / bicubic | background BTV | HF BTV | registration px |
|---|---|---|---|---|---|---|---|
| 3.5 | none | 8 / 16 / 32 / 48 | 29.75 / 30.50 / 30.60 / 30.37 | n/a | n/a | 0.37 / 0.57 / 0.69 / 0.71 | 0.03-0.04 |
| 3.5 | 0.5 px/s | 8 / 16 / 32 / 48 | 29.23 / 29.22 / 27.63 / 26.94 | 24.9 / 23.9 / 20.6 / 19.4 vs 19.6-21.5 | 29.5-30.4 | 0.30 / 0.32 / 0.26 / 0.43 | 0.04-0.07 |
| 3.5 | 2 px/s | 8 / 16 / 32 / 48 | 27.60 / 26.66 / 26.58 / 26.94 | 20.5 / 18.9 / 18.6 / 19.3 vs 19.7-21.4 | 28.9-30.0 | 0.10 / 0.06 / 0.27 / 0.55 | 0.05-0.10 |
| 3.5 | 8 px/s | 8 / 16 / 32 / 48 | 25.06 / 27.10 / 27.38 / 27.33 | 18.8-19.5 vs 19.1-20.1 | 27.6-29.4 | -0.01 / 0.35 / 0.67 / 0.70 | **1.55** / 0.52 / 0.07 / 0.05 |
| 2.5 | none | 8 / 16 / 32 / 48 | 29.93 / 30.50 / 30.79 / 30.68 | n/a | n/a | 0.73 / 0.77 / 0.78 / 0.74 | 0.04-0.05 |
| 2.5 | 0.5 px/s | 8 / 16 / 32 / 48 | 29.67 / 29.20 / 26.80 / **23.60** | 28.6 / 24.2 / 18.9 / 14.3 vs 20.7-22.2 | 29.5-30.4 | 0.72 / 0.52 / -0.49 / **-3.63** | 0.05-0.07 |
| 2.5 | 2 px/s | 8 / 16 / 32 / 48 | 27.63 / 26.26 / 25.67 / 26.37 | 21.2 / 18.2 / 17.7 / 19.2 vs 20.7-22.0 | 28.2-30.3 | 0.36 / 0.05 / -0.89 / 0.51 | 0.05-0.09 |
| 2.5 | 8 px/s | 8 / 16 / 32 / 48 | 26.61 / 27.28 / 27.35 / 27.49 | 19.3-19.5 vs 19.6-20.1 | 29.1-29.8 | 0.47 / 0.77 / 0.77 / 0.74 | 0.33 / 0.07 / 0.06 / 0.06 |

Full tables (trail PSNR, motion dB against the still twin, trail area,
spread of each value) are in the two results files.

- **On a still scene, more frames help up to about 32.** The 3.5's HF rises
  0.37 → 0.57 → 0.69 → 0.71 from 8 to 48 frames while PSNR stays near
  30.5 dB. The 2.5 is already at 0.73 with 8 frames.
- **A moving figure is the weak point.** In the latest frame, BTV draws the
  figure about as well as upscaling that frame alone (bicubic), and worse
  as the window grows: on the 3.5 at 0.5 px/s it falls from 24.9 dB (8
  frames) to 19.4 dB (48). Only a slow figure with a short window does
  clearly better than bicubic (3.5: 24.9 against 19.6 dB; 2.5: 28.6
  against 20.7 dB at 8 frames). Elsewhere the fused figure is smeared and
  ghosted along its trail, which grows to a third of the image at 8 px/s.
- **The background keeps its gain** at every speed and window length
  (28-30 dB, against 20-24 dB for bicubic over the whole image).
- **A slow figure in a long window is the worst case.** It stays in nearly
  the same place, so the reconstruction treats it as scene. On the 2.5, 48
  frames at 0.5 px/s left BTV below bicubic overall (23.60 against 23.64
  dB) and destabilized it in some seeds (HF -3.63 ± 2.50). The 3.5 degraded
  less (26.94 dB).
- **A fast figure can break image registration in short windows.** At 8
  px/s with 8 frames, the RMS registration error averaged 1.55 ± 2.06 px on
  the 3.5 and 0.33 ± 0.60 px on the 2.5: a few seeds failed, presumably by
  locking onto the figure. Longer windows dilute it (0.05-0.07 px at 32-48
  frames).
- **The output rate is independent of the window.** A sliding window can
  output at any rate; the window length sets the trade-off above.

**Deghosting is not free.** In a one-off experiment (not in the benchmark)
I replaced BTV with the latest frame's bicubic upscale everywhere the
figure had been, using the true trail as a perfect mask. That helped at 2
px/s with 32 frames (3.5: 26.58 → 27.05 dB; 2.5: 25.67 → 27.97 dB). But it
lost 0.5-1.7 dB with a slow figure in a short window and with a fast
figure, because a single aliased frame is a poor substitute over a large
trail. A better design would fuse a short window of recent frames
(4-8) in regions that change and the long window elsewhere, or track and
motion-compensate the moving object. Neither is implemented.

**Recommendation:** use about 16 frames (1.8 s) on the 3.5 and 8-16 on
the 2.5 when anything in the scene may move, and 32 only for scenes known
to be still. Detecting moving regions and falling back to fewer frames
there is the next thing to build.

### Live implementation on a Lepton 2.5

A real-time version runs in the web viewer of
[lepton_thermal](https://github.com/jswood180/lepton_thermal/tree/feature/super-resolution)
(`lepton_superres.py`, Lepton 2.5 on a Raspberry Pi 5). It is a lighter method
than the one benchmarked here, chosen to fit one frame period: Gauss-Newton
translation against the median of the registered window, then iterative
back-projection on a 2x to 4x grid, image-only (no gyro). It applies the
findings above as a gate that must pass before the result is shown: scene
contrast of at least 0.3 K, enough sub-pixel spread in the shifts, a bounded
frame-to-frame speed, a mostly static scene, and a window that is emptied
whenever the shutter closes. Where the newest frame disagrees with the older
ones, the output falls back to the newest frame alone.

Its status so far: it roughly halves the error of single-frame upscaling on
that project's own simulated frames, and its gate has been checked on the real
camera fixed in place. The gain on the hand-held camera has not been measured,
and the PSF (0.4 px, as assumed here) has not been measured either. It does
not use this package, so the numbers in this README do not transfer to it.

### Next steps for hardware (Lepton)

1. Over CCI, turn off the temporal filter, SCNR, SPNR and bad-pixel
   replacement. Read TLinear Raw14 with AGC off, in high gain.
2. Set FFC to manual, trigger it before each burst and wait for it to
   finish. Never let an automatic FFC fall inside a burst.
3. Measure the PSF and px/deg with a slanted-edge target on a turntable.
   The sweep shows the PSF assumption decides the result.
4. Measure the row timing and the time constant: pan quickly across an edge
   and fit the shear and lag per row.
5. Capture about 2 s handheld (16 unique frames) and register image-only
   when the scene has more than a few tenths of a kelvin of contrast. Add a
   gyro, with its bias measured during a still second before each burst,
   for low-contrast scenes (about 0.1 K and below, where image registration
   fails) and to detect bad frames.
6. Log the VoSPI segment and frame counters (3.x) or packet numbers and
   frame duplicates (2.5) so that discarded and repeated frames are never
   mistaken for unique ones.
7. On a Lepton 2.5, measure whether temporal or pixel filtering is applied:
   it cannot be switched off over CCI on the 2.5 (only SCNR can).

## Install

Python 3.12 or newer.

```bash
python -m venv .venv
. .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -e .[dev]
```

## Run

```bash
pytest -q                        # fast suite (slow tests are deselected), under a minute
pytest -q -m slow                # benchmark smoke test (run_benchmark.py --quick)
python scripts/demo.py           # writes docs/results/demo_montage.png
python scripts/run_benchmark.py --quick   # smoke run in seconds, written to a new temp directory
python scripts/run_benchmark.py  # full sweep: docs/results/results.{md,csv} and PNG plots
python scripts/run_lepton_benchmark.py                   # Lepton 3.5 sweeps: docs/results/lepton/results.{md,csv}
python scripts/run_lepton_benchmark.py --model lepton25  # Lepton 2.5 sweeps: docs/results/lepton25/
python scripts/run_lepton_benchmark.py --quick           # Lepton smoke run, written to a new temp directory
```

Each full Lepton benchmark (360 cases) took 11-14 minutes on 2 worker processes.
The full MLX90640 benchmark (690 cases) took 99 s on 31 worker processes; use
`--jobs N` to limit the processes, `--sweeps central,k,refresh,psf,scale,reg,exposure`
to run a subset and `--full-csv` to also write every metric column. It runs all
sweeps from the plan with 5 seeds each, with these deliberate trims: the
frame-count, refresh, PSF and scale sweeps use the chart scene with two motions
(0.3 deg tremor and ±2 deg 1 Hz wobble) only, the exposure sweep uses the chart
only, and the registration-vs-contrast sweep uses the BAB only.

## Architecture

```
simulate (scene, motion, sensor, gyro) -> register -> reconstruct -> evaluate
```

| Module | Role |
|---|---|
| `mlx_sr/types.py` | Shared dataclasses and conventions (shift `(dx, dy)` in LR px, grids, timing, exposure model, gyro axes) |
| `mlx_sr/scene.py` | 8x HR scenes with metric metadata (chart, people, text, textured, flat) |
| `mlx_sr/motion.py` | Tremor, drift and wobble synthesis, angle-to-shift, gyro simulation |
| `mlx_sr/sensor.py` | Forward model producing a `Capture` (subpages plus truth): MLX90640 full or staggered exposure, Lepton 3.5 bolometer response with rolling rows and filter stand-ins, `truth_at_scale` |
| `mlx_sr/registration.py` | Phase correlation, masked Gauss-Newton, gyro integration, time-offset estimate, hybrid |
| `mlx_sr/operators.py` | Sparse forward operator `A` (shift, erf-integrated box and Gaussian PSF, chess mask) |
| `mlx_sr/reconstruct.py` | Bicubic, registered average, normalized convolution, IBP, BTV-MAP with optional FPN estimation |
| `mlx_sr/metrics.py` | PSNR/SSIM, slanted-edge MTF, bar contrast, hot-spot error, flat sigma, registration RMS, high-band fidelity |
| `mlx_sr/pipeline.py` | `run_pipeline` / `run_case`: method plus all baselines, oracle, still-twin and no-spread-twin controls, gains |
| `scripts/run_benchmark.py` | Sweeps, `results.csv`, `results.md`, plots |
| `scripts/run_lepton_benchmark.py` | Lepton 3.5 / 2.5 sweeps, `docs/results/lepton{,25}/results.{csv,md}` |
| `scripts/demo.py` | Demo montage |
| `tests/` | Forward model (MLX90640 and Lepton), registration, operators, reconstruction, metrics and pipeline tests |

## License and status

Research prototype. See [docs/RESEARCH.md](docs/RESEARCH.md) for the
literature, the sensor facts and the full list of sources.
