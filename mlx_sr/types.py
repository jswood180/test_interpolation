"""Shared dataclasses and conventions for the MLX90640 super-resolution prototype.

This module is the frozen interface between the simulator (``scene``, ``motion``,
``sensor``) and the consumers (``registration``, ``operators``, ``reconstruct``,
``metrics``, ``pipeline``).  Do not change it without going through the
orchestrator.

Conventions
-----------
Arrays
    Images are row-major numpy arrays: ``img[i, j]`` with row ``i`` = y (down)
    and column ``j`` = x (right).  The sensor array is ``(24, 32)``.

Scene coordinates ("LR scene coords")
    Continuous ``(x, y)`` coordinates in units of LR pixels, with origin at the
    top-left corner of the *central crop* of the HR scene (i.e. after removing
    the margin).  The LR pixel ``(i, j)`` at zero shift covers
    ``x in [j, j+1)``, ``y in [i, i+1)`` and its center is ``(j+0.5, i+0.5)``.
    HR canvas pixel ``(I, J)`` covers
    ``x in [J/hr - margin, (J+1)/hr - margin)`` where ``hr = hr_factor``.

Shift convention
    A shift ``s = (dx, dy)`` is given in LR pixels, in **(x, y) order** (note:
    skimage returns ``(row, col)`` = ``(dy, dx)``).  Under shift ``s`` the LR
    pixel ``(i, j)`` samples scene coordinates ``(j + 0.5 + dx, i + 0.5 + dy)``,
    i.e. its footprint is ``[j+dx, j+1+dx) x [i+dy, i+1+dy)``.  Shifts are
    relative to the reference pose at ``t = 0``.  Consequently a constant shift
    of ``(+1, 0)`` makes the output equal ``np.roll(out0, -1, axis=1)`` in the
    interior, and moving the *scene content* right by one LR pixel makes it
    equal ``np.roll(out0, +1, axis=1)``.

Angles
    ``MotionTrace.theta[:, 0]`` is yaw and ``theta[:, 1]`` is pitch (radians,
    relative to the pose at ``t = 0``).  ``dx = fx * tan(yaw)`` and
    ``dy = fy * tan(pitch)``; positive yaw gives positive ``dx`` and positive
    pitch gives positive ``dy``.  The shift is applied uniformly to every
    pixel (the small-angle shift at the array center); the true pinhole shift
    grows toward the edges (by about ``sec^2`` of the field angle, roughly 3x
    at the BAA corners), so BAA results are optimistic.  This is a known model
    limitation, like roll.  Roll (optional) rotates the sampling
    footprint centers about the array center ``(16, 12)``:
    ``x' = cx + cos(r)(x-cx) - sin(r)(y-cy)``, ``y' = cy + sin(r)(x-cx) + cos(r)(y-cy)``.
    Only translation is assumed by reconstruction; roll is a model error.

Gyro axes
    ``GyroTrace.omega`` columns are ``(x, y, z) = (pitch rate, yaw rate,
    roll rate)`` in rad/s.  Note the order differs from ``theta``
    (yaw, pitch).  Angles are treated as small independent rotations, so
    ``omega = d(theta)/dt`` per axis.

Gyro time offset
    A gyro sample stamped ``t`` measured the motion at camera time
    ``t + time_offset_s``:  ``omega[n] = true_rate(t[n] + tau) + bias + noise``.
    To get the rate at camera time ``T`` use the gyro sample stamped
    ``T - tau``.  Gyro stamps extend beyond the capture on both sides by
    ``GyroConfig.pad_s + |tau|`` (so ``GyroTrace.t`` starts negative and
    ``t == 0`` is always a sample), which covers the reference subpage and
    a time-offset search window.

Explicit motion traces
    A :class:`MotionTrace` passed to ``simulate_capture`` is used as given and
    is *not* re-referenced to ``t = 0`` (e.g. ``trace_from_shifts`` yields
    absolute shifts).  Synthesized motion (``MotionConfig``) is always zero
    at ``t = 0``.

Reference frames for evaluation
    Registration estimates shifts relative to subpage ``ref_index``, whose own
    true shift is generally *not* zero (exposure averaging, motion after
    ``t = 0``).  Compare a reconstruction built from registered shifts with
    ``truth_at_scale(capture, s, ref_index=r)`` (equivalently
    ``shift=capture.ref_shift(r)``); use the default (``t = 0`` grid) only for
    reconstructions built from absolute ``capture.true_shifts``.

Target (super-resolved) grids
    At scale ``s`` the output is ``(24 s, 32 s)``.  Target pixel ``(u, v)``
    covers LR scene coords ``[v/s, (v+1)/s) x [u/s, (u+1)/s)`` plus the grid's
    reference shift.  LR pixel ``(i, j)`` therefore spans target pixels
    ``s*i .. s*i+s-1`` by ``s*j .. s*j+s-1`` at zero shift.

Subpage timing
    ``SensorConfig.refresh_hz`` is the *subpage* rate.  Subpage ``k`` (0-based)
    has ``subpage_id = k % 2``, ``frame_index = k // 2`` and is exposed over
    ``[k / refresh_hz, (k + 1) / refresh_hz)``.  ``n_frames`` in
    ``simulate_capture`` counts full frames, so ``K = 2 * n_frames`` subpages.

Exposure model (``SensorConfig.exposure``; an *assumption*, the datasheet does
not specify per-pixel conversion timing)
    ``"full"`` (default): every read pixel of subpage ``k`` integrates the
    scene over the whole subpage window, so motion faster than the subpage
    rate (e.g. 8-12 Hz tremor at 8 Hz) averages into blur.  ``"staggered"``:
    the read pixels are converted one after another in row-major readout
    order, each over a short window of ``1 / (refresh_hz * n_read)``, so each
    pixel sees its own pose (per-pixel pose jitter instead of blur).  In both
    modes ``Subpage.true_shift`` is the mean shift over the subpage's
    exposure (for ``"staggered"``, the mean over its read pixels' sampling
    times).  The reconstruction operator assumes one shift per subpage, so
    the staggered mode is also a model-mismatch test.

FLIR Lepton mode (``SensorConfig.lepton35()`` / ``SensorConfig.lepton25()``)
    A 24 x 32 window at the center of the microbolometer array (120 x 160
    for the 3.5, 60 x 80 for the 2.5), so
    every scene and metric (all in LR px units) is reused unchanged while
    the pixels get the Lepton's angular pitch (``f_px`` of the full array:
    about 2.57 px/deg at the center of the 3.5's 160 px over 57 deg, 1.50
    px/deg for the 2.5's 80 px over 50 deg), noise, optics and timing.
    ``readout="full"``: every frame reads every pixel, one "subpage" per
    frame (``subpages_per_frame == 1``, ``subpage_id == 0``,
    ``frame_index == k``), so ``n_frames`` frames give ``K = n_frames``.
    ``exposure="bolometer"``: no integration window; each pixel's signal is
    the scene seen through the detector's first-order thermal response
    (``time_constant_s``, about 12 ms per the engineering datasheet),
    truncated at ``3 tau``, sampled when its row is read.  Rows are read
    progressively over ``row_readout_s`` (assumption: one internal frame
    period at ``internal_rate_factor * refresh_hz``), so motion shears the
    frame (rolling readout).  Output frame ``k`` is internal frame
    ``j = internal_rate_factor * (k + 1) - 1``, whose readout starts at
    ``j / (internal_rate_factor * refresh_hz) + 3 tau``.
    ``Subpage.t_start / t_end`` are the equivalent box window (the weighted
    mean sample time +/- sqrt(3) weighted std; it can reach slightly past
    the last sample because the response is skewed), and
    ``Subpage.t_support`` spans every sample; windows are not contiguous.
    Optional on-chip filters (enabled by default on the hardware, can be
    disabled over CCI; both off here by default): ``temporal_filter_alpha``
    (IIR ``y <- (1 - a) y + a x`` over internal frames at
    ``internal_rate_factor * refresh_hz``, output every
    ``internal_rate_factor``-th internal frame; FLIR's filter is
    undocumented, this is a stand-in) and ``spatial_filter_sigma_px`` (a
    Gaussian in LR px standing in for the undocumented SPNR pixel noise
    filter).  Scene-based NUC, the column noise filter, FFC and lens
    distortion are not modeled.

Temperatures
    All image values are degrees Celsius.  Dead pixels read ``DEAD_VALUE``
    (-273.15) and are ``False`` in ``Subpage.mask``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

__all__ = [
    "DEAD_VALUE",
    "LR_SHAPE",
    "SensorConfig",
    "MotionConfig",
    "GyroConfig",
    "MovingObject",
    "Subpage",
    "GyroTrace",
    "MotionTrace",
    "Capture",
    "Registration",
    "Reconstruction",
    "Roi",
    "EdgeSpec",
    "BarGroup",
    "HotSpot",
    "FlatRegion",
    "SceneMeta",
    "Scene",
]

DEAD_VALUE: float = -273.15
"""Value a dead pixel reports (degrees C)."""

LR_SHAPE: tuple[int, int] = (24, 32)
"""MLX90640 array shape (rows, cols)."""


# ---------------------------------------------------------------------------
# Configurations
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SensorConfig:
    """MLX90640 sensor model parameters.

    Defaults marked *assumption* are not taken from a datasheet and should be
    swept in experiments.  NETD defaults are the per-variant averages from
    datasheet Table 14 (BAB 0.25 K, BAA 0.14 K at 1 Hz); the sqrt(rate)
    scaling and the flat (non-vignetted) noise across the array are
    assumptions.  The chess parity (pixel (0, 0) in subpage 0) is assumed.
    """

    variant: Literal["BAA", "BAB", "LEPTON35", "LEPTON25"] = "BAB"
    fov_deg: tuple[float, float] = (55.0, 35.0)  # (horizontal, vertical) of the simulated window
    shape: tuple[int, int] = LR_SHAPE  # (rows, cols)
    refresh_hz: float = 8.0  # subpage rate (MLX) or unique frame rate (Lepton), 0.5-64 Hz
    netd_1hz_k: float = 0.25  # RMS noise at 1 Hz refresh; datasheet Table 14 average (BAB 0.25, BAA 0.14)
    fpn_sigma_k: float = 0.1  # residual per-pixel offset after calibration (assumption)
    n_dead: int = 0  # datasheet allows up to 4 defective pixels
    psf_sigma_px: float = 0.4  # Gaussian optics blur in LR px (unpublished; assumption)
    adc_lsb_k: float = 0.01  # output quantization step (assumption); 0 disables
    readout: Literal["chess", "interleaved", "full"] = "chess"
    exposure: Literal["full", "staggered", "bolometer"] = "full"  # per-pixel timing (see module docstring)
    # Lepton / bolometer parameters (ignored by the MLX exposure models).
    netd_frame_k: float | None = None  # per-frame temporal noise; overrides the sqrt(rate) MLX scaling
    time_constant_s: float = 0.012  # detector thermal time constant ("on the order of 12 msec")
    row_readout_s: float | None = None  # time to read all full_rows rows; None = 1 / (internal frame rate)
    full_rows: int | None = None  # rows of the whole array (the simulated window is a crop); None = shape[0]
    row_offset: int = 0  # first row of the window within the whole array
    internal_rate_factor: int = 3  # internal frames per output frame (26.5 Hz vs 8.7 Hz on the Lepton 3.5)
    temporal_filter_alpha: float | None = None  # on-chip temporal IIR filter; None = disabled
    spatial_filter_sigma_px: float = 0.0  # on-chip spatial noise filter stand-in (LR px); 0 = disabled

    def __post_init__(self) -> None:
        if self.variant not in ("BAA", "BAB", "LEPTON35", "LEPTON25"):
            raise ValueError(f"unknown variant {self.variant!r}")
        if not (0.5 <= self.refresh_hz <= 64.0):
            raise ValueError("refresh_hz must be within 0.5-64 Hz")
        if self.readout not in ("chess", "interleaved", "full"):
            raise ValueError(f"unknown readout {self.readout!r}")
        if self.exposure not in ("full", "staggered", "bolometer"):
            raise ValueError(f"unknown exposure {self.exposure!r}")
        if min(self.netd_1hz_k, self.fpn_sigma_k, self.psf_sigma_px, self.adc_lsb_k,
               self.spatial_filter_sigma_px) < 0:
            raise ValueError("noise, FPN, PSF, LSB and filter parameters must be >= 0")
        if self.netd_frame_k is not None and self.netd_frame_k < 0:
            raise ValueError("netd_frame_k must be >= 0")
        if self.exposure == "bolometer":
            if self.time_constant_s <= 0:
                raise ValueError("time_constant_s must be > 0")
            if self.internal_rate_factor < 1:
                raise ValueError("internal_rate_factor must be >= 1")
            fr = self.full_rows if self.full_rows is not None else self.shape[0]
            if not (0 <= self.row_offset and self.row_offset + self.shape[0] <= fr):
                raise ValueError("the window rows must lie within full_rows")
            if self.temporal_filter_alpha is not None and not (0 < self.temporal_filter_alpha <= 1):
                raise ValueError("temporal_filter_alpha must be in (0, 1]")
            span = 3 * self.time_constant_s + self.readout_period_s
            if span >= self.subpage_period_s:
                raise ValueError("3 tau plus the row readout must fit within one output frame period")
        elif self.temporal_filter_alpha is not None:
            raise ValueError("temporal_filter_alpha requires exposure='bolometer'")

    @classmethod
    def bab(cls, **overrides: Any) -> "SensorConfig":
        """MLX90640ESF-BAB: 55 x 35 deg FOV."""
        kw: dict[str, Any] = dict(variant="BAB", fov_deg=(55.0, 35.0), netd_1hz_k=0.25)
        kw.update(overrides)
        return cls(**kw)

    @classmethod
    def baa(cls, **overrides: Any) -> "SensorConfig":
        """MLX90640ESF-BAA: 110 x 75 deg FOV."""
        kw: dict[str, Any] = dict(variant="BAA", fov_deg=(110.0, 75.0), netd_1hz_k=0.14)
        kw.update(overrides)
        return cls(**kw)

    @classmethod
    def _lepton(cls, variant: str, full_shape: tuple[int, int], hfov_deg: float,
                defaults: dict[str, Any], overrides: dict[str, Any]) -> "SensorConfig":
        """A 24 x 32 (or ``shape``) window at the center of a Lepton array."""
        full_rows, full_cols = full_shape
        rows, cols = overrides.get("shape", LR_SHAPE)
        fx = (full_cols / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)  # square pixels: fy = fx
        fov = (2 * math.degrees(math.atan((cols / 2.0) / fx)), 2 * math.degrees(math.atan((rows / 2.0) / fx)))
        kw: dict[str, Any] = dict(variant=variant, fov_deg=fov, shape=(rows, cols), refresh_hz=8.7,
                                  netd_1hz_k=0.0, netd_frame_k=0.05, fpn_sigma_k=0.05, adc_lsb_k=0.01,
                                  readout="full", exposure="bolometer", time_constant_s=0.012,
                                  full_rows=full_rows, row_offset=(full_rows - rows) // 2,
                                  internal_rate_factor=3)
        kw.update(defaults)
        kw.update(overrides)
        return cls(**kw)

    @classmethod
    def lepton35(cls, **overrides: Any) -> "SensorConfig":
        """FLIR Lepton 3.5 (160 x 120, 12 um, 57 deg HFOV): a 24 x 32 window at
        the array center (see the module docstring).

        Datasheet values: 8.7 Hz unique frames (26.5 Hz internal), NETD
        < 50 mK (35 mK typical; used as the per-frame sigma, but measured with
        the on-chip filters on, so unfiltered noise may be higher), 12 ms
        detector time constant, TLinear resolution 0.01 K, > 99 % operable
        pixels.  ``psf_sigma_px=0.55`` sits between the f/1.1 diffraction
        estimate (about 0.4-0.55 px over 8-14 um) and the spec floor
        "MTF at Nyquist/2 >= 51 %" (box x Gaussian, sigma <= 0.68 px);
        ``fpn_sigma_k=0.05`` is an assumption (residual after FFC).
        """
        return cls._lepton("LEPTON35", (120, 160), 57.0, dict(psf_sigma_px=0.55), overrides)

    @classmethod
    def lepton25(cls, **overrides: Any) -> "SensorConfig":
        """FLIR Lepton 2.5 (80 x 60, 17 um, 50 deg HFOV): a 24 x 32 window at
        the array center.

        Same core timing, noise and response assumptions as
        :meth:`lepton35` (the engineering datasheet gives the family values:
        8.7 Hz unique frames from a ~26 Hz stream, NETD < 50 mK, ~12 ms time
        constant).  ``psf_sigma_px=0.4``: the f/1.1 diffraction Gaussian is
        about 0.3-0.4 px of the larger 17 um pixel, and the spec floor "MTF at
        Nyquist/2 >= 63 %" bounds it at sigma <= 0.54 px.  The temporal and
        pixel noise filters have no documented off switch on the 2.5 (the
        IDD lists those OEM controls for the 3.0/3.5 only), so whether they
        apply is an open question; they are off here by default, as for the
        3.5, and the benchmark sweeps them.
        """
        return cls._lepton("LEPTON25", (60, 80), 50.0, dict(psf_sigma_px=0.4), overrides)

    @property
    def subpages_per_frame(self) -> int:
        """Readouts per full frame: 2 for the MLX chess/interleaved subpages, 1 for ``readout="full"``."""
        return 1 if self.readout == "full" else 2

    @property
    def readout_period_s(self) -> float:
        """Bolometer mode: time to read all ``full_rows`` rows (default one internal frame period)."""
        if self.row_readout_s is not None:
            return float(self.row_readout_s)
        return 1.0 / (self.refresh_hz * self.internal_rate_factor)

    @property
    def f_px(self) -> tuple[float, float]:
        """Pinhole focal length in LR pixels, ``(fx, fy) = (N/2) / tan(FOV/2)``."""
        rows, cols = self.shape
        fx = (cols / 2.0) / math.tan(math.radians(self.fov_deg[0]) / 2.0)
        fy = (rows / 2.0) / math.tan(math.radians(self.fov_deg[1]) / 2.0)
        return fx, fy

    @property
    def px_per_deg(self) -> tuple[float, float]:
        """Small-angle image shift per degree at the array center, ``(x, y)``."""
        fx, fy = self.f_px
        return fx * math.pi / 180.0, fy * math.pi / 180.0

    @property
    def subpage_period_s(self) -> float:
        return 1.0 / self.refresh_hz

    @property
    def noise_sigma_k(self) -> float:
        """Per-subpage (per-frame) temporal noise sigma at the output.

        MLX: ``NETD_1Hz * sqrt(refresh_hz)`` (assumed scaling).  With
        ``netd_frame_k`` set: that value, reduced by the temporal IIR filter
        when enabled (white-noise gain ``sqrt(a / (2 - a))``).
        """
        if self.netd_frame_k is not None:
            a = self.temporal_filter_alpha
            g = 1.0 if a is None else math.sqrt(a / (2.0 - a))
            return self.netd_frame_k * g
        return self.netd_1hz_k * math.sqrt(self.refresh_hz)

    def subpage_mask(self, subpage_id: int) -> np.ndarray:
        """Boolean ``(rows, cols)`` mask of the pixels read in a subpage.

        Chess: ``(i + j) % 2 == subpage_id``.  Interleaved: ``i % 2 == subpage_id``.
        Full: every pixel (``subpage_id`` must be 0).
        """
        rows, cols = self.shape
        if self.readout == "full":
            if subpage_id != 0:
                raise ValueError("readout='full' has a single subpage (id 0)")
            return np.ones((rows, cols), dtype=bool)
        i, j = np.mgrid[0:rows, 0:cols]
        if self.readout == "chess":
            return ((i + j) % 2) == subpage_id
        return (i % 2) == subpage_id


@dataclass(frozen=True)
class MotionConfig:
    """Camera angular motion model (all angles per axis, degrees).

    The total yaw/pitch is ``tremor + drift + drift_rate * t + wobble``, then
    re-referenced so the pose at ``t = 0`` is zero.

    - ``tremor_rms_deg``: per-axis RMS of physiological tremor, band-limited to
      ``tremor_band_hz`` (default 8-12 Hz).  The realized RMS over the capture
      duration is normalized to exactly this value (so sweeps get the
      requested tremor in every capture; for short captures the long-run RMS
      of the same realization can differ by tens of percent).
    - ``drift_rms_deg``: per-axis RMS of slow sway (1/f amplitude spectrum in
      ``drift_band_hz``, below 2 Hz), normalized like tremor.  *Assumption.*
    - ``drift_rate_dps``: constant pan rate ``(yaw, pitch)`` in deg/s.
    - ``wobble_amp_deg`` / ``wobble_hz``: deliberate sweep amplitude (peak,
      i.e. +/- amp) and frequency.  ``wobble_shape``: ``"circle"`` (yaw = A sin,
      pitch = A cos), ``"line"`` (yaw only) or ``"lissajous"`` (pitch at
      1.5 x frequency).  ``wobble_phase_rad=None`` draws a random phase.
    - ``roll_rms_deg``: optional roll (tremor + drift spectrum), normalized RMS.
    - ``n_components``: sinusoids per band per axis in the spectral synthesis.
    """

    tremor_rms_deg: float = 0.1
    tremor_band_hz: tuple[float, float] = (8.0, 12.0)
    drift_rms_deg: float = 0.2
    drift_band_hz: tuple[float, float] = (0.1, 2.0)
    drift_rate_dps: tuple[float, float] = (0.0, 0.0)
    wobble_amp_deg: float = 0.0
    wobble_hz: float = 1.5
    wobble_shape: Literal["circle", "line", "lissajous"] = "circle"
    wobble_phase_rad: float | None = None
    roll_rms_deg: float = 0.0
    n_components: int = 64

    @classmethod
    def still(cls) -> "MotionConfig":
        """No motion at all."""
        return cls(tremor_rms_deg=0.0, drift_rms_deg=0.0)

    @classmethod
    def natural(cls, tremor_rms_deg: float = 0.1, **overrides: Any) -> "MotionConfig":
        """Handheld: tremor plus default drift."""
        return cls(tremor_rms_deg=tremor_rms_deg, **overrides)

    @classmethod
    def wobble(cls, amp_deg: float = 2.0, hz: float = 1.5, **overrides: Any) -> "MotionConfig":
        """Deliberate wobble on top of natural tremor and drift."""
        return cls(wobble_amp_deg=amp_deg, wobble_hz=hz, **overrides)


@dataclass(frozen=True)
class GyroConfig:
    """Simulated MEMS gyro.  Defaults are *assumptions* (typical consumer IMU).

    - ``rate_hz``: output data rate.
    - ``noise_density_dps_rthz``: white rate noise density (deg/s/sqrt(Hz));
      per-sample sigma is ``noise_density * sqrt(rate_hz)`` so the integrated
      angle random walk equals the noise density.
    - ``bias_dps``: constant bias per axis ``(x, y, z)`` in deg/s; ``None``
      draws each axis with magnitude uniform in ``bias_range_dps`` and a random
      sign.
    - ``time_offset_s``: camera-gyro offset tau (see module docstring);
      ``None`` draws it uniformly from ``time_offset_range_s``.
    - ``pad_s``: extra gyro coverage before ``t = 0`` and after the capture
      (in addition to ``|tau|``).
    """

    rate_hz: float = 400.0
    noise_density_dps_rthz: float = 0.007
    bias_dps: tuple[float, float, float] | None = None
    bias_range_dps: tuple[float, float] = (0.05, 1.0)
    time_offset_s: float | None = 0.01
    time_offset_range_s: tuple[float, float] = (0.0, 0.03)
    pad_s: float = 0.05

    @classmethod
    def ideal(cls, rate_hz: float = 400.0) -> "GyroConfig":
        """Noiseless, unbiased, perfectly synchronized gyro."""
        return cls(rate_hz=rate_hz, noise_density_dps_rthz=0.0,
                   bias_dps=(0.0, 0.0, 0.0), time_offset_s=0.0)


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------


@dataclass
class Subpage:
    """One MLX90640 subpage readout.

    ``values``: ``(24, 32)`` degrees C, NaN where not read, ``DEAD_VALUE`` at
    dead pixels of this subpage.  ``mask``: read and not dead.
    ``true_shift``: exposure-averaged true shift ``(dx, dy)`` (truth, may be None).
    ``t_support``: bolometer mode only, ``(earliest, latest)`` pose sample
    time behind the readout; ``t_start / t_end`` are then the equivalent
    box window (same weighted mean time and spread as the bolometer
    response over the rolling rows), which is what a box-window consumer
    such as gyro integration should average over.  None for the MLX, where
    the window is the exposure.
    """

    values: np.ndarray
    mask: np.ndarray
    subpage_id: int
    t_start: float
    t_end: float
    frame_index: int
    true_shift: np.ndarray | None = None
    t_support: tuple[float, float] | None = None

    @property
    def t_mid(self) -> float:
        return 0.5 * (self.t_start + self.t_end)


@dataclass
class GyroTrace:
    """Gyro samples: ``t (N,)`` stamps in s, ``omega (N, 3)`` rad/s (pitch, yaw, roll).

    Stamps lie on the grid ``n / rate_hz`` and extend past the capture on
    both sides (``t[0] < 0``; see the module docstring).  ``bias`` (rad/s,
    ``(3,)``) and ``time_offset_s`` are truth, for evaluation only.
    """

    t: np.ndarray
    omega: np.ndarray
    rate_hz: float
    bias: np.ndarray | None = None
    time_offset_s: float | None = None


@dataclass
class MotionTrace:
    """True camera motion: ``t (N,)`` s, ``theta (N, 2)`` (yaw, pitch) rad.

    ``roll (N,)`` rad is optional (None = no roll).  Angles are relative to the
    pose at ``t = 0``.
    """

    t: np.ndarray
    theta: np.ndarray
    roll: np.ndarray | None = None

    def theta_at(self, t: np.ndarray | float) -> np.ndarray:
        """Linearly interpolated ``(len(t), 2)`` yaw/pitch (clamped at the ends)."""
        tt = np.atleast_1d(np.asarray(t, dtype=float))
        return np.stack([np.interp(tt, self.t, self.theta[:, a]) for a in range(2)], axis=-1)

    def roll_at(self, t: np.ndarray | float) -> np.ndarray:
        tt = np.atleast_1d(np.asarray(t, dtype=float))
        if self.roll is None:
            return np.zeros_like(tt)
        return np.interp(tt, self.t, self.roll)


@dataclass(frozen=True)
class MovingObject:
    """A warm figure moving across the scene during a capture (bolometer mode).

    A person-like shape (elliptical body plus round head) ``delta_k``
    warmer than whatever it covers, added to the scene as a separate layer
    (additive, so the background's texture shows through it; adequate for
    a warm object on the scenes used here).  Geometry is in LR px of the
    sensor, relative to the scene center at ``t = 0``; the object moves at a
    constant ``velocity_px_s`` in scene coordinates.  The truth used for
    scoring has the object where it is at the reference frame's mean
    sample time (see :func:`mlx_sr.sensor.truth_at_scale`).
    """

    delta_k: float = 6.0
    body_px: tuple[float, float] = (1.6, 3.2)  # body semi-axes (x, y)
    head_radius_px: float = 1.1
    start_px: tuple[float, float] = (0.0, 1.0)  # body center offset from the scene center at t = 0
    velocity_px_s: tuple[float, float] = (2.0, 0.0)
    edge_px: float = 0.3  # soft edge width

    @property
    def speed_px_s(self) -> float:
        return float(math.hypot(*self.velocity_px_s))

    def displacement(self, t: np.ndarray) -> np.ndarray:
        """``(..., 2)`` displacement from the ``t = 0`` position."""
        t = np.asarray(t, float)
        return t[..., None] * np.asarray(self.velocity_px_s, float)

    def extent_px(self) -> float:
        """Distance from the body center to the farthest point of the figure."""
        return float(max(self.body_px[0], self.body_px[1] + 2.0 * self.head_radius_px) + self.edge_px)


@dataclass(kw_only=True)
class Capture:
    """A simulated capture plus all ground truth.

    ``scene_hr`` is the unblurred HR scene (degrees C) including the margin;
    ``dead_mask`` (24, 32) bool; ``fpn`` (24, 32) static offsets in K.
    ``meta`` holds ``"scene"`` (:class:`SceneMeta` or None), ``"seed"``,
    ``"n_frames"``, ``"duration_s"``, ``"noise_sigma_k"``, ``"motion_cfg"``,
    ``"gyro_cfg"`` and ``"oob_fraction"`` (fraction of sample footprints that
    left the HR canvas; should be 0).
    """

    subpages: list[Subpage]
    gyro: GyroTrace | None
    sensor: SensorConfig
    scene_hr: np.ndarray
    hr_factor: int = 8
    margin_lr: int = 4
    dead_mask: np.ndarray
    fpn: np.ndarray
    motion: MotionTrace
    meta: dict = field(default_factory=dict)

    @property
    def n_subpages(self) -> int:
        return len(self.subpages)

    @property
    def true_shifts(self) -> np.ndarray:
        """``(K, 2)`` exposure-averaged true shifts relative to the ``t = 0`` pose."""
        return np.array([sp.true_shift for sp in self.subpages], dtype=float)

    def ref_shift(self, ref_index: int = 0) -> np.ndarray:
        """True shift ``(2,)`` of subpage ``ref_index``: the reference shift of
        the grid that registration-based reconstructions live on."""
        return np.asarray(self.subpages[ref_index].true_shift, dtype=float).copy()

    def relative_true_shifts(self, ref_index: int = 0) -> np.ndarray:
        """True shifts relative to subpage ``ref_index`` (what registration estimates)."""
        s = self.true_shifts
        return s - s[ref_index]

    @property
    def subpage_windows(self) -> np.ndarray:
        """``(K, 2)`` exposure windows ``(t_start, t_end)``."""
        return np.array([(sp.t_start, sp.t_end) for sp in self.subpages], dtype=float)

    @property
    def scene_meta(self) -> "SceneMeta | None":
        return self.meta.get("scene")


@dataclass
class Registration:
    """Per-subpage shift estimates ``(K, 2)`` in (dx, dy) relative to ``ref_index``.

    ``gyro_bias``: estimated gyro bias (rad/s, same axis order as
    ``GyroTrace.omega``) when the method estimates it, else None.
    """

    shifts: np.ndarray
    confidence: np.ndarray
    method: str
    time_offset_s: float | None = None
    gyro_bias: np.ndarray | None = None
    info: dict = field(default_factory=dict)


@dataclass
class Reconstruction:
    """Reconstructed image ``(24 s, 32 s)`` on the target grid (see module docstring)."""

    image: np.ndarray
    certainty: np.ndarray | None
    scale: int
    method: str
    info: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Scene metadata (ROIs for metrics)
# ---------------------------------------------------------------------------

_EPS = 1e-9


@dataclass(frozen=True)
class Roi:
    """Axis-aligned region in LR scene coords, half-open ``[x0, x1) x [y0, y1)``."""

    x0: float
    y0: float
    x1: float
    y1: float

    @property
    def width(self) -> float:
        return self.x1 - self.x0

    @property
    def height(self) -> float:
        return self.y1 - self.y0

    @property
    def center(self) -> tuple[float, float]:
        return 0.5 * (self.x0 + self.x1), 0.5 * (self.y0 + self.y1)

    def to_scale(self, scale: float, shift: tuple[float, float] | np.ndarray = (0.0, 0.0)
                 ) -> tuple[slice, slice]:
        """``(rows, cols)`` slices of target-grid pixels lying fully inside the ROI.

        ``scale=1`` gives LR pixel indices.  ``shift`` is the reference shift
        of the target grid (``(0, 0)`` for the ``t = 0`` pose).
        """
        dx, dy = float(shift[0]), float(shift[1])
        c0 = math.ceil((self.x0 - dx) * scale - _EPS)
        c1 = math.floor((self.x1 - dx) * scale + _EPS)
        r0 = math.ceil((self.y0 - dy) * scale - _EPS)
        r1 = math.floor((self.y1 - dy) * scale + _EPS)
        return slice(max(r0, 0), max(r1, 0)), slice(max(c0, 0), max(c1, 0))

    def to_hr(self, hr_factor: int = 8, margin_lr: int = 4) -> tuple[slice, slice]:
        """``(rows, cols)`` slices of HR canvas pixels fully inside the ROI."""
        s = self.to_scale(hr_factor, shift=(-margin_lr, -margin_lr))
        return s


@dataclass(frozen=True)
class EdgeSpec:
    """Slanted edge.  The edge line is ``x_edge(y) = cx + (y - cy) * tan(angle)``
    (angle measured from vertical, positive = edge leans right going down).
    Pixels with ``x > x_edge(y)`` (``hot_side="right"``) are ``high_c``.
    ``roi`` contains only the edge and the two flat sides (no other features).
    """

    roi: Roi
    angle_deg: float
    center: tuple[float, float]
    low_c: float
    high_c: float
    hot_side: Literal["right", "left"] = "right"


@dataclass(frozen=True)
class BarGroup:
    """Square-wave bar group (duty 0.5).  ``orientation="x"``: intensity varies
    along x (vertical bars).  Bars start (hot) at ``roi.x0``; the group spans
    ``n_cycles * period_lr``.  ``roi`` is the exact extent of the bars.
    """

    roi: Roi
    period_lr: float
    n_cycles: int
    low_c: float
    high_c: float
    orientation: Literal["x", "y"] = "x"

    @property
    def freq_cyc_per_lr(self) -> float:
        return 1.0 / self.period_lr


@dataclass(frozen=True)
class HotSpot:
    """Small uniform hot disc of true temperature ``peak_c`` on ``background_c``.
    ``roi`` is a square around the disc with clearance for blur.
    """

    center: tuple[float, float]
    radius_lr: float
    peak_c: float
    background_c: float
    roi: Roi


@dataclass(frozen=True)
class FlatRegion:
    """Uniform region of temperature ``value_c``; ``roi`` keeps >= 2 LR px from
    any feature so blur and motion do not reach it.
    """

    roi: Roi
    value_c: float


@dataclass
class SceneMeta:
    """Metadata a scene generator attaches for metrics.

    All geometry is in LR scene coords (see module docstring).  Convert with
    ``Roi.to_scale(scale, shift)`` for target grids or ``Roi.to_hr`` for the HR
    canvas.  Lists are empty when a scene has no such feature.
    """

    kind: str
    shape_lr: tuple[int, int]
    hr_factor: int
    margin_lr: int
    background_c: float
    edge: EdgeSpec | None = None
    bars: list[BarGroup] = field(default_factory=list)
    hotspots: list[HotSpot] = field(default_factory=list)
    flat: list[FlatRegion] = field(default_factory=list)
    extra: dict = field(default_factory=dict)


@dataclass
class Scene:
    """HR scene ``hr`` (degrees C) of shape
    ``((rows + 2 margin) * hr_factor, (cols + 2 margin) * hr_factor)`` plus metadata.
    """

    hr: np.ndarray
    meta: SceneMeta
    hr_factor: int = 8
    margin_lr: int = 4
