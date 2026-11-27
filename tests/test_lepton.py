"""FLIR Lepton 3.5 forward model: full-frame readout, bolometer response,
rolling rows, on-chip filter stand-ins, and the pipeline controls on it."""

from __future__ import annotations

import math

import numpy as np
import pytest

from mlx_sr.pipeline import motion_diagnostics, nospread_trace, run_case
from mlx_sr.registration import register
from mlx_sr import metrics as M
from mlx_sr.sensor import (BOLOMETER_TRUNCATION, bolometer_sample_times, frame_sample_times,
                           simulate_capture, truth_at_scale)
from mlx_sr.types import DEAD_VALUE, GyroConfig, MotionConfig, MotionTrace, SensorConfig


def _clean(**kw) -> SensorConfig:
    base = dict(netd_frame_k=0.0, fpn_sigma_k=0.0, n_dead=0, psf_sigma_px=0.0, adc_lsb_k=0.0)
    base.update(kw)
    return SensorConfig.lepton35(**base)


def _const_trace(sensor: SensorConfig, shift: tuple[float, float], t_end: float = 10.0) -> MotionTrace:
    fx, fy = sensor.f_px
    th = [math.atan(shift[0] / fx), math.atan(shift[1] / fy)]
    return MotionTrace(t=np.array([-1.0, t_end]), theta=np.array([th, th]))


def _pan_trace(sensor: SensorConfig, rate_px_s: float, t_end: float = 10.0) -> MotionTrace:
    """Constant yaw rate giving ``rate_px_s`` LR px/s at the array center (small angles)."""
    fx, _ = sensor.f_px
    t = np.linspace(-1.0, t_end, 20001)
    yaw = rate_px_s / fx * t
    return MotionTrace(t=t, theta=np.column_stack([yaw, np.zeros_like(t)]))


# Configuration ---------------------------------------------------------------


def test_lepton_config_geometry_and_noise():
    s = SensorConfig.lepton35()
    assert s.shape == (24, 32) and s.subpages_per_frame == 1 and s.readout == "full"
    # Center-of-array pitch of the full 160 px / 57 deg array: 80 / tan(28.5 deg) px per rad.
    expect = 80.0 / math.tan(math.radians(28.5)) * math.pi / 180.0
    np.testing.assert_allclose(s.px_per_deg, (expect, expect), rtol=1e-12)
    assert 2.5 < s.px_per_deg[0] < 2.6
    assert s.row_offset == 48 and s.full_rows == 120
    np.testing.assert_allclose(s.readout_period_s, 1.0 / (3 * 8.7))
    assert s.noise_sigma_k == pytest.approx(0.05)
    tf = SensorConfig.lepton35(temporal_filter_alpha=0.5)
    assert tf.noise_sigma_k == pytest.approx(0.05 * math.sqrt(0.5 / 1.5))
    assert np.all(s.subpage_mask(0))
    with pytest.raises(ValueError):
        s.subpage_mask(1)


def test_lepton_config_validation():
    with pytest.raises(ValueError):
        SensorConfig.bab(temporal_filter_alpha=0.5)  # needs the bolometer model
    with pytest.raises(ValueError):
        SensorConfig.lepton35(temporal_filter_alpha=1.5)
    with pytest.raises(ValueError):
        SensorConfig.lepton35(time_constant_s=0.05)  # 3 tau + readout exceeds the frame period
    with pytest.raises(ValueError):
        SensorConfig.lepton35(row_offset=100)
    with pytest.raises(ValueError):
        simulate_capture(np.zeros((32 * 8, 40 * 8)), SensorConfig.bab(readout="full"), None, None, 1, 0)


# Forward model ---------------------------------------------------------------


@pytest.mark.parametrize("kind", ["chart", "textured"])
def test_static_ideal_equals_block_mean(kind, chart, textured):
    scene = chart if kind == "chart" else textured
    s = _clean()
    cap = simulate_capture(scene, s, None, None, n_frames=3, seed=0)
    assert cap.n_subpages == 3
    assert [sp.frame_index for sp in cap.subpages] == [0, 1, 2]
    assert [sp.subpage_id for sp in cap.subpages] == [0, 0, 0]
    truth = truth_at_scale(cap, 1)
    for sp in cap.subpages:
        assert sp.mask.all()
        np.testing.assert_allclose(sp.values, truth, atol=1e-9)
    assert np.allclose(cap.true_shifts, 0.0)


def test_frame_timing_and_windows():
    s = _clean()
    cap = simulate_capture(np.zeros((32 * 8, 40 * 8)), s, None, None, n_frames=4, seed=0)
    for k, sp in enumerate(cap.subpages):
        ts, w = frame_sample_times(s, k)
        assert w.sum() == pytest.approx(1.0)
        assert ts.min() >= 0.0
        lo, hi = sp.t_support
        assert lo == pytest.approx(ts.min()) and hi == pytest.approx(ts.max())
        # Equivalent box: same weighted mean time and spread as the response.
        mu = w @ ts
        assert 0.5 * (sp.t_start + sp.t_end) == pytest.approx(mu)
        assert (sp.t_end - sp.t_start) == pytest.approx(math.sqrt(12.0 * (w @ (ts - mu) ** 2)))
        assert lo < sp.t_start < sp.t_end
    starts = cap.subpage_windows[:, 0]
    np.testing.assert_allclose(np.diff(starts), 1.0 / 8.7, rtol=1e-9)
    # Support: 3 tau of response before the first window row, up to the last row read.
    # Window row i is read at (48 + i + 0.5) / 120 of the readout; its
    # samples reach back almost 3 tau.
    times = bolometer_sample_times(s, 0.0)
    np.testing.assert_allclose(times[:, 0] - times[:, 0][0], np.arange(24) / 120 * s.readout_period_s,
                               atol=1e-12)
    age_max = (48.5 / 120) * s.readout_period_s - times[0].min()
    assert 0.8 * BOLOMETER_TRUNCATION * s.time_constant_s < age_max < BOLOMETER_TRUNCATION * s.time_constant_s


def test_constant_shift_matches_shifted_truth(textured):
    s = _clean(psf_sigma_px=0.0)
    shift = (0.37, -0.81)
    cap = simulate_capture(textured, s, _const_trace(s, shift), None, n_frames=2, seed=0)
    np.testing.assert_allclose(cap.true_shifts, [shift] * 2, atol=1e-12)
    expect = truth_at_scale(cap, 1, shift=shift)
    for sp in cap.subpages:
        np.testing.assert_allclose(sp.values, expect, atol=1e-9)


def test_pan_lags_read_time_and_shears_rows(textured):
    """A constant pan: the frame's mean pose is the pose at the response-weighted
    mean sample time, and later rows (read later) see a larger shift."""
    s = _clean(time_constant_s=0.012)
    v = 6.0  # LR px / s (stays inside the 4 px scene margin)
    cap = simulate_capture(textured, s, _pan_trace(s, v), None, n_frames=2, seed=0)
    for k, sp in enumerate(cap.subpages):
        ts, w = frame_sample_times(s, k)
        assert sp.true_shift[0] == pytest.approx(v * (w @ ts), rel=1e-3)  # up to the tan nonlinearity
    times = bolometer_sample_times(s, 0.0)
    row_shift = v * times.mean(axis=1)
    np.testing.assert_allclose(np.diff(row_shift), v * s.readout_period_s / 120, rtol=1e-9)
    # Each row equals the truth at that row's mean shift, up to the (small)
    # smear within the response: compare against the frame-mean shift.
    sp = cap.subpages[0]
    per_row = np.stack([truth_at_scale(cap, 1, shift=(r, 0.0))[i] for i, r in
                        enumerate(row_shift + (cap.subpages[0].true_shift[0] - row_shift.mean()))])
    single = truth_at_scale(cap, 1, shift=(sp.true_shift[0], 0.0))
    err_rows = np.abs(sp.values - per_row).max()
    err_single = np.abs(sp.values - single).max()
    assert err_rows < 0.5 * err_single


def test_time_constant_sets_blur():
    s_fast, s_slow = _clean(time_constant_s=0.004), _clean(time_constant_s=0.024)
    mot = MotionConfig.natural(0.3, drift_rms_deg=0.0)
    img = np.zeros((32 * 8, 40 * 8))
    b_fast = motion_diagnostics(simulate_capture(img, s_fast, mot, None, 8, seed=3))["intra_blur_px"]
    b_slow = motion_diagnostics(simulate_capture(img, s_slow, mot, None, 8, seed=3))["intra_blur_px"]
    assert b_slow > 2.0 * b_fast


def test_dead_pixels_and_noise(flat):
    s = SensorConfig.lepton35(n_dead=7, fpn_sigma_k=0.0, adc_lsb_k=0.0)
    cap = simulate_capture(flat, s, None, None, n_frames=6, seed=4)
    assert cap.dead_mask.sum() == 7
    truth = truth_at_scale(cap, 1)
    res = []
    for sp in cap.subpages:
        assert np.all(sp.values[cap.dead_mask] == DEAD_VALUE)
        assert not sp.mask[cap.dead_mask].any() and sp.mask.sum() == 768 - 7
        res.append((sp.values - truth)[sp.mask])
    assert np.std(np.concatenate(res)) == pytest.approx(0.05, rel=0.1)


def test_temporal_filter_static_is_exact_and_denoises(flat):
    a = 0.5
    s0 = _clean(temporal_filter_alpha=a)
    cap = simulate_capture(flat, s0, None, None, n_frames=3, seed=0)
    truth = truth_at_scale(cap, 1)
    for sp in cap.subpages:
        np.testing.assert_allclose(sp.values, truth, atol=1e-9)
    s = SensorConfig.lepton35(temporal_filter_alpha=a, fpn_sigma_k=0.0, adc_lsb_k=0.0)
    cap = simulate_capture(flat, s, None, None, n_frames=12, seed=5)
    late = np.concatenate([(sp.values - truth).ravel() for sp in cap.subpages[4:]])
    assert np.std(late) == pytest.approx(s.noise_sigma_k, rel=0.12)
    assert s.noise_sigma_k < 0.6 * 0.05


def test_temporal_filter_mixes_poses(textured):
    """With the temporal filter a frame's pose is a blend of earlier internal frames."""
    s0, s1 = _clean(), _clean(temporal_filter_alpha=0.5)
    v = 6.0
    c0 = simulate_capture(textured, s0, _pan_trace(s0, v), None, 3, seed=0)
    c1 = simulate_capture(textured, s1, _pan_trace(s1, v), None, 3, seed=0)
    # The filtered frame lags the unfiltered one (it remembers older poses):
    # in steady state an IIR with alpha 0.5 lags by (1 - a) / a = 1 internal frame.
    lag = (c0.true_shifts[:, 0] - c1.true_shifts[:, 0]) / v
    assert np.all(lag > 0.0)
    assert lag[2] == pytest.approx(1.0 / (3 * 8.7), rel=0.05)


def test_spatial_filter_reduces_noise(flat):
    kw = dict(fpn_sigma_k=0.0, adc_lsb_k=0.0, n_dead=0)
    a = simulate_capture(flat, SensorConfig.lepton35(**kw), None, None, 4, seed=1)
    b = simulate_capture(flat, SensorConfig.lepton35(spatial_filter_sigma_px=0.7, **kw), None, None, 4, seed=1)
    t = truth_at_scale(a, 1)
    sa = np.std([sp.values - t for sp in a.subpages])
    sb = np.std([sp.values - t for sp in b.subpages])
    assert sb < 0.6 * sa


# Pipeline controls -------------------------------------------------------------


def test_nospread_twin_keeps_blur_and_removes_spread(chart):
    s = SensorConfig.lepton35()
    cap = simulate_capture(chart, s, MotionConfig.natural(0.1), None, n_frames=8, seed=2)
    twin = simulate_capture(chart, s, nospread_trace(cap), None, n_frames=8, seed=2)
    d0, d1 = motion_diagnostics(cap), motion_diagnostics(twin)
    assert d0["shift_spread_px"] > 0.2
    assert d1["shift_spread_px"] < 1e-3
    assert d1["intra_blur_px"] == pytest.approx(d0["intra_blur_px"], rel=0.02)


def test_nospread_rejects_temporal_filter(chart):
    s = SensorConfig.lepton35(temporal_filter_alpha=0.5)
    cap = simulate_capture(chart, s, MotionConfig.natural(0.1), None, n_frames=4, seed=2)
    with pytest.raises(ValueError):
        nospread_trace(cap)


def test_image_registration_is_accurate(chart):
    s = SensorConfig.lepton35(n_dead=7)
    cap = simulate_capture(chart, s, MotionConfig.natural(0.1), GyroConfig(), n_frames=16, seed=1000)
    reg = register(cap, "gn", ref_index=0)
    assert M.registration_rms(reg.shifts, cap.relative_true_shifts(0), remove="ref") < 0.08


def test_run_case_end_to_end(chart):
    s = SensorConfig.lepton35(n_dead=7)
    res = run_case(chart, s, MotionConfig.natural(0.1), GyroConfig(), 16, 1000, reg_method="gn",
                   baselines=("bicubic", "average"), oracle=("btv",), still_control=("btv",),
                   nospread_control=("btv",))
    assert res["capture"].n_subpages == 16
    assert res["nospread_residual_px"] < 1e-3
    for name in ("bicubic", "average", "btv", "btv@true", "btv@still", "btv@nospread"):
        assert np.isfinite(res["metrics"][name]["psnr"])
    # Natural hand motion gives real sub-pixel spread on the Lepton, and BTV
    # recovers detail above Nyquist that the no-spread twin cannot.
    assert res["shift_spread_px"] > 0.3
    assert res["spread_hf_gain"] > 0.2


def test_lepton25_config():
    s = SensorConfig.lepton25()
    assert s.variant == "LEPTON25" and s.shape == (24, 32) and s.subpages_per_frame == 1
    expect = 40.0 / math.tan(math.radians(25.0)) * math.pi / 180.0  # 80 px over 50 deg, center pitch
    np.testing.assert_allclose(s.px_per_deg, (expect, expect), rtol=1e-12)
    assert 1.45 < s.px_per_deg[0] < 1.55
    assert s.full_rows == 60 and s.row_offset == 18
    assert s.psf_sigma_px == 0.4 and s.noise_sigma_k == pytest.approx(0.05)
    # The window's rows sit at the same relative place in a shorter array: they are read earlier
    # in the frame than the 3.5's but over a larger fraction of it.
    t25 = bolometer_sample_times(s, 0.0)[:, 0]
    t35 = bolometer_sample_times(SensorConfig.lepton35(), 0.0)[:, 0]
    assert (t25[-1] - t25[0]) > (t35[-1] - t35[0])


def test_lepton25_static_ideal(chart):
    s = SensorConfig.lepton25(netd_frame_k=0.0, fpn_sigma_k=0.0, n_dead=0, psf_sigma_px=0.0, adc_lsb_k=0.0)
    cap = simulate_capture(chart, s, None, None, n_frames=2, seed=0)
    for sp in cap.subpages:
        np.testing.assert_allclose(sp.values, truth_at_scale(cap, 1), atol=1e-9)


# Moving objects ------------------------------------------------------------------


def test_moving_object_follows_its_path():
    from mlx_sr.types import MovingObject

    s = _clean()
    flat = np.full((36 * 8, 44 * 8), 25.0)
    cols = np.arange(32) + 0.5
    for v in (0.2, 2.0):
        mo = MovingObject(velocity_px_s=(v, 0.0), start_px=(-4.0, 1.0))
        cap = simulate_capture(flat, s, None, None, 16, 0, moving=mo)
        ft = cap.meta["moving_object"]["frame_times"]
        for k in (0, 15):
            obj = truth_at_scale(cap, 1, ref_index=k) - 25.0
            fr = cap.subpages[k].values - 25.0
            assert (obj * cols).sum() / obj.sum() == pytest.approx(16 - 4 + v * ft[k], abs=0.01)
            assert (fr * cols).sum() / fr.sum() == pytest.approx(16 - 4 + v * ft[k], abs=0.01)
            # Up to smear within the response and the rolling-row lag.
            assert np.abs(fr - obj).max() < 0.01 * max(v, 1.0) + 1e-3


def test_moving_object_trail_and_metrics(chart):
    from mlx_sr.sensor import object_trail_mask
    from mlx_sr.types import MovingObject

    s = SensorConfig.lepton35(n_dead=7)
    mo = MovingObject(velocity_px_s=(2.0, 0.0), start_px=(-2.0, 1.0))
    res = run_case(chart, s, MotionConfig.natural(0.1), None, 16, 1000, reg_method="gn", ref_index=15,
                   baselines=("average",), oracle=False, still_control=("btv",), moving=mo)
    cap = res["capture"]
    trail = object_trail_mask(cap, 2, 15)
    still = object_trail_mask(simulate_capture(chart, s, None, None, 16, 1000,
                                               moving=MovingObject(velocity_px_s=(0.0, 0.0))), 2, 15)
    assert trail.sum() > 1.5 * still.sum()  # the trail is longer than the figure
    m = res["metrics"]
    for name in ("bicubic", "average", "btv", "btv@still"):
        assert np.isfinite(m[name]["object_psnr"]) and np.isfinite(m[name]["background_psnr"])
    # Fusing frames of a moving figure ghosts it: BTV is worse on the trail than off it.
    assert m["btv"]["object_psnr"] < m["btv"]["background_psnr"] - 3.0


def test_moving_object_needs_bolometer(chart):
    from mlx_sr.types import MovingObject

    with pytest.raises(ValueError):
        simulate_capture(chart, SensorConfig.bab(), None, None, 2, 0, moving=MovingObject())
