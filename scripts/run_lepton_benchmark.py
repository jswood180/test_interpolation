"""Benchmark sweeps for the FLIR Lepton 3.5 and 2.5 sensor models.

Same pipeline, controls and significance rule as ``run_benchmark.py`` (it
reuses that script's worker and table helpers), on a 24 x 32 window at the
center of the Lepton array (``SensorConfig.lepton35()`` or ``lepton25()``).
Writes ``results.csv`` and ``results.md`` to ``docs/results/lepton/`` (3.5)
or ``docs/results/lepton25/`` (2.5), or ``--out``, so the MLX90640 results
in ``docs/results/`` are left untouched.

Usage::

    python scripts/run_lepton_benchmark.py                    # Lepton 3.5, full sweep
    python scripts/run_lepton_benchmark.py --model lepton25   # Lepton 2.5
    python scripts/run_lepton_benchmark.py --quick            # smoke run, written to a new temp directory

Sweeps:

Registration is image-only Gauss-Newton (``reg_method="gn"``): on the
Lepton it is several times more accurate than the MLX-tuned gyro hybrid
(whose gyro path assumes a box exposure and no rolling readout), so the
hybrid is reported only as the alternative (``BTV hybrid`` columns).

``lepton_central``
    Chart / people / textured scenes; natural tremor RMS 0.05, 0.1, 0.3 and
    0.5 deg (each with the default 0.2 deg drift), 0.1 deg without drift,
    and two deliberate circular wobbles scaled to the Lepton's pixel pitch
    (+/-0.25 deg at 0.5 Hz, +/-0.5 deg at 1 Hz: about the same motion in
    pixels as the MLX +/-1-2 deg wobbles on the BAB on the 3.5).  K = 16
    frames at 8.7 Hz (1.84 s), on-chip filters off, the model's default
    PSF, hybrid and image-only registration, oracle, still and no-spread
    twins.
``lepton_psf``
    True PSF sigma around the model default while the reconstruction
    assumes the default (3.5: 0.4 / 0.55 / 0.68 / 0.85 px, 0.68 the
    datasheet minimum-MTF bound; 2.5: 0.3 / 0.4 / 0.54 / 0.7 px, 0.54 the
    bound).
``lepton_netd``
    Per-frame noise 0.035 / 0.05 / 0.1 / 0.2 K (the 35-50 mK datasheet
    figures are measured with the on-chip filters on; unfiltered noise is
    not published).
``lepton_filters``
    On-chip filters: none, temporal IIR (alpha 0.5), spatial stand-in
    (sigma 0.5 LR px) and both.  With the temporal filter there is no
    no-spread twin, so compare ``motion dB`` / ``ΔHF still``.
``lepton_tau``
    Detector time constant 6 / 12 / 24 ms.
``lepton_moving``
    Frames per reconstruction (8 / 16 / 32 / 48, i.e. 0.9-5.5 s at 8.7 Hz)
    against a warm person-like figure (6 K, about 3 x 9 px) crossing the
    chart at 0 (absent) / 0.5 / 2 / 8 LR px/s.  The reconstruction is
    referenced to the latest frame, as a live display would be, with the
    figure at the window center at that frame's time.  Tremor 0.1 deg (+
    drift), image-only registration, still twin (with the same figure).
    ``object PSNR`` is over the figure's trail (everywhere it was during the
    window, dilated by 1 LR px), ``background PSNR`` over the rest.
``lepton_reg``
    Registration only (gyro, gn, hybrid) against scene contrast: textured
    scene at 0.03 / 0.1 / 0.3 / 1 / 3 K RMS, tremor 0.1 and 0.3 deg, with
    the default random gyro bias (0.05-1 deg/s, uncalibrated) and with a
    calibrated gyro (0.01 deg/s residual bias).

All cases: 7 dead pixels (1 % of the 768 window pixels: the datasheet's
> 99 % operability, worst case), simulated 400 Hz gyro, 2x output.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np  # noqa: E402

import run_benchmark as RB  # noqa: E402

LEPTON_MOTIONS: dict[str, tuple[str, dict]] = {
    "t0.05": ("tremor 0.05 deg", dict(tremor_rms_deg=0.05)),
    "t0.1_nodrift": ("tremor 0.1 deg, no drift", dict(tremor_rms_deg=0.1, drift_rms_deg=0.0)),
    "t0.1": ("tremor 0.1 deg", dict(tremor_rms_deg=0.1)),
    "t0.3": ("tremor 0.3 deg", dict(tremor_rms_deg=0.3)),
    "t0.5": ("tremor 0.5 deg", dict(tremor_rms_deg=0.5)),
    "lwob0.25_0.5hz": ("wobble +/-0.25 deg 0.5 Hz",
                       dict(tremor_rms_deg=0.1, wobble_amp_deg=0.25, wobble_hz=0.5)),
    "lwob0.5_1hz": ("wobble +/-0.5 deg 1 Hz", dict(tremor_rms_deg=0.1, wobble_amp_deg=0.5, wobble_hz=1.0)),
}
CENTRAL_ORDER = list(LEPTON_MOTIONS)
N_DEAD_LEPTON = 7
FILTERS = {
    "none": dict(),
    "temporal": dict(temporal_filter_alpha=0.5),
    "spatial": dict(spatial_filter_sigma_px=0.5),
    "both": dict(temporal_filter_alpha=0.5, spatial_filter_sigma_px=0.5),
}


MODELS = {
    # model -> (variant, default PSF, PSF sweep, output directory)
    "lepton35": ("LEPTON35", 0.55, (0.4, 0.55, 0.68, 0.85), "lepton"),
    "lepton25": ("LEPTON25", 0.4, (0.3, 0.4, 0.54, 0.7), "lepton25"),
}
CALIBRATED_BIAS = (0.01, -0.01, 0.01)
WINDOW_FRAMES = (8, 16, 32, 48)
OBJECT_SPEEDS = (None, 0.5, 2.0, 8.0)  # LR px / s; None = no object


def build_cases(quick: bool, seeds: int | None, model: str = "lepton35") -> list[dict]:
    n_seed = seeds if seeds is not None else (1 if quick else 5)
    variant, psf0, psf_sweep, _ = MODELS[model]
    cases: list[dict] = []

    def add(sweep, **kw):
        base = dict(sweep=sweep, scene="chart", variant=variant, motion="t0.1", refresh_hz=8.7,
                    n_frames=16, psf_sigma_px=None, psf_assumed=None, scale=2, contrast_k=None,
                    image_only=False, exposure="bolometer", n_dead=N_DEAD_LEPTON, netd_frame_k=None,
                    temporal_filter_alpha=None, spatial_filter_sigma_px=None, time_constant_s=None,
                    filters="none", reg_method="gn", gyro_bias_dps=None, gyro="random bias",
                    object_speed=None, ref="first", nospread=True)
        base.update(kw)
        for seed in range(n_seed):
            cases.append(dict(base, seed=1000 + seed))

    if quick:
        for m in ("t0.1_nodrift", "t0.1", "lwob0.5_1hz"):
            add("lepton_central", motion=m, image_only=True)
        add("lepton_psf", psf_sigma_px=psf_sweep[2], psf_assumed=psf0)
        add("lepton_filters", filters="temporal", **FILTERS["temporal"])
        add("lepton_reg", scene="textured", contrast_k=0.1, gyro_bias_dps=CALIBRATED_BIAS, gyro="calibrated")
        add("lepton_moving", n_frames=32, object_speed=2.0, ref="last", nospread=False)
        return cases

    for scene in ("chart", "people", "textured"):
        for m in CENTRAL_ORDER:
            add("lepton_central", scene=scene, motion=m, image_only=True)
    for ps in psf_sweep:
        add("lepton_psf", psf_sigma_px=ps, psf_assumed=psf0)
    for nz in (0.035, 0.05, 0.1, 0.2):
        add("lepton_netd", netd_frame_k=nz)
    for name, kw in FILTERS.items():
        add("lepton_filters", filters=name, **kw)
    for tau in (0.006, 0.012, 0.024):
        add("lepton_tau", motion="t0.3", time_constant_s=tau)
    for nf in WINDOW_FRAMES:
        for v in OBJECT_SPEEDS:
            add("lepton_moving", n_frames=nf, object_speed=v, ref="last", nospread=False)
    for c in (0.03, 0.1, 0.3, 1.0, 3.0):
        for m in ("t0.1", "t0.3"):
            add("lepton_reg", scene="textured", contrast_k=c, motion=m)
            add("lepton_reg", scene="textured", contrast_k=c, motion=m, gyro_bias_dps=CALIBRATED_BIAS,
                gyro="calibrated")
    return cases


def run_one(case: dict) -> dict:
    RB.MOTIONS.update(LEPTON_MOTIONS)  # worker processes import a fresh run_benchmark
    return RB.run_one(case)


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------

_c, _d, _t = RB._cell, RB._dcell, RB._table


def _label(m: str) -> str:
    return LEPTON_MOTIONS[m][0]


def central_tables(fr) -> list[str]:
    c = fr.where(sweep="lepton_central")
    out = []
    for scene in c.unique("scene"):
        sub = c.where(scene=scene)
        ms = [m for m in CENTRAL_ORDER if m in sub.unique("motion")]
        n = len(sub.where(motion=ms[0]))
        out.append(f"### {scene} (n = {n} seeds per row)\n")
        rows = []
        for m in ms:
            d = sub.where(motion=m)
            rows.append([_label(m), _c(d, "shift_spread_px"), _c(d, "intra_blur_px"), _c(d, "bicubic.psnr"),
                         _c(d, "average.psnr"), _c(d, "btv@still.psnr"), _c(d, "btv@nospread.psnr"),
                         _c(d, "btv.psnr"), _c(d, "btv@true.psnr"), _c(d, "btv@hybrid.psnr"),
                         _d(d, "motion_gain_db"), _d(d, "spread_gain_db"), _d(d, "spread_hf_gain"),
                         _d(d, "spread_hf_gain_oracle"), _c(d, "btv@still.hf_fidelity"), _c(d, "btv.hf_fidelity")])
        out.append(_t(["motion", "spread px", "blur px", "bicubic", "average", "BTV still", "BTV no-spread",
                       "BTV", "BTV true", "BTV hybrid", "motion dB", "spread dB", "ΔHF spread", "ΔHF spread true",
                       "HF still", "HF BTV"], rows))
        out.append("")
        rows = []
        for m in ms:
            d = sub.where(motion=m)
            rows.append([_label(m), _c(d, "reg.rms_px", 3), _c(d, "reg_hybrid.rms_px", 3),
                         _d(d, "oracle_gap_db"), _d(d, "hybrid_minus_gn_db"), _c(d, "average.flat_sigma_k", 3),
                         _c(d, "btv.mtf50"), _c(d, "btv@still.mtf50"), _c(d, "oob_fraction", 3)])
        out.append(_t(["motion", "gn RMS px", "hybrid RMS px", "oracle gap dB", "hybrid - gn dB",
                       "flat σ average", "MTF50 BTV", "MTF50 BTV still", "off-canvas"], rows))
        out.append("")
    return out


def side_tables(fr) -> list[str]:
    specs = [
        ("lepton_psf", "psf_sigma_px", "true PSF σ px", "Reconstruction assumes the model's default PSF."),
        ("lepton_netd", "netd_frame_k", "noise K / frame", "Per-frame temporal noise sigma."),
        ("lepton_filters", "filters", "on-chip filters",
         "temporal = IIR alpha 0.5 over the 26.1 Hz internal frames; spatial = Gaussian σ 0.5 LR px "
         "(stand-ins: FLIR's filters are undocumented).  No no-spread twin with the temporal filter."),
        ("lepton_tau", "time_constant_s", "time constant s", "Tremor 0.3 deg (+ drift)."),
    ]
    out = []
    for sweep, col, label, note in specs:
        s = fr.where(sweep=sweep)
        if not len(s):
            continue
        out.append(f"### {sweep.replace('lepton_', '')}\n")
        out.append(note + f"  Motion: {_label(s.unique('motion')[0])}.\n")
        rows = []
        for x in s.unique(col):
            d = s.where(**{col: x})
            rows.append([str(x), str(len(d)), _c(d, "intra_blur_px"), _c(d, "average.psnr"), _c(d, "btv@still.psnr"),
                         _c(d, "btv@nospread.psnr"), _c(d, "btv.psnr"), _d(d, "motion_gain_db"),
                         _d(d, "motion_hf_gain"), _d(d, "spread_gain_db"), _d(d, "spread_hf_gain"),
                         _d(d, "oracle_gap_db")])
        out.append(_t([label, "n", "blur px", "average", "BTV still", "BTV no-spread", "BTV", "motion dB",
                       "ΔHF still", "spread dB", "ΔHF spread", "oracle gap"], rows))
        out.append("")
    return out


def moving_tables(fr) -> list[str]:
    s = fr.where(sweep="lepton_moving")
    if not len(s):
        return []
    out = ["### window length vs moving object\n",
           "Chart scene, tremor 0.1 deg (+ drift), reconstruction of the latest frame.  `bicubic` "
           "upsamples that frame alone (no history).  PSNR regions: `figure` = where the figure is in "
           "the latest frame; `trail` = everywhere it was during the window (figure plus ghosts); "
           "`background` = the rest; `trail area` = trail fraction of the image.  `motion dB` = BTV "
           "minus its still twin (same figure).  HF is over the whole image.\n"]
    rows = []
    for v in OBJECT_SPEEDS:
        for nf in WINDOW_FRAMES:
            d = s.where(n_frames=nf, object_speed=v)
            if not len(d):
                continue
            lab = "none" if v is None else f"{v:g}"
            obj = v is not None
            na = lambda col: _c(d, col) if obj else "n/a"  # noqa: E731
            rows.append([lab, str(nf), f"{nf / 8.7:.1f}", _c(d, "btv.psnr"), na("btv.object_now_psnr"),
                         na("btv.object_psnr"), na("btv.background_psnr"), _c(d, "bicubic.psnr"),
                         na("bicubic.object_now_psnr"), na("bicubic.object_psnr"), na("average.object_psnr"),
                         _c(d, "btv.hf_fidelity"), _d(d, "motion_gain_db"), _c(d, "reg.rms_px", 3),
                         na("btv.object_fraction"), _c(d, "time.btv", 1)])
    out.append(_t(["speed px/s", "frames", "window s", "BTV", "BTV figure", "BTV trail", "BTV background",
                   "bicubic", "bicubic figure", "bicubic trail", "average trail", "HF BTV", "motion dB",
                   "gn RMS px", "trail area", "BTV s"], rows))
    out.append("")
    return out


def reg_tables(fr) -> list[str]:
    s = fr.where(sweep="lepton_reg")
    if not len(s):
        return []
    out = ["### registration vs contrast\n",
           "Registration RMS error (LR px, relative to the reference frame) on the textured scene.  "
           "`random bias` = the default simulated gyro (bias 0.05-1 deg/s, not calibrated); "
           "`calibrated` = 0.01 deg/s residual bias, as after measuring the bias during a still "
           "period before the burst.  Median and mean ± std over seeds.\n"]
    rows = []
    for c in sorted(s.unique("contrast_k")):
        for m in [m for m in CENTRAL_ORDER if m in s.unique("motion")]:
            for g in ("random bias", "calibrated"):
                d = s.where(contrast_k=c, motion=m, gyro=g)
                if not len(d):
                    continue
                cells = []
                for meth in ("gyro", "gn", "hybrid"):
                    col = f"reg_{meth}.rms_px"
                    v = d[col].astype(float).to_numpy()
                    cells.append(f"{np.median(v):.3f} ({_c(d, col, 3)})")
                rows.append([f"{c:g}", _label(m), g] + cells)
    out.append(_t(["contrast K", "motion", "gyro", "gyro only", "image only (gn)", "hybrid"], rows))
    out.append("")
    return out


def write_markdown(fr, path: Path, meta: dict) -> None:
    variant, psf0, _, _ = MODELS[meta["model"]]
    name = {"LEPTON35": "Lepton 3.5", "LEPTON25": "Lepton 2.5"}[variant]
    from mlx_sr.types import SensorConfig

    sensor = SensorConfig.lepton35() if variant == "LEPTON35" else SensorConfig.lepton25()
    full = "160 x 120" if variant == "LEPTON35" else "80 x 60"
    lines = [
        f"# {name} benchmark results",
        "",
        f"Generated by `scripts/run_lepton_benchmark.py --model {meta['model']}`"
        + (" with `--quick` (smoke run; not for conclusions)" if meta["quick"] else "")
        + f".  {meta['n_cases']} cases, {meta['runtime_s']:.0f} s wall time on {meta['jobs']} worker processes.  "
        "Mean ± sample std over seeds; simulation only.",
        "",
        f"Significance as in `docs/results/results.md`: paired differences marked {RB.SIG} have "
        "|mean| > 2 std / √n.",
        "",
        f"Sensor: `SensorConfig.{meta['model']}()`, a 24 x 32 window at the center of the {full} array "
        f"({sensor.px_per_deg[0]:.2f} px/deg), 8.7 Hz unique frames, bolometer response with τ = 12 ms and "
        "rolling row readout over one 26.1 Hz internal frame, 0.05 K noise per frame, FPN 0.05 K, "
        f"PSF σ {psf0} px, "
        f"{N_DEAD_LEPTON} dead pixels, 0.01 K quantization, on-chip filters off unless a sweep turns "
        "them on.  K = 16 frames (1.84 s), 2x output, image-only (gn) registration; the gyro hybrid is the "
        "alternative column.  "
        + RB.KNOWN_NOTE,
        "",
        "Columns as in the MLX results.  `blur px` here is the RMS pose spread inside one frame "
        "(bolometer smear plus rolling-readout shear), which the reconstruction does not model.  "
        "`off-canvas` is the fraction of pose samples whose footprint left the simulated scene "
        "(should be 0).",
        "",
        "## Central sweep",
        "",
    ]
    lines += central_tables(fr)
    lines += ["## Side sweeps", ""]
    lines += side_tables(fr)
    lines += moving_tables(fr)
    lines += reg_tables(fr)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", choices=sorted(MODELS), default="lepton35")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--seeds", type=int, default=None)
    ap.add_argument("--jobs", type=int, default=None)
    ap.add_argument("--sweeps", default=None,
                    help="comma-separated subset: lepton_central,lepton_psf,lepton_netd,lepton_filters,lepton_tau,"
                         "lepton_moving,lepton_reg")
    args = ap.parse_args(argv)
    if args.out is None:
        if args.quick:
            import tempfile

            args.out = Path(tempfile.mkdtemp(prefix="mlx_sr-lepton-quick-"))
        else:
            args.out = ROOT / "docs" / "results" / MODELS[args.model][3]
    cases = build_cases(args.quick, args.seeds, args.model)
    if args.sweeps:
        keep = set(args.sweeps.split(","))
        cases = [c for c in cases if c["sweep"] in keep]
    jobs = args.jobs or max(1, min(len(cases), os.cpu_count() or 1))
    args.out.mkdir(parents=True, exist_ok=True)
    print(f"{len(cases)} cases on {jobs} worker(s) -> {args.out}", flush=True)
    t0 = time.perf_counter()
    rows = []
    if jobs == 1:
        RB._init_worker()
        rows = [run_one(c) for c in cases]
    else:
        with ProcessPoolExecutor(max_workers=jobs, initializer=RB._init_worker) as ex:
            for i, r in enumerate(ex.map(run_one, cases, chunksize=1)):
                rows.append(r)
                if (i + 1) % max(1, len(cases) // 10) == 0:
                    print(f"  {i + 1}/{len(cases)} cases, {time.perf_counter() - t0:.0f} s", flush=True)
    runtime = time.perf_counter() - t0
    fr = RB.Frame(rows)
    RB.write_csv(rows, args.out / "results.csv")
    write_markdown(fr, args.out / "results.md", dict(quick=args.quick, n_cases=len(cases), runtime_s=runtime,
                                                     jobs=jobs, model=args.model))
    print(f"done in {runtime:.0f} s; wrote results.csv, results.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
