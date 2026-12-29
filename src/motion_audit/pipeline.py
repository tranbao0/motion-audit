"""End-to-end Motion Audit pipeline orchestrator."""

from __future__ import annotations

import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from motion_audit.critic import run_critic
from motion_audit.detector import detect_anomalies
from motion_audit.evidence import generate_evidence
from motion_audit.models import AuditConfig, AuditReport
from motion_audit.report import write_report_html, write_report_json, write_report_markdown
from motion_audit.signals import SignalSeries, extract_signals


def _downsample_series(arr: np.ndarray, max_points: int = 360) -> list[float]:
    if arr.size == 0:
        return []
    if arr.size <= max_points:
        return [round(float(x), 3) for x in arr]
    # Max-pool into buckets so sharp 1-frame spikes never disappear from sparklines
    edges = np.linspace(0, arr.size, max_points + 1, dtype=np.int32)
    out = []
    for i in range(max_points):
        lo, hi = int(edges[i]), int(edges[i + 1])
        seg = arr[lo:hi]
        out.append(round(float(seg.max()) if seg.size else 0.0, 3))
    return out


def _build_timeline(signals: SignalSeries) -> dict[str, list[float]]:
    aba_peak = np.maximum(
        signals.tile_aba_mc_mean.max(axis=(1, 2)) if signals.tile_aba_mc_mean.size else np.zeros(0),
        signals.tile_aba_raw_mean.max(axis=(1, 2)) if signals.tile_aba_raw_mean.size else np.zeros(0),
    )
    # Camera velocity deviation from local trend
    n = signals.cam_vx.size
    cam_dev = np.zeros(n, dtype=np.float32)
    if n >= 5:
        for i in range(n):
            lo, hi = max(0, i - 4), min(n, i + 5)
            mx = float(np.median(signals.cam_vx[lo:hi]))
            my = float(np.median(signals.cam_vy[lo:hi]))
            cam_dev[i] = float(np.hypot(signals.cam_vx[i] - mx, signals.cam_vy[i] - my))
    return {
        "frame_diff": _downsample_series(signals.frame_diff),
        "mean_flow": _downsample_series(signals.mean_flow),
        "aba_peak": _downsample_series(aba_peak),
        "cam_dev": _downsample_series(cam_dev),
    }


def analyze_video(
    video_path: str | Path,
    out_dir: str | Path | None = None,
    config: AuditConfig | None = None,
) -> AuditReport:
    """Run Stage 1 detection, Stage 2 evidence + reports, and optional Stage 3 VLM critic."""
    cfg = config or AuditConfig()
    vpath = Path(video_path).resolve()
    if not vpath.exists():
        raise FileNotFoundError(f"Video not found: {vpath}")

    t0 = time.perf_counter()

    # Stage 1: Native-FPS temporal signal extraction + anomaly detection + Pass B refinement
    signals = extract_signals(vpath, cfg)
    hard_cuts, windows, detect_notes = detect_anomalies(vpath, signals, cfg)

    out_path = Path(out_dir).resolve() if out_dir is not None else None
    notes: list[str] = list(detect_notes)

    # Stage 2: Motion-annotated visual evidence generation
    if out_path is not None:
        out_path.mkdir(parents=True, exist_ok=True)
        generate_evidence(vpath, signals, windows, out_path, cfg)

        # Stage 3: Optional Vertex AI VLM critic pass
        if cfg.critic != "none":
            notes.extend(run_critic(windows, out_path, cfg))

    elapsed = time.perf_counter() - t0
    report = AuditReport(
        video=signals.meta,
        config=asdict(cfg),
        elapsed_sec=elapsed,
        hard_cuts=hard_cuts,
        windows=windows,
        timeline=_build_timeline(signals),
        notes=notes,
    )

    if out_path is not None:
        write_report_json(report, out_path / "report.json")
        write_report_markdown(report, out_path / "report.md")
        write_report_html(report, out_path / "report.html")

    return report
