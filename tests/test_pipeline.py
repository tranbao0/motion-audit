"""Integration tests for hard-cut suppression, 1 px Z-fighting, Stage 2 evidence, critic guard, and CLI."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from motion_audit.cli import main as cli_main
from motion_audit.critic import validate_critic_model
from motion_audit.models import AuditConfig, DefectClass
from motion_audit.pipeline import analyze_video
from tests.synthetic import (
    generate_1px_zfight_clip,
    generate_24_in_30_telecine_clip,
    generate_hard_cut_control,
    generate_prolonged_zfighting_clip,
    generate_solid_backdrop_turntable,
    generate_synthetic_suite,
)


def test_hard_cut_suppressed_zero_false_alarms(tmp_path: Path) -> None:
    clip = generate_hard_cut_control(tmp_path / "hard_cut.mp4", fps=30)
    report = analyze_video(clip, out_dir=None, config=AuditConfig(render_slowmo=False))
    assert len(report.hard_cuts) == 1
    assert abs(report.hard_cuts[0].frame - 45) <= 1
    assert len(report.windows) == 0, f"Hard cut triggered false alarms: {report.windows}"


def test_1px_alternating_zfight_60fps(tmp_path: Path) -> None:
    clip, expected_roi = generate_1px_zfight_clip(tmp_path / "zfight_1px.mp4", fps=60)
    report = analyze_video(clip, out_dir=None, config=AuditConfig(render_slowmo=False))
    hits = [w for w in report.windows if w.defect_class == DefectClass.FLICKER_ZFIGHT]
    assert hits, f"Missed 1 px alternating-phase Z-fighting: {report.windows}"
    w = hits[0]
    assert abs(w.peak_frame - 44) <= 3
    assert max(w.roi.iou(expected_roi), w.roi.overlap_min(expected_roi)) >= 0.35


def test_full_evidence_and_cli_outputs(tmp_path: Path) -> None:
    suite = generate_synthetic_suite(tmp_path / "clips", fps=30)
    out_dir = tmp_path / "audit_out"
    rc = cli_main(["analyze", str(suite["flicker_zfight"].video_path), "--out", str(out_dir)])
    assert rc == 0

    assert (out_dir / "report.json").exists()
    assert (out_dir / "report.md").exists()
    assert (out_dir / "report.html").exists()

    data = json.loads((out_dir / "report.json").read_text(encoding="utf-8"))
    assert data["window_count"] >= 1
    w0 = data["windows"][0]
    assert (out_dir / w0["artifacts"]["strip_png"]).exists()
    assert (out_dir / w0["artifacts"]["context_png"]).exists()
    assert (out_dir / w0["artifacts"]["heatmap_png"]).exists()
    assert (out_dir / w0["artifacts"]["slowmo_mp4"]).exists()

    md_text = (out_dir / "report.md").read_text(encoding="utf-8")
    assert "\u2014" not in md_text  # zero em dashes


def test_critic_model_guard_blocks_carbon_and_argon() -> None:
    validate_critic_model("gemini-4-neon")
    validate_critic_model("gemini-helium")
    with pytest.raises(ValueError):
        validate_critic_model("gemini-4-carbon")
    with pytest.raises(ValueError):
        validate_critic_model("gemini-argon-preview")


def test_periodic_24_in_30_telecine_suppressed(tmp_path: Path) -> None:
    clip = generate_24_in_30_telecine_clip(tmp_path / "telecine.mp4")
    report = analyze_video(clip, out_dir=None, config=AuditConfig(render_slowmo=False))
    freezes = [w for w in report.windows if w.defect_class == DefectClass.FREEZE_DROP]
    assert len(freezes) == 0, f"Periodic 24-in-30 cadence caused false freeze_drop: {freezes}"
    assert any("periodic" in n.lower() for n in report.notes)


def test_turntable_solid_background_zero_false_positives(tmp_path: Path) -> None:
    clip = generate_solid_backdrop_turntable(tmp_path / "turntable.mp4")
    report = analyze_video(clip, out_dir=None, config=AuditConfig(render_slowmo=False))
    assert len(report.windows) == 0, f"Solid-backdrop turntable emitted false alarms: {report.windows}"


def test_prolonged_zfighting_no_self_masking(tmp_path: Path) -> None:
    clip, expected_roi = generate_prolonged_zfighting_clip(tmp_path / "prolonged_zfight.mp4")
    report = analyze_video(clip, out_dir=None, config=AuditConfig(render_slowmo=False))
    hits = [w for w in report.windows if w.defect_class == DefectClass.FLICKER_ZFIGHT]
    assert hits, f"Prolonged Z-fighting masked itself out! Got: {report.windows}"
    assert max(hits[0].roi.iou(expected_roi), hits[0].roi.overlap_min(expected_roi)) >= 0.45
