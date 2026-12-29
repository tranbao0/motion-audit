"""Integration tests for hard-cut suppression, 1 px Z-fighting, Stage 2 evidence, critic guard, and CLI."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from motion_audit.benchmark import diff_corpus_reports, score_against_labels
from motion_audit.cli import main as cli_main
from motion_audit.critic import validate_critic_model
from motion_audit.models import AuditConfig, DefectClass
from motion_audit.pipeline import analyze_video
from motion_audit.signals import _pool_tiles, aba_u8
from tests.synthetic import (
    generate_0_255_zfight_clip,
    generate_15_in_30_with_teleport,
    generate_1px_zfight_clip,
    generate_24_in_30_telecine_clip,
    generate_global_flash_clip,
    generate_hard_cut_control,
    generate_hold2_flicker_clip,
    generate_isoluminant_chroma_zfight_clip,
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


def test_flow_summary_cli_generates_sheet_and_json(tmp_path: Path) -> None:
    suite = generate_synthetic_suite(tmp_path / "clips", fps=30)
    out_dir = tmp_path / "flow_out"
    rc = cli_main(
        [
            "flow-summary",
            str(suite["clean_control"].video_path),
            "--out",
            str(out_dir),
            "--samples",
            "6",
            "--cols",
            "3",
        ]
    )
    assert rc == 0
    assert (out_dir / "flow_summary.png").exists()
    data = json.loads((out_dir / "flow_summary.json").read_text(encoding="utf-8"))
    assert len(data["samples"]) == 6
    assert all("direction_entropy" in s for s in data["samples"])


def test_aba_u8_matches_int32_reference_including_extremes() -> None:
    rng = np.random.default_rng(12345)
    # Mix adversarial extremes (0/255/182) with 200k random 8-bit triplets
    ext_a = np.array([0, 255, 0, 255, 0, 10, 100, 128, 0, 255], dtype=np.uint8)
    ext_b = np.array([255, 0, 182, 73, 181, 200, 100, 255, 128, 128], dtype=np.uint8)
    ext_c = np.array([0, 255, 0, 255, 0, 15, 100, 128, 255, 0], dtype=np.uint8)
    ra = rng.integers(0, 256, size=200_000, dtype=np.uint8)
    rb = rng.integers(0, 256, size=200_000, dtype=np.uint8)
    rc = rng.integers(0, 256, size=200_000, dtype=np.uint8)
    a = np.concatenate([ext_a, ra]).reshape(-1, 1)
    b = np.concatenate([ext_b, rb]).reshape(-1, 1)
    c = np.concatenate([ext_c, rc]).reshape(-1, 1)

    got_aba, got_skip = aba_u8(a, b, c)
    da = b.astype(np.int32) - a.astype(np.int32)
    db = c.astype(np.int32) - b.astype(np.int32)
    dsk = c.astype(np.int32) - a.astype(np.int32)
    ref_aba = np.where((da * db) < 0, np.maximum(0, np.minimum(np.abs(da), np.abs(db)) - np.abs(dsk)), 0)
    assert np.array_equal(got_aba.astype(np.int32), ref_aba)
    assert np.array_equal(got_skip.astype(np.int32), np.abs(dsk))


def test_max_contrast_0_255_zfight_no_overflow(tmp_path: Path) -> None:
    clip, expected_roi = generate_0_255_zfight_clip(tmp_path / "zfight_0_255.mp4")
    report = analyze_video(clip, out_dir=None, config=AuditConfig(render_slowmo=False))
    hits = [w for w in report.windows if w.defect_class == DefectClass.FLICKER_ZFIGHT]
    assert hits, f"Missed 0/255 max-contrast Z-fighting (int16 overflow regression): {report.windows}"
    assert max(hits[0].roi.iou(expected_roi), hits[0].roi.overlap_min(expected_roi)) >= 0.45


def test_isoluminant_chroma_zfight_detected(tmp_path: Path) -> None:
    clip, expected_roi = generate_isoluminant_chroma_zfight_clip(tmp_path / "zfight_chroma.mp4")
    report = analyze_video(clip, out_dir=None, config=AuditConfig(render_slowmo=False))
    hits = [w for w in report.windows if w.defect_class == DefectClass.FLICKER_ZFIGHT]
    assert hits, f"Missed isoluminant pure-chroma Z-fighting: {report.windows}"
    assert max(hits[0].roi.iou(expected_roi), hits[0].roi.overlap_min(expected_roi)) >= 0.40


def test_single_frame_global_flash_not_hard_cut(tmp_path: Path) -> None:
    clip = generate_global_flash_clip(tmp_path / "flash.mp4")
    report = analyze_video(clip, out_dir=None, config=AuditConfig(render_slowmo=False))
    assert len(report.hard_cuts) == 0, f"Single-frame global flash misclassified as hard cut: {report.hard_cuts}"


def test_15_in_30_cadence_does_not_blind_teleport(tmp_path: Path) -> None:
    clip, exp_frame = generate_15_in_30_with_teleport(tmp_path / "cadence_15_30_teleport.mp4")
    report = analyze_video(clip, out_dir=None, config=AuditConfig(render_slowmo=False))
    freezes = [w for w in report.windows if w.defect_class == DefectClass.FREEZE_DROP]
    assert len(freezes) == 0, f"15-in-30 cadence emitted false freezes: {freezes}"
    snaps = [w for w in report.windows if w.defect_class == DefectClass.MOTION_SNAP]
    assert snaps, f"15-in-30 cadence blinded teleport detection! Windows: {report.windows}"
    assert any(abs(w.peak_frame - exp_frame) <= 3 for w in snaps)


def test_pool_tiles_portrait_border_remainder() -> None:
    for h, w in [(2560, 1440), (1001, 701), (365, 643)]:
        arr = np.zeros((h, w), dtype=np.uint8)
        arr[-2:, :40] = 255
        arr[:40, -2:] = 200
        _, maxes = _pool_tiles(arr, 9, 16)
        assert maxes[8, 0] == 255.0, f"Missed bottom border on {h}x{w}"
        assert maxes[0, 15] == 200.0, f"Missed right border on {h}x{w}"


def test_eval_diff_and_label_scorer(tmp_path: Path) -> None:
    b_dir = tmp_path / "before" / "clip_a"
    a_dir = tmp_path / "after" / "clip_a"
    b_dir.mkdir(parents=True)
    a_dir.mkdir(parents=True)
    rep_before = {
        "video": {"duration_ms": 10000.0},
        "elapsed_sec": 4.0,
        "windows": [
            {"defect_class": "freeze_drop", "start_frame": 10, "end_frame": 12, "peak_frame": 11, "severity": 9.8, "roi": [0, 0, 1, 1]},
        ],
    }
    rep_after = {
        "video": {"duration_ms": 10000.0},
        "elapsed_sec": 2.0,
        "windows": [
            {"defect_class": "freeze_drop", "start_frame": 10, "end_frame": 12, "peak_frame": 11, "severity": 7.1, "roi": [0, 0, 1, 1]},
            {"defect_class": "flicker_zfight", "start_frame": 40, "end_frame": 44, "peak_frame": 42, "severity": 8.4, "roi": [0.2, 0.2, 0.4, 0.4]},
        ],
    }
    (b_dir / "report.json").write_text(json.dumps(rep_before), encoding="utf-8")
    (a_dir / "report.json").write_text(json.dumps(rep_after), encoding="utf-8")

    diff = diff_corpus_reports(tmp_path / "before", tmp_path / "after")
    assert diff["kept"] == 1
    assert diff["added"] == 1
    assert diff["severity_ge_9_75_before_pct"] == 100.0
    assert diff["severity_ge_9_75_after_pct"] == 0.0

    labels_file = tmp_path / "labels.json"
    labels_file.write_text(
        json.dumps(
            {
                "clips": {
                    "clip_a": {
                        "clean": False,
                        "events": [
                            {"defect_class": "freeze_drop", "start_frame": 10, "end_frame": 12, "roi": [0, 0, 1, 1]},
                            {"defect_class": "flicker_zfight", "start_frame": 40, "end_frame": 44, "roi": [0.2, 0.2, 0.4, 0.4]},
                        ],
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    score = score_against_labels(tmp_path / "after", labels_file)
    assert score["precision"] == 1.0
    assert score["recall"] == 1.0


@pytest.mark.xfail(strict=True, reason="Known R&D #2 target: multi-timescale lag-2+ AABB hold flicker")
def test_hold2_flicker_documented_gap(tmp_path: Path) -> None:
    clip, _ = generate_hold2_flicker_clip(tmp_path / "hold2.mp4")
    report = analyze_video(clip, out_dir=None, config=AuditConfig(render_slowmo=False))
    hits = [w for w in report.windows if w.defect_class == DefectClass.FLICKER_ZFIGHT]
    assert hits
