"""Mandatory 7-case synthetic-fault calibration benchmark for Motion Audit."""

from __future__ import annotations

from pathlib import Path

import pytest

from motion_audit.models import AuditConfig, DefectClass
from motion_audit.pipeline import analyze_video
from tests.synthetic import PlantedFault, generate_synthetic_suite


@pytest.fixture(scope="module")
def synthetic_suite(tmp_path_factory: pytest.TempPathFactory) -> dict[str, PlantedFault]:
    root = tmp_path_factory.mktemp("motion_audit_synth")
    return generate_synthetic_suite(root, fps=30)


def _assert_fault_detected(fault: PlantedFault, frame_tol: int = 3, min_roi_overlap: float = 0.25) -> None:
    cfg = AuditConfig(render_slowmo=False)
    report = analyze_video(fault.video_path, out_dir=None, config=cfg)

    if fault.expected_class is None:
        assert len(report.windows) == 0, (
            f"Clean control emitted {len(report.windows)} false positive(s): "
            + ", ".join(f"{w.defect_class}@F{w.peak_frame}(sev={w.severity:.1f})" for w in report.windows)
        )
        return

    matching = [w for w in report.windows if w.defect_class == fault.expected_class]
    assert matching, (
        f"Case '{fault.case_name}' missed {fault.expected_class}. "
        f"Detected: {[(str(w.defect_class), w.start_frame, w.end_frame, w.peak_frame) for w in report.windows]}"
    )

    assert fault.expected_frame is not None
    assert fault.expected_roi is not None

    # Verify at least one matching detection hits within +/- frame_tol AND overlaps expected ROI
    best_hit = None
    for w in matching:
        if fault.expected_class == DefectClass.STUCK_OVERLAY:
            # Sustained event: expected midpoint must lie within [start - tol, end + tol]
            frame_ok = (w.start_frame - frame_tol) <= fault.expected_frame <= (w.end_frame + frame_tol)
        else:
            # Instantaneous / short burst: start/peak/end within +/- frame_tol of planted frame
            dist = min(
                abs(w.peak_frame - fault.expected_frame),
                abs(w.start_frame - fault.expected_frame),
                abs(w.end_frame - fault.expected_frame),
            )
            frame_ok = dist <= frame_tol

        overlap = max(w.roi.iou(fault.expected_roi), w.roi.overlap_min(fault.expected_roi))
        if frame_ok and overlap >= min_roi_overlap:
            best_hit = (w, overlap)
            break

    assert best_hit is not None, (
        f"Case '{fault.case_name}' matched class {fault.expected_class} but missed frame/ROI tolerance. "
        f"Expected frame={fault.expected_frame} (+/-{frame_tol}), roi={fault.expected_roi.to_list()}. "
        f"Got: {[(w.start_frame, w.peak_frame, w.end_frame, w.roi.to_list()) for w in matching]}"
    )
    assert len(report.windows) == 1, (
        f"Case '{fault.case_name}' emitted unexpected extra false positive(s): "
        + ", ".join(f"{w.defect_class}@F{w.peak_frame}(sev={w.severity:.2f})" for w in report.windows)
    )


def test_case1_freeze_drop(synthetic_suite: dict[str, PlantedFault]) -> None:
    _assert_fault_detected(synthetic_suite["freeze_drop"], frame_tol=3)


def test_case2_flicker_zfight(synthetic_suite: dict[str, PlantedFault]) -> None:
    _assert_fault_detected(synthetic_suite["flicker_zfight"], frame_tol=3, min_roi_overlap=0.35)


def test_case3_motion_snap(synthetic_suite: dict[str, PlantedFault]) -> None:
    _assert_fault_detected(synthetic_suite["motion_snap"], frame_tol=3, min_roi_overlap=0.25)


def test_case4_camera_jitter(synthetic_suite: dict[str, PlantedFault]) -> None:
    _assert_fault_detected(synthetic_suite["camera_jitter"], frame_tol=3)


def test_case5_ui_pop(synthetic_suite: dict[str, PlantedFault]) -> None:
    _assert_fault_detected(synthetic_suite["ui_pop"], frame_tol=3, min_roi_overlap=0.35)


def test_case6_stuck_overlay(synthetic_suite: dict[str, PlantedFault]) -> None:
    _assert_fault_detected(synthetic_suite["stuck_overlay"], frame_tol=3, min_roi_overlap=0.35)


def test_case7_clean_control_zero_false_positives(synthetic_suite: dict[str, PlantedFault]) -> None:
    _assert_fault_detected(synthetic_suite["clean_control"])
