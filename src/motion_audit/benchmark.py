"""Evaluation scorer: corpus window-diff / severity-saturation diagnostics and external truth-set scoring."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from motion_audit.models import NormalizedBBox


def _load_report(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _match_windows(
    a: dict[str, Any],
    b: dict[str, Any],
    frame_tol: int = 3,
    min_roi_overlap: float = 0.25,
) -> bool:
    if a.get("defect_class") != b.get("defect_class"):
        return False
    a_lo, a_hi = int(a["start_frame"]), int(a["end_frame"])
    b_lo, b_hi = int(b["start_frame"]), int(b["end_frame"])
    t_gap = max(a_lo, b_lo) - min(a_hi, b_hi)
    if t_gap > frame_tol:
        return False
    ra = a.get("roi")
    rb = b.get("roi")
    if ra and rb and len(ra) == 4 and len(rb) == 4:
        ba = NormalizedBBox(*[float(x) for x in ra])
        bb = NormalizedBBox(*[float(x) for x in rb])
        if max(ba.iou(bb), ba.overlap_min(bb)) < min_roi_overlap:
            return False
    return True


def diff_corpus_reports(before_root: Path, after_root: Path, frame_tol: int = 3) -> dict[str, Any]:
    """Compare two corpus report directories (video-by-video window churn and severity saturation)."""
    before_files = {p.parent.name: p for p in before_root.glob("*/report.json")}
    after_files = {p.parent.name: p for p in after_root.glob("*/report.json")}
    common = sorted(set(before_files) & set(after_files))

    per_clip: list[dict[str, Any]] = []
    tot_before = 0
    tot_after = 0
    sat_before = 0
    sat_after = 0
    tot_kept = 0
    tot_added = 0
    tot_removed = 0

    for name in common:
        rb = _load_report(before_files[name])
        ra = _load_report(after_files[name])
        wb = rb.get("windows", [])
        wa = ra.get("windows", [])

        tot_before += len(wb)
        tot_after += len(wa)
        sat_before += sum(1 for w in wb if float(w.get("severity", 0.0)) >= 9.75)
        sat_after += sum(1 for w in wa if float(w.get("severity", 0.0)) >= 9.75)

        matched_a: set[int] = set()
        kept = 0
        removed: list[str] = []
        for w in wb:
            hit = None
            for idx, w2 in enumerate(wa):
                if idx not in matched_a and _match_windows(w, w2, frame_tol=frame_tol):
                    hit = idx
                    break
            if hit is not None:
                matched_a.add(hit)
                kept += 1
            else:
                removed.append(f"{w['defect_class']}@F{w['peak_frame']}(sev={w['severity']})")

        added = [
            f"{w['defect_class']}@F{w['peak_frame']}(sev={w['severity']})"
            for idx, w in enumerate(wa)
            if idx not in matched_a
        ]
        tot_kept += kept
        tot_added += len(added)
        tot_removed += len(removed)

        per_clip.append(
            {
                "clip": name,
                "before_count": len(wb),
                "after_count": len(wa),
                "kept": kept,
                "removed": removed,
                "added": added,
                "before_elapsed_sec": rb.get("elapsed_sec", 0.0),
                "after_elapsed_sec": ra.get("elapsed_sec", 0.0),
            }
        )

    return {
        "clips_compared": len(common),
        "total_before_windows": tot_before,
        "total_after_windows": tot_after,
        "kept": tot_kept,
        "removed": tot_removed,
        "added": tot_added,
        "severity_ge_9_75_before_pct": round(100.0 * sat_before / max(1, tot_before), 1),
        "severity_ge_9_75_after_pct": round(100.0 * sat_after / max(1, tot_after), 1),
        "per_clip": per_clip,
    }


def score_against_labels(
    reports_root: Path,
    labels_path: Path,
    frame_tol: int = 3,
    min_roi_overlap: float = 0.25,
) -> dict[str, Any]:
    """Score Motion Audit report.json outputs against an external ground-truth labels JSON file.

    Expected labels JSON schema:
    {
      "clips": {
        "<clip_name>": {
          "clean": false,
          "events": [
            {"defect_class": "flicker_zfight", "start_frame": 108, "end_frame": 111, "roi": [0.6, 0.1, 1.0, 1.0]}
          ]
        }
      }
    }
    """
    truth = json.loads(labels_path.read_text(encoding="utf-8"))
    clips_truth: dict[str, Any] = truth.get("clips", {})

    tp = fp = fn = 0
    clean_fp = 0
    clean_minutes = 0.0
    by_class: dict[str, dict[str, int]] = {}
    sev_total = 0
    sev_saturated = 0

    def _bump(cls: str, key: str) -> None:
        by_class.setdefault(cls, {"tp": 0, "fp": 0, "fn": 0})[key] += 1

    for clip_name, spec in sorted(clips_truth.items()):
        rpath = reports_root / clip_name / "report.json"
        if not rpath.exists():
            continue
        rep = _load_report(rpath)
        preds = rep.get("windows", [])
        sev_total += len(preds)
        sev_saturated += sum(1 for w in preds if float(w.get("severity", 0.0)) >= 9.75)

        if spec.get("clean", False):
            dur_min = float(rep.get("video", {}).get("duration_ms", 0.0)) / 60000.0
            clean_minutes += dur_min
            clean_fp += len(preds)
            fp += len(preds)
            for w in preds:
                _bump(str(w["defect_class"]), "fp")
            continue

        gt_events = spec.get("events", [])
        matched_gt: set[int] = set()
        for w in preds:
            hit_idx = None
            for gi, gt in enumerate(gt_events):
                if gi in matched_gt:
                    continue
                if _match_windows(w, gt, frame_tol=frame_tol, min_roi_overlap=min_roi_overlap):
                    hit_idx = gi
                    break
            if hit_idx is not None:
                matched_gt.add(hit_idx)
                tp += 1
                _bump(str(w["defect_class"]), "tp")
            else:
                fp += 1
                _bump(str(w["defect_class"]), "fp")

        for gi, gt in enumerate(gt_events):
            if gi not in matched_gt:
                fn += 1
                _bump(str(gt["defect_class"]), "fn")

    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = (2 * precision * recall) / max(1e-9, precision + recall)

    per_class_metrics = {}
    for cls, c in sorted(by_class.items()):
        p_c = c["tp"] / max(1, c["tp"] + c["fp"])
        r_c = c["tp"] / max(1, c["tp"] + c["fn"])
        per_class_metrics[cls] = {
            **c,
            "precision": round(p_c, 3),
            "recall": round(r_c, 3),
        }

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "clean_fp_per_min": round(clean_fp / max(1e-6, clean_minutes), 3) if clean_minutes > 0 else 0.0,
        "severity_ge_9_75_pct": round(100.0 * sev_saturated / max(1, sev_total), 1),
        "by_class": per_class_metrics,
    }
