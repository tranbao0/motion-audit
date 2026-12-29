"""Stage 1b: Hard-cut filtering, robust per-shot thresholding, clustering, Pass B verification, and top-K ranking."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from motion_audit.models import (
    AnomalyWindow,
    AuditConfig,
    DefectClass,
    HardCut,
    NormalizedBBox,
)
from motion_audit.signals import SignalSeries, aba_u8
from motion_audit.video import extract_rgb_frames

FULL_FRAME_ROI = NormalizedBBox(0.0, 0.0, 1.0, 1.0)


def _smooth_severity(strength: float, midpoint: float, floor: float = 2.0) -> float:
    """Monotonic unsaturated severity score in [floor, 9.95) avoiding flat 9.8 caps."""
    s = max(0.0, float(strength))
    span = 9.95 - floor
    val = floor + span * (s / (s + max(midpoint, 1e-3)))
    return round(min(9.95, max(floor, val)), 3)


def _robust_z(values: np.ndarray, floor: float) -> np.ndarray:
    """Compute modified Z-score using median and MAD with a noise floor."""
    if values.size == 0:
        return np.zeros_like(values, dtype=np.float32)
    med = float(np.median(values))
    mad = float(np.median(np.abs(values - med)))
    scale = max(1.4826 * mad, floor)
    return ((values - med) / scale).astype(np.float32)


def _rolling_median_1d(arr: np.ndarray, radius: int) -> np.ndarray:
    """Fast 1D rolling median for small arrays (per-frame scalars)."""
    n = arr.size
    if n == 0:
        return arr.copy()
    out = np.empty(n, dtype=np.float32)
    for i in range(n):
        lo = max(0, i - radius)
        hi = min(n, i + radius + 1)
        out[i] = float(np.median(arr[lo:hi]))
    return out


def _build_ignore_tile_mask(
    rows: int,
    cols: int,
    ignore_boxes: list[NormalizedBBox],
) -> np.ndarray:
    """Return boolean mask (rows, cols) where True = ignored tile."""
    mask = np.zeros((rows, cols), dtype=bool)
    if not ignore_boxes:
        return mask
    for r in range(rows):
        ty1, ty2 = r / rows, (r + 1) / rows
        for c in range(cols):
            tx1, tx2 = c / cols, (c + 1) / cols
            tile_box = NormalizedBBox(tx1, ty1, tx2, ty2)
            for ib in ignore_boxes:
                if tile_box.overlap_min(ib) >= 0.5:
                    mask[r, c] = True
                    break
    return mask


def _tile_mask_to_bbox(active_tiles: np.ndarray) -> NormalizedBBox:
    """Convert a boolean (rows, cols) tile mask into a normalized bounding box."""
    ys, xs = np.where(active_tiles)
    if ys.size == 0:
        return FULL_FRAME_ROI
    rows, cols = active_tiles.shape
    return NormalizedBBox(
        x1=float(xs.min()) / cols,
        y1=float(ys.min()) / rows,
        x2=float(xs.max() + 1) / cols,
        y2=float(ys.max() + 1) / rows,
    ).clamp()


def _extract_primary_tile_component(score_grid: np.ndarray, threshold: float) -> tuple[np.ndarray, float]:
    """Return boolean mask of the strongest connected component above threshold (plus peak value)."""
    mask_u8 = (score_grid >= threshold).astype(np.uint8)
    if int(mask_u8.sum()) == 0:
        return np.zeros_like(score_grid, dtype=bool), 0.0
    # Connect diagonals (8-connectivity) and close 1-tile gaps slightly for dipole snaps
    num_labels, labels = cv2.connectedComponents(mask_u8, connectivity=8)
    if num_labels <= 2:
        m = mask_u8.astype(bool)
        return m, float(score_grid[m].max())

    best_label = 1
    best_energy = -1.0
    for lbl in range(1, num_labels):
        comp = labels == lbl
        energy = float(score_grid[comp].sum())
        if energy > best_energy:
            best_energy = energy
            best_label = lbl
    best_mask = labels == best_label
    return best_mask, float(score_grid[best_mask].max())


def detect_hard_cuts(signals: SignalSeries) -> tuple[list[HardCut], list[tuple[int, int]], np.ndarray]:
    """Detect intentional whole-frame scene cuts (suppressing 1-frame flashes).

    Returns:
      hard_cuts: list of HardCut events
      shots: list of (start_frame, end_frame_exclusive) shot intervals
      cut_suppress: boolean mask (N,) where True marks [cut-1, cut+1]
    """
    n = signals.meta.frame_count
    cut_suppress = np.zeros(n, dtype=bool)
    if n < 4:
        return [], [(0, n)], cut_suppress

    diffs = signals.frame_diff
    med_diff = float(np.median(diffs[1:]))
    mad_diff = float(np.median(np.abs(diffs[1:] - med_diff)))
    diff_thresh = max(20.0, med_diff + max(6.0 * 1.4826 * mad_diff, 14.0))

    cuts: list[HardCut] = []
    cut_frames: list[int] = []
    for t in range(1, n - 1):
        d_now = float(diffs[t])
        cfrac = float(signals.changed_tile_frac[t])
        hdist = float(signals.hist_dist[t])
        if cfrac < 0.72 or d_now < diff_thresh:
            continue
        if hdist < 0.22 and d_now < 42.0:
            continue

        # Symmetric persistence check: a real scene cut at frame t transitions F_{t-1} -> F_t
        # and STAYS in the new shot on F_{t+1}, while F_{t-1} belonged to the prior shot (F_{t-2}).
        # A 1-frame global flash at F_k fails BOTH on entry (t=k: skip_diff[k] = |F_{k+1}-F_{k-1}| ~ 0)
        # AND on exit (t=k+1: skip_diff[k] = |F_{k+1}-F_{k-1}| ~ 0), so neither edge becomes a hard cut.
        skip_across = float(signals.skip_diff[t]) if t < n - 1 else d_now
        prev_skip = float(signals.skip_diff[t - 1]) if t >= 2 else d_now
        next_diff = float(diffs[t + 1]) if t + 1 < n else 0.0
        if skip_across < 0.55 * d_now or (t >= 2 and prev_skip < 0.55 * d_now):
            continue
        if next_diff >= 0.70 * d_now and skip_across < 0.80 * d_now:
            continue

        # Avoid double-reporting consecutive transition frames
        if cut_frames and t - cut_frames[-1] <= 2:
            continue

        cut_frames.append(t)
        cuts.append(
            HardCut(
                frame=t,
                timestamp_ms=round(float(signals.pts_ms[t]), 2),
                diff_score=round(d_now, 2),
                hist_distance=round(hdist, 3),
                changed_tile_frac=round(cfrac, 3),
            )
        )
        lo = max(0, t - 1)
        hi = min(n, t + 2)
        cut_suppress[lo:hi] = True

    shots: list[tuple[int, int]] = []
    prev = 0
    for cf in cut_frames:
        if cf > prev:
            shots.append((prev, cf))
        prev = cf
    if prev < n:
        shots.append((prev, n))
    return cuts, shots, cut_suppress


def _detect_freezes(
    signals: SignalSeries,
    shots: list[tuple[int, int]],
    cut_suppress: np.ndarray,
) -> tuple[list[AnomalyWindow], np.ndarray, np.ndarray, list[str]]:
    """Detect duplicate-pixel freezes inside active motion AND container PTS timestamp gaps.

    Separates real freeze masks (`frozen_mask`) from periodic telecine/cadence duplicate
    frames (`cadence_dup_mask`) so 15-in-30 or 24-in-30 cadence suppression never blinds
    non-duplicate frames in the snap, flicker, or jitter detectors.
    """
    n = signals.meta.frame_count
    frozen_mask = np.zeros(n, dtype=bool)
    cadence_dup_mask = np.zeros(n, dtype=bool)
    windows: list[AnomalyWindow] = []
    notes: list[str] = []
    if n < 5:
        return windows, frozen_mask, cadence_dup_mask, notes

    # 1. Container PTS timestamp gaps (VFR frame drops)
    gap_thresh = max(signals.median_dt_ms * 1.75, signals.median_dt_ms + 15.0)
    gap_frames = [
        t for t in range(1, n)
        if signals.dt_ms[t] >= gap_thresh and not cut_suppress[t]
    ]
    if gap_frames:
        # Cluster contiguous PTS gap frames
        runs: list[list[int]] = []
        for f in gap_frames:
            if not runs or f - runs[-1][-1] > 1:
                runs.append([f])
            else:
                runs[-1].append(f)
        for run in runs:
            s_f, e_f = run[0], run[-1]
            peak_f = max(run, key=lambda idx: float(signals.dt_ms[idx]))
            max_dt = float(signals.dt_ms[peak_f])
            missed = max(1, int(round(max_dt / max(1.0, signals.median_dt_ms))) - 1)
            sev = _smooth_severity(missed * 1.6 + max_dt / 120.0, midpoint=4.5, floor=3.0)
            windows.append(
                AnomalyWindow(
                    window_id="",
                    defect_class=DefectClass.FREEZE_DROP,
                    start_frame=max(0, s_f - 1),
                    end_frame=e_f,
                    peak_frame=peak_f,
                    start_ms=float(signals.pts_ms[max(0, s_f - 1)]),
                    end_ms=float(signals.pts_ms[e_f]),
                    peak_ms=float(signals.pts_ms[peak_f]),
                    severity=sev,
                    confidence=0.98,
                    roi=FULL_FRAME_ROI,
                    summary=f"Timestamp gap of {max_dt:.1f} ms (~{missed} dropped frame{'s' if missed != 1 else ''})",
                    metrics={
                        "subtype": "pts_gap",
                        "max_dt_ms": round(max_dt, 2),
                        "median_dt_ms": round(signals.median_dt_ms, 2),
                        "estimated_dropped_frames": missed,
                    },
                )
            )

    # 2. Pixel-level duplicate freeze runs inside active motion
    for s0, s1 in shots:
        if s1 - s0 < 8:
            continue
        shot_diffs = signals.frame_diff[s0 + 1 : s1]
        shot_flows = signals.mean_flow[s0 + 1 : s1]
        active_diff_ref = float(np.percentile(shot_diffs, 70)) if shot_diffs.size else 0.0
        active_flow_ref = float(np.percentile(shot_flows, 70)) if shot_flows.size else 0.0
        if active_diff_ref < 0.9 and active_flow_ref < 0.25:
            continue  # Static shot

        cand = np.zeros(s1 - s0, dtype=bool)
        for t in range(s0 + 2, s1 - 1):
            if cut_suppress[t]:
                continue
            d = float(signals.frame_diff[t])
            fl = float(signals.mean_flow[t])
            if d > max(0.45, 0.09 * active_diff_ref):
                continue
            if fl > max(0.12, 0.16 * active_flow_ref):
                continue
            # Verify active motion on BOTH sides (prevents flagging static intros/outros/menus)
            left_lo = max(s0 + 1, t - 16)
            left_hi = t
            right_lo = min(s1, t + 1)
            right_hi = min(s1, t + 17)
            if left_hi <= left_lo or right_hi <= right_lo:
                continue
            left_d = float(np.percentile(signals.frame_diff[left_lo:left_hi], 75))
            right_d = float(np.percentile(signals.frame_diff[right_lo:right_hi], 75))
            left_f = float(np.percentile(signals.mean_flow[left_lo:left_hi], 75))
            right_f = float(np.percentile(signals.mean_flow[right_lo:right_hi], 75))
            left_moving = (left_d >= 0.85) or (left_f >= 0.25)
            right_moving = (right_d >= 0.85) or (right_f >= 0.25)
            if left_moving and right_moving:
                local_ref = max(0.5 * (left_d + right_d), 1e-3)
                local_fref = max(0.5 * (left_f + right_f), 1e-3)
                if d <= max(0.38, 0.08 * local_ref) and fl <= max(0.10, 0.15 * local_fref):
                    cand[t - s0] = True

        # Group contiguous duplicate transitions into freeze runs
        raw_runs: list[tuple[int, int, int]] = []
        idx = 0
        while idx < cand.size:
            if not cand[idx]:
                idx += 1
                continue
            j = idx
            while j < cand.size and cand[j]:
                j += 1
            raw_runs.append((s0 + idx, s0 + j - 1, j - idx))
            idx = j

        # Detect regular periodic single-frame duplicate cadence (24-in-30, 15-in-30, 3:2 pulldown)
        single_starts = [st for st, _, rlen in raw_runs if rlen == 1]
        is_periodic_cadence = False
        if len(single_starts) >= 3:
            gaps = np.diff(single_starts)
            med_gap = float(np.median(gaps))
            if 2.0 <= med_gap <= 6.5:
                regular_frac = float((np.abs(gaps - med_gap) <= 1.0).mean())
                if regular_frac >= 0.65:
                    is_periodic_cadence = True
                    # Also mark boundary near-duplicates (e.g. F1/F3 in 15-in-30) as cadence dups
                    for t_dup in range(s0 + 1, s1):
                        if (
                            not cut_suppress[t_dup]
                            and float(signals.frame_diff[t_dup]) <= max(1.0, 0.12 * active_diff_ref)
                            and float(signals.mean_flow[t_dup]) <= max(0.15, 0.18 * active_flow_ref)
                        ):
                            cadence_dup_mask[t_dup] = True
                    notes.append(
                        f"Suppressed {len(single_starts)} periodic single-frame cadence duplicates "
                        f"(median period {med_gap:.1f} frames, shot F{s0}-F{s1 - 1})"
                    )

        for start_t, end_t, run_len in raw_runs:
            if is_periodic_cadence and run_len == 1:
                # Mark ONLY the exact duplicate frame itself, NOT its non-duplicate neighbors!
                cadence_dup_mask[start_t] = True
                continue

            dur_ms = float(signals.pts_ms[end_t] - signals.pts_ms[max(s0, start_t - 1)])

            # Skip long intentional pauses (> 2.5s)
            if dur_ms <= 2500.0:
                frozen_mask[max(s0, start_t - 1) : min(s1, end_t + 3)] = True
                peak_t = start_t + run_len // 2
                min_diff = float(signals.frame_diff[start_t : end_t + 1].min())
                sev = _smooth_severity(
                    run_len * 1.3 + (dur_ms / 140.0) + min(2.0, active_diff_ref / 15.0),
                    midpoint=4.5,
                    floor=2.8,
                )
                conf = min(0.99, 0.82 + 0.06 * min(run_len, 3))
                windows.append(
                    AnomalyWindow(
                        window_id="",
                        defect_class=DefectClass.FREEZE_DROP,
                        start_frame=max(0, start_t - 1),
                        end_frame=end_t,
                        peak_frame=peak_t,
                        start_ms=float(signals.pts_ms[max(0, start_t - 1)]),
                        end_ms=float(signals.pts_ms[end_t]),
                        peak_ms=float(signals.pts_ms[peak_t]),
                        severity=sev,
                        confidence=conf,
                        roi=FULL_FRAME_ROI,
                        summary=f"{run_len + 1}-frame freeze / duplicate drop ({dur_ms:.0f} ms) during active motion",
                        metrics={
                            "subtype": "duplicate_frames",
                            "frozen_transitions": run_len,
                            "duration_ms": round(dur_ms, 2),
                            "min_frame_diff": round(min_diff, 4),
                            "surrounding_active_diff": round(active_diff_ref, 2),
                        },
                    )
                )

    return windows, frozen_mask, cadence_dup_mask, notes


def _detect_camera_jitter(
    signals: SignalSeries,
    shots: list[tuple[int, int]],
    cut_suppress: np.ndarray,
    frozen_mask: np.ndarray,
    cadence_dup_mask: np.ndarray,
) -> tuple[list[AnomalyWindow], np.ndarray]:
    """Detect high-frequency global camera velocity oscillations / stutter bursts."""
    n = signals.meta.frame_count
    jitter_mask = np.zeros(n, dtype=bool)
    windows: list[AnomalyWindow] = []
    if n < 8:
        return windows, jitter_mask

    vx = signals.cam_vx
    vy = signals.cam_vy
    inliers = signals.cam_inliers

    for s0, s1 in shots:
        seg_len = s1 - s0
        if seg_len < 8:
            continue
        svx = vx[s0:s1]
        svy = vy[s0:s1]
        sinl = inliers[s0:s1]

        # Evaluate trend, acceleration, and reversals on unique (non-cadence-duplicate) frames
        # so periodic zero-velocity duplicate frames (15-in-30, 24-in-30) never look like jitter.
        u_idx = np.where(~cadence_dup_mask[s0:s1])[0]
        if u_idx.size < 8:
            continue
        uvx = svx[u_idx]
        uvy = svy[u_idx]
        u_len = int(u_idx.size)

        u_trend_x = _rolling_median_1d(uvx, radius=4)
        u_trend_y = _rolling_median_1d(uvy, radius=4)
        u_dev_x = uvx - u_trend_x
        u_dev_y = uvy - u_trend_y
        u_dev_mag = np.hypot(u_dev_x, u_dev_y)

        u_acc_x = np.zeros(u_len, dtype=np.float32)
        u_acc_y = np.zeros(u_len, dtype=np.float32)
        u_acc_x[1:] = np.diff(uvx)
        u_acc_y[1:] = np.diff(uvy)
        u_acc_mag = np.hypot(u_acc_x, u_acc_y)

        # Back-and-forth directional reversal energy
        u_rev = np.zeros(u_len, dtype=np.float32)
        for i in range(1, u_len - 1):
            dot_dev = -(u_dev_x[i] * u_dev_x[i - 1] + u_dev_y[i] * u_dev_y[i - 1])
            dot_acc = -(u_acc_x[i] * u_acc_x[i + 1] + u_acc_y[i] * u_acc_y[i + 1])
            r1 = float(np.sqrt(max(0.0, dot_dev)))
            r2 = float(np.sqrt(max(0.0, dot_acc)))
            u_rev[i] = max(r1, 0.7 * r2)

        dev_mag = np.zeros(seg_len, dtype=np.float32)
        acc_mag = np.zeros(seg_len, dtype=np.float32)
        rev = np.zeros(seg_len, dtype=np.float32)
        dev_mag[u_idx] = u_dev_mag
        acc_mag[u_idx] = u_acc_mag
        rev[u_idx] = u_rev

        score = (0.55 * dev_mag + 0.45 * rev).astype(np.float32)
        valid = (~cut_suppress[s0:s1]) & (~frozen_mask[s0:s1]) & (~cadence_dup_mask[s0:s1]) & (sinl >= 0.45)
        valid[u_idx[:2]] = False
        valid[u_idx[-1]] = False
        if int(valid.sum()) < 6:
            continue

        z_all = _robust_z(score[valid], floor=0.30)
        z = np.zeros(seg_len, dtype=np.float32)
        z[valid] = z_all

        # Flag jitter frames with coherent camera shift + strong deviation/reversal
        flagged = valid & (z >= 4.5) & (dev_mag >= 1.25) & (acc_mag >= 1.7)
        flagged_idx = np.where(flagged)[0]
        if flagged_idx.size == 0:
            continue

        # Cluster frames separated by <= 3 frames
        clusters: list[list[int]] = []
        for idx in flagged_idx:
            if not clusters or idx - clusters[-1][-1] > 3:
                clusters.append([int(idx)])
            else:
                clusters[-1].append(int(idx))

        for cl in clusters:
            lo_i, hi_i = cl[0], cl[-1]
            span = hi_i - lo_i + 1
            peak_i = max(cl, key=lambda k: float(score[k]))
            peak_dev = float(dev_mag[peak_i])
            peak_rev = float(rev[peak_i])
            peak_z = float(z[peak_i])

            # Require a true multi-frame jitter / stutter burst (>= 2 oscillating frames)
            if len(cl) < 2:
                continue

            g_start = s0 + lo_i
            g_end = s0 + hi_i
            g_peak = s0 + peak_i
            jitter_mask[max(s0, g_start - 1) : min(s1, g_end + 2)] = True
            sev = _smooth_severity(
                0.55 * peak_z + 1.1 * peak_dev + 0.8 * peak_rev + 0.35 * len(cl),
                midpoint=11.0,
                floor=2.5,
            )
            conf = min(0.97, 0.72 + 0.06 * min(len(cl), 4))
            windows.append(
                AnomalyWindow(
                    window_id="",
                    defect_class=DefectClass.CAMERA_JITTER,
                    start_frame=g_start,
                    end_frame=g_end,
                    peak_frame=g_peak,
                    start_ms=float(signals.pts_ms[g_start]),
                    end_ms=float(signals.pts_ms[g_end]),
                    peak_ms=float(signals.pts_ms[g_peak]),
                    severity=sev,
                    confidence=conf,
                    roi=FULL_FRAME_ROI,
                    summary=(
                        f"Camera jitter / stutter burst across {span} frames "
                        f"(peak velocity deviation {peak_dev:.1f} px/f, reversal {peak_rev:.1f})"
                    ),
                    metrics={
                        "burst_frames": len(cl),
                        "span_frames": span,
                        "peak_dev_px": round(peak_dev, 2),
                        "peak_reversal_px": round(peak_rev, 2),
                        "peak_z": round(peak_z, 2),
                        "mean_inlier_ratio": round(float(sinl[lo_i : hi_i + 1].mean()), 3),
                    },
                )
            )

    return windows, jitter_mask


def _detect_aba_anomalies(
    signals: SignalSeries,
    shots: list[tuple[int, int]],
    cut_suppress: np.ndarray,
    frozen_mask: np.ndarray,
    cadence_dup_mask: np.ndarray,
    jitter_mask: np.ndarray,
    ignore_tiles: np.ndarray,
) -> tuple[list[AnomalyWindow], np.ndarray]:
    """Detect localized A-B-A Z-fighting / flicker (multi-frame) and 1-frame UI pop-ins."""
    n = signals.meta.frame_count
    aba_explained = np.zeros(n, dtype=bool)
    windows: list[AnomalyWindow] = []
    if n < 5:
        return windows, aba_explained

    # Compute motion-compensated + full-res combined A-B-A score per tile.
    # Motion-compensated A-B-A suppresses smooth panning/rotating/sliding edges, while
    # strong localized full-res raw_mean preserves 1 px alternating-phase Z-fighting
    # (which downscaling blurs out).
    mc_comb = 0.65 * signals.tile_aba_mc_mean + 0.35 * signals.tile_aba_mc_p95
    raw_support = np.clip((signals.tile_aba_raw_mean - 6.0) / 10.0, 0.0, 1.0)
    raw_comb = 0.75 * signals.tile_aba_raw_mean + 0.25 * raw_support * np.minimum(signals.tile_aba_raw_max, 90.0)

    # Localized Nyquist 1 px override: only allow uncompensated raw A-B-A to override low
    # motion-compensated A-B-A when a tile has strong area-wide raw reversal (>= 18.0)
    # and high contrast (>= 80.0), preventing thin rotating/sliding strokes from leaking through.
    frame_raw_med = np.median(raw_comb, axis=(1, 2), keepdims=True)
    raw_nyquist = np.where(
        (signals.tile_aba_raw_mean >= 18.0) & (signals.tile_aba_raw_max >= 80.0),
        np.maximum(0.0, raw_comb - 2.0 * frame_raw_med - 10.0),
        0.0,
    )

    scene_moving = (signals.cam_speed[:, None, None] >= 0.75) | (signals.mean_flow[:, None, None] >= 0.90)
    tile_moving = scene_moving | (signals.tile_res_flow >= 0.85)
    aba_grid = np.where(tile_moving, np.maximum(mc_comb, 0.85 * raw_nyquist), np.maximum(mc_comb, raw_comb))
    if ignore_tiles.any():
        aba_grid[:, ignore_tiles] = 0.0

    for s0, s1 in shots:
        seg_len = s1 - s0
        if seg_len < 5:
            continue
        seg_grid = aba_grid[s0:s1]
        peak_series = seg_grid.max(axis=(1, 2))
        mc_peak_series = mc_comb[s0:s1].max(axis=(1, 2))
        valid = (~cut_suppress[s0:s1]) & (~frozen_mask[s0:s1]) & (~cadence_dup_mask[s0:s1]) & (~jitter_mask[s0:s1])
        valid[0] = False
        valid[-1] = False
        if int(valid.sum()) < 3:
            continue

        # Anti-self-masking baseline: use lower-tail (25th percentile) + capped scale so
        # clips with prolonged Z-fighting (>25% of frames) do not mask themselves out via MAD.
        v_peaks = peak_series[valid]
        med_peak = float(np.median(v_peaks))
        p25_peak = float(np.percentile(v_peaks, 25))
        mad_peak = float(np.median(np.abs(v_peaks - med_peak)))
        base_level = min(med_peak, p25_peak + 1.5)
        scale_level = max(min(1.4826 * mad_peak, 4.0), 1.4)
        z = np.zeros(seg_len, dtype=np.float32)
        z[valid] = ((peak_series[valid] - base_level) / scale_level).astype(np.float32)

        # Trigger via robust relative spike OR strong absolute motion-compensated reversal
        flagged = valid & (
            ((z >= 4.8) & (peak_series >= max(9.5, base_level + 7.5)))
            | (mc_peak_series >= 18.0)
        )
        f_indices = np.where(flagged)[0]
        if f_indices.size == 0:
            continue

        # Extract per-frame active tile mask & cluster temporally + spatially
        frame_events: list[tuple[int, np.ndarray, float, float]] = []
        for fi in f_indices:
            g = seg_grid[fi]
            pmax = float(g.max())
            # Keep tiles above 35% of peak (and above noise floor)
            thr = max(6.0, 0.35 * pmax)
            comp_mask, comp_peak = _extract_primary_tile_component(g, thr)
            if int(comp_mask.sum()) == 0:
                continue
            area_frac = float(comp_mask.mean())
            if area_frac > 0.55:
                continue  # Whole-frame flash/noise rather than localized defect
            frame_events.append((int(fi), comp_mask, comp_peak, float(z[fi])))

        # Cluster consecutive/nearby events with overlapping spatial tiles
        clusters: list[list[tuple[int, np.ndarray, float, float]]] = []
        for ev in frame_events:
            fi, cmask, _, _ = ev
            placed = False
            for cl in reversed(clusters):
                last_fi, last_mask, _, _ = cl[-1]
                if fi - last_fi <= 2:
                    inter = int((cmask & last_mask).sum())
                    union = int((cmask | last_mask).sum())
                    if union > 0 and (inter > 0 or _tile_mask_to_bbox(cmask).iou(_tile_mask_to_bbox(last_mask)) > 0.05):
                        cl.append(ev)
                        placed = True
                        break
            if not placed:
                clusters.append([ev])

        for cl in clusters:
            frames_local = [e[0] for e in cl]
            union_mask = np.zeros((signals.tile_rows, signals.tile_cols), dtype=bool)
            for _, cm, _, _ in cl:
                union_mask |= cm
            if float(union_mask.mean()) > 0.55:
                continue  # Full-frame moving noise or global flash across the cluster
            best_ev = max(cl, key=lambda e: e[2])
            peak_local, _, peak_score, peak_z = best_ev

            g_start = s0 + frames_local[0]
            g_end = s0 + frames_local[-1]
            g_peak = s0 + peak_local
            span = g_end - g_start + 1

            # Distinguish multi-frame oscillating flicker/Z-fighting vs 1-frame isolated UI pop-in
            is_multiframe = len(cl) >= 2
            # Also check if internal alternating texture exists right on neighbor frames
            raw_peak_max = float(signals.tile_aba_raw_max[g_peak][union_mask].max())
            mc_peak_mean = float(signals.tile_aba_mc_mean[g_peak][union_mask].max())

            # Consecutive-frame pixel-level overlap check for multi-frame flicker:
            # Real Z-fighting/flicker reverses the SAME pixels across consecutive frames,
            # whereas sliding crisp text or a moving diagonal sheen shifts every frame (~0 overlap).
            if is_multiframe:
                ov_vals = [
                    float(signals.tile_aba_pixel_overlap[s0 + fi][cm].max())
                    for fi, cm, _, _ in cl[1:]
                ]
                max_px_ov = max(ov_vals) if ov_vals else 0.0
                if max_px_ov < 0.22 and mc_peak_mean < 18.0:
                    continue
                dclass = DefectClass.FLICKER_ZFIGHT
                summary = (
                    f"Localized A-B-A flicker / Z-fighting across {span} frames "
                    f"(peak reversal {peak_score:.1f}, pixel overlap {max_px_ov:.2f})"
                )
            else:
                max_px_ov = 0.0
                dclass = DefectClass.UI_POP
                summary = (
                    f"1-frame localized pop-in / flash impulse "
                    f"(reversal score {peak_score:.1f}, full-res max {raw_peak_max:.0f})"
                )

            aba_explained[max(s0, g_start - 1) : min(s1, g_end + 3)] = True
            sev = _smooth_severity(
                0.45 * peak_z + 0.25 * peak_score + (1.4 * np.log1p(len(cl)) if is_multiframe else 0.0),
                midpoint=14.0,
                floor=2.5,
            )
            conf = min(0.97, 0.76 + 0.05 * min(len(cl), 4))
            windows.append(
                AnomalyWindow(
                    window_id="",
                    defect_class=dclass,
                    start_frame=g_start,
                    end_frame=g_end,
                    peak_frame=g_peak,
                    start_ms=float(signals.pts_ms[g_start]),
                    end_ms=float(signals.pts_ms[g_end]),
                    peak_ms=float(signals.pts_ms[g_peak]),
                    severity=sev,
                    confidence=conf,
                    roi=_tile_mask_to_bbox(union_mask),
                    summary=summary,
                    metrics={
                        "reversal_frames": len(cl),
                        "span_frames": span,
                        "peak_aba_score": round(peak_score, 2),
                        "peak_aba_raw_max": round(raw_peak_max, 2),
                        "peak_aba_mc_mean": round(mc_peak_mean, 2),
                        "peak_z": round(peak_z, 2),
                        "tile_count": int(union_mask.sum()),
                    },
                )
            )

    return windows, aba_explained


def _detect_snaps_and_persistent_pops(
    signals: SignalSeries,
    shots: list[tuple[int, int]],
    cut_suppress: np.ndarray,
    frozen_mask: np.ndarray,
    cadence_dup_mask: np.ndarray,
    jitter_mask: np.ndarray,
    aba_explained: np.ndarray,
    ignore_tiles: np.ndarray,
) -> list[AnomalyWindow]:
    """Detect localized mid-motion object teleports/snaps and sudden persistent UI layout jumps."""
    n = signals.meta.frame_count
    windows: list[AnomalyWindow] = []
    if n < 6:
        return windows

    # Combine camera-compensated photometric residual + local residual flow acceleration
    snap_grid = (
        signals.tile_cam_comp_err
        + 0.35 * signals.tile_cam_comp_max
        + 3.5 * signals.tile_res_flow_acc
    ).astype(np.float32)
    if ignore_tiles.any():
        snap_grid[:, ignore_tiles] = 0.0

    for s0, s1 in shots:
        seg_len = s1 - s0
        if seg_len < 6:
            continue
        seg_grid = snap_grid[s0:s1]
        peak_series = seg_grid.max(axis=(1, 2))
        # Also track sum of top-3 tiles to capture paired disappearance+appearance teleport dipoles
        flat = seg_grid.reshape(seg_len, -1)
        top3_mean = np.partition(flat, -3, axis=1)[:, -3:].mean(axis=1)

        valid = (
            (~cut_suppress[s0:s1])
            & (~frozen_mask[s0:s1])
            & (~cadence_dup_mask[s0:s1])
            & (~jitter_mask[s0:s1])
            & (~aba_explained[s0:s1])
        )
        valid[:2] = False
        valid[-1] = False
        if int(valid.sum()) < 4:
            continue

        z_peak_v = _robust_z(peak_series[valid], floor=2.0)
        z_top3_v = _robust_z(top3_mean[valid], floor=1.8)
        z_peak = np.zeros(seg_len, dtype=np.float32)
        z_top3 = np.zeros(seg_len, dtype=np.float32)
        z_peak[valid] = z_peak_v
        z_top3[valid] = z_top3_v

        med_p = float(np.median(peak_series[valid]))
        med_t3 = float(np.median(top3_mean[valid]))
        flagged = valid & (
            ((z_peak >= 5.2) & (peak_series >= max(16.0, med_p + 11.0)))
            | ((z_top3 >= 6.5) & (top3_mean >= max(24.0, med_t3 + 12.0)))
        )
        f_indices = np.where(flagged)[0]
        if f_indices.size == 0:
            continue

        # Cluster contiguous frames (gap <= 1)
        clusters: list[list[int]] = []
        for fi in f_indices:
            if not clusters or fi - clusters[-1][-1] > 1:
                clusters.append([int(fi)])
            else:
                clusters[-1].append(int(fi))

        for cl in clusters:
            peak_local = max(cl, key=lambda k: float(peak_series[k]))
            g_start = s0 + cl[0]
            g_end = s0 + cl[-1]
            g_peak = s0 + peak_local

            g_tile = signals.tile_cam_comp_err[g_peak] + 0.35 * signals.tile_cam_comp_max[g_peak] + 3.5 * signals.tile_res_flow_acc[g_peak]
            if ignore_tiles.any():
                g_tile = g_tile.copy()
                g_tile[ignore_tiles] = 0.0

            pmax = float(g_tile.max())
            # Include all strong changed tiles (captures BOTH old & new positions of a teleport!)
            active_mask = g_tile >= max(10.0, 0.42 * pmax)
            if int(active_mask.sum()) == 0:
                continue
            if float(active_mask.mean()) > 0.65:
                continue  # Whole-frame exposure/cut event

            # Confirm persistence (not a reverting A-B-A flicker)
            local_aba = float(signals.tile_aba_raw_mean[g_peak][active_mask].mean())
            local_diff = float(signals.tile_diff_mean[g_peak][active_mask].mean())
            if local_diff > 0.1 and (local_aba / local_diff) > 0.55:
                continue  # Reverting flash already handled or non-persistent

            # Separate moving-object teleport/snap vs static persistent UI pop-in/layout jump:
            # Check local residual foreground flow in dilated neighborhood before & after peak
            dilated = cv2.dilate(active_mask.astype(np.uint8), np.ones((3, 3), dtype=np.uint8)).astype(bool)
            pre_lo, pre_hi = max(s0 + 1, g_peak - 4), g_peak
            post_lo, post_hi = min(s1, g_peak + 1), min(s1, g_peak + 5)
            pre_flow = float(signals.tile_res_flow[pre_lo:pre_hi, dilated].max()) if pre_hi > pre_lo else 0.0
            post_flow = float(signals.tile_res_flow[post_lo:post_hi, dilated].max()) if post_hi > post_lo else 0.0
            peak_racc = float(signals.tile_res_flow_acc[g_peak][active_mask].max())
            peak_cerr = float(signals.tile_cam_comp_err[g_peak][active_mask].max())

            # Count disconnected blobs (a teleport has 2 blobs: departure + arrival!)
            n_blobs, _ = cv2.connectedComponents(active_mask.astype(np.uint8), connectivity=8)
            is_moving_object = (max(pre_flow, post_flow) >= 0.45) or (peak_racc >= 1.8) or (n_blobs >= 3)

            if is_moving_object:
                dclass = DefectClass.MOTION_SNAP
                summary = (
                    f"Localized mid-motion snap / teleport "
                    f"(ego-compensated residual {peak_cerr:.1f}, flow acc {peak_racc:.1f} px/f)"
                )
            else:
                dclass = DefectClass.UI_POP
                summary = (
                    f"Sudden persistent UI pop-in / layout jump "
                    f"(ego-compensated residual {peak_cerr:.1f}, static before/after)"
                )

            pz = max(float(z_peak[peak_local]), float(z_top3[peak_local]))
            sev = _smooth_severity(
                0.55 * pz + 0.08 * pmax + 0.12 * peak_cerr,
                midpoint=16.0,
                floor=2.5,
            )
            conf = min(0.96, 0.74 + 0.03 * min(pz, 7.0))
            windows.append(
                AnomalyWindow(
                    window_id="",
                    defect_class=dclass,
                    start_frame=g_start,
                    end_frame=g_end,
                    peak_frame=g_peak,
                    start_ms=float(signals.pts_ms[g_start]),
                    end_ms=float(signals.pts_ms[g_end]),
                    peak_ms=float(signals.pts_ms[g_peak]),
                    severity=sev,
                    confidence=conf,
                    roi=_tile_mask_to_bbox(active_mask),
                    summary=summary,
                    metrics={
                        "peak_snap_score": round(pmax, 2),
                        "peak_cam_comp_err": round(peak_cerr, 2),
                        "peak_res_flow_acc": round(peak_racc, 2),
                        "pre_res_flow": round(pre_flow, 2),
                        "post_res_flow": round(post_flow, 2),
                        "peak_z": round(pz, 2),
                        "blob_count": max(1, n_blobs - 1),
                    },
                )
            )

    return windows


def _detect_stuck_overlays(
    signals: SignalSeries,
    shots: list[tuple[int, int]],
    ignore_tiles: np.ndarray,
) -> list[AnomalyWindow]:
    """Detect persistent opaque or translucent screen-space overlays over a moving scene."""
    n = signals.meta.frame_count
    windows: list[AnomalyWindow] = []
    eff_fps = max(10.0, min(120.0, signals.meta.analyzed_fps))
    min_sustained = max(7, int(round(0.25 * eff_fps)))
    est_lag = max(8, int(round(0.40 * eff_fps)))
    if n < min_sustained + est_lag:
        return windows

    persist = signals.tile_overlay_persist.copy()
    coh = signals.tile_overlay_coherence
    fratio = signals.tile_flow_ratio
    if ignore_tiles.any():
        persist[:, ignore_tiles] = 0.0

    for s0, s1 in shots:
        if s1 - s0 < 18:
            continue

        # Identify frames with active screen-space edge persistence during camera movement
        # Note: tile_overlay_coherence is the 95th-percentile aligned coherence per tile.
        tile_hit = (persist[s0:s1] >= 6.5) & (coh[s0:s1] >= 0.55)
        frame_hit_count = tile_hit.sum(axis=(1, 2))
        total_tiles = signals.tile_rows * signals.tile_cols
        # Must be localized (1 tile up to 55% of frame) and camera must be moving
        active_frames = np.where(
            (frame_hit_count >= 1)
            & (frame_hit_count <= int(0.55 * total_tiles))
            & (signals.cam_speed[s0:s1] >= 0.75)
        )[0]
        if active_frames.size < min_sustained:
            continue

        # Cluster into sustained spans (gap <= ~0.2s)
        max_gap = max(5, int(round(0.20 * eff_fps)))
        clusters: list[list[int]] = []
        for fi in active_frames:
            if not clusters or fi - clusters[-1][-1] > max_gap:
                clusters.append([int(fi)])
            else:
                clusters[-1].append(int(fi))

        for cl in clusters:
            if len(cl) < min_sustained:
                continue
            lo_f = s0 + cl[0]
            hi_f = s0 + cl[-1]
            # Accumulate tile hit frequency over the span
            hit_freq = tile_hit[cl].mean(axis=0)
            strong_tiles = hit_freq >= 0.40
            if int(strong_tiles.sum()) == 0:
                continue
            if float(strong_tiles.mean()) > 0.55:
                continue

            # Verify attenuated flow or strong coherent edges inside the overlay region
            mean_fratio = float(fratio[lo_f : hi_f + 1, strong_tiles].mean())
            min_fratio = float(fratio[lo_f : hi_f + 1, strong_tiles].min())
            mean_coh = float(coh[lo_f : hi_f + 1, strong_tiles].mean())
            peak_p = float(persist[lo_f : hi_f + 1, strong_tiles].max())
            mean_cspeed = float(signals.cam_speed[lo_f : hi_f + 1].mean())
            # Require either meaningful flow attenuation OR very crisp coherent screen-space edges
            if peak_p < 9.5:
                continue
            if mean_fratio > 0.85 and min_fratio > 0.65 and mean_coh < 0.78:
                continue

            # Extract tight pixel ROI from overlay_persist_map inside the dilated strong-tile mask
            roi = _tile_mask_to_bbox(strong_tiles)
            pmap = signals.overlay_persist_map
            ah, aw = pmap.shape
            px1, py1, px2, py2 = roi.to_pixels(aw, ah)
            pad_x = max(4, aw // 32)
            pad_y = max(4, ah // 24)
            cx1, cy1 = max(0, px1 - pad_x), max(0, py1 - pad_y)
            cx2, cy2 = min(aw, px2 + pad_x), min(ah, py2 + pad_y)
            sub = pmap[cy1:cy2, cx1:cx2]
            if sub.size and float(sub.max()) >= 3.0:
                sub_mask = sub >= max(2.5, 0.25 * float(sub.max()))
                ys, xs = np.where(sub_mask)
                if ys.size >= 8:
                    roi = NormalizedBBox(
                        x1=float(cx1 + xs.min()) / aw,
                        y1=float(cy1 + ys.min()) / ah,
                        x2=float(cx1 + xs.max() + 1) / aw,
                        y2=float(cy1 + ys.max() + 1) / ah,
                    ).clamp()

            # EMA lags onset by ~est_lag frames; extend start slightly back toward actual onset
            est_start = max(s0, lo_f - est_lag)
            peak_f = lo_f + int(np.argmax(persist[lo_f : hi_f + 1, strong_tiles].mean(axis=1)))
            dur_ms = float(signals.pts_ms[hi_f] - signals.pts_ms[est_start])
            span_ratio = float(hi_f - est_start + 1) / max(1.0, float(s1 - s0))
            sev = _smooth_severity(
                0.35 * peak_p + 5.0 * max(0.0, 1.0 - mean_fratio) + min(4.0, dur_ms / 500.0),
                midpoint=11.0,
                floor=2.5,
            )
            conf = min(0.96, 0.72 + 0.20 * min(mean_coh, 1.0))

            windows.append(
                AnomalyWindow(
                    window_id="",
                    defect_class=DefectClass.STUCK_OVERLAY,
                    start_frame=est_start,
                    end_frame=hi_f,
                    peak_frame=peak_f,
                    start_ms=float(signals.pts_ms[est_start]),
                    end_ms=float(signals.pts_ms[hi_f]),
                    peak_ms=float(signals.pts_ms[peak_f]),
                    severity=sev,
                    confidence=conf,
                    roi=roi,
                    summary=(
                        f"Stuck screen-space overlay over moving scene for {dur_ms:.0f} ms "
                        f"(edge coherence {mean_coh:.2f}, flow ratio {mean_fratio:.2f})"
                    ),
                    metrics={
                        "sustained_frames": len(cl),
                        "duration_ms": round(dur_ms, 2),
                        "peak_persist_score": round(peak_p, 2),
                        "mean_coherence": round(mean_coh, 3),
                        "interior_flow_ratio": round(mean_fratio, 3),
                        "surrounding_cam_speed": round(mean_cspeed, 2),
                        "clip_span_ratio": round(span_ratio, 3),
                    },
                )
            )

    return windows


def _refine_windows_pass_b(
    video_path: str | Path,
    signals: SignalSeries,
    windows: list[AnomalyWindow],
    config: AuditConfig,
) -> list[AnomalyWindow]:
    """Pass B: Tight pixel ROI localization + forward-backward DIS occlusion-masked verification."""
    localized = [
        w for w in windows
        if w.defect_class in (DefectClass.FLICKER_ZFIGHT, DefectClass.UI_POP, DefectClass.MOTION_SNAP)
    ]
    if not localized:
        return windows

    n = signals.meta.frame_count
    needed: set[int] = set()
    for w in localized:
        p = w.peak_frame
        needed.add(max(0, p - 1))
        needed.add(p)
        needed.add(min(n - 1, p + 1))

    rgb_map = extract_rgb_frames(
        video_path,
        needed,
        max_fps=config.max_fps,
        pts_by_index=signals.pts,
    )
    if not rgb_map:
        return windows

    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    dis.setUseSpatialPropagation(True)

    kept: list[AnomalyWindow] = []
    for w in windows:
        if w.defect_class not in (DefectClass.FLICKER_ZFIGHT, DefectClass.UI_POP, DefectClass.MOTION_SNAP):
            kept.append(w)
            continue

        p = w.peak_frame
        f_prev = rgb_map.get(max(0, p - 1))
        f_curr = rgb_map.get(p)
        f_next = rgb_map.get(min(n - 1, p + 1))
        if f_prev is None or f_curr is None or f_next is None:
            kept.append(w)
            continue

        h, wd = f_curr.shape[:2]
        # Work inside padded coarse ROI for speed & exact localization
        pad = 0.08
        crop_box = NormalizedBBox(
            w.roi.x1 - pad,
            w.roi.y1 - pad,
            w.roi.x2 + pad,
            w.roi.y2 + pad,
        ).clamp()
        x1, y1, x2, y2 = crop_box.to_pixels(wd, h)
        if (x2 - x1) < 16 or (y2 - y1) < 16:
            kept.append(w)
            continue

        c_prev = f_prev[y1:y2, x1:x2]
        c_curr = f_curr[y1:y2, x1:x2]
        c_next = f_next[y1:y2, x1:x2]
        g_prev = cv2.cvtColor(c_prev, cv2.COLOR_RGB2GRAY)
        g_curr = cv2.cvtColor(c_curr, cv2.COLOR_RGB2GRAY)
        g_next = cv2.cvtColor(c_next, cv2.COLOR_RGB2GRAY)

        if w.defect_class in (DefectClass.FLICKER_ZFIGHT, DefectClass.UI_POP):
            # Exact overflow-free uint8 RGB A-B-A map inside padded ROI
            aba_rgb_u8, _ = aba_u8(c_prev, c_curr, c_next)
            energy_map = aba_rgb_u8.max(axis=2).astype(np.float32)

            # For persistent UI pop (non-ABA), fall back to direct uint8 diff
            if w.defect_class == DefectClass.UI_POP and float(energy_map.max()) < 15.0:
                energy_map = cv2.absdiff(c_curr, c_prev).max(axis=2).astype(np.float32)

            # Forward-backward DIS occlusion mask verification on flicker_zfight (ReVQ principle)
            if w.defect_class == DefectClass.FLICKER_ZFIGHT and g_curr.shape[0] >= 32 and g_curr.shape[1] >= 32:
                flow_f = dis.calc(g_curr, g_next, None)
                flow_b = dis.calc(g_next, g_curr, None)
                ch, cw = g_curr.shape
                gy, gx = np.mgrid[0:ch, 0:cw].astype(np.float32)
                warped_fb_x = cv2.remap(flow_b[..., 0], gx + flow_f[..., 0], gy + flow_f[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                warped_fb_y = cv2.remap(flow_b[..., 1], gx + flow_f[..., 0], gy + flow_f[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                fb_err = np.hypot(flow_f[..., 0] + warped_fb_x, flow_f[..., 1] + warped_fb_y)
                occ_mask = fb_err > 2.0
                occ_frac = float(occ_mask.mean())
                non_occ_energy = energy_map[~occ_mask] if (~occ_mask).any() else energy_map.ravel()
                non_occ_p98 = float(np.percentile(non_occ_energy, 98)) if non_occ_energy.size else 0.0
                w.metrics["pass_b_non_occ_aba_p98"] = round(non_occ_p98, 2)
                w.metrics["pass_b_occ_frac"] = round(occ_frac, 3)
                # Down-rank occlusion-dominated candidates (without hard-deleting before human calibration)
                if occ_frac > 0.35 and non_occ_p98 < 20.0:
                    penalty = max(0.55, 1.0 - 0.5 * occ_frac)
                    w.confidence = round(w.confidence * penalty, 3)
                    w.severity = round(w.severity * penalty, 3)
                    w.metrics["pass_b_occ_downranked"] = True
        else:
            # MOTION_SNAP: camera-compensated diff at native crop resolution using RAW per-frame shift
            scale_x = wd / max(1, signals.analysis_width)
            scale_y = h / max(1, signals.analysis_height)
            dx = float(signals.cam_dx_raw[p]) * scale_x
            dy = float(signals.cam_dy_raw[p]) * scale_y
            M_shift = np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]], dtype=np.float32)
            ch, cw = c_curr.shape[:2]
            warped_prev = cv2.warpAffine(c_prev, M_shift, (cw, ch), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            energy_map = cv2.absdiff(c_curr, warped_prev).max(axis=2).astype(np.float32)
            bpx = int(min(cw // 6, abs(dx) + 4))
            bpy = int(min(ch // 6, abs(dy) + 4))
            if bpx > 0:
                energy_map[:, :bpx] = 0.0
                energy_map[:, -bpx:] = 0.0
            if bpy > 0:
                energy_map[:bpy, :] = 0.0
                energy_map[-bpy:, :] = 0.0

        peak_val = float(energy_map.max()) if energy_map.size else 0.0
        if peak_val >= 12.0:
            # Slight morphological close so textured patches form one cohesive box
            bin_mask = (energy_map >= max(10.0, 0.28 * peak_val)).astype(np.uint8)
            bin_mask = cv2.morphologyEx(bin_mask, cv2.MORPH_CLOSE, np.ones((5, 5), dtype=np.uint8))
            ys, xs = np.where(bin_mask > 0)
            if ys.size >= 4:
                nx1 = (x1 + float(xs.min())) / wd
                ny1 = (y1 + float(ys.min())) / h
                nx2 = (x1 + float(xs.max() + 1)) / wd
                ny2 = (y1 + float(ys.max() + 1)) / h
                refined = NormalizedBBox(nx1, ny1, nx2, ny2).clamp()
                # Ensure tiny 1-2px defects still get a visible minimum box (~2% frame)
                if refined.width < 0.02:
                    cx = 0.5 * (refined.x1 + refined.x2)
                    refined = NormalizedBBox(cx - 0.01, refined.y1, cx + 0.01, refined.y2).clamp()
                if refined.height < 0.02:
                    cy = 0.5 * (refined.y1 + refined.y2)
                    refined = NormalizedBBox(refined.x1, cy - 0.01, refined.x2, cy + 0.01).clamp()
                w.roi = refined
                w.metrics["pass_b_roi_refined"] = True

        kept.append(w)

    return kept


def _rank_and_deduplicate(windows: list[AnomalyWindow], config: AuditConfig) -> list[AnomalyWindow]:
    """Deduplicate overlapping windows, guarantee class diversity first, then fill top-K."""
    if not windows:
        return []

    ordered = sorted(windows, key=lambda w: (w.severity * w.confidence, w.severity), reverse=True)
    # First deduplicate overlapping same-class detections
    deduped: list[AnomalyWindow] = []
    for w in ordered:
        dup = False
        for s in deduped:
            t_overlap = min(w.end_frame, s.end_frame) - max(w.start_frame, s.start_frame)
            if t_overlap >= -2:
                if w.defect_class == s.defect_class and (w.roi.iou(s.roi) >= 0.25 or w.roi.overlap_min(s.roi) >= 0.5):
                    dup = True
                    break
        if not dup:
            deduped.append(w)

    # Round-robin diversity pass: pick the strongest window of EACH distinct defect class first
    # so one repetitive class (e.g., 4 freezes) never starves out another class (e.g., Z-fighting).
    selected: list[AnomalyWindow] = []
    used_ids: set[int] = set()
    class_counts: dict[DefectClass, int] = {}

    for idx, w in enumerate(deduped):
        if len(selected) >= config.top_k:
            break
        if w.defect_class not in class_counts:
            selected.append(w)
            used_ids.add(idx)
            class_counts[w.defect_class] = 1

    # Fill remaining top-K slots in strict score order respecting max_per_class
    for idx, w in enumerate(deduped):
        if len(selected) >= config.top_k:
            break
        if idx in used_ids:
            continue
        if class_counts.get(w.defect_class, 0) >= config.max_per_class:
            continue
        selected.append(w)
        class_counts[w.defect_class] = class_counts.get(w.defect_class, 0) + 1

    # Sort final selection by severity*confidence descending and assign W01..WK
    selected.sort(key=lambda w: (w.severity * w.confidence, w.severity), reverse=True)
    for idx, w in enumerate(selected, start=1):
        w.window_id = f"W{idx:02d}"
    return selected


def detect_anomalies(
    video_path: str | Path,
    signals: SignalSeries,
    config: AuditConfig,
) -> tuple[list[HardCut], list[AnomalyWindow], list[str]]:
    """Run full Stage 1b detection, clustering, Pass B refinement, and top-K ranking."""
    hard_cuts, shots, cut_suppress = detect_hard_cuts(signals)
    ignore_tiles = _build_ignore_tile_mask(signals.tile_rows, signals.tile_cols, config.ignore_boxes)

    freeze_wins, frozen_mask, cadence_dup_mask, freeze_notes = _detect_freezes(signals, shots, cut_suppress)
    jitter_wins, jitter_mask = _detect_camera_jitter(signals, shots, cut_suppress, frozen_mask, cadence_dup_mask)
    aba_wins, aba_explained = _detect_aba_anomalies(
        signals, shots, cut_suppress, frozen_mask, cadence_dup_mask, jitter_mask, ignore_tiles
    )
    snap_pop_wins = _detect_snaps_and_persistent_pops(
        signals, shots, cut_suppress, frozen_mask, cadence_dup_mask, jitter_mask, aba_explained, ignore_tiles
    )
    overlay_wins = _detect_stuck_overlays(signals, shots, ignore_tiles)

    all_wins = freeze_wins + jitter_wins + aba_wins + snap_pop_wins + overlay_wins
    pre_cfg = AuditConfig(
        max_fps=config.max_fps,
        analysis_width=config.analysis_width,
        tile_cols=config.tile_cols,
        tile_rows=config.tile_rows,
        top_k=min(max(config.top_k * 2, config.top_k), max(1, len(all_wins))),
        max_per_class=max(config.max_per_class + 2, config.max_per_class),
        dis_preset=config.dis_preset,
        enable_chroma=config.enable_chroma,
    )
    pre_ranked = _rank_and_deduplicate(all_wins, pre_cfg)
    refined = _refine_windows_pass_b(video_path, signals, pre_ranked, config)
    final_wins = _rank_and_deduplicate(refined, config)
    return hard_cuts, final_wins, freeze_notes
