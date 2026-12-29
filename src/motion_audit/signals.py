"""Stage 1: Native-FPS deterministic temporal signal extraction.

Implements:
- Full-resolution lag-1 / lag-2 luminance & subsampled chroma differencing BEFORE tile pooling
  (preserving 1 px alternating-phase Z-fighting and isoluminant color flicker).
- Always-on low-res dense DIS optical flow with RANSAC global camera ego-motion fit.
- Motion-compensated A-B-A flicker (ReVQ principle) and camera-compensated photometric residual.
- Screen-space signed gradient persistence for opaque and translucent stuck overlays
  (Dekel et al., CVPR 2017 principle).
- Exact PTS gap detection separate from duplicate-pixel freezes.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from motion_audit.models import AuditConfig, VideoMeta
from motion_audit.video import DecodedFrame, iter_decoded_frames, probe_video


@dataclass(slots=True)
class SignalSeries:
    """Compact per-frame and per-tile temporal signals for an entire video."""

    meta: VideoMeta
    tile_rows: int
    tile_cols: int
    analysis_width: int
    analysis_height: int
    pts: list[int | None]
    pts_ms: np.ndarray  # (N,) float64
    dt_ms: np.ndarray  # (N,) float64
    median_dt_ms: float

    # Global per-frame signals (N,) float32
    frame_diff: np.ndarray  # full-res mean |Y_t - Y_{t-1}| (plus chroma boost)
    skip_diff: np.ndarray  # full-res mean |Y_{t+1} - Y_{t-1}| centered at t
    hist_dist: np.ndarray  # Bhattacharyya histogram distance between t-1 and t
    changed_tile_frac: np.ndarray  # fraction of tiles with strong diff at t

    mean_flow: np.ndarray  # mean dense DIS flow magnitude at analysis scale
    cam_vx: np.ndarray  # global camera dx (px/nominal-frame at analysis scale)
    cam_vy: np.ndarray  # global camera dy
    cam_speed: np.ndarray  # hypot(cam_vx, cam_vy)
    cam_rot_deg: np.ndarray  # global camera rotation per frame (deg)
    cam_scale: np.ndarray  # global camera scale factor per frame
    cam_inliers: np.ndarray  # RANSAC inlier fraction [0, 1]

    # Spatial tile grids (N, R, C) float32
    tile_diff_mean: np.ndarray
    tile_diff_max: np.ndarray
    tile_aba_raw_mean: np.ndarray  # full-res A-B-A reversal mean per tile (at middle frame t)
    tile_aba_raw_max: np.ndarray  # full-res A-B-A reversal max per tile (catches 1 px Z-fighting)
    tile_aba_mc_mean: np.ndarray  # motion-compensated A-B-A reversal mean per tile
    tile_aba_mc_p95: np.ndarray  # motion-compensated A-B-A high-percentile per tile
    tile_aba_pixel_overlap: np.ndarray  # consecutive-frame pixel-level A-B-A overlap [0, 1] per tile
    tile_cam_comp_err: np.ndarray  # camera-compensated |I_t - warp(I_{t-1}, G_t)| mean per tile
    tile_cam_comp_max: np.ndarray  # camera-compensated residual high-percentile per tile
    tile_res_flow: np.ndarray  # mean local residual flow ||V_t - G_t|| per tile
    tile_res_flow_acc: np.ndarray  # local residual flow acceleration ||R_t - R_{t-1}|| per tile
    tile_overlay_persist: np.ndarray  # screen-space gradient persistence score per tile
    tile_overlay_coherence: np.ndarray  # signed-gradient coherence [0, 1] per tile
    tile_flow_ratio: np.ndarray  # local_flow / max(cam_speed, 1.0) per tile

    # Accumulator map of persistent screen-space edges for tight stuck-overlay ROI extraction
    overlay_persist_map: np.ndarray  # (ah, aw) float32 peak persistence map


def _create_dis(preset: str) -> cv2.DISOpticalFlow:
    mapping = {
        "ultrafast": cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST,
        "fast": cv2.DISOPTICAL_FLOW_PRESET_FAST,
        "medium": cv2.DISOPTICAL_FLOW_PRESET_MEDIUM,
    }
    mode = mapping.get(preset.lower(), cv2.DISOPTICAL_FLOW_PRESET_FAST)
    dis = cv2.DISOpticalFlow_create(mode)
    dis.setUseSpatialPropagation(True)
    return dis


def _pool_tiles(arr: np.ndarray, rows: int, cols: int) -> tuple[np.ndarray, np.ndarray]:
    """Pool a 2D array into (rows, cols) mean and max tiles without pre-downscaling artifacts."""
    h, w = arr.shape
    th = max(1, h // rows)
    tw = max(1, w // cols)
    h_use = th * rows
    w_use = tw * cols
    if h_use == h and w_use == w:
        blocks = arr.reshape(rows, th, cols, tw)
        return blocks.mean(axis=(1, 3), dtype=np.float32), blocks.max(axis=(1, 3)).astype(np.float32)

    # Exact coverage including remainder pixels via slices (fast for small R*C like 9x16)
    y_edges = np.linspace(0, h, rows + 1, dtype=np.int32)
    x_edges = np.linspace(0, w, cols + 1, dtype=np.int32)
    means = np.empty((rows, cols), dtype=np.float32)
    maxes = np.empty((rows, cols), dtype=np.float32)
    # Fast vectorized interior + slice only if needed
    blocks = arr[:h_use, :w_use].reshape(rows, th, cols, tw)
    if h - h_use < rows and w - w_use < cols:
        means = blocks.mean(axis=(1, 3), dtype=np.float32)
        maxes = blocks.max(axis=(1, 3)).astype(np.float32)
        # Fold trailing remainder strip into last row/col so border defects aren't dropped
        if h_use < h:
            for c in range(cols):
                sub = arr[y_edges[rows - 1] :, x_edges[c] : x_edges[c + 1]]
                if sub.size:
                    means[rows - 1, c] = float(sub.mean())
                    maxes[rows - 1, c] = float(sub.max())
        if w_use < w:
            for r in range(rows):
                sub = arr[y_edges[r] : y_edges[r + 1], x_edges[cols - 1] :]
                if sub.size:
                    means[r, cols - 1] = float(sub.mean())
                    maxes[r, cols - 1] = float(sub.max())
        return means, maxes

    for r in range(rows):
        y0, y1 = int(y_edges[r]), int(y_edges[r + 1])
        for c in range(cols):
            x0, x1 = int(x_edges[c]), int(x_edges[c + 1])
            sub = arr[y0:y1, x0:x1]
            if sub.size:
                means[r, c] = float(sub.mean())
                maxes[r, c] = float(sub.max())
            else:
                means[r, c] = 0.0
                maxes[r, c] = 0.0
    return means, maxes


def _pool_tiles_mean_p95(arr: np.ndarray, rows: int, cols: int) -> tuple[np.ndarray, np.ndarray]:
    """Pool a low-res 2D array into (rows, cols) mean and 95th-percentile values."""
    h, w = arr.shape
    th = max(1, h // rows)
    tw = max(1, w // cols)
    blocks = arr[: th * rows, : tw * cols].reshape(rows, th, cols, tw)
    flat = blocks.transpose(0, 2, 1, 3).reshape(rows, cols, th * tw)
    means = flat.mean(axis=2, dtype=np.float32)
    k = max(0, int(round(0.95 * (flat.shape[2] - 1))))
    p95 = np.partition(flat, k, axis=2)[:, :, k].astype(np.float32)
    return means, p95


def _fit_camera_motion(
    flow: np.ndarray,
    grad_mag: np.ndarray,
    grid_x: np.ndarray,
    grid_y: np.ndarray,
    sample_ys: np.ndarray,
    sample_xs: np.ndarray,
) -> tuple[np.ndarray, float, float, float, float, float, np.ndarray]:
    """Fit global 2D similarity transform (tx, ty, rot, scale) via RANSAC on textured flow samples.

    Returns:
      M (2x3 float32 affine matrix mapping prev -> curr),
      cam_vx, cam_vy (center translation),
      rot_deg, scale, inlier_ratio,
      global_flow_field (H, W, 2) float32
    """
    h, w = flow.shape[:2]
    g_vals = grad_mag[sample_ys, sample_xs]
    mask = g_vals >= 5.0
    textured_frac = float(mask.mean()) if g_vals.size else 0.0

    # Check outer border ring texture separately so a centered 3D object rotating on a
    # flat solid backdrop (turntable orbit / dark-space VFX) is never mistaken for global
    # camera pan even when the object spans the center quadrants.
    border_pts = (
        (sample_xs < w * 0.20)
        | (sample_xs > w * 0.80)
        | (sample_ys < h * 0.18)
        | (sample_ys > h * 0.82)
    )
    border_tex_frac = float((g_vals[border_pts] >= 5.0).mean()) if border_pts.any() else 0.0

    identity = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    zero_flow = np.zeros((h, w, 2), dtype=np.float32)
    if textured_frac < 0.18 or border_tex_frac < 0.09 or int(mask.sum()) < 24:
        return identity, 0.0, 0.0, 0.0, 1.0, 0.0, zero_flow

    ys = sample_ys[mask]
    xs = sample_xs[mask]
    q_tl = bool(((xs < w * 0.5) & (ys < h * 0.5)).any())
    q_tr = bool(((xs >= w * 0.5) & (ys < h * 0.5)).any())
    q_bl = bool(((xs < w * 0.5) & (ys >= h * 0.5)).any())
    q_br = bool(((xs >= w * 0.5) & (ys >= h * 0.5)).any())
    if (int(q_tl) + int(q_tr) + int(q_bl) + int(q_br)) < 3:
        return identity, 0.0, 0.0, 0.0, 1.0, 0.0, zero_flow

    fx = flow[ys, xs, 0]
    fy = flow[ys, xs, 1]

    pts0 = np.stack([xs.astype(np.float32), ys.astype(np.float32)], axis=1)
    pts1 = pts0 + np.stack([fx, fy], axis=1)

    med_vx = float(np.median(flow[..., 0]))
    med_vy = float(np.median(flow[..., 1]))

    M: np.ndarray | None = None
    inlier_ratio = 0.0
    if len(pts0) >= 12:
        M_est, inliers = cv2.estimateAffinePartial2D(
            pts0,
            pts1,
            method=cv2.RANSAC,
            ransacReprojThreshold=1.5,
            maxIters=200,
            confidence=0.98,
        )
        if M_est is not None and inliers is not None:
            inl_mask = inliers.ravel().astype(bool)
            inlier_ratio = float(inl_mask.mean())
            if inlier_ratio >= 0.35 and int(inl_mask.sum()) >= 16:
                # Verify RANSAC inliers themselves span at least 3 quadrants (background, not 1 object)
                ixs = xs[inl_mask]
                iys = ys[inl_mask]
                iq = (
                    int(((ixs < w * 0.5) & (iys < h * 0.5)).any())
                    + int(((ixs >= w * 0.5) & (iys < h * 0.5)).any())
                    + int(((ixs < w * 0.5) & (iys >= h * 0.5)).any())
                    + int(((ixs >= w * 0.5) & (iys >= h * 0.5)).any())
                )
                if iq >= 3:
                    M = M_est.astype(np.float32)

    if M is None:
        return identity, 0.0, 0.0, 0.0, 1.0, 0.0, zero_flow

    # Evaluate global flow field G(x, y) = M @ [x, y, 1]^T - [x, y]^T
    a, b, tx = float(M[0, 0]), float(M[0, 1]), float(M[0, 2])
    c, d, ty = float(M[1, 0]), float(M[1, 1]), float(M[1, 2])

    gx_field = (a - 1.0) * grid_x + b * grid_y + tx
    gy_field = c * grid_x + (d - 1.0) * grid_y + ty
    global_flow = np.stack([gx_field, gy_field], axis=-1).astype(np.float32)

    cx, cy = w * 0.5, h * 0.5
    cam_vx = (a - 1.0) * cx + b * cy + tx
    cam_vy = c * cx + (d - 1.0) * cy + ty
    scale = float(np.hypot(a, c))
    rot_deg = float(np.degrees(np.arctan2(c, a)))

    return M, float(cam_vx), float(cam_vy), rot_deg, scale, inlier_ratio, global_flow


def _luma_hist(y: np.ndarray) -> np.ndarray:
    hist = cv2.calcHist([y], [0], None, [64], [0, 256]).astype(np.float32)
    s = float(hist.sum())
    if s > 0.0:
        hist /= s
    return hist


def extract_signals(video_path: str | Path, config: AuditConfig) -> SignalSeries:
    """Run Pass 1 native-FPS signal extraction over the entire video."""
    meta = probe_video(video_path)
    rows = config.tile_rows
    cols = config.tile_cols

    aw = min(meta.width, config.analysis_width)
    aw = max(160, aw - (aw % 2))
    ah = max(90, int(round(meta.height * (aw / max(1, meta.width)))))
    ah = ah - (ah % 2)

    dis = _create_dis(config.dis_preset)

    # Precomputed coordinate grids for camera warping and sampling
    grid_y, grid_x = np.mgrid[0:ah, 0:aw].astype(np.float32)
    sy_1d = np.linspace(8, ah - 9, 16, dtype=np.int32)
    sx_1d = np.linspace(8, aw - 9, 24, dtype=np.int32)
    syy, sxx = np.meshgrid(sy_1d, sx_1d, indexing="ij")
    sample_ys = syy.ravel()
    sample_xs = sxx.ravel()

    # Dynamic lists collected during streaming pass
    pts_list: list[int | None] = []
    pts_ms_list: list[float] = []

    frame_diff_l: list[float] = []
    skip_diff_l: list[float] = []
    hist_dist_l: list[float] = []
    changed_tile_frac_l: list[float] = []

    mean_flow_l: list[float] = []
    cam_vx_l: list[float] = []
    cam_vy_l: list[float] = []
    cam_speed_l: list[float] = []
    cam_rot_l: list[float] = []
    cam_scale_l: list[float] = []
    cam_inliers_l: list[float] = []

    tile_diff_mean_l: list[np.ndarray] = []
    tile_diff_max_l: list[np.ndarray] = []
    tile_aba_raw_mean_l: list[np.ndarray] = []
    tile_aba_raw_max_l: list[np.ndarray] = []
    tile_aba_mc_mean_l: list[np.ndarray] = []
    tile_aba_mc_p95_l: list[np.ndarray] = []
    tile_aba_pixel_overlap_l: list[np.ndarray] = []
    tile_cam_comp_err_l: list[np.ndarray] = []
    tile_cam_comp_max_l: list[np.ndarray] = []
    tile_res_flow_l: list[np.ndarray] = []
    tile_res_flow_acc_l: list[np.ndarray] = []
    tile_overlay_persist_l: list[np.ndarray] = []
    tile_overlay_coherence_l: list[np.ndarray] = []
    tile_flow_ratio_l: list[np.ndarray] = []

    zeros_tile = np.zeros((rows, cols), dtype=np.float32)

    # Ring state for lag-1 and lag-2 computations
    prev2: DecodedFrame | None = None
    prev1: DecodedFrame | None = None
    prev2_small: np.ndarray | None = None
    prev1_small: np.ndarray | None = None
    prev1_hist: np.ndarray | None = None
    prev_flow_f: np.ndarray | None = None  # flow(t-2 -> t-1)
    prev_res_flow: np.ndarray | None = None

    # Signed gradient EMA for translucent/opaque stuck overlay detection (FPS-normalized)
    eff_fps = min(meta.native_fps, config.max_fps) if config.max_fps else meta.native_fps
    eff_fps = max(10.0, min(120.0, eff_fps))
    ema_gx = np.zeros((ah, aw), dtype=np.float32)
    ema_gy = np.zeros((ah, aw), dtype=np.float32)
    ema_gmag = np.zeros((ah, aw), dtype=np.float32)
    moving_streak = 0
    overlay_persist_map = np.zeros((ah, aw), dtype=np.float32)
    warmup_frames = max(10, int(round(0.45 * eff_fps)))
    # ~0.40s EMA time constant regardless of 15/24/30/60 FPS
    ema_alpha = float(1.0 - np.exp(-1.0 / max(4.0, 0.40 * eff_fps)))
    prev_aba_active_small: np.ndarray | None = None

    for curr in iter_decoded_frames(
        video_path,
        max_fps=config.max_fps,
        enable_chroma=config.enable_chroma,
    ):
        pts_list.append(curr.pts)
        pts_ms_list.append(curr.pts_ms)

        curr_small = cv2.resize(curr.y, (aw, ah), interpolation=cv2.INTER_AREA)
        curr_hist = _luma_hist(curr_small)

        # Placeholders for current frame (triplet signals for frame t-1 will backfill index -2)
        tile_aba_raw_mean_l.append(zeros_tile)
        tile_aba_raw_max_l.append(zeros_tile)
        tile_aba_mc_mean_l.append(zeros_tile)
        tile_aba_mc_p95_l.append(zeros_tile)
        tile_aba_pixel_overlap_l.append(zeros_tile)
        skip_diff_l.append(0.0)

        if prev1 is None or prev1_small is None or prev1_hist is None:
            frame_diff_l.append(0.0)
            hist_dist_l.append(0.0)
            changed_tile_frac_l.append(0.0)
            mean_flow_l.append(0.0)
            cam_vx_l.append(0.0)
            cam_vy_l.append(0.0)
            cam_speed_l.append(0.0)
            cam_rot_l.append(0.0)
            cam_scale_l.append(1.0)
            cam_inliers_l.append(1.0)
            tile_diff_mean_l.append(zeros_tile)
            tile_diff_max_l.append(zeros_tile)
            tile_cam_comp_err_l.append(zeros_tile)
            tile_cam_comp_max_l.append(zeros_tile)
            tile_res_flow_l.append(zeros_tile)
            tile_res_flow_acc_l.append(zeros_tile)
            tile_overlay_persist_l.append(zeros_tile)
            tile_overlay_coherence_l.append(zeros_tile)
            tile_flow_ratio_l.append(zeros_tile)

            prev1 = curr
            prev1_small = curr_small
            prev1_hist = curr_hist
            continue

        # 1. FULL-RESOLUTION LAG-1 DIFFERENCE (before any downscaling!)
        abs_d1_y = cv2.absdiff(curr.y, prev1.y)
        td_mean, td_max = _pool_tiles(abs_d1_y, rows, cols)

        if config.enable_chroma and curr.u is not None and prev1.u is not None and curr.v is not None and prev1.v is not None:
            du = cv2.absdiff(curr.u, prev1.u)
            dv = cv2.absdiff(curr.v, prev1.v)
            dc = np.maximum(du, dv)
            tc_mean, tc_max = _pool_tiles(dc, rows, cols)
            # Combine luma with scaled chroma so isoluminant color shifts register cleanly
            td_mean = np.maximum(td_mean, 1.5 * tc_mean)
            td_max = np.maximum(td_max, 1.5 * tc_max)

        f_diff = float(td_mean.mean())
        h_dist = float(cv2.compareHist(prev1_hist, curr_hist, cv2.HISTCMP_BHATTACHARYYA))
        changed_frac = float((td_mean >= max(8.0, 0.45 * f_diff + 4.0)).mean())

        frame_diff_l.append(f_diff)
        hist_dist_l.append(h_dist)
        changed_tile_frac_l.append(changed_frac)
        tile_diff_mean_l.append(td_mean)
        tile_diff_max_l.append(td_max)

        # 2. ALWAYS-ON LOW-RES DENSE DIS OPTICAL FLOW + CAMERA EGO-MOTION FIT
        flow_f = dis.calc(prev1_small, curr_small, None)  # prev1 -> curr
        flow_mag = np.hypot(flow_f[..., 0], flow_f[..., 1])
        m_flow = float(flow_mag.mean())

        gx_prev = cv2.Sobel(prev1_small, cv2.CV_32F, 1, 0, ksize=3) * 0.25
        gy_prev = cv2.Sobel(prev1_small, cv2.CV_32F, 0, 1, ksize=3) * 0.25
        gmag_prev = np.hypot(gx_prev, gy_prev)

        M, cvx, cvy, crot, cscale, cinliers, g_flow = _fit_camera_motion(
            flow_f, gmag_prev, grid_x, grid_y, sample_ys, sample_xs
        )
        cspeed = float(np.hypot(cvx, cvy))

        mean_flow_l.append(m_flow)
        cam_vx_l.append(cvx)
        cam_vy_l.append(cvy)
        cam_speed_l.append(cspeed)
        cam_rot_l.append(crot)
        cam_scale_l.append(cscale)
        cam_inliers_l.append(cinliers)

        # 3. CAMERA-COMPENSATED PHOTOMETRIC RESIDUAL & LOCAL RESIDUAL FLOW
        res_flow = flow_f - g_flow
        res_mag = np.hypot(res_flow[..., 0], res_flow[..., 1])
        t_res_mean, _ = _pool_tiles_mean_p95(res_mag, rows, cols)
        tile_res_flow_l.append(t_res_mean)

        if prev_res_flow is not None:
            r_acc = np.hypot(
                res_flow[..., 0] - prev_res_flow[..., 0],
                res_flow[..., 1] - prev_res_flow[..., 1],
            )
            t_racc, _ = _pool_tiles_mean_p95(r_acc, rows, cols)
            tile_res_flow_acc_l.append(t_racc)
        else:
            tile_res_flow_acc_l.append(zeros_tile)

        warped_prev = cv2.warpAffine(
            prev1_small,
            M,
            (aw, ah),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        valid_mask = cv2.warpAffine(
            np.full((ah, aw), 255, dtype=np.uint8),
            M,
            (aw, ah),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        # Erode valid mask slightly so pan-border interpolation seams never fire
        valid_mask = cv2.erode(valid_mask, np.ones((7, 7), dtype=np.uint8))
        cam_err = cv2.absdiff(curr_small, warped_prev).astype(np.float32)
        cam_err[valid_mask == 0] = 0.0
        t_cerr_mean, t_cerr_p95 = _pool_tiles_mean_p95(cam_err, rows, cols)
        tile_cam_comp_err_l.append(t_cerr_mean)
        tile_cam_comp_max_l.append(t_cerr_p95)

        # 4. SCREEN-SPACE SIGNED GRADIENT PERSISTENCE (STUCK STATIC / TRANSLUCENT OVERLAYS)
        likely_cut = (changed_frac >= 0.72 and f_diff >= 22.0 and h_dist >= 0.25)
        if likely_cut:
            ema_gx.fill(0.0)
            ema_gy.fill(0.0)
            ema_gmag.fill(0.0)
            moving_streak = 0
            tile_overlay_persist_l.append(zeros_tile)
            tile_overlay_coherence_l.append(zeros_tile)
            tile_flow_ratio_l.append(np.ones((rows, cols), dtype=np.float32))
        elif cspeed >= 0.75 and cinliers >= 0.40:
            gx_c = cv2.Sobel(curr_small, cv2.CV_32F, 1, 0, ksize=3) * 0.25
            gy_c = cv2.Sobel(curr_small, cv2.CV_32F, 0, 1, ksize=3) * 0.25
            gmag_c = np.hypot(gx_c, gy_c)
            ema_gx = (1.0 - ema_alpha) * ema_gx + ema_alpha * gx_c
            ema_gy = (1.0 - ema_alpha) * ema_gy + ema_alpha * gy_c
            ema_gmag = (1.0 - ema_alpha) * ema_gmag + ema_alpha * gmag_c
            moving_streak += 1

            if moving_streak >= warmup_frames:
                # Bias correction for zero-initialized EMA
                norm = 1.0 - (1.0 - ema_alpha) ** moving_streak
                egx = ema_gx / norm
                egy = ema_gy / norm
                egm = ema_gmag / norm
                p_str = np.hypot(egx, egy)
                p_coh = p_str / (egm + 6.0)
                # Instantaneous gradient agreement with EMA + low local screen-space flow
                # eliminates moving-object wakes and 1D aperture-problem sliding tangents.
                align = (gx_c * egx + gy_c * egy) / (p_str * gmag_c + 1e-3)
                flow_locked = flow_mag < max(0.9, 0.48 * cspeed)
                locked = (p_str >= 4.5) & (p_coh >= 0.58) & (align >= 0.45) & flow_locked
                p_score = np.where(locked, p_str * p_coh * align, 0.0).astype(np.float32)
                # Suppress thin outer 4px frame border
                p_score[:4, :] = 0.0
                p_score[-4:, :] = 0.0
                p_score[:, :4] = 0.0
                p_score[:, -4:] = 0.0
                overlay_persist_map = np.maximum(overlay_persist_map, p_score)
                t_op_mean, t_op_p95 = _pool_tiles_mean_p95(p_score, rows, cols)
                _, t_coh_p95 = _pool_tiles_mean_p95((p_coh * np.clip(align, 0.0, 1.0)).astype(np.float32), rows, cols)
                t_fm_mean, _ = _pool_tiles_mean_p95(flow_mag, rows, cols)
                tile_overlay_persist_l.append(np.maximum(t_op_mean, 0.35 * t_op_p95))
                tile_overlay_coherence_l.append(t_coh_p95)
                tile_flow_ratio_l.append(t_fm_mean / max(cspeed, 0.5))
            else:
                tile_overlay_persist_l.append(zeros_tile)
                tile_overlay_coherence_l.append(zeros_tile)
                tile_flow_ratio_l.append(np.ones((rows, cols), dtype=np.float32))
        else:
            # Pause streak gently when camera is momentarily still
            moving_streak = max(0, moving_streak - 2)
            tile_overlay_persist_l.append(zeros_tile)
            tile_overlay_coherence_l.append(zeros_tile)
            tile_flow_ratio_l.append(np.ones((rows, cols), dtype=np.float32))

        # 5. TRIPLET A-B-A REVERSAL AT MIDDLE FRAME m = t - 1 (FULL-RES + MOTION-COMPENSATED)
        if prev2 is not None and prev2_small is not None and prev_flow_f is not None:
            mid_idx = len(pts_ms_list) - 2

            # Full-res signed diffs around middle frame prev1
            da = prev1.y.astype(np.int16) - prev2.y.astype(np.int16)
            db = curr.y.astype(np.int16) - prev1.y.astype(np.int16)
            dskip = curr.y.astype(np.int16) - prev2.y.astype(np.int16)
            abs_da = np.abs(da)
            abs_db = np.abs(db)
            abs_dskip = np.abs(dskip)
            opp = (da * db) < 0
            aba_full = np.where(opp, np.maximum(0, np.minimum(abs_da, abs_db) - abs_dskip), 0).astype(np.float32)

            aba_raw_mean, aba_raw_max = _pool_tiles(aba_full, rows, cols)
            skip_tile_mean, _ = _pool_tiles(abs_dskip.astype(np.float32), rows, cols)

            # Subsampled chroma A-B-A reversal (catches isoluminant hue flicker / Z-fighting)
            if (
                config.enable_chroma
                and prev2.u is not None
                and prev1.u is not None
                and curr.u is not None
                and prev2.v is not None
                and prev1.v is not None
                and curr.v is not None
            ):
                u_da = prev1.u.astype(np.int16) - prev2.u.astype(np.int16)
                u_db = curr.u.astype(np.int16) - prev1.u.astype(np.int16)
                u_sk = curr.u.astype(np.int16) - prev2.u.astype(np.int16)
                u_aba = np.where((u_da * u_db) < 0, np.maximum(0, np.minimum(np.abs(u_da), np.abs(u_db)) - np.abs(u_sk)), 0).astype(np.float32)

                v_da = prev1.v.astype(np.int16) - prev2.v.astype(np.int16)
                v_db = curr.v.astype(np.int16) - prev1.v.astype(np.int16)
                v_sk = curr.v.astype(np.int16) - prev2.v.astype(np.int16)
                v_aba = np.where((v_da * v_db) < 0, np.maximum(0, np.minimum(np.abs(v_da), np.abs(v_db)) - np.abs(v_sk)), 0).astype(np.float32)

                c_aba = np.maximum(u_aba, v_aba)
                c_mean, c_max = _pool_tiles(c_aba, rows, cols)
                aba_raw_mean = np.maximum(aba_raw_mean, 1.5 * c_mean)
                aba_raw_max = np.maximum(aba_raw_max, 1.5 * c_max)

                c_sk = np.maximum(np.abs(u_sk), np.abs(v_sk)).astype(np.float32)
                c_sk_mean, _ = _pool_tiles(c_sk, rows, cols)
                skip_tile_mean = np.maximum(skip_tile_mean, 1.5 * c_sk_mean)

            skip_diff_l[mid_idx] = float(skip_tile_mean.mean())

            tile_aba_raw_mean_l[mid_idx] = aba_raw_mean
            tile_aba_raw_max_l[mid_idx] = aba_raw_max

            # Motion-compensated A-B-A at analysis resolution (eliminates scrolling-stripe aliasing!)
            # Warp prev2 onto prev1 using -prev_flow_f; warp curr onto prev1 using +flow_f
            map_prev_x = grid_x - prev_flow_f[..., 0]
            map_prev_y = grid_y - prev_flow_f[..., 1]
            map_next_x = grid_x + flow_f[..., 0]
            map_next_y = grid_y + flow_f[..., 1]

            w_prev2 = cv2.remap(prev2_small, map_prev_x, map_prev_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            w_curr = cv2.remap(curr_small, map_next_x, map_next_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

            mc_da = prev1_small.astype(np.float32) - w_prev2.astype(np.float32)
            mc_db = w_curr.astype(np.float32) - prev1_small.astype(np.float32)
            mc_skip = w_curr.astype(np.float32) - w_prev2.astype(np.float32)
            mc_opp = (mc_da * mc_db) < 0
            mc_aba = np.where(
                mc_opp,
                np.maximum(0.0, np.minimum(np.abs(mc_da), np.abs(mc_db)) - np.abs(mc_skip)),
                0.0,
            ).astype(np.float32)
            # Zero out thin border where remap clamped
            mc_aba[:4, :] = 0.0
            mc_aba[-4:, :] = 0.0
            mc_aba[:, :4] = 0.0
            mc_aba[:, -4:] = 0.0

            mc_mean, mc_p95 = _pool_tiles_mean_p95(mc_aba, rows, cols)
            tile_aba_mc_mean_l[mid_idx] = mc_mean
            tile_aba_mc_p95_l[mid_idx] = mc_p95

            # Consecutive-frame pixel-level A-B-A mask overlap:
            # Real Z-fighting / flicker reverses the SAME pixels across consecutive frames,
            # whereas sliding crisp text / moving sheen shifts its reversal mask every frame.
            aba_small_raw = cv2.resize(aba_full, (aw, ah), interpolation=cv2.INTER_AREA)
            curr_aba_active = ((mc_aba >= 10.0) | (aba_small_raw >= 12.0)).astype(np.float32)
            if prev_aba_active_small is not None:
                # Warp previous reversal mask forward by prev_flow_f so flicker on moving surfaces still overlaps!
                w_prev_aba = cv2.remap(
                    prev_aba_active_small,
                    map_prev_x,
                    map_prev_y,
                    cv2.INTER_NEAREST,
                    borderMode=cv2.BORDER_CONSTANT,
                    borderValue=0,
                )
                same_px = np.maximum(curr_aba_active * prev_aba_active_small, curr_aba_active * w_prev_aba)
                ov_num, _ = _pool_tiles_mean_p95(same_px, rows, cols)
                ov_den, _ = _pool_tiles_mean_p95(curr_aba_active, rows, cols)
                tile_aba_pixel_overlap_l[mid_idx] = (ov_num / np.maximum(ov_den, 1e-4)).astype(np.float32)
            prev_aba_active_small = curr_aba_active

        # Advance ring buffer
        prev2 = prev1
        prev2_small = prev1_small
        prev1 = curr
        prev1_small = curr_small
        prev1_hist = curr_hist
        prev_flow_f = flow_f
        prev_res_flow = res_flow

    n = len(pts_ms_list)
    pts_ms = np.array(pts_ms_list, dtype=np.float64)
    dt_ms = np.zeros(n, dtype=np.float64)
    if n > 1:
        dt_ms[1:] = np.diff(pts_ms)
        pos_dts = dt_ms[1:][dt_ms[1:] > 0.1]
        median_dt = float(np.median(pos_dts)) if pos_dts.size else (1000.0 / max(1.0, meta.native_fps))
    else:
        median_dt = 1000.0 / max(1.0, meta.native_fps)

    # Normalize camera velocity by actual frame time interval so VFR gaps don't mimic jitter
    cam_vx = np.array(cam_vx_l, dtype=np.float32)
    cam_vy = np.array(cam_vy_l, dtype=np.float32)
    if n > 1 and median_dt > 0.1:
        dt_scale = np.clip(dt_ms / median_dt, 0.25, 10.0).astype(np.float32)
        dt_scale[0] = 1.0
        cam_vx_norm = cam_vx / dt_scale
        cam_vy_norm = cam_vy / dt_scale
    else:
        cam_vx_norm = cam_vx
        cam_vy_norm = cam_vy

    # Update VideoMeta with exact decoded counts and VFR stats
    meta.frame_count = n
    if n > 1:
        meta.duration_ms = float(pts_ms[-1] - pts_ms[0]) + median_dt
        meta.analyzed_fps = 1000.0 / median_dt if median_dt > 0 else meta.native_fps
        gap_mask = (dt_ms[1:] > max(median_dt * 1.75, median_dt + 15.0))
        meta.pts_gap_count = int(gap_mask.sum())
        dt_iqr = float(np.percentile(dt_ms[1:], 95) - np.percentile(dt_ms[1:], 5))
        meta.is_vfr = (dt_iqr > 0.25 * median_dt) or (meta.pts_gap_count > 0)

    return SignalSeries(
        meta=meta,
        tile_rows=rows,
        tile_cols=cols,
        analysis_width=aw,
        analysis_height=ah,
        pts=pts_list,
        pts_ms=pts_ms,
        dt_ms=dt_ms,
        median_dt_ms=median_dt,
        frame_diff=np.array(frame_diff_l, dtype=np.float32),
        skip_diff=np.array(skip_diff_l, dtype=np.float32),
        hist_dist=np.array(hist_dist_l, dtype=np.float32),
        changed_tile_frac=np.array(changed_tile_frac_l, dtype=np.float32),
        mean_flow=np.array(mean_flow_l, dtype=np.float32),
        cam_vx=cam_vx_norm,
        cam_vy=cam_vy_norm,
        cam_speed=np.array(cam_speed_l, dtype=np.float32),
        cam_rot_deg=np.array(cam_rot_l, dtype=np.float32),
        cam_scale=np.array(cam_scale_l, dtype=np.float32),
        cam_inliers=np.array(cam_inliers_l, dtype=np.float32),
        tile_diff_mean=np.stack(tile_diff_mean_l, axis=0) if n else np.zeros((0, rows, cols), dtype=np.float32),
        tile_diff_max=np.stack(tile_diff_max_l, axis=0) if n else np.zeros((0, rows, cols), dtype=np.float32),
        tile_aba_raw_mean=np.stack(tile_aba_raw_mean_l, axis=0) if n else np.zeros((0, rows, cols), dtype=np.float32),
        tile_aba_raw_max=np.stack(tile_aba_raw_max_l, axis=0) if n else np.zeros((0, rows, cols), dtype=np.float32),
        tile_aba_mc_mean=np.stack(tile_aba_mc_mean_l, axis=0) if n else np.zeros((0, rows, cols), dtype=np.float32),
        tile_aba_mc_p95=np.stack(tile_aba_mc_p95_l, axis=0) if n else np.zeros((0, rows, cols), dtype=np.float32),
        tile_aba_pixel_overlap=np.stack(tile_aba_pixel_overlap_l, axis=0) if n else np.zeros((0, rows, cols), dtype=np.float32),
        tile_cam_comp_err=np.stack(tile_cam_comp_err_l, axis=0) if n else np.zeros((0, rows, cols), dtype=np.float32),
        tile_cam_comp_max=np.stack(tile_cam_comp_max_l, axis=0) if n else np.zeros((0, rows, cols), dtype=np.float32),
        tile_res_flow=np.stack(tile_res_flow_l, axis=0) if n else np.zeros((0, rows, cols), dtype=np.float32),
        tile_res_flow_acc=np.stack(tile_res_flow_acc_l, axis=0) if n else np.zeros((0, rows, cols), dtype=np.float32),
        tile_overlay_persist=np.stack(tile_overlay_persist_l, axis=0) if n else np.zeros((0, rows, cols), dtype=np.float32),
        tile_overlay_coherence=np.stack(tile_overlay_coherence_l, axis=0) if n else np.zeros((0, rows, cols), dtype=np.float32),
        tile_flow_ratio=np.stack(tile_flow_ratio_l, axis=0) if n else np.zeros((0, rows, cols), dtype=np.float32),
        overlay_persist_map=overlay_persist_map,
    )
