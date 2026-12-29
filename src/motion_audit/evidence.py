"""Stage 2: Motion-annotated visual evidence generator (2x3 grids, context frames, heatmaps, 0.25x slow-mo MP4)."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from motion_audit.models import (
    AnomalyWindow,
    AuditConfig,
    DefectClass,
    EvidenceArtifacts,
    NormalizedBBox,
)
from motion_audit.signals import SignalSeries
from motion_audit.video import extract_rgb_frames

# Palette aligned with calm recessed dark surfaces and crisp tabular readouts
BG_CANVAS = (15, 17, 21)
BG_PANEL = (22, 25, 32)
BORDER_HAIRLINE = (42, 48, 60)
TEXT_PRIMARY = (232, 236, 244)
TEXT_MUTED = (154, 164, 178)
ACCENT_AMBER = (245, 158, 11)
ACCENT_CYAN = (56, 189, 248)
ACCENT_DARK_TEXT = (15, 17, 21)


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        [
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        ]
        if bold
        else [
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ]
    )
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size)
            except OSError:
                continue
    return ImageFont.load_default()


def select_evidence_frames(window: AnomalyWindow, total_frames: int, count: int = 6) -> list[int]:
    """Choose 6 chronological frames tailored to the defect class."""
    if total_frames <= 0:
        return []
    last = total_frames - 1

    if window.defect_class == DefectClass.STUCK_OVERLAY:
        # Spread across the overlay duration so background motion is unmistakable
        lo = max(0, window.start_frame)
        hi = min(last, max(window.end_frame, lo + count - 1))
        pts = np.linspace(lo, hi, count)
        return [int(round(v)) for v in pts]

    # Consecutive frames straddling the peak (or window start for multi-frame runs)
    span = window.end_frame - window.start_frame + 1
    if span >= count:
        center = window.peak_frame
        start = max(0, min(last - count + 1, center - count // 2))
    else:
        # Center the anomaly with 2 leading context frames when possible
        start = max(0, min(last - count + 1, window.start_frame - 2))
    return [min(last, start + i) for i in range(count)]


def _compute_crop_rect(
    roi: NormalizedBBox,
    width: int,
    height: int,
    is_full_frame: bool,
) -> tuple[int, int, int, int]:
    """Compute a consistent context crop around ROI (or full frame for global defects)."""
    if is_full_frame or roi.area >= 0.45:
        return 0, 0, width, height

    rx1, ry1, rx2, ry2 = roi.to_pixels(width, height)
    rw = max(1, rx2 - rx1)
    rh = max(1, ry2 - ry1)
    cx = 0.5 * (rx1 + rx2)
    cy = 0.5 * (ry1 + ry2)

    # Expand context (~2.6x ROI, minimum 360x220 or full frame, matching source aspect loosely)
    target_w = min(width, max(int(round(rw * 2.6)), min(width, 384)))
    target_h = min(height, max(int(round(rh * 2.6)), min(height, 240)))

    # Keep crop aspect ratio bounded between 1:1 and 2:1 so 2x3 grid cells stay clean
    aspect = target_w / max(1, target_h)
    if aspect < 1.1:
        target_w = min(width, int(round(target_h * 1.35)))
    elif aspect > 2.0:
        target_h = min(height, int(round(target_w / 1.75)))

    # Ensure even dimensions for video encoding
    target_w = max(64, target_w - (target_w % 2))
    target_h = max(64, target_h - (target_h % 2))

    x1 = int(round(cx - target_w / 2.0))
    y1 = int(round(cy - target_h / 2.0))
    x1 = max(0, min(width - target_w, x1))
    y1 = max(0, min(height - target_h, y1))
    x2 = x1 + target_w
    y2 = y1 + target_h
    return x1, y1, x2, y2


def _apply_spotlight_and_roi(
    crop_rgb: np.ndarray,
    crop_rect: tuple[int, int, int, int],
    roi: NormalizedBBox,
    full_w: int,
    full_h: int,
    draw_box: bool,
    spotlight: bool,
    is_peak: bool,
) -> np.ndarray:
    """Apply optional mild MotionSight-style dimming outside ROI + crisp corner-accent ROI box."""
    out = crop_rgb.copy()
    if not draw_box:
        return out

    cx1, cy1, cx2, cy2 = crop_rect
    rx1, ry1, rx2, ry2 = roi.to_pixels(full_w, full_h)
    # Map ROI into crop pixel coordinates (scaled to current crop_rgb size)
    ch, cw = out.shape[:2]
    sx = cw / max(1, cx2 - cx1)
    sy = ch / max(1, cy2 - cy1)
    bx1 = max(0, min(cw - 1, int(round((rx1 - cx1) * sx))))
    by1 = max(0, min(ch - 1, int(round((ry1 - cy1) * sy))))
    bx2 = max(bx1 + 1, min(cw, int(round((rx2 - cx1) * sx))))
    by2 = max(by1 + 1, min(ch, int(round((ry2 - cy1) * sy))))

    if spotlight and roi.area < 0.70:
        dimmed = (out.astype(np.float32) * 0.58).astype(np.uint8)
        # Keep a tiny 4px halo around the ROI bright so boundary edges remain 100% legible
        px1 = max(0, bx1 - 4)
        py1 = max(0, by1 - 4)
        px2 = min(cw, bx2 + 4)
        py2 = min(ch, by2 + 4)
        dimmed[py1:py2, px1:px2] = out[py1:py2, px1:px2]
        out = dimmed

    color = ACCENT_AMBER if is_peak else ACCENT_CYAN
    # Thin outer hairline box (1px) + crisp corner brackets (never occluding interior)
    cv2.rectangle(out, (bx1, by1), (bx2 - 1, by2 - 1), color, 1, lineType=cv2.LINE_AA)
    tick = max(6, min(16, (bx2 - bx1) // 4, (by2 - by1) // 4))
    t = 2
    # Top-left
    cv2.line(out, (bx1, by1), (bx1 + tick, by1), color, t)
    cv2.line(out, (bx1, by1), (bx1, by1 + tick), color, t)
    # Top-right
    cv2.line(out, (bx2 - 1, by1), (bx2 - 1 - tick, by1), color, t)
    cv2.line(out, (bx2 - 1, by1), (bx2 - 1, by1 + tick), color, t)
    # Bottom-left
    cv2.line(out, (bx1, by2 - 1), (bx1 + tick, by2 - 1), color, t)
    cv2.line(out, (bx1, by2 - 1), (bx1, by2 - 1 - tick), color, t)
    # Bottom-right
    cv2.line(out, (bx2 - 1, by2 - 1), (bx2 - 1 - tick, by2 - 1), color, t)
    cv2.line(out, (bx2 - 1, by2 - 1), (bx2 - 1, by2 - 1 - tick), color, t)
    return out


def _render_contact_grid(
    window: AnomalyWindow,
    sampled_frames: list[int],
    rgb_map: dict[int, np.ndarray],
    pts_ms: np.ndarray,
    crop_rect: tuple[int, int, int, int],
    full_w: int,
    full_h: int,
    spotlight: bool,
    out_path: Path,
) -> None:
    """Render a chronological 2x3 contact grid with gutter frame numbers and timestamps."""
    cx1, cy1, cx2, cy2 = crop_rect
    crop_w = cx2 - cx1
    crop_h = cy2 - cy1

    tile_w = 460
    tile_h = max(180, int(round(tile_w * (crop_h / max(1, crop_w)))))
    gutter_h = 28
    pad = 12
    header_h = 54
    cols, rows = 3, 2

    canvas_w = pad + cols * (tile_w + pad)
    canvas_h = header_h + pad + rows * (tile_h + gutter_h + pad)
    canvas = Image.new("RGB", (canvas_w, canvas_h), BG_CANVAS)
    draw = ImageDraw.Draw(canvas)

    font_title = _load_font(16, bold=True)
    font_sub = _load_font(12, bold=False)
    font_gutter = _load_font(12, bold=True)
    font_badge = _load_font(11, bold=True)

    # Top header banner
    draw.rectangle([0, 0, canvas_w, header_h], fill=BG_PANEL)
    draw.line([(0, header_h - 1), (canvas_w, header_h - 1)], fill=BORDER_HAIRLINE, width=1)
    title = (
        f"{window.window_id}  |  {str(window.defect_class).upper()}  |  "
        f"SEVERITY {window.severity:.1f}/10  |  F{window.start_frame:04d}-F{window.end_frame:04d} "
        f"({window.start_ms:.0f}-{window.end_ms:.0f} ms)"
    )
    draw.text((pad, 10), title, fill=TEXT_PRIMARY, font=font_title)
    draw.text((pad, 32), window.summary[:125], fill=TEXT_MUTED, font=font_sub)

    is_global = window.defect_class in (DefectClass.FREEZE_DROP, DefectClass.CAMERA_JITTER)

    for idx, fnum in enumerate(sampled_frames[:6]):
        r = idx // cols
        c = idx % cols
        tx = pad + c * (tile_w + pad)
        ty = header_h + pad + r * (tile_h + gutter_h + pad)

        is_peak = fnum == window.peak_frame
        in_win = window.start_frame <= fnum <= window.end_frame

        # Gutter bar above tile (keeps all frame numbers/timestamps off the image pixels)
        g_bg = (34, 30, 20) if is_peak else BG_PANEL
        border_col = ACCENT_AMBER if is_peak else (ACCENT_CYAN if in_win else BORDER_HAIRLINE)
        draw.rectangle([tx, ty, tx + tile_w, ty + gutter_h + tile_h], fill=g_bg, outline=border_col, width=1)

        ts_val = float(pts_ms[fnum]) if 0 <= fnum < len(pts_ms) else 0.0
        label = f"#{idx + 1}  F{fnum:04d}  |  {ts_val:.0f} ms"
        draw.text((tx + 8, ty + 6), label, fill=TEXT_PRIMARY, font=font_gutter)

        if is_peak:
            badge_w = 48
            draw.rectangle([tx + tile_w - badge_w - 6, ty + 5, tx + tile_w - 6, ty + gutter_h - 5], fill=ACCENT_AMBER)
            draw.text((tx + tile_w - badge_w + 2, ty + 7), "PEAK", fill=ACCENT_DARK_TEXT, font=font_badge)
        elif in_win:
            badge_w = 56
            draw.rectangle([tx + tile_w - badge_w - 6, ty + 5, tx + tile_w - 6, ty + gutter_h - 5], fill=(32, 62, 82))
            draw.text((tx + tile_w - badge_w + 1, ty + 7), "EVENT", fill=TEXT_PRIMARY, font=font_badge)

        frame_rgb = rgb_map.get(fnum)
        if frame_rgb is None:
            continue
        crop = frame_rgb[cy1:cy2, cx1:cx2]
        resized = cv2.resize(crop, (tile_w, tile_h), interpolation=cv2.INTER_AREA if crop_w > tile_w else cv2.INTER_LINEAR)
        annotated = _apply_spotlight_and_roi(
            resized,
            crop_rect,
            window.roi,
            full_w,
            full_h,
            draw_box=(not is_global and (in_win or window.defect_class == DefectClass.STUCK_OVERLAY)),
            spotlight=(spotlight and not is_global),
            is_peak=is_peak,
        )
        canvas.paste(Image.fromarray(annotated), (tx, ty + gutter_h))

    canvas.save(out_path, format="PNG", optimize=True)


def _render_context_frame(
    window: AnomalyWindow,
    rgb_map: dict[int, np.ndarray],
    full_w: int,
    full_h: int,
    out_path: Path,
) -> None:
    """Render a compact full-frame context image at the peak frame with crisp ROI outline."""
    frame_rgb = rgb_map.get(window.peak_frame)
    if frame_rgb is None:
        return

    target_w = min(760, full_w)
    target_h = max(120, int(round(target_w * (full_h / max(1, full_w)))))
    resized = cv2.resize(frame_rgb, (target_w, target_h), interpolation=cv2.INTER_AREA)

    is_global = window.defect_class in (DefectClass.FREEZE_DROP, DefectClass.CAMERA_JITTER)
    annotated = _apply_spotlight_and_roi(
        resized,
        (0, 0, full_w, full_h),
        window.roi,
        full_w,
        full_h,
        draw_box=(not is_global),
        spotlight=False,
        is_peak=True,
    )

    header_h = 30
    canvas = Image.new("RGB", (target_w, target_h + header_h), BG_PANEL)
    draw = ImageDraw.Draw(canvas)
    font = _load_font(12, bold=True)
    roi_str = ", ".join(f"{v:.2f}" for v in window.roi.to_list())
    draw.text(
        (10, 8),
        f"{window.window_id} CONTEXT  |  PEAK F{window.peak_frame:04d} ({window.peak_ms:.0f} ms)  |  ROI [{roi_str}]",
        fill=TEXT_PRIMARY,
        font=font,
    )
    draw.line([(0, header_h - 1), (target_w, header_h - 1)], fill=BORDER_HAIRLINE, width=1)
    canvas.paste(Image.fromarray(annotated), (0, header_h))
    canvas.save(out_path, format="PNG", optimize=True)


def _draw_flow_arrows(img_rgb: np.ndarray, flow: np.ndarray, step: int = 24) -> np.ndarray:
    """Overlay crisp sparse optical-flow arrows onto a heatmap tile."""
    out = img_rgb.copy()
    h, w = flow.shape[:2]
    for y in range(step // 2, h, step):
        for x in range(step // 2, w, step):
            fx, fy = float(flow[y, x, 0]), float(flow[y, x, 1])
            mag = float(np.hypot(fx, fy))
            if mag < 0.7:
                continue
            scale = min(3.0, max(1.2, 12.0 / max(mag, 1.0)))
            ex = int(round(x + fx * scale))
            ey = int(round(y + fy * scale))
            cv2.arrowedLine(
                out,
                (x, y),
                (ex, ey),
                (238, 244, 255),
                1,
                tipLength=0.35,
                line_type=cv2.LINE_AA,
            )
    return out


def _render_heatmap_strip(
    window: AnomalyWindow,
    sampled_frames: list[int],
    rgb_map: dict[int, np.ndarray],
    pts_ms: np.ndarray,
    crop_rect: tuple[int, int, int, int],
    full_w: int,
    full_h: int,
    out_path: Path,
    config_flow_viz: str = "magnitude",
) -> None:
    """Render an aligned 2-row diagnostic strip: Row 1 = Amplified Diff (5x gain), Row 2 = DIS Optical Flow."""
    cx1, cy1, cx2, cy2 = crop_rect
    crop_w = cx2 - cx1
    crop_h = cy2 - cy1

    n_tiles = len(sampled_frames)
    tile_w = 290
    tile_h = max(130, int(round(tile_w * (crop_h / max(1, crop_w)))))
    gutter_h = 24
    row_label_h = 24
    header_h = 46
    pad = 8

    canvas_w = pad + n_tiles * (tile_w + pad)
    canvas_h = header_h + 2 * (row_label_h + gutter_h + tile_h + pad) + pad
    canvas = Image.new("RGB", (canvas_w, canvas_h), BG_CANVAS)
    draw = ImageDraw.Draw(canvas)

    font_title = _load_font(14, bold=True)
    font_row = _load_font(12, bold=True)
    font_gutter = _load_font(11, bold=False)

    draw.rectangle([0, 0, canvas_w, header_h], fill=BG_PANEL)
    draw.line([(0, header_h - 1), (canvas_w, header_h - 1)], fill=BORDER_HAIRLINE, width=1)
    draw.text(
        (pad, 8),
        f"{window.window_id} DIAGNOSTIC HEATMAPS  |  {str(window.defect_class).upper()}  |  PEAK F{window.peak_frame:04d}",
        fill=TEXT_PRIMARY,
        font=font_title,
    )
    flow_subtitle = (
        "Row 2: Dense DIS optical flow direction (HSV hue=angle, value=speed)"
        if config_flow_viz == "hsv"
        else "Row 2: Dense DIS optical flow magnitude + vectors"
    )
    draw.text(
        (pad, 26),
        f"Row 1: Amplified temporal diff (5x fixed gain, turbo colormap)   |   {flow_subtitle}",
        fill=TEXT_MUTED,
        font=font_gutter,
    )

    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    dis.setUseSpatialPropagation(True)
    is_global = window.defect_class in (DefectClass.FREEZE_DROP, DefectClass.CAMERA_JITTER)
    flow_viz = config_flow_viz if config_flow_viz in ("magnitude", "hsv") else "magnitude"

    # Pre-crop and resize the sampled frames (plus preceding frame for tile #1 diff/flow)
    crops_rgb: list[np.ndarray | None] = []
    crops_gray: list[np.ndarray | None] = []
    for fnum in sampled_frames:
        fr = rgb_map.get(fnum)
        if fr is None:
            crops_rgb.append(None)
            crops_gray.append(None)
            continue
        cr = fr[cy1:cy2, cx1:cx2]
        rs = cv2.resize(cr, (tile_w, tile_h), interpolation=cv2.INTER_AREA if crop_w > tile_w else cv2.INTER_LINEAR)
        crops_rgb.append(rs)
        crops_gray.append(cv2.cvtColor(rs, cv2.COLOR_RGB2GRAY))

    prev0_num = max(0, sampled_frames[0] - 1) if sampled_frames else 0
    prev0_fr = rgb_map.get(prev0_num) if sampled_frames and sampled_frames[0] > 0 else None
    prev0_rgb: np.ndarray | None = None
    prev0_gray: np.ndarray | None = None
    if prev0_fr is not None:
        cr0 = prev0_fr[cy1:cy2, cx1:cx2]
        prev0_rgb = cv2.resize(cr0, (tile_w, tile_h), interpolation=cv2.INTER_AREA if crop_w > tile_w else cv2.INTER_LINEAR)
        prev0_gray = cv2.cvtColor(prev0_rgb, cv2.COLOR_RGB2GRAY)

    # Row headers
    r1_top = header_h + pad
    r2_top = r1_top + row_label_h + gutter_h + tile_h + pad
    draw.text((pad, r1_top + 4), "ROW 1 - AMPLIFIED FRAME DIFF (5X GAIN)", fill=ACCENT_AMBER, font=font_row)
    r2_label = (
        "ROW 2 - OPTICAL FLOW DIRECTION (HSV HUE=ANGLE, VALUE=SPEED)"
        if flow_viz == "hsv"
        else "ROW 2 - OPTICAL FLOW MAGNITUDE & VECTORS"
    )
    draw.text((pad, r2_top + 4), r2_label, fill=ACCENT_CYAN, font=font_row)

    for i, fnum in enumerate(sampled_frames):
        tx = pad + i * (tile_w + pad)
        is_peak = fnum == window.peak_frame
        in_win = window.start_frame <= fnum <= window.end_frame
        ts_val = float(pts_ms[fnum]) if 0 <= fnum < len(pts_ms) else 0.0
        border_col = ACCENT_AMBER if is_peak else (ACCENT_CYAN if in_win else BORDER_HAIRLINE)

        g_curr = crops_gray[i]
        rgb_curr = crops_rgb[i]
        if g_curr is None or rgb_curr is None:
            continue

        # Distinct transition for every tile (tile #1 uses f0-1 -> f0 when available)
        if i == 0 and prev0_rgb is not None and prev0_gray is not None:
            rgb_ref = prev0_rgb
            g_ref = prev0_gray
            tag1 = f"F{prev0_num:04d}->F{fnum:04d}"
            raw_diff = cv2.absdiff(rgb_curr, rgb_ref).max(axis=2)
            flow = dis.calc(g_ref, g_curr, None)
        elif i == 0 and len(sampled_frames) > 1 and crops_rgb[1] is not None and crops_gray[1] is not None:
            tag1 = f"F{fnum:04d}->F{sampled_frames[1]:04d}"
            raw_diff = cv2.absdiff(crops_rgb[1], rgb_curr).max(axis=2)
            flow = dis.calc(g_curr, crops_gray[1], None)
        else:
            ref_idx = max(0, i - 1)
            rgb_ref = crops_rgb[ref_idx] if crops_rgb[ref_idx] is not None else rgb_curr
            g_ref = crops_gray[ref_idx] if crops_gray[ref_idx] is not None else g_curr
            tag1 = f"F{sampled_frames[ref_idx]:04d}->F{fnum:04d}"
            raw_diff = cv2.absdiff(rgb_curr, rgb_ref).max(axis=2)
            flow = dis.calc(g_ref, g_curr, None)

        amp = np.clip(raw_diff.astype(np.float32) * 5.0, 0.0, 255.0).astype(np.uint8)
        heat_bgr = cv2.applyColorMap(amp, cv2.COLORMAP_TURBO)
        heat_rgb = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB)
        base_gray = cv2.cvtColor((g_curr.astype(np.float32) * 0.45).astype(np.uint8), cv2.COLOR_GRAY2RGB)
        alpha = np.clip(amp.astype(np.float32) / 255.0, 0.0, 1.0)[..., None] * 0.85
        blend_diff = (base_gray * (1.0 - alpha) + heat_rgb * alpha).astype(np.uint8)
        blend_diff = _apply_spotlight_and_roi(
            blend_diff, crop_rect, window.roi, full_w, full_h, draw_box=(not is_global), spotlight=False, is_peak=is_peak
        )

        y_diff = r1_top + row_label_h
        draw.rectangle([tx, y_diff, tx + tile_w, y_diff + gutter_h + tile_h], fill=BG_PANEL, outline=border_col, width=1)
        draw.text((tx + 6, y_diff + 5), f"#{i + 1} {tag1} ({ts_val:.0f} ms)", fill=TEXT_PRIMARY, font=font_gutter)
        canvas.paste(Image.fromarray(blend_diff), (tx, y_diff + gutter_h))

        # Row 2: Dense DIS Optical Flow (magnitude+arrows or HSV direction wheel)
        mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1], angleInDegrees=True)
        if flow_viz == "hsv":
            hsv = np.zeros((tile_h, tile_w, 3), dtype=np.uint8)
            hsv[..., 0] = (ang / 2.0).astype(np.uint8)
            hsv[..., 1] = 255
            scale_ref = max(float(np.percentile(mag, 98)), 2.0)
            hsv[..., 2] = np.clip((mag / scale_ref) * 255.0, 0.0, 255.0).astype(np.uint8)
            flow_vis = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
        else:
            # Fixed 12 px/frame full-scale for consistent visual comparison across tiles
            mag_u8 = np.clip((mag / 12.0) * 255.0, 0.0, 255.0).astype(np.uint8)
            fheat_bgr = cv2.applyColorMap(mag_u8, cv2.COLORMAP_INFERNO)
            fheat_rgb = cv2.cvtColor(fheat_bgr, cv2.COLOR_BGR2RGB)
            flow_vis = (base_gray * 0.35 + fheat_rgb * 0.65).astype(np.uint8)
            flow_vis = _draw_flow_arrows(flow_vis, flow, step=26)
        flow_vis = _apply_spotlight_and_roi(
            flow_vis, crop_rect, window.roi, full_w, full_h, draw_box=(not is_global), spotlight=False, is_peak=is_peak
        )

        y_flow = r2_top + row_label_h
        draw.rectangle([tx, y_flow, tx + tile_w, y_flow + gutter_h + tile_h], fill=BG_PANEL, outline=border_col, width=1)
        draw.text((tx + 6, y_flow + 5), f"mean {float(mag.mean()):.1f} px | max {float(mag.max()):.1f} px", fill=TEXT_PRIMARY, font=font_gutter)
        canvas.paste(Image.fromarray(flow_vis), (tx, y_flow + gutter_h))

    canvas.save(out_path, format="PNG", optimize=True)


def _render_slowmo_clip(
    window: AnomalyWindow,
    clip_frames: list[int],
    rgb_map: dict[int, np.ndarray],
    pts_ms: np.ndarray,
    crop_rect: tuple[int, int, int, int],
    full_w: int,
    full_h: int,
    native_fps: float,
    out_path: Path,
) -> bool:
    """Pipe annotated 0.25x slow-motion cropped RGB frames to ffmpeg (zero frame interpolation)."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin or not clip_frames:
        return False

    cx1, cy1, cx2, cy2 = crop_rect
    crop_w = cx2 - cx1
    crop_h = cy2 - cy1

    # Scale cleanly so output is readable and capped at 720px wide (even dimensions)
    out_w = min(720, max(320, crop_w))
    out_w = out_w - (out_w % 2)
    out_h = max(180, int(round(out_w * (crop_h / max(1, crop_w)))))
    out_h = out_h - (out_h % 2)
    hud_h = 28
    total_h = out_h + hud_h

    slow_fps = max(2.0, round(native_fps * 0.25, 3))
    cmd = [
        ffmpeg_bin,
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{out_w}x{total_h}",
        "-r",
        f"{slow_fps}",
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "21",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(out_path),
    ]

    is_global = window.defect_class in (DefectClass.FREEZE_DROP, DefectClass.CAMERA_JITTER)
    font = _load_font(12, bold=True)

    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        for fnum in clip_frames:
            fr = rgb_map.get(fnum)
            if fr is None:
                continue
            cr = fr[cy1:cy2, cx1:cx2]
            rs = cv2.resize(cr, (out_w, out_h), interpolation=cv2.INTER_AREA if crop_w > out_w else cv2.INTER_LINEAR)
            is_peak = fnum == window.peak_frame
            in_win = window.start_frame <= fnum <= window.end_frame
            ann = _apply_spotlight_and_roi(
                rs,
                crop_rect,
                window.roi,
                full_w,
                full_h,
                draw_box=(not is_global and (in_win or window.defect_class == DefectClass.STUCK_OVERLAY)),
                spotlight=False,
                is_peak=is_peak,
            )

            # Compose bottom HUD strip via PIL
            hud = Image.new("RGB", (out_w, hud_h), (34, 30, 20) if is_peak else BG_PANEL)
            d = ImageDraw.Draw(hud)
            ts_val = float(pts_ms[fnum]) if 0 <= fnum < len(pts_ms) else 0.0
            status = "PEAK" if is_peak else ("EVENT" if in_win else "CONTEXT")
            d.text(
                (8, 6),
                f"{window.window_id}  F{fnum:04d}  |  {ts_val:.0f} ms  |  0.25x  |  {status}",
                fill=ACCENT_AMBER if is_peak else TEXT_PRIMARY,
                font=font,
            )
            combined = np.vstack([ann, np.asarray(hud, dtype=np.uint8)])
            proc.stdin.write(combined.tobytes())
        proc.stdin.close()
        ret = proc.wait(timeout=30)
        return ret == 0 and out_path.exists()
    except Exception:
        proc.kill()
        proc.wait()
        return False


def generate_evidence(
    video_path: str | Path,
    signals: SignalSeries,
    windows: list[AnomalyWindow],
    out_dir: Path,
    config: AuditConfig,
) -> None:
    """Decode required RGB frames once and render all Stage 2 visual evidence artifacts."""
    if not windows:
        return

    ev_dir = out_dir / "evidence"
    ev_dir.mkdir(parents=True, exist_ok=True)
    n = signals.meta.frame_count
    full_w = signals.meta.width
    full_h = signals.meta.height

    # Gather ONLY the small set of frames needed for PNG strips/context/heatmaps (~7 per window)
    # so 4K videos do not retain hundreds of slow-mo RGB frames in RAM simultaneously.
    sampled_by_win: dict[str, list[int]] = {}
    slowmo_by_win: dict[str, list[int]] = {}
    png_needed: set[int] = set()

    for w in windows:
        s_frames = select_evidence_frames(w, n, count=6)
        sampled_by_win[w.window_id] = s_frames
        png_needed.update(s_frames)
        if s_frames and s_frames[0] > 0:
            png_needed.add(s_frames[0] - 1)
        png_needed.add(w.peak_frame)

        if config.render_slowmo:
            pad = 8
            lo = max(0, w.start_frame - pad)
            hi = min(n - 1, w.end_frame + pad)
            if (hi - lo + 1) > 48:
                center = w.peak_frame
                lo = max(0, center - 24)
                hi = min(n - 1, lo + 47)
            slowmo_by_win[w.window_id] = list(range(lo, hi + 1))

    rgb_map = extract_rgb_frames(
        video_path,
        png_needed,
        max_fps=config.max_fps,
        pts_by_index=signals.pts,
    )

    for w in windows:
        s_frames = sampled_by_win[w.window_id]
        is_global = w.defect_class in (DefectClass.FREEZE_DROP, DefectClass.CAMERA_JITTER)
        crop_rect = _compute_crop_rect(w.roi, full_w, full_h, is_full_frame=is_global)

        strip_name = f"evidence/{w.window_id.lower()}_strip.png"
        ctx_name = f"evidence/{w.window_id.lower()}_context.png"
        heat_name = f"evidence/{w.window_id.lower()}_heatmap.png"
        slow_name = f"evidence/{w.window_id.lower()}_slowmo.mp4"

        _render_contact_grid(
            w,
            s_frames,
            rgb_map,
            signals.pts_ms,
            crop_rect,
            full_w,
            full_h,
            spotlight=config.spotlight,
            out_path=out_dir / strip_name,
        )
        _render_context_frame(
            w,
            rgb_map,
            full_w,
            full_h,
            out_path=out_dir / ctx_name,
        )
        _render_heatmap_strip(
            w,
            s_frames,
            rgb_map,
            signals.pts_ms,
            crop_rect,
            full_w,
            full_h,
            out_path=out_dir / heat_name,
            config_flow_viz=config.flow_viz,
        )

        slow_ok = False
        if config.render_slowmo:
            c_frames = slowmo_by_win.get(w.window_id, [])
            # Stream-decode only this window's slow-mo frames and release immediately
            slow_rgb = extract_rgb_frames(
                video_path,
                c_frames,
                max_fps=config.max_fps,
                pts_by_index=signals.pts,
            )
            slow_ok = _render_slowmo_clip(
                w,
                c_frames,
                slow_rgb,
                signals.pts_ms,
                crop_rect,
                full_w,
                full_h,
                native_fps=signals.meta.analyzed_fps,
                out_path=out_dir / slow_name,
            )
            slow_rgb.clear()

        w.artifacts = EvidenceArtifacts(
            strip_png=strip_name,
            context_png=ctx_name,
            heatmap_png=heat_name,
            slowmo_mp4=slow_name if slow_ok else None,
            sampled_frames=s_frames,
        )


def render_flow_summary_sheet(
    video_path: str | Path,
    out_dir: Path,
    samples: int = 12,
    cols: int = 6,
    analysis_width: int = 480,
    dis_preset: str = "medium",
) -> dict[str, object]:
    """Render a paired Raw + HSV optical-flow contact sheet across the full video timeline.

    Surfaces smooth kinetic-motion layers and hidden motion-defined shapes/text that single
    RGB frames and anomaly-only detectors do not expose.
    """
    from motion_audit.video import probe_video

    out_dir.mkdir(parents=True, exist_ok=True)
    meta = probe_video(video_path)
    total = meta.frame_count
    if total <= 0:
        # Count frames quickly if container header omitted nb_frames
        import av

        with av.open(str(video_path)) as c:
            total = sum(1 for _ in c.decode(c.streams.video[0]))
    if total < 2:
        raise ValueError(f"Video has fewer than 2 frames: {video_path}")

    n_samples = max(2, min(samples, total - 1))
    # Avoid exact frame 0 and final frame; sample evenly across [2% .. 98%] of clip
    lo = min(total - 2, max(0, int(round(total * 0.02))))
    hi = max(lo + 1, min(total - 2, int(round(total * 0.98))))
    starts = sorted({int(round(v)) for v in np.linspace(lo, hi, n_samples)})
    needed = sorted({f for s in starts for f in (s, min(total - 1, s + 1))})

    rgb_map = extract_rgb_frames(video_path, needed)
    preset_map = {
        "ultrafast": cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST,
        "fast": cv2.DISOPTICAL_FLOW_PRESET_FAST,
        "medium": cv2.DISOPTICAL_FLOW_PRESET_MEDIUM,
    }
    dis = cv2.DISOpticalFlow_create(preset_map.get(dis_preset.lower(), cv2.DISOPTICAL_FLOW_PRESET_MEDIUM))
    dis.setUseSpatialPropagation(True)

    full_w, full_h = meta.width, meta.height
    fw = min(full_w, max(200, analysis_width))
    fw = fw - (fw % 2)
    fh = max(120, int(round(full_h * (fw / max(1, full_w)))))
    fh = fh - (fh % 2)

    cols = max(2, min(cols, len(starts)))
    tile_w = 280
    tile_h = max(140, int(round(tile_w * (full_h / max(1, full_w)))))
    tile_h = min(tile_h, 460)
    gutter_h = 24
    header_h = 52
    pad = 8

    # Each grid row consists of a paired (Raw RGB row + HSV Flow row) for instant top/bottom comparison
    pair_rows = (len(starts) + cols - 1) // cols
    pair_block_h = 2 * (gutter_h + tile_h) + pad
    canvas_w = pad + cols * (tile_w + pad)
    canvas_h = header_h + pad + pair_rows * (pair_block_h + pad)
    canvas = Image.new("RGB", (canvas_w, canvas_h), BG_CANVAS)
    draw = ImageDraw.Draw(canvas)

    font_title = _load_font(15, bold=True)
    font_sub = _load_font(12, bold=False)
    font_gutter = _load_font(11, bold=True)

    draw.rectangle([0, 0, canvas_w, header_h], fill=BG_PANEL)
    draw.line([(0, header_h - 1), (canvas_w, header_h - 1)], fill=BORDER_HAIRLINE, width=1)
    draw.text(
        (pad, 8),
        f"FLOW SUMMARY  |  {Path(video_path).name}  |  {full_w}x{full_h} @ {meta.native_fps:.2f} FPS ({total} frames)",
        fill=TEXT_PRIMARY,
        font=font_title,
    )
    draw.text(
        (pad, 30),
        "Top of each pair: Raw RGB frame   |   Bottom: Dense DIS optical flow (HSV hue=direction, brightness=speed)",
        fill=TEXT_MUTED,
        font=font_sub,
    )

    sample_stats: list[dict[str, object]] = []
    for idx, f0 in enumerate(starts):
        f1 = min(total - 1, f0 + 1)
        im0 = rgb_map.get(f0)
        im1 = rgb_map.get(f1)
        if im0 is None or im1 is None:
            continue

        s0 = cv2.resize(im0, (fw, fh), interpolation=cv2.INTER_AREA)
        s1 = cv2.resize(im1, (fw, fh), interpolation=cv2.INTER_AREA)
        g0 = cv2.cvtColor(s0, cv2.COLOR_RGB2GRAY)
        g1 = cv2.cvtColor(s1, cv2.COLOR_RGB2GRAY)
        flow = dis.calc(g0, g1, None)
        mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1], angleInDegrees=True)

        # HSV direction wheel visualization
        hsv = np.zeros((fh, fw, 3), dtype=np.uint8)
        hsv[..., 0] = (ang / 2.0).astype(np.uint8)
        hsv[..., 1] = 255
        scale_ref = max(float(np.percentile(mag, 98)), 1.5)
        hsv[..., 2] = np.clip((mag / scale_ref) * 255.0, 0.0, 255.0).astype(np.uint8)
        flow_rgb = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)

        # Direction entropy across moving pixels (high entropy indicates multi-layer kinetic motion)
        moving = mag >= max(0.5, 0.25 * float(np.median(mag)))
        if int(moving.sum()) >= 32:
            hist, _ = np.histogram(ang[moving], bins=12, range=(0.0, 360.0))
            p = hist.astype(np.float64) / max(1.0, float(hist.sum()))
            p_nz = p[p > 0]
            dir_entropy = float(-(p_nz * np.log2(p_nz)).sum() / np.log2(12.0))
        else:
            dir_entropy = 0.0

        ts_sec = f0 / max(1.0, meta.native_fps)
        sample_stats.append(
            {
                "slot": idx + 1,
                "frame_start": f0,
                "frame_end": f1,
                "time_sec": round(ts_sec, 2),
                "mean_flow_px": round(float(mag.mean()), 2),
                "p98_flow_px": round(float(np.percentile(mag, 98)), 2),
                "direction_entropy": round(dir_entropy, 3),
            }
        )

        pr = idx // cols
        pc = idx % cols
        tx = pad + pc * (tile_w + pad)
        ty_raw = header_h + pad + pr * (pair_block_h + pad)
        ty_flow = ty_raw + gutter_h + tile_h + 4

        raw_tile = cv2.resize(im0, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
        flow_tile = cv2.resize(flow_rgb, (tile_w, tile_h), interpolation=cv2.INTER_AREA)

        draw.rectangle([tx, ty_raw, tx + tile_w, ty_raw + gutter_h + tile_h], fill=BG_PANEL, outline=BORDER_HAIRLINE, width=1)
        draw.text((tx + 6, ty_raw + 5), f"#{idx + 1} RAW F{f0:04d} ({ts_sec:.1f}s)", fill=ACCENT_AMBER, font=font_gutter)
        canvas.paste(Image.fromarray(raw_tile), (tx, ty_raw + gutter_h))

        draw.rectangle([tx, ty_flow, tx + tile_w, ty_flow + gutter_h + tile_h], fill=BG_PANEL, outline=BORDER_HAIRLINE, width=1)
        draw.text(
            (tx + 6, ty_flow + 5),
            f"FLOW F{f0}->{f1} | {float(mag.mean()):.1f}px H={dir_entropy:.2f}",
            fill=ACCENT_CYAN,
            font=font_gutter,
        )
        canvas.paste(Image.fromarray(flow_tile), (tx, ty_flow + gutter_h))

    sheet_path = out_dir / "flow_summary.png"
    canvas.save(sheet_path, format="PNG", optimize=True)
    return {
        "video": str(Path(video_path).resolve()),
        "width": full_w,
        "height": full_h,
        "native_fps": round(meta.native_fps, 3),
        "frame_count": total,
        "sheet_png": str(sheet_path),
        "samples": sample_stats,
    }
