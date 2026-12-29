"""Programmatic 30/60 FPS synthetic video generator with calibrated planted faults."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import av
import cv2
import numpy as np

from motion_audit.models import DefectClass, NormalizedBBox


@dataclass(slots=True)
class PlantedFault:
    case_name: str
    video_path: Path
    expected_class: DefectClass | None  # None for clean control
    expected_frame: int | None
    expected_roi: NormalizedBBox | None
    fps: int
    frame_count: int


def _make_textured_world(world_w: int, world_h: int, seed: int = 7) -> np.ndarray:
    """Create a rich, smooth multi-frequency textured background with crisp landmarks (RGB uint8)."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:world_h, 0:world_w].astype(np.float32)

    # Smooth multi-frequency terrain waves (natural low/mid frequencies, no harsh Nyquist aliasing)
    base_r = 72 + 28 * np.sin(xx * 0.017) * np.cos(yy * 0.013) + 16 * np.sin((xx + yy) * 0.031)
    base_g = 96 + 30 * np.cos(xx * 0.013 + 0.7) * np.sin(yy * 0.019) + 14 * np.cos((xx - yy) * 0.025)
    base_b = 112 + 26 * np.sin(xx * 0.011 + 1.4) + 18 * np.cos(yy * 0.023)

    # Gentle blurred noise for micro-texture that tracks well in optical flow
    noise = rng.normal(0.0, 14.0, size=(world_h // 4, world_w // 4, 3)).astype(np.float32)
    noise = cv2.resize(noise, (world_w, world_h), interpolation=cv2.INTER_CUBIC)

    img = np.stack([base_r, base_g, base_b], axis=-1) + noise
    img = np.clip(img, 18, 238).astype(np.uint8)

    # Softly anti-aliased architectural/landscape blocks & markers across the world
    for i in range(42):
        cx = int(rng.integers(40, world_w - 40))
        cy = int(rng.integers(40, world_h - 40))
        rad = int(rng.integers(14, 36))
        col = tuple(int(c) for c in rng.integers(45, 215, size=3))
        if i % 2 == 0:
            cv2.circle(img, (cx, cy), rad, col, -1, lineType=cv2.LINE_AA)
            cv2.circle(img, (cx, cy), max(4, rad // 2), (225, 225, 230), 2, lineType=cv2.LINE_AA)
        else:
            cv2.rectangle(img, (cx - rad, cy - rad // 2), (cx + rad, cy + rad // 2), col, -1, lineType=cv2.LINE_AA)
            cv2.rectangle(img, (cx - rad, cy - rad // 2), (cx + rad, cy + rad // 2), (40, 46, 56), 2, lineType=cv2.LINE_AA)

    return img


def _draw_moving_actor(frame: np.ndarray, cx: float, cy: float, radius: int = 26) -> None:
    """Draw a smooth anti-aliased foreground actor with internal pattern."""
    ix, iy = int(round(cx)), int(round(cy))
    cv2.circle(frame, (ix, iy), radius, (230, 128, 48), -1, lineType=cv2.LINE_AA)
    cv2.circle(frame, (ix, iy), radius, (35, 28, 24), 2, lineType=cv2.LINE_AA)
    cv2.circle(frame, (ix - radius // 3, iy - radius // 4), max(4, radius // 4), (248, 236, 200), -1, lineType=cv2.LINE_AA)
    cv2.ellipse(frame, (ix, iy + radius // 4), (radius // 2, max(4, radius // 5)), 0, 0, 180, (42, 34, 30), 2, lineType=cv2.LINE_AA)


def _write_h264_mp4(frames_rgb: list[np.ndarray], out_path: Path, fps: int = 30, crf: int = 18) -> None:
    h, w = frames_rgb[0].shape[:2]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(out_path), mode="w") as container:
        stream = container.add_stream("libx264", rate=fps)
        stream.codec_context.width = w
        stream.codec_context.height = h
        stream.codec_context.pix_fmt = "yuv420p"
        stream.codec_context.options = {"crf": str(crf), "preset": "ultrafast"}
        for idx, arr in enumerate(frames_rgb):
            frame = av.VideoFrame.from_ndarray(arr, format="rgb24")
            frame.pts = idx
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


def _render_base_frame(
    world: np.ndarray,
    w: int,
    h: int,
    cam_x: float,
    cam_y: float,
    actor_x: float,
    actor_y: float,
) -> np.ndarray:
    # Subpixel camera viewport extraction via warpAffine so pan motion is butter-smooth (zero rounding jitter!)
    M = np.array([[1.0, 0.0, -cam_x], [0.0, 1.0, -cam_y]], dtype=np.float32)
    crop = cv2.warpAffine(world, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    _draw_moving_actor(crop, actor_x, actor_y, radius=26)
    return crop


def generate_synthetic_suite(out_dir: Path, fps: int = 30) -> dict[str, PlantedFault]:
    """Generate all 7 mandatory benchmark cases (6 planted defects + 1 clean control)."""
    w, h = 640, 360
    n_frames = 96
    world = _make_textured_world(1280, 720, seed=11)

    def base_cam(t: int) -> tuple[float, float]:
        return 60.0 + 3.6 * t, 90.0 + 1.1 * t

    def base_actor(t: int) -> tuple[float, float]:
        return 140.0 + 2.8 * t, 210.0 + 24.0 * float(np.sin(t * 0.08))

    suite: dict[str, PlantedFault] = {}

    # Case 7: Clean smooth control (0 false positives expected!)
    clean_frames = [
        _render_base_frame(world, w, h, *base_cam(t), *base_actor(t))
        for t in range(n_frames)
    ]
    p_clean = out_dir / "case7_clean_control.mp4"
    _write_h264_mp4(clean_frames, p_clean, fps=fps)
    suite["clean_control"] = PlantedFault(
        case_name="clean_control",
        video_path=p_clean,
        expected_class=None,
        expected_frame=None,
        expected_roi=None,
        fps=fps,
        frame_count=n_frames,
    )

    # Case 1: 2-frame freeze / duplicate drop at frames 45-46
    f_freeze = [f.copy() for f in clean_frames]
    f_freeze[45] = f_freeze[44].copy()
    f_freeze[46] = f_freeze[44].copy()
    p_freeze = out_dir / "case1_freeze_drop.mp4"
    _write_h264_mp4(f_freeze, p_freeze, fps=fps)
    suite["freeze_drop"] = PlantedFault(
        case_name="freeze_drop",
        video_path=p_freeze,
        expected_class=DefectClass.FREEZE_DROP,
        expected_frame=45,
        expected_roi=NormalizedBBox(0.0, 0.0, 1.0, 1.0),
        fps=fps,
        frame_count=n_frames,
    )

    # Case 2: Localized 3-frame Z-fighting / A-B-A flicker patch at frames 45, 46, 47
    # Patch anchored in screen-region [260:340, 130:194] alternating two conflicting coplanar surfaces
    f_zfight = [f.copy() for f in clean_frames]
    zx1, zy1, zx2, zy2 = 260, 130, 344, 194
    surf_a = np.full((zy2 - zy1, zx2 - zx1, 3), (235, 60, 50), dtype=np.uint8)
    surf_b = np.full((zy2 - zy1, zx2 - zx1, 3), (40, 225, 235), dtype=np.uint8)
    # Add diagonal coplanar Z-fighting stripes on alternating frames
    yy, xx = np.mgrid[0 : zy2 - zy1, 0 : zx2 - zx1]
    stripes = ((xx + yy) // 4) % 2 == 0
    patch_1 = np.where(stripes[..., None], surf_a, surf_b)
    patch_2 = np.where(stripes[..., None], surf_b, surf_a)
    f_zfight[44][zy1:zy2, zx1:zx2] = patch_1
    f_zfight[45][zy1:zy2, zx1:zx2] = patch_2
    f_zfight[46][zy1:zy2, zx1:zx2] = patch_1
    f_zfight[47][zy1:zy2, zx1:zx2] = patch_2
    f_zfight[48][zy1:zy2, zx1:zx2] = patch_1
    p_zfight = out_dir / "case2_flicker_zfight.mp4"
    _write_h264_mp4(f_zfight, p_zfight, fps=fps)
    suite["flicker_zfight"] = PlantedFault(
        case_name="flicker_zfight",
        video_path=p_zfight,
        expected_class=DefectClass.FLICKER_ZFIGHT,
        expected_frame=46,
        expected_roi=NormalizedBBox(zx1 / w, zy1 / h, zx2 / w, zy2 / h),
        fps=fps,
        frame_count=n_frames,
    )

    # Case 3: Mid-motion object teleport / animation snap at frame 45
    f_snap: list[np.ndarray] = []
    for t in range(n_frames):
        cx, cy = base_cam(t)
        ax, ay = base_actor(t)
        if t >= 45:
            ax += 155.0
            ay -= 75.0
        f_snap.append(_render_base_frame(world, w, h, cx, cy, ax, ay))
    old_ax, old_ay = base_actor(44)
    new_ax, new_ay = base_actor(45)
    new_ax += 155.0
    new_ay -= 75.0
    snap_roi = NormalizedBBox(
        min(old_ax, new_ax - 30) / w,
        min(old_ay, new_ay - 30) / h,
        max(old_ax + 30, new_ax + 30) / w,
        max(old_ay + 30, new_ay + 30) / h,
    ).clamp()
    p_snap = out_dir / "case3_motion_snap.mp4"
    _write_h264_mp4(f_snap, p_snap, fps=fps)
    suite["motion_snap"] = PlantedFault(
        case_name="motion_snap",
        video_path=p_snap,
        expected_class=DefectClass.MOTION_SNAP,
        expected_frame=45,
        expected_roi=snap_roi,
        fps=fps,
        frame_count=n_frames,
    )

    # Case 4: Camera jitter / stutter burst at frames 44..49
    jitter_offsets = {
        44: (14.0, -9.0),
        45: (-15.0, 10.0),
        46: (13.0, -8.0),
        47: (-14.0, 9.0),
        48: (11.0, -7.0),
        49: (-9.0, 6.0),
    }
    f_jitter: list[np.ndarray] = []
    for t in range(n_frames):
        cx, cy = base_cam(t)
        dx, dy = jitter_offsets.get(t, (0.0, 0.0))
        ax, ay = base_actor(t)
        f_jitter.append(_render_base_frame(world, w, h, cx + dx, cy + dy, ax - dx, ay - dy))
    p_jitter = out_dir / "case4_camera_jitter.mp4"
    _write_h264_mp4(f_jitter, p_jitter, fps=fps)
    suite["camera_jitter"] = PlantedFault(
        case_name="camera_jitter",
        video_path=p_jitter,
        expected_class=DefectClass.CAMERA_JITTER,
        expected_frame=46,
        expected_roi=NormalizedBBox(0.0, 0.0, 1.0, 1.0),
        fps=fps,
        frame_count=n_frames,
    )

    # Case 5: 1-frame UI pop-in / layout jump at frame 45
    f_uipop = [f.copy() for f in clean_frames]
    ux1, uy1, ux2, uy2 = 430, 36, 596, 124
    cv2.rectangle(f_uipop[45], (ux1, uy1), (ux2, uy2), (242, 244, 248), -1)
    cv2.rectangle(f_uipop[45], (ux1, uy1), (ux2, uy2), (24, 30, 42), 3)
    cv2.rectangle(f_uipop[45], (ux1 + 14, uy1 + 16), (ux2 - 14, uy1 + 38), (38, 120, 220), -1)
    cv2.rectangle(f_uipop[45], (ux1 + 14, uy1 + 50), (ux2 - 42, uy1 + 68), (55, 62, 74), -1)
    p_uipop = out_dir / "case5_ui_pop.mp4"
    _write_h264_mp4(f_uipop, p_uipop, fps=fps)
    suite["ui_pop"] = PlantedFault(
        case_name="ui_pop",
        video_path=p_uipop,
        expected_class=DefectClass.UI_POP,
        expected_frame=45,
        expected_roi=NormalizedBBox(ux1 / w, uy1 / h, ux2 / w, uy2 / h),
        fps=fps,
        frame_count=n_frames,
    )

    # Case 6: Stuck static translucent overlay over panning scene (frames 22..76)
    f_overlay = [f.copy() for f in clean_frames]
    ox1, oy1, ox2, oy2 = 220, 110, 420, 250
    ov_graphic = np.zeros((oy2 - oy1, ox2 - ox1, 3), dtype=np.uint8)
    ov_graphic[:] = (248, 220, 64)
    cv2.rectangle(ov_graphic, (0, 0), (ox2 - ox1 - 1, oy2 - oy1 - 1), (20, 24, 32), 4)
    cv2.rectangle(ov_graphic, (20, 22), (ox2 - ox1 - 20, 56), (220, 56, 48), -1)
    cv2.line(ov_graphic, (20, 80), (ox2 - ox1 - 20, 80), (20, 24, 32), 4)
    cv2.line(ov_graphic, (20, 108), (ox2 - ox1 - 60, 108), (20, 24, 32), 4)
    alpha = 0.45  # Translucent! Background still moves visibly underneath
    for t in range(22, 77):
        roi_slice = f_overlay[t][oy1:oy2, ox1:ox2].astype(np.float32)
        blended = (1.0 - alpha) * roi_slice + alpha * ov_graphic.astype(np.float32)
        f_overlay[t][oy1:oy2, ox1:ox2] = np.clip(blended, 0, 255).astype(np.uint8)
    p_overlay = out_dir / "case6_stuck_overlay.mp4"
    _write_h264_mp4(f_overlay, p_overlay, fps=fps)
    suite["stuck_overlay"] = PlantedFault(
        case_name="stuck_overlay",
        video_path=p_overlay,
        expected_class=DefectClass.STUCK_OVERLAY,
        expected_frame=48,
        expected_roi=NormalizedBBox(ox1 / w, oy1 / h, ox2 / w, oy2 / h),
        fps=fps,
        frame_count=n_frames,
    )

    return suite


def generate_hard_cut_control(out_path: Path, fps: int = 30) -> Path:
    """Generate two distinct smooth panning shots joined by an intentional hard cut at frame 45."""
    w, h = 640, 360
    world_a = _make_textured_world(1280, 720, seed=3)
    world_b = _make_textured_world(1280, 720, seed=99)
    # Tint world B distinctly so it's a clean shot change
    world_b = np.clip(world_b.astype(np.int16) * np.array([[[0.7, 0.9, 1.35]]]) + np.array([[[25, 10, 30]]]), 0, 255).astype(np.uint8)
    frames: list[np.ndarray] = []
    for t in range(90):
        if t < 45:
            frames.append(_render_base_frame(world_a, w, h, 40.0 + 3.2 * t, 80.0 + 0.9 * t, 150.0 + 2.5 * t, 200.0))
        else:
            u = t - 45
            frames.append(_render_base_frame(world_b, w, h, 90.0 + 2.8 * u, 140.0 - 0.8 * u, 420.0 - 2.2 * u, 160.0))
    _write_h264_mp4(frames, out_path, fps=fps)
    return out_path


def generate_1px_zfight_clip(out_path: Path, fps: int = 60) -> tuple[Path, NormalizedBBox]:
    """Generate a 60 FPS clip with a subtle 1 px alternating-phase stripe Z-fighting patch."""
    w, h = 640, 360
    world = _make_textured_world(1280, 720, seed=21)
    zx1, zy1, zx2, zy2 = 280, 140, 344, 196
    yy, xx = np.mgrid[0 : zy2 - zy1, 0 : zx2 - zx1]
    stripe_a = np.where(((xx % 2) == 0)[..., None], 220, 40).astype(np.uint8)
    stripe_b = np.where(((xx % 2) == 1)[..., None], 220, 40).astype(np.uint8)
    stripe_a = np.repeat(stripe_a, 3, axis=2)
    stripe_b = np.repeat(stripe_b, 3, axis=2)

    frames: list[np.ndarray] = []
    for t in range(90):
        fr = _render_base_frame(world, w, h, 60.0 + 2.4 * t, 90.0, 120.0 + 2.0 * t, 240.0)
        if 42 <= t <= 46:
            fr[zy1:zy2, zx1:zx2] = stripe_a if (t % 2 == 0) else stripe_b
        frames.append(fr)
    _write_h264_mp4(frames, out_path, fps=fps)
    return out_path, NormalizedBBox(zx1 / w, zy1 / h, zx2 / w, zy2 / h)


def generate_0_255_zfight_clip(out_path: Path, fps: int = 30) -> tuple[Path, NormalizedBBox]:
    """Generate a clip with max-contrast 0/255 alternating Z-fighting (exposes int16 overflow)."""
    w, h = 640, 360
    world = _make_textured_world(1280, 720, seed=61)
    zx1, zy1, zx2, zy2 = 250, 125, 350, 215
    white = np.full((zy2 - zy1, zx2 - zx1, 3), 255, dtype=np.uint8)
    black = np.zeros((zy2 - zy1, zx2 - zx1, 3), dtype=np.uint8)
    frames: list[np.ndarray] = []
    for t in range(90):
        fr = _render_base_frame(world, w, h, 40.0 + 2.4 * t, 70.0 + 0.5 * t, 100.0 + 1.8 * t, 260.0)
        if 42 <= t <= 47:
            fr[zy1:zy2, zx1:zx2] = white if (t % 2 == 0) else black
        frames.append(fr)
    _write_h264_mp4(frames, out_path, fps=fps, crf=12)
    return out_path, NormalizedBBox(zx1 / w, zy1 / h, zx2 / w, zy2 / h)


def generate_isoluminant_chroma_zfight_clip(out_path: Path, fps: int = 30) -> tuple[Path, NormalizedBBox]:
    """Generate a clip with constant-luma (~128) alternating red/cyan chroma flicker."""
    w, h = 640, 360
    world = _make_textured_world(1280, 720, seed=67)
    zx1, zy1, zx2, zy2 = 240, 120, 360, 220
    # Matched BT.601 luma (~128): R=(255, 74, 74) -> Y~128; Cyan=(0, 182, 182) -> Y~128
    col_a = np.full((zy2 - zy1, zx2 - zx1, 3), (250, 76, 76), dtype=np.uint8)
    col_b = np.full((zy2 - zy1, zx2 - zx1, 3), (6, 180, 180), dtype=np.uint8)
    frames: list[np.ndarray] = []
    for t in range(90):
        fr = _render_base_frame(world, w, h, 40.0 + 2.4 * t, 70.0 + 0.5 * t, 100.0 + 1.8 * t, 260.0)
        if 42 <= t <= 47:
            fr[zy1:zy2, zx1:zx2] = col_a if (t % 2 == 0) else col_b
        frames.append(fr)
    _write_h264_mp4(frames, out_path, fps=fps, crf=12)
    return out_path, NormalizedBBox(zx1 / w, zy1 / h, zx2 / w, zy2 / h)


def generate_global_flash_clip(out_path: Path, fps: int = 30) -> Path:
    """Generate a smooth panning clip with a single-frame global white flash at frame 45 (NOT a cut)."""
    w, h = 640, 360
    world = _make_textured_world(1280, 720, seed=73)
    frames = [
        _render_base_frame(world, w, h, 40.0 + 2.8 * t, 80.0 + 0.7 * t, 140.0 + 2.2 * t, 200.0)
        for t in range(90)
    ]
    frames[45] = np.clip(frames[45].astype(np.int16) + 145, 0, 255).astype(np.uint8)
    _write_h264_mp4(frames, out_path, fps=fps, crf=14)
    return out_path


def generate_15_in_30_with_teleport(out_path: Path) -> tuple[Path, int]:
    """Generate a 15-in-30 cadence clip (every frame duplicated) WITH a mid-motion object teleport."""
    w, h = 640, 360
    world = _make_textured_world(1280, 720, seed=79)
    frames: list[np.ndarray] = []
    teleport_src_step = 22  # unique frame 22 -> output frame 44
    for u in range(48):
        cx, cy = 40.0 + 5.0 * u, 80.0 + 1.2 * u
        ax, ay = 110.0 + 4.5 * u, 215.0
        if u >= teleport_src_step:
            ax += 155.0
            ay -= 75.0
        fr = _render_base_frame(world, w, h, cx, cy, ax, ay)
        frames.append(fr)
        frames.append(fr.copy())  # 15 FPS content in 30 FPS container
    _write_h264_mp4(frames, out_path, fps=30, crf=10)
    return out_path, teleport_src_step * 2


def generate_hold2_flicker_clip(out_path: Path, fps: int = 30) -> tuple[Path, NormalizedBBox]:
    """Generate a hold-2 (AABB) flicker patch (documents #2 multi-timescale R&D target)."""
    w, h = 640, 360
    world = _make_textured_world(1280, 720, seed=83)
    zx1, zy1, zx2, zy2 = 250, 125, 350, 215
    pa = np.full((zy2 - zy1, zx2 - zx1, 3), (235, 55, 45), dtype=np.uint8)
    pb = np.full((zy2 - zy1, zx2 - zx1, 3), (45, 220, 235), dtype=np.uint8)
    frames: list[np.ndarray] = []
    for t in range(96):
        fr = _render_base_frame(world, w, h, 40.0 + 2.4 * t, 70.0 + 0.5 * t, 100.0 + 1.8 * t, 260.0)
        if 40 <= t <= 55:
            fr[zy1:zy2, zx1:zx2] = pa if (((t - 40) // 2) % 2 == 0) else pb
        frames.append(fr)
    _write_h264_mp4(frames, out_path, fps=fps, crf=12)
    return out_path, NormalizedBBox(zx1 / w, zy1 / h, zx2 / w, zy2 / h)


def generate_24_in_30_telecine_clip(out_path: Path) -> Path:
    """Generate a smooth 24 FPS panning clip transcoded with 24-in-30 pulldown (1 dup every 5 frames)."""
    w, h = 640, 360
    world = _make_textured_world(1280, 720, seed=41)
    src_frames = [
        _render_base_frame(world, w, h, 40.0 + 3.5 * t, 80.0 + 0.8 * t, 140.0 + 2.5 * t, 200.0)
        for t in range(72)
    ]
    pulldown: list[np.ndarray] = []
    for i, fr in enumerate(src_frames):
        pulldown.append(fr)
        if (i + 1) % 4 == 0:
            pulldown.append(fr.copy())  # 4 unique + 1 dup = 5 frames (24 -> 30 FPS)
    _write_h264_mp4(pulldown, out_path, fps=30, crf=10)
    return out_path


def generate_solid_backdrop_turntable(out_path: Path, fps: int = 24) -> Path:
    """Generate a clean textured object oscillating/orbiting on a flat solid studio background."""
    w, h = 640, 360
    frames: list[np.ndarray] = []
    for t in range(96):
        bg = np.full((h, w, 3), (128, 178, 224), dtype=np.uint8)
        cx = w // 2
        cy = h // 2
        # Simulate smooth 3D turntable perspective shift of textured box center
        shift = int(round(18.0 * np.sin(t * 0.10)))
        cv2.rectangle(bg, (cx - 65, cy - 95), (cx + 65, cy + 95), (218, 194, 152), -1)
        cv2.rectangle(bg, (cx - 65, cy - 95), (cx + 65, cy + 95), (60, 72, 95), 3)
        cv2.circle(bg, (cx + shift, cy - 30), 28, (242, 236, 190), -1, lineType=cv2.LINE_AA)
        cv2.circle(bg, (cx + shift, cy - 30), 28, (48, 56, 78), 2, lineType=cv2.LINE_AA)
        cv2.rectangle(bg, (cx - 18 + shift, cy + 25), (cx + 18 + shift, cy + 80), (62, 108, 196), -1)
        frames.append(bg)
    _write_h264_mp4(frames, out_path, fps=fps)
    return out_path


def generate_prolonged_zfighting_clip(out_path: Path, fps: int = 30) -> tuple[Path, NormalizedBBox]:
    """Generate a clip where localized Z-fighting runs across 45% of all frames (anti-self-masking test)."""
    w, h = 640, 360
    world = _make_textured_world(1280, 720, seed=55)
    zx1, zy1, zx2, zy2 = 240, 120, 360, 220
    yy, xx = np.mgrid[0 : zy2 - zy1, 0 : zx2 - zx1]
    stripes = ((xx + yy) // 4) % 2 == 0
    pa = np.where(stripes[..., None], np.array([235, 55, 45], dtype=np.uint8), np.array([45, 220, 235], dtype=np.uint8))
    pb = np.where(stripes[..., None], np.array([45, 220, 235], dtype=np.uint8), np.array([235, 55, 45], dtype=np.uint8))
    frames: list[np.ndarray] = []
    for t in range(100):
        fr = _render_base_frame(world, w, h, 40.0 + 2.6 * t, 70.0 + 0.6 * t, 100.0 + 1.8 * t, 260.0)
        if 30 <= t <= 74:
            fr[zy1:zy2, zx1:zx2] = pa if (t % 2 == 0) else pb
        frames.append(fr)
    _write_h264_mp4(frames, out_path, fps=fps)
    return out_path, NormalizedBBox(zx1 / w, zy1 / h, zx2 / w, zy2 / h)


def generate_0_255_zfight_clip(out_path: Path, fps: int = 30) -> tuple[Path, NormalizedBBox]:
    """Generate a clip with max-contrast 0/255 alternating Z-fighting (exposes int16 overflow)."""
    w, h = 640, 360
    world = _make_textured_world(1280, 720, seed=61)
    zx1, zy1, zx2, zy2 = 250, 125, 350, 215
    white = np.full((zy2 - zy1, zx2 - zx1, 3), 255, dtype=np.uint8)
    black = np.zeros((zy2 - zy1, zx2 - zx1, 3), dtype=np.uint8)
    frames: list[np.ndarray] = []
    for t in range(90):
        fr = _render_base_frame(world, w, h, 40.0 + 2.4 * t, 70.0 + 0.5 * t, 100.0 + 1.8 * t, 260.0)
        if 42 <= t <= 47:
            fr[zy1:zy2, zx1:zx2] = white if (t % 2 == 0) else black
        frames.append(fr)
    _write_h264_mp4(frames, out_path, fps=fps, crf=12)
    return out_path, NormalizedBBox(zx1 / w, zy1 / h, zx2 / w, zy2 / h)


def generate_isoluminant_chroma_zfight_clip(out_path: Path, fps: int = 30) -> tuple[Path, NormalizedBBox]:
    """Generate a clip with constant-luma (~128) alternating red/cyan chroma flicker."""
    w, h = 640, 360
    world = _make_textured_world(1280, 720, seed=67)
    zx1, zy1, zx2, zy2 = 240, 120, 360, 220
    # Matched BT.601 luma (~128): R=(255, 74, 74) -> Y~128; Cyan=(0, 182, 182) -> Y~128
    col_a = np.full((zy2 - zy1, zx2 - zx1, 3), (250, 76, 76), dtype=np.uint8)
    col_b = np.full((zy2 - zy1, zx2 - zx1, 3), (6, 180, 180), dtype=np.uint8)
    frames: list[np.ndarray] = []
    for t in range(90):
        fr = _render_base_frame(world, w, h, 40.0 + 2.4 * t, 70.0 + 0.5 * t, 100.0 + 1.8 * t, 260.0)
        if 42 <= t <= 47:
            fr[zy1:zy2, zx1:zx2] = col_a if (t % 2 == 0) else col_b
        frames.append(fr)
    _write_h264_mp4(frames, out_path, fps=fps, crf=12)
    return out_path, NormalizedBBox(zx1 / w, zy1 / h, zx2 / w, zy2 / h)


def generate_global_flash_clip(out_path: Path, fps: int = 30) -> Path:
    """Generate a smooth panning clip with a single-frame global white flash at frame 45 (NOT a cut)."""
    w, h = 640, 360
    world = _make_textured_world(1280, 720, seed=73)
    frames = [
        _render_base_frame(world, w, h, 40.0 + 2.8 * t, 80.0 + 0.7 * t, 140.0 + 2.2 * t, 200.0)
        for t in range(90)
    ]
    frames[45] = np.clip(frames[45].astype(np.int16) + 145, 0, 255).astype(np.uint8)
    _write_h264_mp4(frames, out_path, fps=fps, crf=14)
    return out_path


def generate_15_in_30_with_teleport(out_path: Path) -> tuple[Path, int]:
    """Generate a 15-in-30 cadence clip (every frame duplicated) WITH a mid-motion object teleport."""
    w, h = 640, 360
    world = _make_textured_world(1280, 720, seed=79)
    frames: list[np.ndarray] = []
    teleport_src_step = 22  # unique frame 22 -> output frame 44
    for u in range(48):
        cx, cy = 40.0 + 5.0 * u, 80.0 + 1.2 * u
        ax, ay = 110.0 + 4.5 * u, 215.0
        if u >= teleport_src_step:
            ax += 155.0
            ay -= 75.0
        fr = _render_base_frame(world, w, h, cx, cy, ax, ay)
        frames.append(fr)
        frames.append(fr.copy())  # 15 FPS content in 30 FPS container
    _write_h264_mp4(frames, out_path, fps=30, crf=10)
    return out_path, teleport_src_step * 2


def generate_hold2_flicker_clip(out_path: Path, fps: int = 30) -> tuple[Path, NormalizedBBox]:
    """Generate a hold-2 (AABB) flicker patch (documents #2 multi-timescale R&D target)."""
    w, h = 640, 360
    world = _make_textured_world(1280, 720, seed=83)
    zx1, zy1, zx2, zy2 = 250, 125, 350, 215
    pa = np.full((zy2 - zy1, zx2 - zx1, 3), (235, 55, 45), dtype=np.uint8)
    pb = np.full((zy2 - zy1, zx2 - zx1, 3), (45, 220, 235), dtype=np.uint8)
    frames: list[np.ndarray] = []
    for t in range(96):
        fr = _render_base_frame(world, w, h, 40.0 + 2.4 * t, 70.0 + 0.5 * t, 100.0 + 1.8 * t, 260.0)
        if 40 <= t <= 55:
            fr[zy1:zy2, zx1:zx2] = pa if (((t - 40) // 2) % 2 == 0) else pb
        frames.append(fr)
    _write_h264_mp4(frames, out_path, fps=fps, crf=12)
    return out_path, NormalizedBBox(zx1 / w, zy1 / h, zx2 / w, zy2 / h)
