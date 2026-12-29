"""PyAV-based native-FPS video decoding with exact PTS and stride-aware YUV plane access."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import av
import numpy as np

from motion_audit.models import VideoMeta


@dataclass(slots=True)
class DecodedFrame:
    index: int
    pts: int | None
    pts_ms: float
    y: np.ndarray  # (H, W) uint8 luma plane at full native resolution
    u: np.ndarray | None  # (H_c, W_c) uint8 chroma U plane (or None)
    v: np.ndarray | None  # (H_c, W_c) uint8 chroma V plane (or None)


_YUV_8BIT_FORMATS = {
    "yuv420p",
    "yuvj420p",
    "yuv422p",
    "yuvj422p",
    "yuv444p",
    "yuvj444p",
}


def _plane_to_2d_u8(plane: av.video.plane.VideoPlane) -> np.ndarray:
    """Extract a contiguous 2D uint8 array respecting AVFrame line_size stride padding."""
    raw = np.frombuffer(plane, dtype=np.uint8)
    expected = plane.height * plane.line_size
    if raw.size < expected:
        raise ValueError(f"Plane buffer too small: {raw.size} < {expected}")
    view = raw[:expected].reshape(plane.height, plane.line_size)[:, : plane.width]
    return np.ascontiguousarray(view)


def _extract_yuv_planes(
    frame: av.VideoFrame,
    want_chroma: bool,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Return full-res uint8 Y and optional U, V planes without RGB round-trips when possible."""
    fmt = frame.format.name
    if fmt in _YUV_8BIT_FORMATS and len(frame.planes) >= 3:
        y = _plane_to_2d_u8(frame.planes[0])
        if not want_chroma:
            return y, None, None
        u = _plane_to_2d_u8(frame.planes[1])
        v = _plane_to_2d_u8(frame.planes[2])
        return y, u, v

    if fmt == "gray" and len(frame.planes) >= 1:
        y = _plane_to_2d_u8(frame.planes[0])
        return y, None, None

    # Fallback for 10-bit, NV12, RGB/RGBA, etc.: reformat cleanly in libswscale to yuv420p.
    conv = frame.reformat(format="yuv420p")
    y = _plane_to_2d_u8(conv.planes[0])
    if not want_chroma:
        return y, None, None
    u = _plane_to_2d_u8(conv.planes[1])
    v = _plane_to_2d_u8(conv.planes[2])
    return y, u, v


def probe_video(path: str | Path) -> VideoMeta:
    """Inspect stream metadata via PyAV."""
    p = str(path)
    with av.open(p) as container:
        if not container.streams.video:
            raise ValueError(f"No video stream found in {p}")
        stream = container.streams.video[0]
        fps_frac = stream.average_rate or stream.guessed_rate or stream.base_rate
        native_fps = float(fps_frac) if fps_frac and float(fps_frac) > 0 else 30.0
        duration_ms = 0.0
        if stream.duration is not None and stream.time_base is not None:
            duration_ms = float(stream.duration * stream.time_base) * 1000.0
        elif container.duration is not None:
            duration_ms = float(container.duration) / 1000.0
        frame_count = int(stream.frames or 0)
        return VideoMeta(
            path=str(Path(p).resolve()),
            width=int(stream.codec_context.width),
            height=int(stream.codec_context.height),
            native_fps=native_fps,
            analyzed_fps=native_fps,
            frame_count=frame_count,
            duration_ms=duration_ms,
            codec=stream.codec_context.name or "unknown",
            pixel_format=stream.codec_context.pix_fmt or "unknown",
        )


def iter_decoded_frames(
    path: str | Path,
    max_fps: float | None = None,
    enable_chroma: bool = True,
) -> Iterator[DecodedFrame]:
    """Stream native-resolution Y (and optional U/V) planes with exact presentation timestamps.

    Uses PyAV sequential decoding with thread_type='AUTO' (zero frame duplication on VFR gaps).
    """
    p = str(path)
    with av.open(p) as container:
        if not container.streams.video:
            raise ValueError(f"No video stream found in {p}")
        stream = container.streams.video[0]
        stream.codec_context.thread_type = "AUTO"
        time_base = float(stream.time_base) if stream.time_base is not None else 1.0 / 90000.0
        fps_frac = stream.average_rate or stream.guessed_rate or stream.base_rate
        native_fps = float(fps_frac) if fps_frac and float(fps_frac) > 0 else 30.0

        min_dt_ms = (1000.0 / max_fps) if (max_fps is not None and max_fps > 0 and max_fps < native_fps * 0.98) else 0.0
        first_pts_ms: float | None = None
        last_emitted_ms: float | None = None
        emitted_idx = 0

        for raw_idx, frame in enumerate(container.decode(stream)):
            if frame.pts is not None:
                raw_ms = float(frame.pts) * time_base * 1000.0
                if first_pts_ms is None:
                    first_pts_ms = raw_ms
                pts_ms = raw_ms - first_pts_ms
            else:
                pts_ms = raw_idx * (1000.0 / native_fps)

            if min_dt_ms > 0.0 and last_emitted_ms is not None:
                if (pts_ms - last_emitted_ms) < (min_dt_ms * 0.85):
                    continue

            y, u, v = _extract_yuv_planes(frame, want_chroma=enable_chroma)
            yield DecodedFrame(
                index=emitted_idx,
                pts=frame.pts,
                pts_ms=pts_ms,
                y=y,
                u=u,
                v=v,
            )
            last_emitted_ms = pts_ms
            emitted_idx += 1


def extract_rgb_frames(
    path: str | Path,
    frame_indices: Iterable[int],
    max_fps: float | None = None,
    pts_by_index: list[int | None] | None = None,
) -> dict[int, np.ndarray]:
    """Decode exact RGB uint8 frames for the requested analyzed frame indices.

    Matches the exact indexing produced by `iter_decoded_frames`.
    """
    needed = sorted({int(i) for i in frame_indices if i >= 0})
    if not needed:
        return {}
    needed_set = set(needed)
    max_needed = needed[-1]
    result: dict[int, np.ndarray] = {}

    p = str(path)
    with av.open(p) as container:
        if not container.streams.video:
            return {}
        stream = container.streams.video[0]
        stream.codec_context.thread_type = "AUTO"
        time_base = float(stream.time_base) if stream.time_base is not None else 1.0 / 90000.0
        fps_frac = stream.average_rate or stream.guessed_rate or stream.base_rate
        native_fps = float(fps_frac) if fps_frac and float(fps_frac) > 0 else 30.0
        min_dt_ms = (1000.0 / max_fps) if (max_fps is not None and max_fps > 0 and max_fps < native_fps * 0.98) else 0.0

        # Fast path for long clips when exact PTS mapping is known and max_fps isn't subsampling
        if (
            pts_by_index is not None
            and min_dt_ms == 0.0
            and max_needed > 1800
            and all(0 <= idx < len(pts_by_index) and pts_by_index[idx] is not None for idx in needed)
        ):
            target_pts_to_idx: dict[int, int] = {}
            for idx in needed:
                pts_val = pts_by_index[idx]
                if pts_val is not None:
                    target_pts_to_idx[int(pts_val)] = idx
            # Group contiguous clusters separated by > 120 frames
            clusters: list[list[int]] = []
            for idx in needed:
                if not clusters or idx - clusters[-1][-1] > 120:
                    clusters.append([idx])
                else:
                    clusters[-1].append(idx)

            pad_pts = int(round(1.5 / time_base))
            for cluster in clusters:
                start_pts_opt = pts_by_index[cluster[0]]
                end_pts_opt = pts_by_index[cluster[-1]]
                if start_pts_opt is None or end_pts_opt is None:
                    continue
                start_pts = int(start_pts_opt)
                end_pts = int(end_pts_opt)
                seek_target = max(0, start_pts - pad_pts)
                container.seek(seek_target, stream=stream, backward=True, any_frame=False)
                for frame in container.decode(stream):
                    if frame.pts is None:
                        continue
                    if frame.pts in target_pts_to_idx:
                        idx = target_pts_to_idx[frame.pts]
                        result[idx] = frame.to_ndarray(format="rgb24")
                    if frame.pts > end_pts:
                        break
            if len(result) == len(needed_set):
                return result
            # Fall back to exact sequential pass if any frame missed due to open-GOP seek
            result.clear()
            container.seek(0, stream=stream, backward=True, any_frame=False)

        first_pts_ms: float | None = None
        last_emitted_ms: float | None = None
        emitted_idx = 0
        for raw_idx, frame in enumerate(container.decode(stream)):
            if frame.pts is not None:
                raw_ms = float(frame.pts) * time_base * 1000.0
                if first_pts_ms is None:
                    first_pts_ms = raw_ms
                pts_ms = raw_ms - first_pts_ms
            else:
                pts_ms = raw_idx * (1000.0 / native_fps)

            if min_dt_ms > 0.0 and last_emitted_ms is not None:
                if (pts_ms - last_emitted_ms) < (min_dt_ms * 0.85):
                    continue

            if emitted_idx in needed_set:
                result[emitted_idx] = frame.to_ndarray(format="rgb24")
                if len(result) == len(needed_set):
                    break
            if emitted_idx >= max_needed:
                break
            last_emitted_ms = pts_ms
            emitted_idx += 1

    return result
