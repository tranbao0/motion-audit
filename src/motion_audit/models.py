"""Core data structures for Motion Audit."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import StrEnum
from typing import Any


class DefectClass(StrEnum):
    FREEZE_DROP = "freeze_drop"
    FLICKER_ZFIGHT = "flicker_zfight"
    MOTION_SNAP = "motion_snap"
    CAMERA_JITTER = "camera_jitter"
    UI_POP = "ui_pop"
    STUCK_OVERLAY = "stuck_overlay"


@dataclass(slots=True)
class NormalizedBBox:
    """Normalized [x1, y1, x2, y2] bounding box in [0.0, 1.0]."""

    x1: float
    y1: float
    x2: float
    y2: float

    def clamp(self) -> NormalizedBBox:
        x1 = max(0.0, min(1.0, self.x1))
        y1 = max(0.0, min(1.0, self.y1))
        x2 = max(x1, min(1.0, self.x2))
        y2 = max(y1, min(1.0, self.y2))
        return NormalizedBBox(x1=x1, y1=y1, x2=x2, y2=y2)

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def area(self) -> float:
        return self.width * self.height

    def iou(self, other: NormalizedBBox) -> float:
        ix1 = max(self.x1, other.x1)
        iy1 = max(self.y1, other.y1)
        ix2 = min(self.x2, other.x2)
        iy2 = min(self.y2, other.y2)
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        if inter <= 0.0:
            return 0.0
        union = self.area + other.area - inter
        return inter / union if union > 0.0 else 0.0

    def overlap_min(self, other: NormalizedBBox) -> float:
        """Intersection divided by the smaller box area (good for ROI containment checks)."""
        ix1 = max(self.x1, other.x1)
        iy1 = max(self.y1, other.y1)
        ix2 = min(self.x2, other.x2)
        iy2 = min(self.y2, other.y2)
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        if inter <= 0.0:
            return 0.0
        denom = min(self.area, other.area)
        return inter / denom if denom > 0.0 else 0.0

    def to_pixels(self, width: int, height: int) -> tuple[int, int, int, int]:
        c = self.clamp()
        px1 = int(round(c.x1 * width))
        py1 = int(round(c.y1 * height))
        px2 = int(round(c.x2 * width))
        py2 = int(round(c.y2 * height))
        px2 = max(px1 + 1, min(width, px2))
        py2 = max(py1 + 1, min(height, py2))
        px1 = max(0, min(px2 - 1, px1))
        py1 = max(0, min(py2 - 1, py1))
        return px1, py1, px2, py2

    def to_list(self) -> list[float]:
        return [round(self.x1, 4), round(self.y1, 4), round(self.x2, 4), round(self.y2, 4)]


@dataclass(slots=True)
class VideoMeta:
    path: str
    width: int
    height: int
    native_fps: float
    analyzed_fps: float
    frame_count: int
    duration_ms: float
    codec: str
    pixel_format: str
    is_vfr: bool = False
    pts_gap_count: int = 0


@dataclass(slots=True)
class AuditConfig:
    max_fps: float | None = None
    analysis_width: int = 480
    tile_cols: int = 16
    tile_rows: int = 9
    top_k: int = 10
    max_per_class: int = 4
    dis_preset: str = "fast"  # "ultrafast" | "fast" | "medium"
    flow_viz: str = "magnitude"  # "magnitude" | "hsv"
    enable_chroma: bool = True
    spotlight: bool = True
    render_slowmo: bool = True
    ignore_boxes: list[NormalizedBBox] = field(default_factory=list)
    critic: str = "none"  # "none" | "vertex"
    critic_model: str = "gemini-4-neon"
    triage_model: str = "gemini-helium"
    critic_project: str = "gen-lang-client-0200233382"
    critic_location: str = "global"
    critic_max_windows: int = 6
    critic_include_heatmap: bool = False


@dataclass(slots=True)
class CriticVerdict:
    verdict: str  # "supports" | "unclear" | "contradicts" | "error"
    model: str
    observed_behavior: str
    evidence_frames: list[int] = field(default_factory=list)
    alternative_explanation: str = ""
    suspected_cause_hypothesis: str = ""
    confidence: float = 0.0
    escalated: bool = False
    input_tokens: int = 0
    output_tokens: int = 0


@dataclass(slots=True)
class EvidenceArtifacts:
    strip_png: str | None = None
    context_png: str | None = None
    heatmap_png: str | None = None
    slowmo_mp4: str | None = None
    sampled_frames: list[int] = field(default_factory=list)


@dataclass(slots=True)
class AnomalyWindow:
    window_id: str
    defect_class: DefectClass
    start_frame: int
    end_frame: int
    peak_frame: int
    start_ms: float
    end_ms: float
    peak_ms: float
    severity: float
    confidence: float
    roi: NormalizedBBox
    summary: str
    metrics: dict[str, float | int | str | bool] = field(default_factory=dict)
    artifacts: EvidenceArtifacts = field(default_factory=EvidenceArtifacts)
    critic: CriticVerdict | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "window_id": self.window_id,
            "defect_class": str(self.defect_class),
            "start_frame": self.start_frame,
            "end_frame": self.end_frame,
            "peak_frame": self.peak_frame,
            "start_ms": round(self.start_ms, 2),
            "end_ms": round(self.end_ms, 2),
            "peak_ms": round(self.peak_ms, 2),
            "severity": round(self.severity, 3),
            "confidence": round(self.confidence, 3),
            "roi": self.roi.to_list(),
            "summary": self.summary,
            "metrics": self.metrics,
            "artifacts": asdict(self.artifacts),
            "critic": asdict(self.critic) if self.critic is not None else None,
        }


@dataclass(slots=True)
class HardCut:
    frame: int
    timestamp_ms: float
    diff_score: float
    hist_distance: float
    changed_tile_frac: float


@dataclass(slots=True)
class AuditReport:
    video: VideoMeta
    config: dict[str, Any]
    elapsed_sec: float
    hard_cuts: list[HardCut]
    windows: list[AnomalyWindow]
    timeline: dict[str, list[float]]
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": "0.1.0",
            "video": asdict(self.video),
            "config": self.config,
            "elapsed_sec": round(self.elapsed_sec, 3),
            "hard_cuts": [asdict(c) for c in self.hard_cuts],
            "window_count": len(self.windows),
            "windows": [w.to_dict() for w in self.windows],
            "timeline": self.timeline,
            "notes": self.notes,
        }
