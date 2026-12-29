"""Stage 2b: Machine-readable JSON, plain-English Markdown, and self-contained HTML reports."""

from __future__ import annotations

import html
import json
from pathlib import Path

from motion_audit.models import AnomalyWindow, AuditReport, HardCut


def _svg_sparkline(
    values: list[float],
    windows: list[AnomalyWindow],
    hard_cuts: list[HardCut],
    total_frames: int,
    label: str,
    stroke: str,
    width: int = 860,
    height: int = 76,
) -> str:
    """Build a crisp inline SVG sparkline with highlighted anomaly windows and cut ticks."""
    if not values:
        return ""
    n = len(values)
    vmax = max(max(values), 1e-3)
    pad_x, pad_y = 6, 10
    plot_w = width - 2 * pad_x
    plot_h = height - 2 * pad_y

    def fx(frame_idx: float) -> float:
        return pad_x + (frame_idx / max(1.0, float(total_frames - 1))) * plot_w

    pts = []
    for i, val in enumerate(values):
        x = pad_x + (i / max(1, n - 1)) * plot_w
        y = pad_y + plot_h * (1.0 - min(1.0, val / vmax))
        pts.append(f"{x:.1f},{y:.1f}")
    polyline = " ".join(pts)

    bands = []
    for w in windows:
        x1 = fx(w.start_frame)
        x2 = max(x1 + 3.0, fx(w.end_frame))
        bands.append(
            f'<rect x="{x1:.1f}" y="{pad_y}" width="{x2 - x1:.1f}" height="{plot_h}" '
            f'fill="#f59e0b" fill-opacity="0.18"><title>{html.escape(w.window_id)}: {html.escape(str(w.defect_class))}</title></rect>'
        )

    cut_lines = []
    for c in hard_cuts:
        cx = fx(c.frame)
        cut_lines.append(
            f'<line x1="{cx:.1f}" y1="{pad_y}" x2="{cx:.1f}" y2="{pad_y + plot_h}" '
            f'stroke="#64748b" stroke-dasharray="2,2" stroke-width="1"/>'
        )

    return (
        f'<div class="spark-row">'
        f'<div class="spark-meta"><span>{html.escape(label)}</span><span>max {vmax:.1f}</span></div>'
        f'<svg viewBox="0 0 {width} {height}" class="spark-svg" preserveAspectRatio="none">'
        f'{"".join(bands)}{"".join(cut_lines)}'
        f'<polyline fill="none" stroke="{stroke}" stroke-width="1.5" points="{polyline}"/>'
        f"</svg></div>"
    )


def write_report_json(report: AuditReport, out_path: Path) -> None:
    out_path.write_text(json.dumps(report.to_dict(), indent=2) + "\n", encoding="utf-8")


def write_report_markdown(report: AuditReport, out_path: Path) -> None:
    v = report.video
    lines: list[str] = [
        "# Motion Audit Report",
        "",
        f"- **Video:** `{Path(v.path).name}` ({v.width}x{v.height}, {v.analyzed_fps:.2f} FPS, {v.frame_count} frames, {v.duration_ms / 1000.0:.2f} s, codec `{v.codec}`)",
        f"- **Timing:** {'VFR' if v.is_vfr else 'CFR'} ({v.pts_gap_count} PTS gap{'s' if v.pts_gap_count != 1 else ''})",
        f"- **Hard cuts filtered:** {len(report.hard_cuts)}",
        f"- **Flagged windows:** {len(report.windows)}",
        f"- **Analysis time:** {report.elapsed_sec:.2f} s",
        "",
    ]

    if report.notes:
        lines.append("## Notes")
        for note in report.notes:
            lines.append(f"- {note}")
        lines.append("")

    if not report.windows:
        lines.append("## Findings")
        lines.append("")
        lines.append("No temporal motion defects flagged.")
        lines.append("")
        out_path.write_text("\n".join(lines), encoding="utf-8")
        return

    lines.append("## Ranked Anomaly Windows")
    lines.append("")
    lines.append("| ID | Defect | Frames | Time (ms) | Severity | ROI [x1,y1,x2,y2] | Critic | Summary |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for w in report.windows:
        roi_s = "[" + ", ".join(f"{x:.2f}" for x in w.roi.to_list()) + "]"
        critic_s = w.critic.verdict if w.critic is not None else "n/a"
        lines.append(
            f"| {w.window_id} | `{w.defect_class}` | F{w.start_frame}-F{w.end_frame} (peak F{w.peak_frame}) "
            f"| {w.start_ms:.0f}-{w.end_ms:.0f} | {w.severity:.1f}/10 | `{roi_s}` | {critic_s} | {w.summary} |"
        )
    lines.append("")

    for w in report.windows:
        lines.append(f"### {w.window_id} - `{w.defect_class}` (F{w.start_frame}-F{w.end_frame}, {w.start_ms:.0f}-{w.end_ms:.0f} ms)")
        lines.append("")
        lines.append(f"- **Summary:** {w.summary}")
        lines.append(f"- **Severity / Confidence:** {w.severity:.2f} / {w.confidence:.2f}")
        lines.append(f"- **ROI:** `{w.roi.to_list()}`")
        if w.metrics:
            m_pairs = ", ".join(f"`{k}={val}`" for k, val in w.metrics.items())
            lines.append(f"- **Metrics:** {m_pairs}")
        if w.critic is not None:
            lines.append(f"- **VLM Critic ({w.critic.model}):** `{w.critic.verdict}` (confidence {w.critic.confidence:.2f})")
            lines.append(f"  - Observed: {w.critic.observed_behavior}")
            if w.critic.suspected_cause_hypothesis:
                lines.append(f"  - Hypothesis: {w.critic.suspected_cause_hypothesis}")
            if w.critic.alternative_explanation:
                lines.append(f"  - Alternative: {w.critic.alternative_explanation}")
        if w.artifacts.strip_png:
            lines.append(f"- **Contact Grid:** `{w.artifacts.strip_png}`")
        if w.artifacts.heatmap_png:
            lines.append(f"- **Diff + Flow Heatmap:** `{w.artifacts.heatmap_png}`")
        if w.artifacts.slowmo_mp4:
            lines.append(f"- **0.25x Slow-Motion Clip:** `{w.artifacts.slowmo_mp4}`")
        lines.append("")

    out_path.write_text("\n".join(lines), encoding="utf-8")


def write_report_html(report: AuditReport, out_path: Path) -> None:
    """Write a calm, recessed dark-surface self-contained HTML inspection report."""
    v = report.video
    sparks = "".join(
        [
            _svg_sparkline(report.timeline.get("frame_diff", []), report.windows, report.hard_cuts, v.frame_count, "Frame Diff (full-res luma+chroma)", "#38bdf8"),
            _svg_sparkline(report.timeline.get("mean_flow", []), report.windows, report.hard_cuts, v.frame_count, "Dense DIS Optical Flow (px/frame)", "#a78bfa"),
            _svg_sparkline(report.timeline.get("aba_peak", []), report.windows, report.hard_cuts, v.frame_count, "A-B-A Flicker Peak (motion-comp + full-res)", "#f59e0b"),
            _svg_sparkline(report.timeline.get("cam_dev", []), report.windows, report.hard_cuts, v.frame_count, "Camera Velocity Deviation (px/frame)", "#34d399"),
        ]
    )

    cards: list[str] = []
    for w in report.windows:
        roi_str = ", ".join(f"{x:.2f}" for x in w.roi.to_list())
        metrics_html = "".join(
            f'<span class="kv"><b>{html.escape(str(k))}</b> {html.escape(str(val))}</span>'
            for k, val in w.metrics.items()
        )
        critic_html = ""
        if w.critic is not None:
            cls = f"verdict-{html.escape(w.critic.verdict)}"
            critic_html = (
                f'<div class="critic-box {cls}">'
                f'<div class="critic-head">VLM CRITIC ({html.escape(w.critic.model)}) - '
                f'<strong>{html.escape(w.critic.verdict.upper())}</strong> '
                f'<span>conf {w.critic.confidence:.2f}</span></div>'
                f'<div>{html.escape(w.critic.observed_behavior)}</div>'
                f'<div class="muted">Hypothesis: {html.escape(w.critic.suspected_cause_hypothesis or "n/a")} | '
                f'Alternative: {html.escape(w.critic.alternative_explanation or "n/a")}</div>'
                f"</div>"
            )

        media_blocks = []
        if w.artifacts.strip_png:
            media_blocks.append(
                f'<figure><figcaption>2x3 Contact Grid (gutter frame index + timestamp)</figcaption>'
                f'<img src="{html.escape(w.artifacts.strip_png)}" loading="lazy" alt="contact strip"/></figure>'
            )
        if w.artifacts.heatmap_png:
            media_blocks.append(
                f'<figure><figcaption>Amplified Frame Diff (5x) + Optical Flow Heatmap</figcaption>'
                f'<img src="{html.escape(w.artifacts.heatmap_png)}" loading="lazy" alt="heatmap strip"/></figure>'
            )

        side_blocks = []
        if w.artifacts.context_png:
            side_blocks.append(
                f'<figure><figcaption>Full-Frame Context</figcaption>'
                f'<img src="{html.escape(w.artifacts.context_png)}" loading="lazy" alt="context frame"/></figure>'
            )
        if w.artifacts.slowmo_mp4:
            side_blocks.append(
                f'<figure><figcaption>0.25x Slow-Motion Crop</figcaption>'
                f'<video controls loop muted playsinline preload="metadata" src="{html.escape(w.artifacts.slowmo_mp4)}"></video></figure>'
            )

        cards.append(
            f'<section class="card" id="{html.escape(w.window_id)}">'
            f'<div class="card-head">'
            f'<div class="card-title"><span class="win-id">{html.escape(w.window_id)}</span>'
            f'<span class="defect-tag">{html.escape(str(w.defect_class))}</span>'
            f'<span class="range">F{w.start_frame}-F{w.end_frame} (peak F{w.peak_frame}) | {w.start_ms:.0f}-{w.end_ms:.0f} ms</span></div>'
            f'<div class="score-pill">SEV {w.severity:.1f}/10</div>'
            f"</div>"
            f'<p class="summary">{html.escape(w.summary)}</p>'
            f'<div class="meta-line">ROI [{roi_str}] | Confidence {w.confidence:.2f}</div>'
            f'<div class="kv-grid">{metrics_html}</div>'
            f"{critic_html}"
            f'<div class="media-primary">{"".join(media_blocks)}</div>'
            f'<div class="media-secondary">{"".join(side_blocks)}</div>'
            f"</section>"
        )

    empty_state = (
        '<div class="empty">No temporal motion defects flagged in this capture.</div>'
        if not report.windows
        else ""
    )

    page = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>Motion Audit - {html.escape(Path(v.path).name)}</title>
<style>
  :root {{
    --bg: #0f1115;
    --surface: #161920;
    --border: #252b36;
    --text: #e6eaf2;
    --muted: #9aa4b2;
    --amber: #f59e0b;
    --cyan: #38bdf8;
    --green: #34d399;
    --red: #f87171;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    background-color: var(--bg);
    background-image: radial-gradient(#1f2430 1px, transparent 1px);
    background-size: 16px 16px;
    color: var(--text);
    font: 14px/1.5 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  }}
  .wrap {{ max-width: 1440px; margin: 0 auto; padding: 24px 28px 64px; }}
  header {{
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: baseline;
    gap: 16px; padding-bottom: 16px; border-bottom: 1px solid var(--border); margin-bottom: 20px;
  }}
  h1 {{ margin: 0; font-size: 20px; font-weight: 600; letter-spacing: -0.01em; }}
  .stats {{
    display: flex; flex-wrap: wrap; gap: 18px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 12px; color: var(--muted); font-variant-numeric: tabular-nums;
  }}
  .stats b {{ color: var(--text); font-weight: 600; }}
  .panel {{
    background: var(--surface); border: 1px solid var(--border); padding: 14px 16px; margin-bottom: 20px;
  }}
  .spark-row {{ margin-bottom: 10px; }}
  .spark-row:last-child {{ margin-bottom: 0; }}
  .spark-meta {{
    display: flex; justify-content: space-between; font-size: 11px; color: var(--muted);
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace; margin-bottom: 2px;
  }}
  .spark-svg {{ width: 100%; height: 64px; display: block; background: #101319; border: 1px solid #1e232d; }}
  .card {{
    background: var(--surface); border: 1px solid var(--border); padding: 16px 18px; margin-bottom: 20px;
  }}
  .card-head {{
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
    gap: 12px; padding-bottom: 10px; border-bottom: 1px solid var(--border);
  }}
  .card-title {{ display: flex; flex-wrap: wrap; align-items: center; gap: 10px; }}
  .win-id {{
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-weight: 700;
    color: var(--amber); font-size: 15px;
  }}
  .defect-tag {{
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px;
    text-transform: uppercase; letter-spacing: 0.04em; padding: 2px 7px;
    border: 1px solid var(--border); background: #101319; color: var(--text);
  }}
  .range {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px; color: var(--muted); }}
  .score-pill {{
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px; font-weight: 700;
    background: var(--amber); color: #0f1115; padding: 3px 8px;
  }}
  .summary {{ margin: 10px 0 6px; font-size: 14px; color: var(--text); }}
  .meta-line {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px; color: var(--muted); }}
  .kv-grid {{
    display: flex; flex-wrap: wrap; gap: 8px 14px; margin-top: 10px;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 11px; color: var(--muted);
  }}
  .kv b {{ color: var(--text); font-weight: 500; }}
  .critic-box {{
    margin-top: 12px; padding: 10px 12px; background: #11151d; border: 1px solid var(--border);
    border-left: 3px solid var(--cyan); font-size: 13px;
  }}
  .critic-box.verdict-supports {{ border-left-color: var(--amber); }}
  .critic-box.verdict-contradicts {{ border-left-color: var(--green); }}
  .critic-head {{
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 11px;
    color: var(--muted); margin-bottom: 4px;
  }}
  .critic-head strong {{ color: var(--text); }}
  .muted {{ color: var(--muted); font-size: 12px; margin-top: 4px; }}
  .media-primary {{ display: grid; grid-template-columns: 1fr; gap: 14px; margin-top: 14px; }}
  .media-secondary {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 14px; margin-top: 14px; }}
  figure {{ margin: 0; background: #101319; border: 1px solid #1e232d; padding: 8px; }}
  figcaption {{
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 11px;
    color: var(--muted); margin-bottom: 6px;
  }}
  img, video {{ width: 100%; height: auto; display: block; }}
  .empty {{
    padding: 36px; text-align: center; background: var(--surface); border: 1px solid var(--border);
    color: var(--green); font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>Motion Audit - {html.escape(Path(v.path).name)}</h1>
    <div class="stats">
      <span><b>{v.width}x{v.height}</b></span>
      <span><b>{v.analyzed_fps:.2f}</b> FPS</span>
      <span><b>{v.frame_count}</b> frames ({v.duration_ms / 1000.0:.2f} s)</span>
      <span>Timing <b>{"VFR" if v.is_vfr else "CFR"}</b></span>
      <span>Cuts <b>{len(report.hard_cuts)}</b></span>
      <span>Windows <b>{len(report.windows)}</b></span>
      <span>Runtime <b>{report.elapsed_sec:.2f} s</b></span>
    </div>
  </header>

  <div class="panel">
    {sparks}
  </div>

  {empty_state}
  {"".join(cards)}
</div>
</body>
</html>
"""
    out_path.write_text(page, encoding="utf-8")
