"""Command-line interface for Motion Audit."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from motion_audit import __version__
from motion_audit.benchmark import diff_corpus_reports, score_against_labels
from motion_audit.critic import run_flow_summary_critic
from motion_audit.evidence import render_flow_summary_sheet
from motion_audit.models import AuditConfig, NormalizedBBox
from motion_audit.pipeline import analyze_video


def _parse_ignore_box(spec: str) -> NormalizedBBox:
    parts = [p.strip() for p in spec.split(",")]
    if len(parts) != 4:
        raise argparse.ArgumentTypeError(f"Expected x1,y1,x2,y2 normalized box, got: {spec}")
    vals = [float(p) for p in parts]
    return NormalizedBBox(vals[0], vals[1], vals[2], vals[3]).clamp()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="motion-audit",
        description="Fast, domain-agnostic native-FPS video and motion defect evaluation engine.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")

    sub = parser.add_subparsers(dest="command", required=True)
    ana = sub.add_parser("analyze", help="Analyze a video for temporal and motion defects.")
    ana.add_argument("video", type=Path, help="Path to input video file")
    ana.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output directory for report.json, report.md, report.html, and evidence/ (default: <stem>_audit)",
    )
    ana.add_argument("--top-k", type=int, default=10, help="Maximum anomaly windows to report (default: 10)")
    ana.add_argument("--max-per-class", type=int, default=4, help="Maximum windows per defect class (default: 4)")
    ana.add_argument("--max-fps", type=float, default=None, help="Optional analysis FPS cap (default: native FPS)")
    ana.add_argument(
        "--analysis-width",
        type=int,
        default=480,
        help="Width for dense optical flow pass (default: 480; lag-1/2 diffs run at full native res)",
    )
    ana.add_argument(
        "--dis-preset",
        choices=["ultrafast", "fast", "medium"],
        default="fast",
        help="OpenCV DIS optical flow preset (default: fast)",
    )
    ana.add_argument(
        "--flow-viz",
        choices=["magnitude", "hsv"],
        default="magnitude",
        help="Optical flow heatmap style: magnitude+arrows or HSV direction wheel (default: magnitude)",
    )
    ana.add_argument("--no-chroma", action="store_true", help="Disable subsampled U/V chroma differencing")
    ana.add_argument("--no-spotlight", action="store_true", help="Disable ROI dimming spotlight on contact grids")
    ana.add_argument("--no-slowmo", action="store_true", help="Skip 0.25x slow-motion MP4 clip generation")
    ana.add_argument(
        "--ignore-box",
        type=_parse_ignore_box,
        action="append",
        default=[],
        help="Normalized ROI box x1,y1,x2,y2 to ignore (repeatable, e.g. permanent HUD)",
    )
    ana.add_argument(
        "--critic",
        choices=["none", "vertex"],
        default="none",
        help="Optional Stage 3 VLM critic backend (default: none)",
    )
    ana.add_argument(
        "--critic-model",
        default="gemini-4-neon",
        help="Primary Vertex AI critic model (default: gemini-4-neon)",
    )
    ana.add_argument(
        "--triage-model",
        default="gemini-helium",
        help="Fast Vertex AI triage model before escalation (default: gemini-helium)",
    )
    ana.add_argument(
        "--critic-project",
        default="",
        help="GCP project ID for Vertex AI critic (default: GOOGLE_CLOUD_PROJECT or ADC)",
    )
    ana.add_argument(
        "--critic-location",
        default="global",
        help="Vertex AI location (default: global)",
    )
    ana.add_argument(
        "--critic-max-windows",
        type=int,
        default=6,
        help="Maximum flagged windows sent to VLM critic (default: 6)",
    )
    ana.add_argument(
        "--critic-include-heatmap",
        action="store_true",
        help="Include diff/flow heatmap in initial VLM critic pass (default: only on escalation)",
    )

    fs = sub.add_parser(
        "flow-summary",
        help="Render a paired Raw + HSV optical-flow contact sheet across the clip timeline.",
    )
    fs.add_argument("video", type=Path, help="Path to input video file")
    fs.add_argument("--out", type=Path, default=None, help="Output directory (default: <stem>_flow)")
    fs.add_argument("--samples", type=int, default=12, help="Number of evenly-spaced frame pairs (default: 12)")
    fs.add_argument("--cols", type=int, default=6, help="Columns per row in contact sheet (default: 6)")
    fs.add_argument("--analysis-width", type=int, default=480, help="Optical flow width in px (default: 480)")
    fs.add_argument(
        "--dis-preset",
        choices=["ultrafast", "fast", "medium"],
        default="medium",
        help="OpenCV DIS optical flow preset (default: medium)",
    )
    fs.add_argument("--critic", choices=["none", "vertex"], default="none", help="Optional blind VLM readout")
    fs.add_argument("--critic-model", default="gemini-4-neon", help="Vertex AI model (default: gemini-4-neon)")
    fs.add_argument(
        "--critic-project",
        default="",
        help="GCP project ID (default: GOOGLE_CLOUD_PROJECT or ADC)",
    )
    fs.add_argument("--critic-location", default="global", help="Vertex AI location (default: global)")

    ev = sub.add_parser(
        "eval",
        help="Diff two corpus report directories or score reports against an external labels JSON file.",
    )
    ev.add_argument("--reports", type=Path, required=True, help="Report directory containing <clip>/report.json")
    ev.add_argument("--before", type=Path, default=None, help="Optional baseline report directory for diffing")
    ev.add_argument("--labels", type=Path, default=None, help="Optional external ground-truth labels JSON file")
    ev.add_argument("--frame-tol", type=int, default=3, help="Frame tolerance for event matching (default: 3)")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "analyze":
        out_dir = args.out or Path(f"{args.video.stem}_audit")
        cfg = AuditConfig(
            max_fps=args.max_fps,
            analysis_width=args.analysis_width,
            top_k=args.top_k,
            max_per_class=args.max_per_class,
            dis_preset=args.dis_preset,
            flow_viz=args.flow_viz,
            enable_chroma=not args.no_chroma,
            spotlight=not args.no_spotlight,
            render_slowmo=not args.no_slowmo,
            ignore_boxes=args.ignore_box,
            critic=args.critic,
            critic_model=args.critic_model,
            triage_model=args.triage_model,
            critic_project=args.critic_project,
            critic_location=args.critic_location,
            critic_max_windows=args.critic_max_windows,
            critic_include_heatmap=args.critic_include_heatmap,
        )
        report = analyze_video(args.video, out_dir=out_dir, config=cfg)

        v = report.video
        print(
            f"Motion Audit complete: {Path(v.path).name} "
            f"({v.width}x{v.height}, {v.analyzed_fps:.2f} FPS, {v.frame_count} frames) "
            f"in {report.elapsed_sec:.2f}s"
        )
        print(f"Hard cuts filtered: {len(report.hard_cuts)} | Flagged windows: {len(report.windows)}")
        for w in report.windows:
            critic_tag = f" [critic:{w.critic.verdict}]" if w.critic is not None else ""
            print(
                f"  {w.window_id} {str(w.defect_class):15s} "
                f"F{w.start_frame:04d}-F{w.end_frame:04d} (peak F{w.peak_frame:04d}, {w.peak_ms:6.0f} ms) "
                f"sev={w.severity:.1f} roi={w.roi.to_list()}{critic_tag}"
            )
        print(f"Report written to: {out_dir.resolve() / 'report.html'}")
        return 0

    if args.command == "flow-summary":
        out_dir = args.out or Path(f"{args.video.stem}_flow")
        data = render_flow_summary_sheet(
            args.video,
            out_dir=out_dir.resolve(),
            samples=args.samples,
            cols=args.cols,
            analysis_width=args.analysis_width,
            dis_preset=args.dis_preset,
        )
        if args.critic == "vertex":
            data["critic"] = run_flow_summary_critic(
                Path(str(data["sheet_png"])),
                data,
                model_name=args.critic_model,
                project=args.critic_project,
                location=args.critic_location,
            )
        json_path = out_dir.resolve() / "flow_summary.json"
        json_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        print(f"Flow summary written to: {data['sheet_png']}")
        if "critic" in data:
            c = data["critic"]
            print(f"Critic ({c['model']}, {c['input_tokens']} in / {c['output_tokens']} out): {c['summary']}")
            if c.get("readable_text_in_flow"):
                print(f"Readable text in flow: {c['readable_text_in_flow']}")
        return 0

    if args.command == "eval":
        out: dict[str, object] = {}
        if args.before is not None:
            out["diff"] = diff_corpus_reports(args.before.resolve(), args.reports.resolve(), frame_tol=args.frame_tol)
        if args.labels is not None:
            out["score"] = score_against_labels(args.reports.resolve(), args.labels.resolve(), frame_tol=args.frame_tol)
        if not out:
            parser.error("eval requires --before and/or --labels")
        print(json.dumps(out, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
