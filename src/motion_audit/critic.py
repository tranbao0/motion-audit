"""Stage 3: Pluggable VLM critic pass (none | vertex) on flagged motion-annotated evidence only."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from motion_audit.models import AnomalyWindow, AuditConfig, CriticVerdict

_DISALLOWED_MODEL_SUBSTRINGS = ("carbon", "argon")

_CRITIC_RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "OBJECT",
    "properties": {
        "verdict": {
            "type": "STRING",
            "enum": ["supports", "unclear", "contradicts"],
        },
        "observed_behavior": {"type": "STRING"},
        "evidence_frames": {
            "type": "ARRAY",
            "items": {"type": "INTEGER"},
        },
        "alternative_explanation": {"type": "STRING"},
        "suspected_cause_hypothesis": {"type": "STRING"},
        "confidence": {"type": "NUMBER"},
    },
    "required": [
        "verdict",
        "observed_behavior",
        "evidence_frames",
        "alternative_explanation",
        "suspected_cause_hypothesis",
        "confidence",
    ],
}


def validate_critic_model(model_name: str) -> None:
    lower = model_name.lower()
    for banned in _DISALLOWED_MODEL_SUBSTRINGS:
        if banned in lower:
            raise ValueError(f"Model '{model_name}' is disallowed (never use {banned} models).")


def _build_prompt(window: AnomalyWindow, include_heatmap: bool) -> str:
    payload = {
        "window_id": window.window_id,
        "detector_class": str(window.defect_class),
        "start_frame": window.start_frame,
        "end_frame": window.end_frame,
        "peak_frame": window.peak_frame,
        "start_ms": round(window.start_ms, 1),
        "end_ms": round(window.end_ms, 1),
        "roi_normalized": window.roi.to_list(),
        "severity": round(window.severity, 2),
        "detector_summary": window.summary,
        "metrics": window.metrics,
        "sampled_grid_frames": window.artifacts.sampled_frames,
    }
    img_desc = (
        "Image 1 is a 2x3 chronological contact grid (left-to-right, top-to-bottom) with frame numbers "
        "and timestamps in the top gutter above each frame. "
        "Image 2 is the full-frame context at the peak frame with the ROI outlined."
    )
    if include_heatmap:
        img_desc += (
            " Image 3 shows the aligned 5x amplified frame-diff heatmap (row 1) "
            "and dense optical flow magnitude with vectors (row 2)."
        )

    return (
        "You are a strict, evidence-grounded visual motion QA critic reviewing a deterministic anomaly detection.\n"
        f"{img_desc}\n\n"
        "Deterministic measurements:\n"
        f"{json.dumps(payload, indent=2)}\n\n"
        "Rules:\n"
        "- Decide whether the visual evidence 'supports' a real temporal defect, is 'unclear', or 'contradicts' "
        "(benign intentional motion, permanent HUD, expected animation, or normal effect).\n"
        "- Describe ONLY what is directly visible across the numbered frames in observed_behavior.\n"
        "- Keep suspected_cause_hypothesis framed as a hypothesis (pixels cannot prove code-level root cause).\n"
        "- Use concise plain English with '-' instead of em dashes.\n"
        "- Cite the exact frame numbers from the gutter in evidence_frames."
    )


def _call_vertex_window(
    client: Any,
    model_name: str,
    window: AnomalyWindow,
    out_dir: Path,
    include_heatmap: bool,
) -> CriticVerdict:
    from google.genai import types

    validate_critic_model(model_name)
    parts: list[Any] = []

    if window.artifacts.strip_png:
        strip_bytes = (out_dir / window.artifacts.strip_png).read_bytes()
        parts.append(types.Part.from_bytes(data=strip_bytes, mime_type="image/png"))
    if window.artifacts.context_png:
        ctx_bytes = (out_dir / window.artifacts.context_png).read_bytes()
        parts.append(types.Part.from_bytes(data=ctx_bytes, mime_type="image/png"))
    if include_heatmap and window.artifacts.heatmap_png:
        heat_bytes = (out_dir / window.artifacts.heatmap_png).read_bytes()
        parts.append(types.Part.from_bytes(data=heat_bytes, mime_type="image/png"))

    parts.append(_build_prompt(window, include_heatmap=include_heatmap))

    gen_cfg = types.GenerateContentConfig(
        temperature=0.1,
        max_output_tokens=2048,
        thinking_config=types.ThinkingConfig(thinking_level="LOW"),
        response_mime_type="application/json",
        response_schema=_CRITIC_RESPONSE_SCHEMA,
    )
    response = client.models.generate_content(
        model=model_name,
        contents=parts,
        config=gen_cfg,
    )

    raw_text = (response.text or "").strip()
    if not raw_text:
        raise RuntimeError(f"Empty response from {model_name} (finish_reason={getattr(response.candidates[0], 'finish_reason', 'unknown') if response.candidates else 'none'})")
    data = json.loads(raw_text)
    usage = getattr(response, "usage_metadata", None)
    in_tok = int(getattr(usage, "prompt_token_count", 0) or 0)
    out_tok = int(getattr(usage, "candidates_token_count", 0) or 0)

    return CriticVerdict(
        verdict=str(data.get("verdict", "unclear")),
        model=model_name,
        observed_behavior=str(data.get("observed_behavior", "")).replace("\u2014", " - "),
        evidence_frames=[int(f) for f in data.get("evidence_frames", []) if isinstance(f, (int, float))],
        alternative_explanation=str(data.get("alternative_explanation", "")).replace("\u2014", " - "),
        suspected_cause_hypothesis=str(data.get("suspected_cause_hypothesis", "")).replace("\u2014", " - "),
        confidence=float(data.get("confidence", 0.0)),
        input_tokens=in_tok,
        output_tokens=out_tok,
    )


def run_critic(
    windows: list[AnomalyWindow],
    out_dir: Path,
    config: AuditConfig,
) -> list[str]:
    """Run optional Stage 3 VLM critic on top flagged windows without deleting detections."""
    notes: list[str] = []
    if config.critic == "none" or not windows:
        return notes

    if config.critic != "vertex":
        raise ValueError(f"Unsupported critic backend: {config.critic}")

    validate_critic_model(config.critic_model)
    validate_critic_model(config.triage_model)

    from google import genai

    project_id = resolve_critic_project(config.critic_project)
    client = genai.Client(
        vertexai=True,
        project=project_id,
        location=config.critic_location,
    )

    target_windows = windows[: max(1, config.critic_max_windows)]
    total_in = 0
    total_out = 0

    for w in target_windows:
        try:
            use_triage = bool(config.triage_model) and config.triage_model != config.critic_model
            first_model = config.triage_model if use_triage else config.critic_model
            verdict = _call_vertex_window(
                client,
                first_model,
                w,
                out_dir,
                include_heatmap=config.critic_include_heatmap,
            )
            total_in += verdict.input_tokens
            total_out += verdict.output_tokens

            # Escalate unclear or high-severity detections from Helium to Neon with diagnostic heatmap
            if use_triage and (verdict.verdict == "unclear" or (verdict.verdict == "supports" and w.severity >= 6.5)):
                escalated = _call_vertex_window(
                    client,
                    config.critic_model,
                    w,
                    out_dir,
                    include_heatmap=True,
                )
                escalated.escalated = True
                escalated.input_tokens += verdict.input_tokens
                escalated.output_tokens += verdict.output_tokens
                total_in += escalated.input_tokens - verdict.input_tokens
                total_out += escalated.output_tokens - verdict.output_tokens
                verdict = escalated

            w.critic = verdict
        except Exception as exc:
            w.critic = CriticVerdict(
                verdict="error",
                model=config.critic_model,
                observed_behavior=f"Vertex critic call failed: {exc}",
            )
            notes.append(f"{w.window_id}: Vertex critic error ({exc})")

    notes.append(
        f"Vertex critic reviewed {len(target_windows)} window(s) "
        f"(total tokens: {total_in} in / {total_out} out)"
    )
    return notes


def resolve_critic_project(project: str = "") -> str:
    """Resolve GCP project ID from explicit argument, environment, or ADC."""
    if project and project.strip():
        return project.strip()
    env_proj = os.environ.get("GOOGLE_CLOUD_PROJECT") or os.environ.get("VERTEX_PROJECT")
    if env_proj and env_proj.strip():
        return env_proj.strip()
    try:
        import google.auth

        _, adc_proj = google.auth.default()
        if adc_proj:
            return str(adc_proj)
    except Exception:
        pass
    raise ValueError(
        "Vertex AI GCP project ID not configured. Pass --critic-project, "
        "set GOOGLE_CLOUD_PROJECT, or configure gcloud Application Default Credentials."
    )


def run_flow_summary_critic(
    sheet_png: Path,
    summary_data: dict[str, Any],
    model_name: str = "gemini-4-neon",
    project: str = "",
    location: str = "global",
) -> dict[str, Any]:
    """Run a single blind Vertex AI pass over a paired Raw + HSV flow summary contact sheet."""
    validate_critic_model(model_name)
    from google import genai
    from google.genai import types

    project_id = resolve_critic_project(project)

    schema: dict[str, Any] = {
        "type": "OBJECT",
        "properties": {
            "summary": {"type": "STRING"},
            "motion_only_elements": {
                "type": "ARRAY",
                "items": {"type": "STRING"},
            },
            "readable_text_in_flow": {
                "type": "ARRAY",
                "items": {"type": "STRING"},
            },
            "per_slot_notes": {
                "type": "ARRAY",
                "items": {
                    "type": "OBJECT",
                    "properties": {
                        "slot": {"type": "INTEGER"},
                        "time_sec": {"type": "NUMBER"},
                        "visible_in_raw": {"type": "STRING"},
                        "visible_in_flow": {"type": "STRING"},
                    },
                    "required": ["slot", "time_sec", "visible_in_raw", "visible_in_flow"],
                },
            },
        },
        "required": ["summary", "motion_only_elements", "readable_text_in_flow", "per_slot_notes"],
    }

    prompt = (
        "You are inspecting a paired chronological video contact sheet.\n"
        "For each numbered slot (#1, #2, ...), the TOP tile is the raw RGB video frame and the BOTTOM tile "
        "is the dense optical-flow map between consecutive frames (HSV color wheel: hue = motion direction, brightness = speed).\n"
        "Your job:\n"
        "1. Compare each raw RGB frame with its HSV optical-flow map.\n"
        "2. Identify any silhouettes, objects, animals, people, or text that are invisible/hidden in raw static or noise "
        "but clearly revealed in the HSV optical flow map.\n"
        "3. Report any readable words/letters revealed in the optical flow in readable_text_in_flow.\n"
        "4. Use concise plain English with '-' instead of em dashes.\n\n"
        f"Slot metadata:\n{json.dumps(summary_data.get('samples', []), indent=2)}"
    )

    client = genai.Client(vertexai=True, project=project_id, location=location)
    resp = client.models.generate_content(
        model=model_name,
        contents=[
            types.Part.from_bytes(data=sheet_png.read_bytes(), mime_type="image/png"),
            prompt,
        ],
        config=types.GenerateContentConfig(
            temperature=0.1,
            max_output_tokens=2048,
            thinking_config=types.ThinkingConfig(thinking_level="LOW"),
            response_mime_type="application/json",
            response_schema=schema,
        ),
    )
    raw = (resp.text or "").strip()
    if not raw:
        raise RuntimeError(f"Empty flow-summary critic response from {model_name}")
    parsed = json.loads(raw)
    usage = getattr(resp, "usage_metadata", None)
    parsed["model"] = model_name
    parsed["input_tokens"] = int(getattr(usage, "prompt_token_count", 0) or 0)
    parsed["output_tokens"] = int(getattr(usage, "candidates_token_count", 0) or 0)
    return parsed
