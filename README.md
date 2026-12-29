# Motion Audit

Fast, domain-agnostic native-FPS video and motion defect evaluation engine.

Motion Audit catches temporal rendering, animation, UI, and camera defects that single screenshots and 1-FPS VLM video ingestion miss:

- Freeze frames, duplicate frame drops, and variable-frame-rate timestamp gaps
- Localized A-B-A flicker and Z-fighting (including 1 px alternating-phase seams and isoluminant chroma flicker)
- Mid-motion object teleports and animation snaps
- Camera jitter and stutter bursts
- 1-frame UI pop-ins and sudden layout jumps
- Stuck static or translucent screen-space overlays over moving scenes
- Automatic intentional hard-cut filtering so shot changes do not trigger false alarms

## Install

```bash
uv sync --extra dev
```

## CLI Usage

Deterministic mode (fast CPU-only signals + annotated evidence pack, zero LLM tokens):

```bash
uv run motion-audit analyze path/to/video.mp4 --out reports/run1
```

With optional Vertex AI VLM critic pass on flagged windows:

```bash
uv run motion-audit analyze path/to/video.mp4 --out reports/run1 --critic vertex
```

Timeline HSV optical-flow contact sheet (reveals smooth kinetic layers and motion-only shapes/text across the whole video):

```bash
uv run motion-audit flow-summary path/to/video.mp4 --out reports/flow1 --samples 12 [--critic vertex]
```

Evaluate corpus diffs (churn + severity saturation) or score against an external labels file:

```bash
uv run motion-audit eval --reports reports/v3 --before reports/v2 [--labels ~/.local/share/motion-audit/labels.json]
```

Key options:

- `--out DIR`: output directory for `report.json`, `report.md`, `report.html`, and `evidence/`
- `--top-k N`: maximum ranked anomaly windows (default `10`)
- `--max-fps FPS`: optional analysis FPS cap (default: native FPS)
- `--analysis-width PX`: width for dense DIS optical flow (default `480`; lag-1/lag-2 diffs always run at full native resolution)
- `--dis-preset {ultrafast,fast,medium}`: OpenCV DIS optical flow preset (default `fast`)
- `--flow-viz {magnitude,hsv}`: optical flow heatmap style - magnitude+vectors or HSV direction wheel (default `magnitude`)
- `--ignore-box x1,y1,x2,y2`: repeatable normalized ROI box to ignore (useful for permanent HUD elements)
- `--no-slowmo`: skip 0.25x slow-motion `.mp4` clip generation
- `--no-spotlight`: disable ROI darkening spotlight on contact grids
- `--critic {none,vertex}`: optional VLM critic pass (default `none`)
- `--critic-model MODEL`: primary Vertex AI critic model (default `gemini-4-neon`)
- `--triage-model MODEL`: fast Vertex AI triage model (default `gemini-helium`)

## Architecture

1. **Stage 1 - Native-FPS Temporal Signal Engine:** Sequential `PyAV` decoding with exact presentation timestamps (`pts * time_base`), full-resolution lag-1/lag-2 luminance + chroma differencing pooled to spatial tiles (preserving 1 px alternating flicker), always-on low-res dense `DIS` optical flow with RANSAC global camera decomposition, motion-compensated + occlusion-masked stability scoring, screen-space gradient persistence for translucent stuck overlays, and per-shot rolling Median/MAD thresholding reset at hard cuts.
2. **Stage 2 - Motion-Annotated Visual Evidence:** For each top-K window, generates a chronological 2x3 contact grid with gutter frame numbers and timestamps, a full-frame boxed context image, an aligned amplified diff + optical flow heatmap strip, a 0.25x cropped slow-motion `.mp4`, plus `report.json`, `report.md`, and self-contained `report.html`.
3. **Stage 3 - Pluggable VLM Critic:** Sends only the flagged contact grid, context image, and measured JSON signals to Vertex AI to confirm or contextualize defects without silently dropping deterministic findings.

## Running Tests

```bash
uv run pytest
```
