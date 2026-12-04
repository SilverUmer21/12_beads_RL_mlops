# Embercourt desktop presentation revision

The desktop pass keeps the original fox PNGs and the plum/copper paper style. It changes the interface and the motion rig in the game client; the rules, trained models, database and AWS infrastructure are unchanged.

## Interface

- Smaller foxes meet the outer screen edges, retaining the artwork’s intended crop.
- Compact dark score panels separate beads left, capture totals and the twelve bead markers. Numbers animate only when they change.
- A serif display face is paired with a bundled, licensed DejaVu Sans subset for controls and instructions.
- The turn panel uses a smaller heading, side emblem, explicit capture/chain guidance, last AI move and turn number. Notifications sit outside that panel.
- Board lines and bead stamps are lighter, with quieter highlights and shadows.

## Fox behavior

The original image is composed with native SVG masks into body, head, near ear and eye layers. The neck underlap covers the interior joint. No replacement fox image was generated.

| Event/state | Reaction |
| --- | --- |
| Waiting | Visible breathing, occasional eye looks and ear flicks |
| Human turn | Attentive head and eye motion |
| AI turn | An alert eye and a considering head loop |
| Ordinary move | A short head follow, triggered by the confirmed board change |
| Capture | Capturing fox lifts and blinks; opposing fox recoils at the same impact |
| Falling behind | The waiting fox settles into a lower pose |
| Win/loss | Winning fox stays alert; losing fox settles lower |
| Replay | Resting ambience; capture effects follow replay moves |

Capture blink duration remains 1,500 ms with 140 ms impact delay. The input barrier remains 600 ms. A new capture cancels prior eye/head reactions rather than stacking them. Restart and reduced motion cancel event effects. The ambient preference and operating-system reduced-motion preference remain effective.

## Review and validation

Visually inspected inside real 1366 × 768, 1440 × 900 and 1920 × 1080 iframe viewports using the managed browser. Played a live local API capture exchange and a two-jump engine fixture; checked score changes, automatic bead selection, chain guidance, AI thinking, Settings, restart confirmation and final-result states. Reworked the head masks after visible jaw seams appeared in the first pass.

Local checks: 32 Python tests covering API/engine/serving and 13 JavaScript flow/motion checks passed. Static asset hashes and lint passed. The browser review uses a clearly labelled demo opponent, not the trained champion.

CI also exposed a fresh dependency incompatibility: OpenTelemetry 1.46 changed `get_logger` to keyword-only optional arguments, while the pinned FastAPI 0.165 calls it positionally. Reproduced the HTTP failure in an isolated environment and pinned the serving API dependency to 1.45.2. This keeps requests working without disabling telemetry or changing game behavior. Upstream change: https://github.com/open-telemetry/opentelemetry-python/releases/tag/v1.46.0 (breaking change #5934).

Mobile fox placement is intentionally deferred. A compact fallback keeps the changed score markup usable there; this revision’s visual review targets desktop.

The downloadable HTML is a bounded art-and-motion preview with engine-generated positions. It is not a complete replacement for the production game. Use the real API-backed client for the presentation after integrating this branch.

After changing a script or stylesheet, run `python scripts/update_embercourt_versions.py`; the HTTP regression test verifies those versions against the served bytes.
