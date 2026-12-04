# Embercourt UI review

The local theme preserves the approved plum/copper artwork and makes the board the
main focus. The complete Alquerque graph follows the existing rules engine.

## Completed

- Refined paper buttons, book/gear icons, bead shadows, spacing and touch targets.
- New Game and How to Play remain directly accessible. Game contains replay,
  leaderboard/name, move history, evaluation and the existing API/GitHub links.
  Settings contains side, opponent, ambient motion and sound preferences.
- Live bead counts, last AI move, mandatory-capture highlights and a plain-language
  chained-capture hint. Loading and connection errors keep recovery controls visible.
- Native win/loss/draw dialogs, inspect-board and view-result actions, restart/side
  confirmation, saved-game restoration, replay navigation and return to the active game.
- Confirmed moves save locally. Preferences survive refresh. Replay cannot overwrite
  the saved match. Invalid saved histories offer a new-game recovery.
- Rapid moves and Retry clicks are guarded. Starting a new game discards stale
  responses and cancels pending effects.

## Capture and fox timing

The capturing side's fox blinks. The left fox represents the human; the right fox
represents the AI, including when the human chooses Moon.

| Event | Timing from the confirmed move |
| --- | --- |
| Bead jump | 0–280 ms |
| Jump impact, start elimination and blink | 140 ms |
| Opposing bead disappears | 140–440 ms |
| Small body reaction returns to rest | 140–600 ms |
| Longer fox blink returns to rest | 140–1,640 ms (1.5 s blink) |

Every jump in a capture chain has its own reaction. Quiet moves do not blink.
The longer blink continues after input unlocks at the existing 600 ms mark. A new
capture restarts that fox's blink without stacking eye animations.
Breathing and occasional ear flicks remain ambient; their phases are not reset by
captures. Device reduced-motion and the in-game switch suppress motion immediately.
The original fox PNGs are unchanged. Native SVG masks and eye overlays provide motion.

## Validation

| Check | Result |
| --- | --- |
| Python suite | 49 passed; 3 model/RL-dependent checks or modules skipped |
| JavaScript flow and motion contracts | 11 passed |
| Ruff, JavaScript syntax, diff checks | Passed |
| Wheel | Built; packaged runtime files compared byte-for-byte with source |
| Browser | Desktop, 390×844 portrait and 844×390 landscape inspected |
| Interactions | Moves, AI capture/counts, double tap, chain/chain restoration, restart cancel, side switch, preferences, help, replay/return, win/loss/draw and Retry |
| Animation exports | Verified 12 s idle loops, 1,640 ms fox reaction exports (140 ms impact + 1.5 s blink), 300 ms elimination sprites; inspected render frames |

The browser's live local API uses the real engine and a clearly labelled heuristic
demo opponent. API integration tests finish a legal game, record it, read the replay,
restore a middle position, check leaderboard data and reject invalid histories.
Result/error visual fixtures are generated from the engine in a separate offline
review. They are not injected into production routes.

## Review files

Open `Embercourt-Preview.html` for the offline capture scene. It contains 1,427 prepared
states and is intentionally bounded. `?opening=1` shows the normal 24-bead opening;
`?case=chain`, `win`, `loss`, `draw` or `retry` selects a review scenario.
`Embercourt-Review.html` adds device-size controls. Keep it beside the preview.
Offline replay game #1 is a generated sample, and offline result saves are simulated.
`Embercourt-Capture-Sync.mp4` is a rendered animation study, not a screen recording.

## Pre-release checkpoint

This report records the local review before the first Embercourt production
deployment. The baseline was main at `416f51873b3593ab950038351bb9fc66282bb3e5`.

Before release, run the complete existing CI/container/model gates with Torch,
Gymnasium and the real champion bundle, then exercise both AI modes, saved matches
and named results against the staging backend. Review the final visuals before
promoting the image through the existing AWS deployment workflow. The engine,
inference endpoints, model selection and database schema are unchanged.
