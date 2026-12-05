# Embercourt: approved Duel composition

The desktop interface combines Demo 2's Duel layout with Demo 1's Open Court wordmark. The native text/SVG wordmark stays sharp at presentation sizes. Existing paper fox assets and their breathing, ear, eye and capture reactions remain in use.

The board is the central focus. Card-free player labels, team symbols and remaining counts sit above the corresponding fox. An underline and a short instruction identify the active player; the cue follows the AI during its turn. Capture totals, the last AI move and detailed game information remain available in Game. Normal gameplay has no bottom status card. Errors retain an explanatory message and Retry control. Help, New game, Game and Settings retain their existing behavior and keyboard focus treatment.

## Validation

- Inspected the rendered interface at 1366 × 768, 1440 × 900 and 1920 × 1080 using an actual iframe viewport of each size.
- Checked restored local API game, both team symbols, Game statistics and last AI notation.
- Played a two-jump capture fixture: the count decreased after each capture, the moving bead remained selected, and the instruction changed to Keep jumping.
- Triggered a simulated AI failure and checked its explanatory panel and Retry action.
- Played a finishing capture and checked the victory dialog, saved game notice and Play again / See the board controls.
- Existing animation/session JavaScript tests: 13 passed. API/engine tests: 32 passed. Ruff passed.

Local art review uses an explicitly labelled demo opponent. Offline fixtures are generated from the Python engine and cover a bounded set of moves; they are not the trained champion. Production keeps its existing model loader and API. The previously deferred mobile fox composition is outside this desktop pass.
