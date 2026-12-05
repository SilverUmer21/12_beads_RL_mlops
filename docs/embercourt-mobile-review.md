# Embercourt mobile layout

Portrait phones use one small animated AI fox beside the turn hint below the board. The fox never covers playable points. Landscape phones use a board and side-panel composition without decorative foxes. The approved desktop composition keeps both foxes.

Mobile scores are card-free and retain each side's symbol, label, live count and active underline. Help, Game, New game and Settings share one reachable bottom row. Controls have rectangular shapes with 8px corner radii, 44–48px minimum heights, a cream primary action and outlined secondary actions. Menus, replay and restart controls follow the same style.

The mobile interface uses a locally served Latin/punctuation subset of Lato, renamed Embercourt Sans for the modified font. The original crescent serif wordmark stays in use. Scores and turn headings use the bold face; instructions use the regular face at 15px. Source: https://github.com/google/fonts/tree/main/ofl/lato . The SIL OFL license is included with the font files and embedded in standalone exported previews.

## Validation

- Inspected browser iframe viewports at 360 × 640, 390 × 844, 430 × 932 and 844 × 390, plus the unchanged desktop at 1366 × 768.
- Checked small-phone control visibility and board/fox separation, menu text, replay loading, next move and return to the saved match.
- Existing JavaScript animation/session tests passed (13). API tests passed (3), including asset serving, content-versioned entry points and complete-game save/replay/restore.
- Visual fixtures come from the Python rules engine and use a bounded demo opponent. They are not the production champion. Browser viewport checks do not replace a final check on a physical phone, including its browser chrome and safe-area behavior.
