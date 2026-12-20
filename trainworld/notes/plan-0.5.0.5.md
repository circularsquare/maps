# Plan: beta 0.5.0.5, the Berlin turnback and the player bugs

Kept by the trainworld orchestrator; rewritten in place as things land. First draft 2026-12-19, right after 0.5.0.4 went out;
rewritten 2026-12-20 06:20 by orchestrator 6. The live game is still 0.4.7.4. No date is set. Publishing waits for her yes, as always.

## The aim

The next beta, still not 0.5 replacing live (her 12-17: not until the beta has been out a while with few complaints).
Fix the Berlin turnback, the P1 bugs players reported on 0.5.0.3 and 0.5.0.4, and ship what landed after 0.5.0.4's cut.
Track and speed stay first in GOALS.md.

## What goes in

Every task of the first draft has landed: T-7112 (Berlin turnback, her "nice!! friesnstrasse works"), T-7118 (wider track
keeps its outer joins), T-7121 (saves that went back to the menu), T-6311 (stop edits, closed on her feel test), T-7129 (money
history), T-7117, T-7114, T-7120 (rest T-7180, T-7181), T-6477, T-7113, T-7110, and T-7128 stage 1 (12-20, save level 105).
Also landed 12-20: T-7026, T-7212, T-7194, T-7197, T-7213, T-7208, T-7215, T-7214, T-7163.

| Task | What it does for players | Where it stands |
|---|---|---|
| T-6492 | A platform follows each of its tracks on its own | Astra building; Niigata run passed, report next |
| T-7205 | A track reach tool for checks (no player change) | Astra building, after a diagnosis |
| T-7211 | The move arrows' hover says how far a train can move | Planned and checked; starts when T-7205 frees en.json |
| T-6513 | A hovered ghost can't use up the crash repairs | Planned and checked; after T-7205 and T-6492 |
| T-6479 | Extending from a station's loose end responds at once | Planned and checked; after T-6492 |
| T-7106 | Y terminus holds on five-minute service | Opus planner diagnosing |
| T-6806 | Building a station as quick as on live | Opus planner looking for the added step |
| T-7219 | T-7128 stage 2: single track ways read the stored branch marks | Waits on her OK to the R55 wording (a-2026-12-20-4) |

Not in my hands, P1 on the world-data side: T-6700, T-5959 and the borders tasks T-5548, T-6263, T-6386. They reach the game
only when a data freeze is cut.

## Must before publishing

- 8800 rebuilt at master (started 12-20 06:17) and her playtest; tell her a save made there may not load if T-7128 is reverted.
- A changelog pass over the 59 unpublished items (2 hidden) by Neon, then her review on the board.
- NYC figure diffs owed for T-7005, T-6488, T-7076, T-7078, T-6545 once the US packs are back.
- Release prep as in docs/orchestrator/publish.md: Gemini review by area and a fix round, text and translation sweep, smoke and
  perf_bench on the three saves, a release branch on its freeze, her OK on new strings, her yes.
- Release findings since 0.5.0.4: T-7131 to T-7133 (all P3, none blocks).

## After 0.5.0.5

T-7219 (stage 2 of T-7128), T-7192 and its followers T-7202, T-7203 (wait on her a-2026-12-20-1), T-7198 (her a-2026-12-20-3),
the edit-speed landings T-6558 to T-6567, the loading tasks T-6260, T-6596, T-7065, T-7080. Then the beta exit list plus memory
before 0.5 replaces live.
