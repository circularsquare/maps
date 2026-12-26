VERDICT: simplest

1. Replacing the `d.stops` vs `l.stops` comparison in [points.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/points.ts#L118-L121) and [editNote.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/editNote.ts#L105-L112) with the existing pending-line signal in [lineFigures.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/lineFigures.ts#L22) removes a broken derivation from stop lists (which permanently disagrees whenever `line_fwd_stops !== line_stops`, [clockDemand.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockDemand.ts#L481-L485)) without adding a second model or extra plumbing.
rule: Points and the edit note wait until every running line's full trip calculation (including intercity riders) has finished, then show the new figures; exceptions: none (if demand stops, the last finished score stays or stays a dash; if a solve is refused twice, points follow the kept figures like other panels — keep).

2. edit time ok
Both [points.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/points.ts#L118-L121) and [editNote.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/editNote.ts#L105-L112) drop an O(lines × stops) loop for an O(1) `.size` check. Re-arming the 8 s `NO_SOLVE_MS` timer in [lineFigures.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/lineFigures.ts#L128-L130) runs no per-edit or whole-world work.

3. derived state: none
No new cache, table, or copy is added; the plan deletes a broken derived stop-list check and reads existing signals (`linesCalculating`/`linesPending`, `demandStopped`).

4. visible: as asked
Matches T-7865's goal in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L227-L229): games with `line_fwd_stops !== line_stops` get their points, leaderboard submission, and edit note instead of staying stuck on `–` / `"calculating trips…"`. No unasked UI or strings.

5. limits: ok
No fixed speed/memory thresholds, no removed penalties or test limits, and no track rules touched.

6. gaps: two small fixes needed in [T-7865-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7865-plan.md)
   - **Use `linesCalculating` (once T-7857 lands) and fix the inaccurate `editNote.ts` claim (plan lines 58, 63-64):** Plan line 64 claims *"Don't use `linesCalculating`: it would hold the note to the whole solve."* On master, [editNote.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/editNote.ts#L219-L224) already gates on `demandUpdating` (`updating`) and `finalWorld < editWorld`, both of which already hold the note until the whole solve's `publish()` lands. Reading `linesCalculating.value.size` in both `scoreSettled` (placed after the `"idle"` return) and `editNote.ts` makes the full-intercity invariant explicit in both places with zero extra delay.
   - **Cross-game stop condition on `NO_SOLVE_MS` (plan line 67):** Stopping only when `world.version < w.version` can collide if a newly loaded game's `world.version` is already `>= w.version` (e.g. `w.version === 1`). Capture `gameStamp.peek()` (as [editNote.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/editNote.ts#L238-L241) does) or check `!since.size` to stop timers from a previous game cleanly.
   - All other claims verified: [demandLayers.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/demandLayers.ts#L54-L57) (`stretchDay`), [account.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/account.ts#L472-L473), [demandFeed.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/demandFeed.ts#L35-L38), [ui-panels.md](file:///C:/Users/anita/projects/maps/trainworld/docs/ui-panels.md#L1043-L1044), Melbourne save exists, and typecheck + 1 `play.mjs` run on builder's Vite fits the App logic budget row ([CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L118)) and [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py).

## Brief questions settled

- **`linesPending` vs `linesCalculating` for points:** Use **`linesCalculating`** (after T-7857 lands). At a local/city result (`publishCluster`, `c.local && !s.endLocal`), `demandUpdating` is still `true` and `finalWorld < networkWorld` ([demandClientPublish.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t7857/trainworld/app/src/workers/demandClientPublish.ts#L723), [demandClientPublish.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t7857/trainworld/app/src/workers/demandClientPublish.ts#L278-L300)), so `scoreSettled` already stays `null` until the whole solve's `publish()` lands and `moneyCaughtUp` catches up (no partial total, no flicker). Reading `linesCalculating` makes that guarantee explicit in `scoreSettled` itself at zero cost (`linesCalculating` returns `linesPending` directly when `linesOwed` is empty, [lineFigures.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t7857/trainworld/app/src/game/lineFigures.ts#L21-L24)).
- **Can any line keep `linesPending` or `linesCalculating` non-empty for good?** **No**, once Plan Step 3 fixes the `NO_SOLVE_MS` timer giving up during an active solve/pause-hold. Every entry in `linesPending` and `linesOwed` is cleared together by `settleAll(at)` ([lineFigures.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t7857/trainworld/app/src/game/lineFigures.ts#L59)) when `finalWorld` advances (`publish`, `keepLast`, `settleIdle`, or `key === lastKey` in [demandClient.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClient.ts#L643-L647)), when `NO_SOLVE_MS` fires with `networkWorld < w.version`, when `demandStopped` fires, or when a new game loads (`loading`).
- **Does the score sent to leaderboards ever go out on a partial result?** **No.** [account.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/account.ts#L472-L473) (`figures()`, the sole caller feeding `PUT trainworld/score/${e.id}` at line 530-542) returns `null` whenever `scoreSettled.peek()` is `null`, which requires `!demandUpdating`, `!demandHeld`, `finalWorld >= net`, `dv?.final`, `moneyCaughtUp`, `!demandStopped`, and `linesCalculating.size === 0`. (The one accepted edge case named in plan line 71-72 is `keepLast` after two refused solves, where `keepLast` intentionally settles `finalWorld` and `demandUpdating` onto the kept figures.)

## Goals

goals: none further away

CHECK: PASS WITH FIXES
