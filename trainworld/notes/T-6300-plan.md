# T-6300 plan: a line alert at each legacy turnback, and the after-load retry

**Mid-build call 12-12 (orchestrator 17, from the Opus review artifacts/trainworld/claude-reviews/t6300.md):** the app retries the lines in the sim's `mend.retries` list, sent in the `loaded` message as `retryLegacy: number[]`; `retry_legacy_due()`, the `lineStats` filter and the `from !== "new"` gate go. The hover reads "No crossover fits, so trains use v0.4 turning, with no extra wait. A newer version of the game may try again." (her "v0.4 turning").

**Her 12-12 evening (orchestrator 13), on the mark:** "i dont want the gray row to take up additional vertical space. also want it to be pretty lowkey". The alert takes no new row or line of height in the panel, and reads quieter than a broken-line alert: the builder shows her a screenshot of its look before landing.

Revised 12-12, third time, for her 12-12 design change: the mark is a line alert (red, like other line alerts), not a grey row; no Build crossover button; no load notice; the app sends T-6299's `retry_legacy` for each such line once the game shows. Still folded from Neon's check: `i18n/context.json` with `checks/i18n.mjs`, no `--help`. Deleted this round: the `buildTurnback` op and all its wiring (`protocolEdits`, `clockEdits`, `editTraits` `BUILD`, `editCap`, `LINE_PATH_OPS`, `CLEAR_BAD_OPS`, `afterEditSound`), the button, its notices and reused strings, the load notice (`load_legacy`, `legacyTurnNoticePending`, the `ToolNotes` and `clockClient` changes and its string), the grey row and the D6 wording section.

Written 12-12 against master eaddfabb4, read only; nothing was run. The second of two landings for one rule (D6:
"A loaded line whose end has no room for a crossover turns at the last stop without one or added delay, under an
alert; every load retries the crossover."). The first, notes/T-6299-plan.md, stores the ends, sets them only at load,
and adds the sim calls this one uses: `line_legacy_ends(id)`, `retry_legacy(line)`. **Launch after it lands.** Paths
start at `trainworld/app/src/`.

## Simplest model and invariant
- **One source:** the panel shows exactly the stored ends the sim reports (`line_legacy_ends`, read with the line's
  other heavy fields only when the line changed). Nothing in the app works out where a line turns.
- **One alert per end**, the panel's `Alert` as the repeated-track alert uses it on a running line.
- **One retry pass per load:** after the game shows, one quiet `retryLegacy` edit per line holding an end, in line
  order through the ordinary edit queue, so a player's edit waits for at most one line.
- **Invariant:** a line shows one turnback alert per stored legacy end and no other; after any edit or retry the
  alerts follow the sim's next read of the line.
- **No load notice:** every such line carries its own alert, and a notice would come back on every load (the ends
  stay until a retry succeeds) or need a "shown once" record. The stopped-lines notice still covers lines that stop.
- **Not chosen:** a map mark (comes with T-6301, direction and crossover marks); listing these lines in the trouble
  list (they run, and an old save would fill it).

## Changes
- **workers/stateRowsParts.ts** `readHeavy` reads `legacyEnds: [...a.line_legacy_ends(id)]`; `Heavy` and `lineRowOf`
  carry it. **workers/protocolState.ts** and **game/types.ts** `LineStats.legacyEnds: number[]` (beside `endTurns`);
  **workers/clockSnapshot.ts** copies it as it copies `endTurns`; **workers/clockPatchLines.test.ts** fixture adds `[]`.
- **ui/inspector/LineInspector.tsx:** for each `st.legacyEnds` station, beside the repeated-track alert:
  `<ul class="alerts"><Alert tip={legacyTurnTip}>{legacyTurn}</Alert></ul>`. Not shown on a broken line.
- **The retry:** **workers/protocolEdits.ts** `{ op: "retryLegacy"; line: number }`; **workers/clockEdits.ts**
  `case "retryLegacy": return { r: a.retry_legacy(op.line) }`; **workers/editTraits.ts** traits as
  `finalizeLineCrossovers`'s without `buys` (a final sim edit that charges nothing). **workers/clockMain.ts** adds
  `retryLegacy: boolean` to the `loaded` message, false on a rebuilt model or a Community view (the guards
  `load_stopped` has); **game/legacyRetry.ts** (new, started where `startBuildSounds` is) waits for `startup` to reach
  "ready" after such a load, then sends `edit({ op: "retryLegacy", line }, true, true)` for each line whose
  `legacyEnds` is not empty, one at a time; a refusal is silent (nothing changed).
- **i18n/messages/en.json** the two new keys below, with a note for each in **i18n/context.json**; other languages
  follow docs/localization.md "Translating" (the orchestrator's pass), never by hand.
- **docs/ui-panels.md** the line panel's alerts paragraph (this alert, its hover, when it shows); docs/text-style.md
  needs nothing ("turn back" is hers).

## Readers, from a search (file:line on master)
| Thing | Readers | Owner |
|---|---|---|
| `endTurns` (the field to copy) | workers/stateRowsParts.ts:134, :311, :626; workers/protocolState.ts:367; game/types.ts:332; workers/clockSnapshot.ts:550; workers/clockPatchLines.test.ts:61; map/reversalMarks.ts:63; game/turnedLine.ts:13-15; ui/inspector/LineInspector.tsx:229 | workers/stateRowsParts.ts `readHeavy` |
| line alerts (the pattern) | ui/inspector/LineInspector.tsx:1053-1062 (broken, repeated track); ui/widgets.tsx:255-261 (`Alert`) | ui/inspector/LineInspector.tsx |
| a final sim edit's op and traits (the pattern) | workers/editTraits.ts:135 (`finalizeLineCrossovers`); workers/clockEdits.ts; game/world.ts:217, :246 (sent quietly) | workers/clockEdits.ts |
| load guards | workers/clockMain.ts:791-796 (`isView`, `reason === "rebuilt"`) | workers/clockMain.ts |
| strings | i18n/context.json:1426 (a note's shape) | i18n |

## Strings (drafted for her review; old -> new)
- new `lineInspector.legacyTurn`: (none) -> "Trains turn back at {station} without a crossover."
- new `lineInspector.legacyTurnTip` (its hover): (none) -> "No crossover fit there, so trains turn back the old v0.4
  way, with no extra wait. The game tries again each time it loads."
- reused, unchanged: `issues.noRoomForTurnback` "No room for a turnback crossover at {station}." (the stop-edit
  refusal), `lineInspector.brokenNoTurn`, `toolNotes.turnbackLoadNotice`.
- Dropped from the last draft: `toolNotes.legacyTurnLoadNotice`, and the reuse of `crossovers.buildAction`,
  `crossovers.built`, `issues.moneyBuild`.

## What the player will see
1. **The line's panel**, for a line that turns back without a crossover, shows under its name and length a red alert
   like other line alerts: "Trains turn back at Seoul without a crossover." Hover: "No crossover fit there, so trains
   turn back the old v0.4 way, with no extra wait. The game tries again each time it loads." A line turning this way
   at both ends has two alerts. There is no button.
2. **No notice at load.** An old save opens as T-6299 says; the alerts are the only sign, in each line's panel.
3. **Each load, once the game shows,** the game quietly tries those ends again, one line at a time (guessed 1-2 s a
   line). Where a crossover now fits, it is laid, free and built, the line turns on it, and its alert goes, with no
   notice; Undo does not take it back. An edit made meanwhile waits for at most the line being tried.
4. **Stop clicks** never add an alert: a click that would make a new end with no room is refused as today ("No room
   for a turnback crossover at Seoul."). The alert goes by itself when that station stops being the line's end.
5. Nothing on the map changes (a map mark comes with T-6301); the trouble list does not list these lines.
6. Changelog (the closest area, the line panel's): "A line that turns back without a crossover shows an alert in its
   panel, naming the station."
- A big design (a rule players reason about): the orchestrator files the ack with T-6299's.

## Edit time and derived state
- One more getter per changed line in the heavy read (a vector of at most 2); nothing per frame, nothing per preview.
- After a load, one `retryLegacy` edit per such line; its seconds are T-6299's report.
- Derived state: none in the app.

## Done commands (allowlist-checked 12-12)
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm` (the tree's WASM, for the new sim calls)
- `npm run check --prefix trainworld/app`; `node trainworld/checks/i18n.mjs`
- One game run in the tree's own Vite: `node trainworld/checks/play.mjs` (how-to at its top) on the held save that
  T-6299's report shows with a legacy line, the smallest of day-324, day-212, then Korea
  (`artifacts/trainworld/scratch/t6179/fetched/`, `.../t6243/fetched/`): after it shows, read that the retry edits were
  answered, open that line, one screenshot of its alert.
- `venv/Scripts/python.exe trainworld/tools/changelog.py add ...` (flags in its `main()`);
  `node trainworld/checks/gates.mjs --change feature`
- Budget: "UI, text, CSS" plus "App logic": typecheck, 1 screenshot, 1 game run; no benchmarks.

## Stop rules
- The tree's WASM lacks `line_legacy_ends` or `retry_legacy`: T-6299 has not landed; stop.
- The game run shows no alert on a line T-6299's report lists with a legacy end that its retry did not clear, or the
  retry edits land on the undo stack: stop and report what was seen.

## Production files
- trainworld/app/src/workers/stateRowsParts.ts#readHeavy#Heavy#lineRowOf
- trainworld/app/src/workers/protocolState.ts, trainworld/app/src/game/types.ts#LineStats
- trainworld/app/src/workers/clockSnapshot.ts, trainworld/app/src/workers/clockPatchLines.test.ts
- trainworld/app/src/workers/protocolEdits.ts#EditOp, trainworld/app/src/workers/clockEdits.ts, trainworld/app/src/workers/editTraits.ts#TRAITS
- trainworld/app/src/workers/clockMain.ts, trainworld/app/src/game/legacyRetry.ts#*
- trainworld/app/src/ui/inspector/LineInspector.tsx
- trainworld/app/src/i18n/messages/en.json, trainworld/app/src/i18n/context.json, trainworld/docs/ui-panels.md

## Estimate and builder
About 11 small app edits copying two patterns (`endTurns`, the repeated-track alert), one small op and a load-time
loop, a WASM build and one game run: **about 60 min of one agent. Builder: Opus** (app/UI).

VERDICT: simplest
