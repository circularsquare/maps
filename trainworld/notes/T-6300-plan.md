# T-6300 plan: the line panel names each legacy turnback and offers Build crossover

Revised 12-12 for Fable's review (artifacts/trainworld/claude-reviews/t6299-design-fable.md) and Neon's check (notes/T-6300-check.md): Build crossover is its own charged op, out of `TURNBACK_OPS`, paying or refusing in one step with one undo (Fable 3, Neon's two-Undo note); a plain row, not a red alert, with D6's "marked" put to her below (Fable 5); `i18n/context.json`, `LINE_PATH_OPS` and the `ToolNotes` effect deps added (Neon); no `--help`; hover reworded so it stays true after the track changes.

Written 12-12 against master eaddfabb4, read only; nothing was run. The second of two landings for one rule (D6); the
first, notes/T-6299-plan.md, stores the fact, makes the router and checks read it, sets and clears it by outcome in
`lay_line` (old saves at load and every stop edit alike, so it also does T-6300's "a line still runs") and adds the
sim calls this one uses: `line_legacy_ends(id)`, `build_turnback(line, station)`, `load_legacy()`. **Launch after it
lands.** Paths start at `trainworld/app/src/`.

## Simplest model and invariant
- **One source:** the panel shows exactly the stored ends the sim reports (`line_legacy_ends`, read with the line's
  other heavy fields only when the line changed). Nothing in the app works out where a line turns.
- **One action, one step:** Build crossover sends `buildTurnback`, which the sim lays built and charges in one undoable
  edit, or refuses with nothing changed (no room, or not enough money). It is not in `TURNBACK_OPS`, so no
  `finalizeLineCrossovers` follows, nothing waits in blueprint, and Edit stops changes nothing about it.
- **Invariant:** a line shows one "turns back without a crossover" row per stored legacy end and no other; after any
  edit the rows follow the sim's next read of the line.
- **Not chosen:** a map mark at the end (T-6301 decides when crossover marks show; see "D6 wording for Anita");
  listing these lines in the trouble list (they run, and an old save would fill it); a "Build crossovers on all lines"
  action (her ask first: it would spend money on many lines at once).

## Changes
- **workers/stateRowsParts.ts** `readHeavy` reads `legacyEnds: [...a.line_legacy_ends(id)]`; `Heavy` and `lineRowOf`
  carry it. **workers/protocolState.ts** and **game/types.ts** `LineStats.legacyEnds: number[]` (beside `endTurns`);
  **workers/clockSnapshot.ts** copies it as it copies `endTurns`; **workers/clockPatchLines.test.ts** fixture adds `[]`.
- **workers/protocolEdits.ts** `{ op: "buildTurnback"; line: number; station: number }`; **workers/clockEdits.ts**
  `case "buildTurnback": return { r: a.build_turnback(op.line, op.station) }`; **workers/editTraits.ts** `BUILD` (as
  `finalizeLineCrossovers`, so a money refusal reads as building); **game/editCap.ts** beside `sortStops`;
  **workers/clockWord.ts** `LINE_PATH_OPS` gains it (the line path ahead updates with the new crossover, as
  `dropCrossover`); **game/world.ts** `CLEAR_BAD_OPS` gains it; **map/buildSound.ts** `afterEditSound` plays
  "construct" when `a.ok && a.charge > 0`, else "pop" on ok (as `stationUpgrade`).
- **ui/inspector/LineInspector.tsx:** for each `st.legacyEnds` station, under the sub-header where the broken alerts
  sit, a plain row (the panel's `rows` list, as `LoopDirection` sits in; not an `Alert`) with the row text and hover
  below, and a `btn text mini` "Build crossover" sending `buildTurnback` through `edit(.., "click")` as
  BusInspector's BRT build does; on ok with `a.charge > 0`, the `crossovers.built` notice with count 1 and that price.
  Refusals are worded by `edit` as every edit's are. Not shown on a broken line (its own alert says why).
- **Load notice:** `workers/clockMain.ts` reads `load_legacy()` beside `load_stopped()` (same guards: not on a rebuilt
  model or a Community view) into the `loaded` message (**workers/protocolState.ts**); **workers/clockClient.ts** keeps
  it pending as `pendingTurnback` is kept; **game/ui.ts** signal `legacyTurnNoticePending`; **ui/ToolNotes.tsx** shows
  it after the stopped-lines and links notices, the same `ask` with `lines` and Close, and adds the signal's value to
  the `useEffect` deps (`stoppedLinks` is missing there today too; add it).
- **i18n/messages/en.json** the three new keys below, with a note for each in **i18n/context.json** (checks/i18n.mjs
  fails without); other languages follow docs/localization.md "Translating" (the orchestrator's pass), never by hand.
- **docs/ui-panels.md** the line panel's rows paragraph (the row, its hover, the button, when it shows) and the load
  notices; docs/text-style.md needs nothing ("turn back" is hers).

## Readers, from a search (file:line on master)
| Thing | Readers | Owner |
|---|---|---|
| `endTurns` (the field to copy) | workers/stateRowsParts.ts:134, :311, :626; workers/protocolState.ts:367; game/types.ts:332; workers/clockSnapshot.ts:550; workers/clockPatchLines.test.ts:61; map/reversalMarks.ts:63; game/turnedLine.ts:13-15; ui/inspector/LineInspector.tsx:229 | workers/stateRowsParts.ts `readHeavy` |
| op lists the new op joins | workers/editTraits.ts:135 (`BUILD`); game/editCap.ts:117; workers/clockWord.ts:28 (`LINE_PATH_OPS`); game/world.ts:61-63 (`CLEAR_BAD_OPS`; not `TURNBACK_OPS` :55-59); map/buildSound.ts:50-82 (`afterEditSound`; not `soundOf` :33, since it can refuse) | workers/clockEdits.ts |
| a panel build button (the pattern) | ui/inspector/BusInspector.tsx:389-390; ui/Blueprint.tsx:222-223 | the panel |
| `load_stopped` notice | workers/clockMain.ts:795; workers/protocolState.ts:871; workers/clockClient.ts:633, :1029-1031, :1208-1209; game/ui.ts:393; ui/ToolNotes.tsx:219-258 | ui/ToolNotes.tsx |
| broken alerts block | ui/inspector/LineInspector.tsx:29-35, :1053-1058 | ui/inspector/LineInspector.tsx |
| strings reused | i18n/messages/en.json:1304 (`issues.moneyBuild`), :3646 (`issues.noRoomForTurnback`), :3648 (`crossovers.built`), :3654 (`crossovers.buildAction`); i18n/context.json:1426 (a note's shape) | i18n |

## Strings (drafted for her review; old -> new)
- new `lineInspector.legacyTurn`: (none) -> "Trains turn back at {station} without a crossover."
- new `lineInspector.legacyTurnTip` (its hover): (none) -> "They wait the usual turnaround and leave on the other
  track, as in v0.4."
- new `toolNotes.legacyTurnLoadNotice`: (none) -> "These lines had no room for a crossover at an end, so their trains
  turn back there without one, as in v0.4."
- reused `crossovers.buildAction` (count 1): "Build crossover"
- reused `crossovers.built` (count 1): "Built 1 crossover for {price}"
- reused `issues.noRoomForTurnback`: "No room for a turnback crossover at {station}."
- reused `issues.moneyBuild`: "Not enough money to build this. It costs {cost}."
- The first draft's hover said "No crossover fits there", which turns false once room is made or a crossover is drawn
  there; this one says only what happens. Unchanged and still true for lines the rule cannot save:
  `lineInspector.brokenNoTurn`, `toolNotes.turnbackLoadNotice`.

## What the player will see
1. **An old 0.4 save opens** with some line ends that had no room: after it loads, one notice says "These lines had
   no room for a crossover at an end, so their trains turn back there without one, as in v0.4." with those lines below
   it (chip and name, at most as many rows as the stopped-lines notice shows, then "and N more") and Close. Lines that
   could not run at all get today's notice first. Shown once: saved and opened again, no notice.
2. **The line's panel** shows, under its name and length, a plain grey row (not the red alert a broken line has)
   "Trains turn back at Seoul without a crossover." (hover: "They wait the usual turnaround and leave on the other
   track, as in v0.4."), and under it a small "Build crossover" button. A line turning this way at both ends has two
   rows, each with its own button.
3. **Clicking Build crossover** tries again to fit a crossover at that station, on the track as it is now, with
   Auto-build crossovers on or off. If one fits: it is built and paid at once ("Built 1 crossover for $1.2M"), the line
   turns on it, and the row goes; one Undo takes it all back, money included. If one is already there (the player drew
   it): the line turns on it at no charge and the row goes, with no notice. If one fits but cash is short: "Not enough
   money to build this. It costs $1.2M." and nothing changes. If none fits: "No room for a turnback crossover at
   Seoul." and nothing changes. Unlike other crossovers the game lays, it is never left as a blueprint, inside Edit
   stops or out.
4. **A stop click** that made a new end with no room (taken since T-6299) shows the same row at once.
5. **The row goes by itself** when that station stops being the line's end, or at the line's next stop edit if a
   crossover then fits there or is already there. A track edit alone leaves it.
6. Nothing on the map changes; the trouble list does not list these lines.
7. Changelog (the closest area, the line panel's): "The line panel names each station where trains turn back without
   a crossover, with a Build crossover button."
- A big design (a new control, a rule players reason about): the orchestrator files the ack with T-6299's.

## D6 wording for Anita
D6 says "marked", and the assessment she agreed to said "a small mark on those ends". This plan marks them in the
line panel only, so the rule would read (one sentence, 30 words): "Where no crossover fits at a line's end, trains turn
at the last stop without one and without added delay; its line panel says so, with a Build crossover button."
- A small map mark at that end comes with T-6301 (direction and crossover marks), not in this landing.

## Edit time and derived state
- One more getter per changed line in the heavy read (a vector of at most 2); nothing per frame, nothing per preview.
- Derived state: none in the app.

## Done commands (allowlist-checked 12-12)
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm` (the tree's WASM, for the new sim calls)
- `npm run check --prefix trainworld/app`; `node trainworld/checks/i18n.mjs`
- One game run in the tree's own Vite: `node trainworld/checks/play.mjs` (how-to at its top) on the held save that
  T-6299's report shows with a legacy line, the smallest of day-324, day-212, then Korea
  (`artifacts/trainworld/scratch/t6179/fetched/`, `.../t6243/fetched/`): open that line, one screenshot of the rows and
  button, click Build crossover, read the answer (the refusal text, or the built notice and the row gone, then Undo
  and the row back).
- `venv/Scripts/python.exe trainworld/tools/changelog.py add ...` (flags in its `main()`);
  `node trainworld/checks/gates.mjs --change feature`
- Budget: "UI, text, CSS" plus "App logic": typecheck, 1 screenshot, 1 game run; no benchmarks.

## Stop rules
- The tree's WASM lacks `line_legacy_ends`, `build_turnback` or `load_legacy`: T-6299 has not landed; stop.
- The game run shows no row on a line T-6299's report lists with a legacy end, or the button's answer differs from
  the sim test `t6300_build_turnback_pays_or_refuses`'s, or the click leaves a blueprint crossover: stop and report
  what was seen.

## Production files
- trainworld/app/src/workers/stateRowsParts.ts#readHeavy#Heavy#lineRowOf
- trainworld/app/src/workers/protocolState.ts, trainworld/app/src/game/types.ts#LineStats
- trainworld/app/src/workers/clockSnapshot.ts, trainworld/app/src/workers/clockPatchLines.test.ts
- trainworld/app/src/workers/protocolEdits.ts#EditOp, trainworld/app/src/workers/clockEdits.ts, trainworld/app/src/workers/editTraits.ts#TRAITS
- trainworld/app/src/game/editCap.ts, trainworld/app/src/game/world.ts#CLEAR_BAD_OPS, trainworld/app/src/workers/clockWord.ts#LINE_PATH_OPS, trainworld/app/src/map/buildSound.ts#afterEditSound
- trainworld/app/src/ui/inspector/LineInspector.tsx
- trainworld/app/src/workers/clockMain.ts, trainworld/app/src/workers/clockClient.ts, trainworld/app/src/game/ui.ts, trainworld/app/src/ui/ToolNotes.tsx#ToolNotes
- trainworld/app/src/i18n/messages/en.json, trainworld/app/src/i18n/context.json, trainworld/docs/ui-panels.md

## Estimate and builder
About 16 small app edits copying three patterns (`endTurns`, a panel build button, the stopped-lines notice), a WASM
build and one game run: **about 75 min of one agent. Builder: Opus** (app/UI).

VERDICT: simplest
