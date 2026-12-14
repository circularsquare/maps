# T-6305 plan: one card, once, says what the load changed on an old save's lines (with T-6366's row designed in)

**Her 12-13 ~19:20 on the card:** "6305 text looks good. though we should also list all the lines of each case that get broken ... like as bullets, i think would make the mot sense". So each row lists its lines by name as bullets under it (the existing "and N more lines" string only if a list is very long). Text acknowledged.

**Call mid-build (orchestrator 18, 12-13, after notes/T-6305-diag.md):** fix the empty list in the sim's `MendOut`, not the app. (a) Every line that ends the load not running goes in the "stopped running" row, whatever stopped it (today only lines from `old` are named; T-6337's cause A partway reversals are not). (b) A line mended on its existing track with no new pieces gets no row and no new string: nothing on the map changed that the player owns, and a row for it would be unasked text. Lines given new pieces stay in "got free crossovers", one-way and v0.4 turning rows as planned. Check per the diagnosis: a throwaway ignored test loading day-212 prints `load_mended()`, `load_changes()` and the broken lines, then one browser read with `--full`. The 26 I5 lines on day-212 are a separate check false alarm (T-6405 family): note them, don't chase them here.

**Call before launch (orchestrator 13, 12-13, her answer on a-2026-12-13-88: "i think one box makes sense, these are asking for basically the same thing right?"):** the legacy stations question ("Redraw them for free?") moves into this card as a row with a Redraw all button, so an old save opens with one box, not two. The separate legacy stations box goes.

**A big design** (it adds a card players see, the confirmation look): the orchestrator files the ack.

Written 12-13 against master b0184366a, read only; nothing was run. Source: Fable's v0.5 assessment
(artifacts/trainworld/claude-reviews/v05-assessment-2026-12-12.md, "a 'what changed' card the first time a 0.4 save
opens"), her 12-12 "yeah this would be nice to have"; T-6366 (her 12-12: "flag any old line that comes out more than
about 5% longer after a save is converted. can go in the same like conversion flag thing"); T-6299 and T-6300 (D6,
landed). Paths under `trainworld/` unless they start with `artifacts/`.

## What the load already knows, and where
- **Per load, in memory only: `MendOut`** (sim/src/track/wasm/mend.rs), reset at each `load` (saves.rs). `mended`
  (lines the old-save mend kept a change for: crossovers laid, runs rewritten, or old rings made One way, all in one
  list), `stopped` (lines that ran in the save and stop now, with the issue), `stopped_links` (T-6111 lines),
  `retries` (T-6300's after-load list). Read through `load_mended`, `load_stopped` (filtered to `NoWayBack`/`NoLapBack`),
  `load_stopped_links`, `load_retries`.
- **Stored, in the save: `LineData::legacy_ends`** (`LLT1`), the ends using v0.4 turning. Lasts; the line panel's alert
  reads it (T-6300).
- **Not known:** which mended lines got new track (it is inside `mend_one`, `laid.edges`, never kept), which were made
  One way (`one_way_old_rings` returns them, then they are folded into `mended`), and any length before or after.
- **Shown today:** two one-time modals in `ToolNotes` (`toolNotes.turnbackLoadNotice` or `issues.noLapBack`, then
  `toolNotes.linkLoadNotice`, each with a line list), then the legacy stations question.

## Simplest model and invariant
- **Store once: `MendOut` is the one record of what this load's one-time repair did.** It gains `laid` (mended lines whose
  kept mend laid track), `one_way` (the rings), `legacy` (mended lines holding a legacy end once the mend is done); T-6366
  later adds `longer`. One getter, `load_changes()`, hands it to the app; the card draws that and nothing else.
- **Invariant:** the card shows exactly when a real load's repair changed or stopped a line, and lists exactly the lines
  `MendOut` names, worst first. Nothing in the app works out what changed.
- **"Never again" needs no flag:** a save this version writes has nothing left to repair, so its later loads have an
  empty `MendOut` and no card. Closed before any save, the next load repairs again and shows the same card, which is
  true. (`legacyAsked` exists because legacy stations outlast a save; these facts do not.)
- **One card replaces the two load modals**: their lists are the card's "stopped" row. The legacy stations question
  stays its own dialog, after the card, as today.
- **Why nothing simpler:** the app can't tell new crossovers or One way rings from line stats; reading
  `lineStats.legacyEnds` would count ends an earlier load stored, on a beta save retried in a newer update. A stored
  "shown" flag would be a second copy of "was this save converted", which the save level already says.

## Encoding
`load_changes() -> Vec<u32>`: triples `[kind, line, value]`, kind = display order: 0 stopped (`stopped` all issues, plus
`stopped_links`), 1 longer (T-6366; value = growth in per mille), 2 v0.4 turning, 3 one way, 4 crossovers. Value 0 except kind 1.
`stopped` is listed whole: every line in it ran in its save (`old_rule`), so the `load_stopped` filter was only for
the old notice's wording.

## Changes
- **wasm/mend.rs** `MendOut` + `laid`, `one_way`, `legacy`; `mend_one` pushes `l` to `laid` in its keep branch when
  `laid.edges` is not empty; `mend_old_cycles` keeps `rings` as `one_way` before folding them into `mended`, and at its
  end sets `legacy` from `mended` lines with a non-empty `line_legacy_ends`.
- **wasm/saves.rs** `load_changes` beside `load_mended` (doc line: the encoding above).
- **workers/clockMain.ts#restart** sends `changes: [...load.load_changes()]` (same `load` guard: no rebuilt model, no
  Community view) in place of `stoppedTurnback` and `stoppedLinks`; **workers/protocolState.ts** the `loaded` message
  likewise.
- **workers/clockClient.ts** `pendingChanges` replaces `pendingTurnback`/`pendingLinks` (set on `loaded` when
  `realLoad`, handed over with the first full state as today).
- **game/ui.ts** `loadChanges` signal replaces `turnbackNoticePending` and `linkNoticePending`; `AskBase` gains
  `rows?: { icon; text; tip?; lines: number[] }[]`.
- **ui/ToolNotes.tsx#ToolNotes** one branch: from `loadChanges`, one `ask` (plain, the lead as `text`, `rows`, `no`
  Close); then the legacy stations branch as today. **#Ask** draws `rows`: icon, text (with `data-tip` when `tip`), then
  that row's lines in the existing chip list (shared with `lines`, `MAX_LINE_ROWS`, `toolNotes.moreLines`).
- **map/icons.tsx** new `crossover` icon (two level tracks and a diagonal between them, the house line style). Others
  reused: `alert` (in `--bad`), `uturn`, `chevron`; T-6366 uses `route`.
- **ui/style.css** `.confirmation-rows` (icon 16 px, the row's lines under its text, indented to the text); no new font size.
- **checks/lib.mjs#dismissLoadDialogs** waits on `loadChanges` in place of `turnbackNoticePending`.
- **i18n**: en.json the keys below, notes in context.json; `toolNotes.turnbackLoadNotice` and `toolNotes.linkLoadNotice`
  deleted from every catalog (messages and sources), as T-6341 did.
- **docs/ui-panels.md** a short "## Save update card" section after "Trouble list"; **docs/track-and-service.md** "Old
  saves and turnbacks" one sentence: what the load did is shown once on a card.

## Strings (drafted for her review; old -> new)
- new `toolNotes.changesLead`: "Your save was updated for v0.5. Trains need real track to turn back now."
- new `toolNotes.changesStopped`: "{count, plural, one {# line stopped running} other {# lines stopped running}}"
- new `toolNotes.changesTurning`: "{count, plural, one {# line uses v0.4 turning} other {# lines use v0.4 turning}}"
- new `toolNotes.changesOneWay`: "{count, plural, one {# loop now runs one way} other {# loops now run one way}}"
- new `toolNotes.changesCrossovers`: "{count, plural, one {# line got free crossovers} other {# lines got free crossovers}}"
- reused: `lineInspector.legacyTurnTip` "No crossover fits, so trains use v0.4 turning." (the turning row's hover);
  `issues.noLapBack` "This loop's track only goes around one way." (the one way row's hover); `modal.close` "Close";
  `toolNotes.moreLines` "and {count} more lines".
- T-6366's, drafted here, added there: `toolNotes.changesLonger` "{count, plural, one {# line is over 5% longer than
  before} other {# lines are over 5% longer than before}}", each line then showing "+7%" after its name (a number, no key).
- deleted: `toolNotes.turnbackLoadNotice`, `toolNotes.linkLoadNotice`.

## What the player will see
1. **An old save opens** (0.4, or a beta save whose stopped lines get their one retry in a new update) with the same
   loading steps.
2. **Once the map shows** and nothing else is open (start menu, saved games, another question), a box opens in the
   middle of the screen over the grey shade, the confirmation look. The map waits until it is closed.
3. **It reads, top to bottom** (Asahikawa day-212's numbers from notes/T-6337.md, for shape):
   - "Your save was updated for v0.5. Trains need real track to turn back now."
   - red alert icon, "7 lines stopped running", then up to 5 rows of line chip and name, then "and 2 more lines"
   - (from T-6366) route icon, "3 lines are over 5% longer than before", each line row ending "+7%"
   - U-turn icon, "4 lines use v0.4 turning" (hover: "No crossover fits, so trains use v0.4 turning."), its lines
   - arrow icon, "1 loop now runs one way" (hover: "This loop's track only goes around one way."), its line
   - crossover icon, "35 lines got free crossovers", 5 lines, "and 30 more lines"
   - one button, Close, at the bottom right.
   A row with no lines is left out. A line can be in two rows (a crossover at one end, v0.4 turning at the other).
4. **Clicks:** line chips and names are not buttons, as in today's notice. Close, Escape or a click outside closes it.
5. **Then**, if the save has legacy stations, today's "Redraw them for free?" question comes next.
6. **Never again for that save:** its next save (the autosave) is in this version's format, with nothing to update, so
   later loads show nothing. Closed before it saves, the next load updates it again and shows the same card.
7. **What stays afterward:** v0.4 turning keeps its alert in the line's panel (T-6300); a stopped line its panel's
   alert. New crossovers and one way loops are just track. The after-load retry (T-6300) stays silent.
8. **No card** for a save already in this version, a new game, a Community view, or a reload after a crash or side flip.
9. **Phone:** the same box, 350 px wide on a 390 px phone (the confirmation's `min(380px, 100vw - 40px)`); a tall card
   scrolls inside itself; no hovers, so the two hover texts are lost there (the line panel says the turning one).
10. Changelog (area track): "When an old save opens, one card lists what changed on its lines: lines stopped, lines
    using v0.4 turning, loops made one way and lines given free crossovers."

## Readers, from a search (file:line on master)
| Thing | Readers | Owner |
|---|---|---|
| `MendOut` fields | mend.rs:12-19, :91-105, :262; saves.rs:168, :172, :280-289; snapshot.rs:317; mend_tests.rs:215, :216, :233, :293, :635, :680, :757-764 | wasm/mend.rs |
| `load_stopped` | clockMain.ts:795; bin/demand_mem.rs:371; loop_way_tests.rs:49, :54, :58; mend_tests.rs:130, :197, :594 | wasm/saves.rs |
| `load_stopped_links` | clockMain.ts:796; mend_tests.rs:594, :992, :1250, :1302, :1435, :1511 | wasm/saves.rs |
| `loaded` `stoppedTurnback` / `stoppedLinks` | clockMain.ts:795-798; protocolState.ts:871; clockClient.ts:1211, :1213 | workers/clockMain.ts |
| `turnbackNoticePending` | game/ui.ts:393; ToolNotes.tsx:4, :219, :233; clockClient.ts:29, :1033, :1212; checks/lib.mjs:139, :143 | game/ui.ts |
| `linkNoticePending` | game/ui.ts:395; ToolNotes.tsx:4, :220, :239; clockClient.ts:29, :1037, :1214 | game/ui.ts |
| `AskBase.lines` | game/ui.ts:387; ToolNotes.tsx:55-62, :235, :242; game/remove.ts:129 | game/ui.ts |
| deleted strings | en.json:2686, :2687; context.json:2659; every catalog in i18n/messages and i18n/sources | i18n |

## Deletes
- The two load modals' branches in `ToolNotes` (the lap/turn split included), `turnbackNoticePending`,
  `linkNoticePending`, `pendingTurnback`, `pendingLinks`, the `loaded` fields `stoppedTurnback` and `stoppedLinks`, and
  both notice strings in every catalog.
- Kept, named here: `load_stopped` and `load_stopped_links` (tests and `demand_mem` read them; the app no longer does).

## Edit time and derived state
- Nothing per edit, preview or frame. At load, one pass over the mended lines; nothing when no repair ran.
- Derived state: none. `MendOut` is written once per load by the mend; the app's `loadChanges` is a copy held until shown.

## Tests and done commands
- **wasm/mend_tests.rs `t6305_load_changes_name_what_the_mend_did`** on `old_save()` loaded at `OLD_CYCLES` (as
  `t5414_old_save_mends_failing_only`): `load_changes` is exactly `[4, 0, 0]` (line 0 got crossovers, line 1 absent);
  saved and loaded again, empty. In `t6299_old_save_end_without_room_runs` (Korea, ignored) add: line 24 has a kind 2 triple.
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t6305 -- --nocapture`, then `agent_cargo.py test`
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`; `npm run check --prefix trainworld/app`; `node trainworld/checks/i18n.mjs`
- One game run in the tree's Vite (`node trainworld/checks/play.mjs`, how-to at its top) opening the real 0.4 save
  `artifacts/trainworld/scratch/t6179/fetched/trainsworld-game-day-212.save` (Asahikawa, 50 KB, 4 s load, 35 mended and 7
  stopped in T-6337): read the `loaded` message's `changes`, one screenshot of the card at 1400 px and one at 390x844.
  Saved and opened again: no card.
- `venv/Scripts/python.exe trainworld/tools/changelog.py add ...` (flags in its `main()`); `node trainworld/checks/gates.mjs --change feature`
- Budget: "UI, text, CSS" plus "App logic" with one extra screenshot for the phone; no benchmarks.

## Stop rules
- Any existing test fails (`t5414_*`, `t6353_*`, `t6332_*`, loop_way_tests): stop and ask with expected and got.
- A row's count on the card differs from that kind's triples in the same run's `loaded` message, or the card shows on
  the second open: stop and report what was seen.

## For T-6366 (after this lands)
Fills kind 1: `MendOut.longer` from each `m` line's round trip (path plus stored return) measured before the mend, in
the lenient window, and after the load's repairs; kept over 5% with its growth in per mille; one string (above) and the
"+N%" after each name. Its held-saves counts are its own.

## Production files
- trainworld/sim/src/track/wasm/mend.rs#MendOut#mend_old_cycles#mend_one, trainworld/sim/src/track/wasm/saves.rs#load_changes
- trainworld/sim/src/track/wasm/mend_tests.rs#t6305_load_changes_name_what_the_mend_did#t6299_old_save_end_without_room_runs
- trainworld/app/src/workers/clockMain.ts#restart, trainworld/app/src/workers/protocolState.ts, trainworld/app/src/workers/clockClient.ts
- trainworld/app/src/game/ui.ts#loadChanges#AskBase, trainworld/app/src/ui/ToolNotes.tsx#Ask#ToolNotes
- trainworld/app/src/map/icons.tsx#Icon, trainworld/app/src/ui/style.css, trainworld/checks/lib.mjs#dismissLoadDialogs
- trainworld/app/src/i18n/messages/*.json, trainworld/app/src/i18n/sources/*.json, trainworld/app/src/i18n/context.json
- trainworld/docs/ui-panels.md, trainworld/docs/track-and-service.md

## Estimate and builder
Like T-6300 (a sim getter, a `loaded` field, a panel addition, strings: 16.6 min) and T-6239 (a load dialog: 15.9 min),
plus the rows in `Ask`, one icon, deleting two keys from every catalog, a WASM build and two screenshots: **about 50
min of one agent, one task. Builder: Opus** (app UI she reviews; Astra fits too).

Ask Anita: fold the legacy stations question ("Redraw them for free?") into this card as a row with a Redraw all button, so an old save opens with one box, not two? I'd keep them apart for this landing.

VERDICT: simplest
