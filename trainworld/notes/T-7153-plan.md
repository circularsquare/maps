# T-7153 plan: a line that isn't running says why in its panel

**Call made mid-build, 12-19 11:45 (orchestrator, to t7153):** Opus review FAIL on one string (artifacts/trainworld/claude-reviews/t7153-code.md): the weekend alert ignores the row in force. Name the row there too, as the weekday ones do: 'No trains set for High demand on weekends' (and the tram and Rush versions in the same shape). Fix any other finding in the review, rerun typecheck, i18n.mjs and your game run, and report the final strings old -> new.

Written 12-19 against master ed585c2ae. Diagnosis: notes/exact-stops-add-2026-12-19.md; her calls: notes/T-7152.md.
Nothing here was run. Kind: App logic. Builder: Astra (app only, no `sim/`).

## Where this differs from the brief (her 12-19 rule: say so at the top)
- **"Between which stops"**: the plan keeps "No route near {station}" and does not name both stops. Her 12-15 call
  (notes/T-6636.md): "No route between .... is a bit lengthy, lets do No route near"; T-6638 then made it the one
  stop nearest the gap. The station named is already from the first stop pair that fails (`route_faults` stops at the
  first failing pair of the first run). So the broken texts stay as they are.
- **Order**: "fewer than two stops" comes first, before broken and not built. With under two stops there is no path to
  look for and nothing to construct, so it is the useful reason. The game today also calls a one-stop line "planned",
  so checking "not built" first would say the wrong thing.
- **"One stop" covers none too**: a line with 0 or 1 stops gets the same row.

## Simplest model and invariant
- **One function decides "not running" and why: `idleWhy(id)` in game/lineRunning.ts.** It returns null for a running
  line with trains now, else one reason, first match wins:
  1. `stops`: the line has fewer than two stops (`l.stops.length < 2`, the same test the Construct button uses);
  2. `broken`: `st.status === "broken"` (from the worker, clockSnapshot.ts `statsOf`);
  3. `notBuilt`: `st.status === "planned"` (ok but not all constructed, sim `LineSvc.running` false);
  4. `trains`: 0 trains in the row in force now, or a weekday headway of 0 (today's `idleLines` test, unchanged),
     carrying that row and whether it is a weekend day (`rowInForce`, `rowNow`).
- `idleLines` becomes the set of ids where `idleWhy` is not null. The bullet and the panel read the same function, so
  **invariant: a line's bullet is faded exactly when its panel shows a not-running row, and the row's reason is the
  one `idleWhy` returns.**
- Where each reason comes from, no copies: `status` (worker), `l.stops` (save), the trains and headway rows
  (`rowTrainsShown`, `rowWeekendShown`, `rowHeadwayShown`, already read by `idleLines`), and for `broken` the existing
  `routeFaults` answer, `faultText` and `brokenIssueText` (routeFaults.ts), as the panel uses today.
- **Why nothing simpler**: the reasons already exist; only the panel ignores three of them. A per-reason flag in the
  worker's `LineStatus` (a new "short" status) would touch every `status === "planned"` reader for no gain; a second
  predicate in the panel would be a copy of `idleLines` that can drift. Making the existing predicate return its
  reason is the one-owner version.
- **Track rules**: adds 0 rows, removes 0. No track rule is touched. **Goals**: no refusal, rollback or undo added;
  no goal made less true.

## Places that change
- **app/src/game/lineRunning.ts**
  - New type `IdleWhy` (the four kinds above; `trains` carries `row` and `weekend`) and `idleWhy(id)`, holding the
    whole test now inlined in `idleLines`.
  - `idleLines` loops lines and adds the id when `idleWhy(id)` is not null. Its set identity trick stays, so bullets
    redraw as today.
  - The header comment: one line saying the panel reads `idleWhy` too.
- **app/src/ui/inspector/LineInspector.tsx `RailLineInspector`**
  - Read `why = idleWhy(l.id)` once.
  - The alert block under `LineSub` shows when `why` is set, one `Alert` (red, today's only look):
    `stops`, `notBuilt`, `trains` get their new text; `broken` keeps today's content exactly (the locate button with
    `faultText`, else `brokenIssueText`, and the `LoopDirection` row for `NoLapBack`).
  - The Construct button's condition becomes `why?.kind === "notBuilt"` instead of `status === "planned" && nStops >= 2`
    (the same lines, one copy of the rule fewer).
  - `trains` text: the row name from `rowLabel(st.periods, why.row)` (ui/inspector/schedule.tsx), with "demand" after
    it on a three-row line, as the schedule names it; weekends get their own sentence.
- **app/src/i18n/messages/en.json, app/src/i18n/context.json**: three new keys under `lineInspector.` (below), each with
  its note. Translations follow in the usual Neon batch.
- **docs/ui-inspectors.md**
  - The alerts paragraph (line panel, "Alerts are a plain list"): a line that isn't running has one alert under the
    sub line with its reason, in the order above; a broken line's is the existing text.
  - The faded-bullet paragraph ("A line with no trains at the demand level in force"): one test (`idleWhy`) read by the
    bullets and the panel's alert.

## Player strings (old -> new)
- (none) -> `lineInspector.idleStops`: "Needs two stops to run"
- (none) -> `lineInspector.idleNotBuilt`: "Trains run once it is constructed." / "Trams run once it is constructed."
  (wording reused from the Construct button's hover, `constructButton.tipNone`; a new key, since it is another place)
- (none) -> `lineInspector.idleNoTrains`, one message, selects wrapping whole sentences:
  - "No trains set for High demand" (three-row line; Medium, Low likewise)
  - "No trains set for Rush" (lines with more rows; Morning, Midday, Afternoon, Evening, Night likewise)
  - "No trains set on weekends" (a weekend or holiday with 0 there)
  - trams: "No trams set for ...", "No trams set on weekends"
- Broken lines, reused unchanged: "No route near {station}", "One-way track runs the wrong way near {station}",
  "Trains can't turn back near {station}", and with no marked gap "No route between these stops", "Trains can't turn
  back at the end of this line", "This loop's track only goes around one way. Set the line to One way to run it."
- Changelog: one item, "the line panel says why a line isn't running: too few stops, broken, not constructed, or no
  trains set" (area: lines).

## Readers, from a search
| Thing | Readers (file:line) | Owner |
|---|---|---|
| `idleLines` | lineRunning.ts:36, :54; map/trackTagRows.ts:229 (`.has`) | lineRunning.ts |
| `isIdleLine`, `IDLE_TIP` | ui/widgets.tsx:39, :42 (Chip) | lineRunning.ts |
| new `idleWhy` | lineRunning.ts (`idleLines`); LineInspector.tsx `RailLineInspector` | lineRunning.ts |
| `faultText`, `brokenIssueText` | ui/TroubleList.tsx:77; LineInspector.tsx:881, :882 | game/routeFaults.ts (unchanged) |
| `routeFaults` | LineInspector.tsx:869; TroubleList.tsx:19 | game/routeFaults.ts (unchanged) |
| `trainsNowAt` | lineRunning.ts:43; ui/LinesTab.tsx:234; GroupInspector.tsx:56; ui/stationLines.ts:58 | lineRunning.ts (unchanged) |
| Construct button condition | LineInspector.tsx:874 (`status === "planned" && nStops >= 2`) | moves to `idleWhy` |
| `rowLabel` | schedule.tsx:301, LineInspector.tsx:908 | schedule.tsx (unchanged) |

## Deletes
- The inline test in `idleLines` (moves into `idleWhy`).
- LineInspector.tsx: the `st.status === "broken" && (...)` block's condition and the Construct condition
  `st.status === "planned" && nStops >= 2` (both now read `why`).

## What the player will see
Open a line that isn't running and the first thing under its name and stop count is one red line saying why: "Needs
two stops to run", the broken text as today ("No route near Bukhara St", with the button that shows the place),
"Trains run once it is constructed." beside the Construct button, or "No trains set for High demand". On her Tashkent
save, Line 2 (routes, 0 trains) would say "No trains set for ..." for the row in force; Line 1 (broken, no gap the game
can place) says "No route between these stops", as today. A running line with trains looks as it does now. Bullets fade
exactly as today.

## Not asked for (out of the build until she says yes)
- The same row in the bus and ferry panel ("No buses set for High demand", "Buses run once it is constructed.")? Today
  that panel says nothing for a bus line that isn't running. I'd add it: a few lines, same function.
- A faded bullet's hover gives the reason ("Not running: no trains set") instead of only "Not running"?
- A softer look (the yellow warning mark) for "not constructed" and "no trains set", keeping red for broken only? Those
  two are the player's own choices, not faults. Today only the red mark exists in code.
- A follow-up task, not part of this one: a broken line where the game finds no gap (her Line 1) only says "No route
  between these stops". Naming the stop the route search gets stuck at needs sim work in `route_faults`
  (`PairGap::Unnamed`, sim/src/track/wasm/gap.rs). Worth filing once T-7152 lands, since then no-route lines are common.

## Edit time
No whole-world scan inside a loop: `idleWhy` does per line exactly what `idleLines` does now, and the panel calls it
once for one line. No cache skipped, no work per edit or preview.

## Derived state
None. Every reason is read from state that already exists on each render.

## Production files
- `trainworld/app/src/game/lineRunning.ts#IdleWhy#idleWhy#idleLines`
- `trainworld/app/src/ui/inspector/LineInspector.tsx#RailLineInspector`
- `trainworld/app/src/i18n/messages/en.json`
- `trainworld/app/src/i18n/context.json`
- `trainworld/docs/ui-inspectors.md`
- Read only: game/routeFaults.ts, ui/inspector/schedule.tsx, ui/inspector/ConstructButton.tsx, workers/clockSnapshot.ts.

## Done command and tests
- `npm run check --prefix trainworld/app`
- `node trainworld/checks/i18n.mjs`
- One game run on her save copy, `artifacts/trainworld/scratch/d-stops/trainsworld-tashkent-day-1.save`
  (`node trainworld/checks/play.mjs start <that save> --port <tree's Vite>`): select Line 2, `see.panel()` shows "No
  trains set for ..."; select Line 1, it shows "No route between these stops"; one screenshot of Line 2's panel. Then a
  new line with one stop (`act.newLine`) shows "Needs two stops to run".
- `node trainworld/checks/gates.mjs --change feature`
- No unit test: the function is a straight reordering of an existing test (her 11-28). The standing
  `checks/t1792-idle-bullets.mjs` covers the bullets and is not run in the tree.
- Budget row: App logic (typecheck + 1 game run). No benchmarks.

## Estimate
- Similar: T-6636 (broken-line text, 16+/14-, Astra 9 min) and T-6638 (5 min); this adds one function, three keys and
  a game run on a real save. About 60-80 lines: **30-40 min**, Astra.
- Overlap: T-7152 lands after this and touches the same panel only through `routeFaults`; no file conflict expected.

VERDICT: simplest
