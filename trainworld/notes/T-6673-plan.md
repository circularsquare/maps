# T-6673 plan: the Lines and Stations lists redo only changed rows (edit speed, page half of landing 8)

**Call made mid-build, 12-15 18:31 (orchestrator, answering t6673's question 3):** No extra calls after all: the cap stays. What you have is enough (undo restored the 38 stops, hover and colour match). Write the two unverified points (station redraw ids on undo, costs as the clock moves) into your report as left for the bench builder, which will check them on its run, and report now. Question: "Call 10 timed out waiting for core, but game notes show Undo eventually restored 38 stops. Have exact hover and colour match and all other checks. You allowed 3 extra play calls but play.mjs enforces hard cap 10 via TW_PLAY_COUNT_FILE. Can you grant those on your side now so I can verify station redraw IDs on undo and compare costs as clock moves? I will not modify the counter myself."

**Call made mid-build, 12-15 18:21 (orchestrator, answering t6673's question 2):** Retry now: T-6544's landing is the last big run and the measuring builder just finished, so cores are freeing up. You may use up to 3 extra play calls beyond your 10 for the hover and undo probe if a call times out waiting for a core. Then report. Question: "NYC rerun after batching the two reads has zero blueprint deltas, only edited line redrawn on grouped stop removal, pending cleared, no T-6673 or T-4150 errors. Remaining hover and undo probe is ready but call 8/10 timed out after 170s waiting for a core and 6/10 did too. Can you signal when a core is free for my final play calls, or should I retry right away? I prefer to wait for a core to avoid losing the game check."

**Call made mid-build, 12-15 18:05 (orchestrator, answering t6673's question 1):** Yes. A check-mode mismatch is a fault in your own code: find why the kept crowding answers differ from a fresh query for lines 9-14 (likely kept across an account update), fix the cache or what it is keyed on, keep the exact-equality check as it is, and every expected result. Then repeat the NYC checks and report. Question: "T-6673 NYC patch=check blueprint deltas all zero, but console showed T-6673 check crowding for lines 9 through 14 during game load or edits. The original plan says stop on a named test failure. May I diagnose and fix the comparison or cache now, keeping exact equality and every expected result, then repeat and finish the NYC checks? I recommend yes, especially as the full query may be comparing across account updates."

**Call made mid-build, 12-15 17:25 (orchestrator, answering t6673's question 1):** Defer stage 0 and implement now. The machine is busy (an 8800 rebuild is running, which likely explains the pack.unreachable errors, plus three Rust builds), so a retry would likely hit the same walls. I'll have a bench builder take the baseline and your tree's timings with the core hold once 8800 is rebuilt; stage 0's stop gate is judged from those numbers before landing. Write in your report exactly which clicks and save stage 0 was to time. Question: "T-6673 stage 0 reached its 10 min budget with NA save loaded after two reload timeouts, pack.unreachable errors, a demand wait timeout and a 170s free core timeout. No click timings yet, 6 of 10 play calls used. May I retry the baseline with another 170s core wait, defer stage 0 to builder and implement now, or stop with tooling only? I prefer one retry if cores available since stage 0 is a stop gate."

**Call made mid-build, 12-15 20:46 (orchestrator, to t6673):** Game check of your tree (two Sonnet builders, NYC, ?patch=check; scripts and outputs in artifacts/trainworld/scratch/t6673/, s1-s7.js) found two faults. (1) After a stop click with the Lines list open, once 'calculating trips' clears, the edited line row lacks its trains hover ('Peak load 115%') and per-train crowding colours; a freshly opened tab has them (row HTML 904 vs 1691 chars, s7). So the memoized row is not redrawn when that line's crowding answer arrives. (2) With the Stations list open on a settled game, placing an open-ground blueprint piece draws the list once (+80 rows), and selecting the track tool draws it twice; the plan wants no draw for either. Counters drift while trips calculate after load, so judge on a settled game. Also seen: '[invariant] edit.refused-no-reason edit undo: code 1' on a Ctrl+Z with nothing of that kind to undo; say whether master does the same. Fix the fault, not the place it showed: state the rule for when a row redraws (its inputs changed, crowding answers included) and make both cases follow it. Then typecheck, one game run of the two cases on a settled game (play.mjs, your Vite), gates, and report. A failing test: fix your own code; ask before changing an expected result.

**Call made mid-build, 12-15 20:50 (orchestrator, answering t6673's question 1):** Yes, that's right. A tab reopen is a mount and counts as one draw; don't keep a hidden Stations tab alive across tab changes. Stop the centre tracking only while Near is hidden (it must still follow the camera when Near shows), then show zero draws for a camera move and for an open-ground piece with the Stations list open, and the crowding fix on the Lines row. Question: "The s7 tool step combines a camera move, act.tool opening Build (unmounts Stations in Dock), and explicitly reopening Stations (one required mount). A second draw comes from unconditional centre tracking when Near is hidden. I propose keeping ordinary tab mounts as settled by the plan, removing unrelated centre tracking and verifying zero draws for camera and track placement, plus separating the one deliberate tab reopen in the counters. Is that right or do you require keeping a hidden Stations tab alive across tab changes? The latter would add work with the tab closed."

**Call made mid-build, 12-15 21:11 (orchestrator, answering t6673's question 2):** OK: keep the rule that the pending label follows demand, don't hold rider numbers back for crowding. With your last call, show the final cleared and settled row matching a fresh open, then report. Question: "NYC s7 station counters pass. Lines mutation observer shows the stop removed, calculating trips cleared once before a new whole-day account existed, then pending returned and the still-open row updated through Peak load 139%, 144%, 88%, 104%, 130% and matched a fresh open (HTML and colour identical). Worker computes whole days later than demand, so a brief gap until that answer exists is real. Plan says pending riders follows demand. I propose preserving that rule and verifying the final cleared and settled row with the last call, not holding back rider numbers until crowding exists. OK?"

**Call made mid-build, 12-15 21:18 (orchestrator, to t6673):** One check left, nothing else: on a settled NYC game with the Lines list open, remove a stop on line A, wait until 'calculating trips' has cleared for good and the crowding answer has arrived, then compare the row with a fresh open of the tab (HTML and trains colour). Use as few play.mjs calls as you can (one script). Then report with Fate: done. No code changes unless it differs.

**Call made mid-build, 12-15 21:41 (orchestrator, answering t6673's question 1):** The call cap stays at 10, and cores are busy with two benches and a survey. Put both waits and the comparison into one play.mjs call (wait.final() before the stop click, the stop click, wait.final() again, then compare the row with a fresh open), and spend at most your two remaining calls on it. If it still doesn't finish, report what you saw with Fate: left: the final row check, and I'll resume you once the cores are free. Question: "The real NYC demand final is taking over 6 minutes on this host. 8/10 calls used including ledger and reload timeouts, latest demand round 2 of 3. Same script resumes in place. Is a core available now, and can you enable enough calls if needed to let the two 170-second waits for initial final and post-stop final complete? I plan to leave the game alone to settle until your reply."

**Call made mid-build, 12-15 21:58 (orchestrator, to t6673):** The last check ran (builder g6673c): on settled NYC with the Lines list open, line A 30 -> 29 stops; after 'calculating trips' cleared and wait.final(), the row read 'A A 358k $47.1M 11'; after closing and reopening the Lines tab the row's visible text and trains colour were identical and its HTML the same length (915), differing only in the order of two attributes on the profit span. No 'T-6673 check' or 'T-4150 check' console lines. Minutes later, with the clock running, the row showed 'calculating trips' again with new figures, which is the next day's demand, not a stale row. Record this in notes/T-6673.md in place of the unverified line, change nothing else, and report with Fate: done.

**Call made mid-build, 12-15 22:03 (orchestrator, to t6673):** One more note for notes/T-6673.md (the close check reads only your notes and report): the plan's North America bench pair ran (b6673, report r-603d45d6, tree and master on her NA save, 3 runs each, --list lines, --list stations and no list). Lines open: track piece long tasks 145 vs 146 ms, built 427 vs 497; stop removed panel rows 6503 vs 6934 ms; stations open about the same. Page timings swing 6-10 s between runs, far more than the 20-70 ms row differences, so per the plan's last stop rule the bench can't show the saving and it is judged on the DEV counters, which passed (your earlier runs and builders g6673, g6673b, g6673c). Add this, change nothing else, and report with Fate: done.

Read only, 12-15, against master e7c0c075f. App paths are under `trainworld/app/src/`. Split from notes/T-6563-plan.md
(the map half); design notes/edit-independent-of-save-size-2026-12-14.md section 4 row 8 and section 5 ("open lists
compare their rows, microseconds each"). Nothing was run.

## What happens today, read from the code
- **`listWorld`** (game/listScope.ts) follows every `world`, a task later (T-1021). Both tabs read it, so each state
  re-renders both lists whole, a blueprint click included, though it changes no line or station.
- **The lists also follow `world` and `moneyState` directly**, through helpers they call while rendering:
  `trainsNowAt` and `rowNow` (game/lineRunning.ts, `world.value`), `lineCountry` (game/holidays.ts, `world.value`;
  LinesTab's `kindOf`, `dayNote`), `placeHasLines` (game/listScope.ts, `world.value`, under `scopedLists` and
  `scopeEmpty`), `runningToday` (game/today.ts, `moneyState.value`; LinesTab's `lineNet`, `MoneyToday`, `GroupFigures`,
  stationLines.ts `lineNet`). So gating `listWorld` alone would change nothing.
- **Crowding**: LinesTab asks `linesPeriods` for every running line, one ask per kind of day, keyed on `w.version`: every
  state, every line, though only the edited line's answer can differ (the worker's per-line `line_periods`, T-4149).
- **`today`** (game/today.ts `ask`) is asked again on every `world.version` and every answer makes a new Map of new
  objects for every line, so every row reading it (`RidersToday`, `MoneyToday`, `TrainsNow`, StationsTab's `tod`,
  `stationsToday`) draws again after every state.
- **Rows**: LinesTab draws every row (no limit); StationsTab rebuilds `stationRows` over every station and sorts them,
  drawing the first 80+. No row is memoised.
Unmeasured: how long the page spends on this on her North America save (stage 0 measures it before any app edit).

## Simplest model and invariant
**I-L: a list moves only with `listWorld`, and `listWorld` moves only when the world diff names a line or a station.
Each row is drawn from its own records and figures, passed in; a row whose inputs are the same objects or numbers is
not drawn again. Data the page asks per line is kept per line with the inputs it came from.**
- **The change set is already there**: `worldDiff(a, b)` (game/worldDiff.ts) names the lines whose row or figures
  changed (`lines`) and the stations (`stations`), by identity, since `toWorld` keeps each unchanged record's object
  (clockSnapshot.ts). A blueprint click names neither; a stop click names one line.
- **One gate, at the owner**: listScope.ts's effect diffs each new world from the last **state** world it saw, as
  map/snapIndex.ts does: `side = sideOf(w)`, `from = side ?? lastMain`, and `lastMain` advances only when `!side`. A
  click world (clockClient.ts:843 `noteSide`) has no serial, so diffing the next state from it would walk every station
  (2,810 on North America) each click; from the last state the diff stays on the step ids. It sets `listWorld` only
  when `lines` or `stations` is non-empty, or there is no diff (a new game). Lists read `world` and `moneyState` only
  under `untracked`; the list world is `listWorld`.
- **Kept identity instead of new objects**: `today`'s answer keeps each line's last `LineToday` when its figures are
  equal, and the last Map when all are, so an answer that changed nothing moves no signal.
- **Crowding kept per line**: each running line's `linesPeriods` numbers kept with its row object, its `LineStats`
  object, its kind of day and `accountVersion`; one ask per kind of day for the lines whose inputs differ only.
  **Why store it**: the answer lives in the worker, so recomputing means a round trip per state that waits in the
  worker's one queue ahead of edits (T-4541), plus a parse of every line's numbers; keeping it costs one identity
  compare per line. **Where it refreshes** (every input of `line_periods(n, day)` the page can see):
  (a) the line's `LineInput` object changes (stops, name: `toWorld` makes a new one); (b) its `LineStats` object
  changes (running or not, service, periods and hours, which `statsOf` copies from the line's row); (c) its kind of day
  changes (`kindIn(lineCountry, day)`: the day turning or the holiday data arriving); (d) `accountVersion` moves (a new
  boarding board after trips: every line asked, as today); (e) a line gone or no longer running: its entry is dropped
  (a pass keeps only the lines it asked for); (f) a new game: every record is new, so every line is asked. The keep
  lives in the tab (`useRef`), so closing and opening the tab asks every line, as today. Under `?patch=check` every
  answer is compared with a whole ask.
- **Rows memoised** (`memo` from preact/compat, already used for `createPortal`): a Lines row gets its line, stats,
  today entry, crowding, trains now, money and view flags as props, and its handlers through one stable ref; a Stations
  row compares its fields and its lines element by element.
- **Why nothing simpler**: gating `listWorld` alone leaves the direct `world`, `moneyState` and `today` subscriptions;
  memo alone still asks every line's crowding and walks every station per state; asking the worker which rows changed
  is a second source of truth beside `worldDiff`. A virtualised Lines list is more than this needs (a few hundred rows).
- Track rules: none touched. Rows added 0, removed 0.

## Stages (one landing)
0. **Measure on master first (10 min, before any app edit)**: tools/edit_bench.mjs gets `--list lines|stations` (it
   opens that tab right before each track piece's press, and for stop clicks after Edit stops), and
   checks/lib/actions.mjs `drawTrack`'s guard accepts the track bar on the map (`see('toolbar').bar`) as the tool in
   hand, so a piece can be drawn with another tab open. One play.mjs game on her North America save
   (`C:/Users/anita/Downloads/trainsworld-north-america-day-640.save`) on the tree's untouched app: a blueprint piece
   with the Build tab, the Lines tab and the Stations tab open, and one stop click with Lines open; the page's long tasks
   for each (PerformanceObserver). **If no list-open click has a long task the Build-tab click lacks, stop and report
   the figures**: the orchestrator decides whether the rest is worth building.
1. **game/listScope.ts** effect: the gate, diffing from `sideOf(w) ?? lastMain` (above); `placeHasLines` reads
   `listWorld.value` (the list's world). `scopedLists` then reads no `world.value` (its bus stops use `world.peek()`),
   so it stays tracked: it must keep following `listScope`, `viewedZone`, `viewCentre` and `zonesLoaded`.
2. **game/today.ts `ask`**: keep equal entries and the equal Map (`sameToday`, a field and stops compare per line).
3. **ui/LinesTab.tsx**: a `useCrowding` hook in place of the six `useClockQuery` asks (kept per line as above; under
   `?patch=check` it also asks every line whole and logs `T-6673 check: crowding` on a difference); one `untracked`
   pass making each line's row figures (trains now, kind of day, net, money hover, pending kind and riders); a memoised
   `LineRow`; `RidersToday`, `MoneyToday`, `TrainsNow` take the today entry and figures as props; `GroupFigures` reads
   money under `untracked`. **What stays tracked**: `LinesTab` reads `today.value` itself (today it reads `today.peek()`
   at :234 and leaves the subscription to the rows, which no longer read it; Stage 2 makes this safe), and reads
   `linesPending.value` and `demandView.value` outside the `untracked` pass, so a pending label still clears when its
   8 s timeout or a stopped solve changes `linesPending` alone (today.ts:259-266, docs/ui-inspectors.md:179-180).
   Only `world` and `moneyState` reads go under `untracked`. `openings` stays read in `RidersToday` (opening day only).
4. **ui/StationsTab.tsx**: a memoised `StationItem` with a comparer over the row's fields and its `members` and `lines`
   element by element (`membersOf` makes a new array each render, StationsTab.tsx:185). `StationToday` takes its riders
   figure as a prop, worked out in the parent (`stationRiders`), so a `today` change after a stop click doesn't draw
   every shown station row again; the parent stays subscribed to `stationsToday`, `display` and `stationUse`.
   `scopedLists` and `stationLineOrder` stay tracked (they follow the scope, the centre, `lineSort`, `handOrder`,
   `linesView`); only `lineNet` and `trainsNowAt` inside **ui/stationLines.ts** `stationLineOrder` (:64-65) go under
   `untracked`.
5. **DEV counters** `listStats` (lists drawn, rows drawn), on `window.twListStats` in DEV as `twDiffStats` is; kept,
   named in the report, for the guard's page count later (T-6558).
6. **docs/ui-inspectors.md** "Trains to add": the tab asks per kind of day only for lines whose row, figures or the
   boarding account changed since it last asked.
Cut line if over budget: stage 4's memo (the gate already keeps the Stations list still on blueprint clicks) becomes
a follow-up the worker names in its report.

## Readers, from a search (owner of each)
```
listWorld        listScope.ts:19 (owner) 25; LinesTab.tsx:181; StationsTab.tsx:223
click worlds     worldDiff.ts:99-104 (noteSide, sideOf: owner); clockClient.ts:843; pattern map/snapIndex.ts:73-81
linesPending     lineFigures.ts:21 (owner); today.ts:259 263 (pendingOf), read by LinesTab via pendingOf/pendingRiders
stationsToday    today.ts:340 (owner); StationsTab.tsx:38 (stationRiders, from StationToday :50 and the sort :232)
placeHasLines    listScope.ts:46 (owner) 36 42; scopeZone: listScope.ts:65, MoneyTab.tsx:336; scopeEmpty: listParts.tsx:24
today (Map)      today.ts:405 (owner, ask) 268 284 298 342 381 416 433; LinesTab.tsx:71 96 112 122 164 234;
                 StationsTab.tsx:240; stationLines.ts:53; placeLineOrder.ts:23; openingDay.ts:60 (values only);
                 bridge.ts:465 529; GroupPill.tsx:67; inspector/ BusStop:63 CityDetails:110 Group:142 224 301
                 Line:290 394 schedule:672 Station:169 201 484 (all read values; none uses an answer as a tick)
linesPeriods     LinesTab.tsx:189 (only asker); clockQueries.ts:50, clockMoney.ts:525 (worker, unchanged);
                 clockClient.ts:88 118 (read sets, keyed by the question); protocolEdits.ts:622; docs/ui-inspectors.md:193
trainsNowAt      lineRunning.ts:19 (owner) 43; LinesTab.tsx:242 547; stationLines.ts:65; GroupInspector.tsx:54
lineCountry      holidays.ts:52 (owner); LinesTab.tsx:187; today.ts:211 (dayNote); lineRunning.ts:29; bridge.ts:294;
                 editCap.ts:93; profitEstimate.ts:106; inspector/ CrowdingPanel.tsx:269 TrainTable.tsx:447 480
                 schedule.tsx:449 645 (unchanged: the helper keeps its .value read)
runningToday     today.ts:226 (owner); LinesTab.tsx:94 99; stationLines.ts:19; achievements.ts:624 630;
                 inspector/schedule.tsx:687 (unchanged)
stationRows      StationsTab.tsx:174 (owner) 243 254
drawTrack guard  checks/lib/actions.mjs:223 (owner); toolbar read checks/lib/reads.mjs:61
```
Helpers keep their own `.value` reads (inspectors rely on them); only the lists' calls go under `untracked`.

## Deletes
```
LinesTab.tsx     the six useClockQuery("linesPeriods") asks keyed on w.version, and split/kindAt's parse of every line
LinesTab.tsx     RidersToday's, MoneyToday's and TrainsNow's own today.value reads (props now)
LinesTab.tsx     lineRow's inline closures per row (one handler ref)
StationsTab.tsx  StationToday's own stationsToday read (a prop now)
today.ts         the new LineToday object for every line on every answer (kept when equal)
```

## What the player will see
With the Lines or Stations list open, drawing blueprint track on a big save no longer makes the list redraw, and a stop
click redraws only that line's row (and its group's) and the rows of its stations. The lists show the same rows,
figures, colours and hovers as now. No new text, no new control. Changelog only if the bench shows the click with a list
open faster than master's: area track, "Drawing track with the Lines or Stations list open no longer stutters on big
saves" (`--note "T-6673"`).

## Not asked for
Nothing in the build. Ideas: `idleLines` (lineRunning.ts) walks every line at every state for the bullets' dimming;
`placeHasLines` walks every line's stops on every list render; the Stations list sorts every station by name
(`Intl.Collator`) whenever a line changes, which a kept order could skip if the bench shows it.

## Edit time and derived state
- Takes out per state with a list open: both lists' whole render, every line's crowding ask and parse, every row's
  redraw after `today`. Adds one `worldDiff` per state, always from the last state world (a click world is diffed from
  the state it was laid on, by `sideOf`), so the stations are looked up by the step ids and never walked; the lines are
  a pointer walk of `lineStats` (a few hundred). Adds a per-line compare per `today` answer. No scan inside a loop over
  stops, pairs or lines; no cache skipped; nothing per preview.
- Derived: the per-line crowding keep (LinesTab), refreshed at (a)-(f) in the model and checked whole under
  `?patch=check`; stored because the alternative is a worker round trip per state. `listWorld` held while nothing
  listed changed (a reference, not a copy). `today` entries kept by equality (no repair).

## Production files
```
trainworld/app/src/game/listScope.ts#listWorld#placeHasLines
trainworld/app/src/game/today.ts#ask#sameToday
trainworld/app/src/ui/LinesTab.tsx#LinesTab#useCrowding#LineRow#RidersToday#MoneyToday#TrainsNow#GroupFigures
trainworld/app/src/ui/StationsTab.tsx#StationsTab#StationItem#StationToday
trainworld/app/src/ui/stationLines.ts#stationLineOrder#lineNet
trainworld/tools/edit_bench.mjs#play#main
trainworld/checks/lib/actions.mjs#drawTrack
trainworld/docs/ui-inspectors.md
```
No overlap with T-6563 (networkLines.ts, network.ts, clockMain.ts, clockPost.ts, protocolState.ts). Read only:
worldDiff.ts#worldDiff, clockSnapshot.ts#toWorld, lineRunning.ts, holidays.ts#lineCountry. In flight: none of these
files is marked taken; T-6675 (b6675) is in the clock client, compile risk only.

## Done command, game run, bench
- Budget row "Edit speed": typecheck, 1 game run, the bench below, plus stage 0's 10-minute master run (agents.md "Plan
  before launch": a plan that reproduces a problem shows it on master first; approved by the orchestrator 12-15). No
  Rust, no WASM build.
- `npm run check --prefix trainworld/app`; `node trainworld/checks/gates.mjs --change refactor`.
- **Game run** (play.mjs, `T-007-real-nyc.save`, `?patch=check`, DEV counters): with the Lines list open, a blueprint
  piece in open ground, then a stop click on a line in a group, then its undo; the same piece with the Stations list
  open. Show: no `T-6673 check` or `T-4150 check` line; the blueprint piece draws neither list (`twListStats` unchanged);
  the stop click draws one line row plus its group rows, and Stations rows only for that line's stations; the edited
  row's trains colour and hover match a fresh open of the tab; the line's pending riders label (`pendingLabel`) shows and then
  clears on its own while the list stays open (`linesPending` still tracked).
- **Bench** (the orchestrator's Sonnet builder, core hold, tree and master back to back in one session; master's run uses
  the tree's edit_bench.mjs with `--url` at a master Vite, since master has no `--list`), on her North America save, for
  each of `--list lines`, `--list stations` and no `--list`:
  `powershell -NoProfile -ExecutionPolicy Bypass -File trainworld/tools/ops/bench_hold.ps1 -Cores 4 -Run "node trainworld/tools/edit_bench.mjs --only track,stop --save C:/Users/anita/Downloads/trainsworld-north-america-day-640.save --runs 3 --steps --list lines --label T-6673-lines"`,
  then master's and `--compare`.
- **Stop rules, from that run** (one not met: stop and report which):
  - Track piece with a list open: the tree's page long tasks per click (`long` in `--steps`) no more than the tree's own
    no-list run's highest of 3, and below master's with the same list.
  - Stop click with the Lines list open: the tree's `stop click, removed: panel rows` and its page long tasks below
    master's; `stop click, removed: line path` no higher than master's highest of 3.
  - If master's no-list and list-open long tasks don't differ by more than their own spread, say the bench can't show
    the saving and judge on the counters.

## Builder and estimate
Astra: five app files, two tool files and one doc sentence, about 150 lines added and 60 removed, no Rust. About 90
minutes launch to landing (the task said 60): T-6561 (7 app files, +104) took 91 with two bench pairs, T-6273 (+73) 27;
here stage 0 about 15, coding about 40, the game run 15, the report 10. The bench pair is the builder's, outside this.

VERDICT: simplest
edit time ok
derived state: per-line crowding kept on the page, refreshed on the line's row, stats, kind of day or the account changing (and dropped with the line or the tab), checked whole under ?patch=check
visible: as asked
