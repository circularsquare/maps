# T-6673 plan: the Lines and Stations lists redo only changed rows (edit speed, page half of landing 8)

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
- **One gate, at the owner**: listScope.ts's effect diffs each new world from the last one it saw (one step, so the
  diff uses the step ids) and sets `listWorld` only when `lines` or `stations` is non-empty, or there is no diff (a new
  game). Lists read `world` and `moneyState` only under `untracked`; the list world is `listWorld`.
- **Kept identity instead of new objects**: `today`'s answer keeps each line's last `LineToday` when its figures are
  equal, and the last Map when all are, so an answer that changed nothing moves no signal.
- **Crowding kept per line**: each running line's `linesPeriods` numbers kept with its row object, its `LineStats`
  object, its kind of day and `accountVersion`; one ask per kind of day for the lines whose inputs differ only.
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
1. **game/listScope.ts** effect: the gate; `placeHasLines` reads `listWorld.value` (the list's world).
2. **game/today.ts `ask`**: keep equal entries and the equal Map (`sameToday`, a field and stops compare per line).
3. **ui/LinesTab.tsx**: a `useCrowding` hook in place of the six `useClockQuery` asks (kept per line as above; under
   `?patch=check` it also asks every line whole and logs `T-6673 check: crowding` on a difference); one `untracked`
   pass making each line's row figures (trains now, kind of day, net, money hover, pending kind and riders); a memoised
   `LineRow`; `RidersToday`, `MoneyToday`, `TrainsNow` take the today entry and figures as props; `GroupFigures` reads
   money under `untracked`.
4. **ui/StationsTab.tsx**: a memoised `StationItem` with a comparer over the row's fields and its `lines` element by
   element; `scopedLists` and `stationLineOrder` called under `untracked` where they reach `world`.
5. **DEV counters** `listStats` (lists drawn, rows drawn), on `window.twListStats` in DEV as `twDiffStats` is; kept,
   named in the report, for the guard's page count later (T-6558).
6. **docs/ui-inspectors.md** "Trains to add": the tab asks per kind of day only for lines whose row, figures or the
   boarding account changed since it last asked.
Cut line if over budget: stage 4's memo (the gate already keeps the Stations list still on blueprint clicks) becomes
a follow-up the worker names in its report.

## Readers, from a search (owner of each)
```
listWorld        listScope.ts:19 (owner) 25; LinesTab.tsx:181; StationsTab.tsx:223
placeHasLines    listScope.ts:46 (owner) 36 42; scopeZone: listScope.ts:65, MoneyTab.tsx:336; scopeEmpty: listParts.tsx:24
today (Map)      today.ts:405 (owner, ask) 268 284 298 342 381 416 433; LinesTab.tsx:71 96 112 122 164 234;
                 StationsTab.tsx:240; stationLines.ts:53; placeLineOrder.ts:23; openingDay.ts:60 (values only);
                 bridge.ts:465 529; GroupPill.tsx:67; inspector/ BusStop:63 CityDetails:110 Group:142 224 301
                 Line:290 394 schedule:672 Station:169 201 484 (all read values; none uses an answer as a tick)
linesPeriods     LinesTab.tsx:189 (only asker); clockQueries.ts:50, clockMoney.ts:525 (worker, unchanged);
                 clockClient.ts:88 118 (read sets, keyed by the question); protocolEdits.ts:622; docs/ui-inspectors.md:193
trainsNowAt      lineRunning.ts:19 (owner) 43; LinesTab.tsx:242 547; stationLines.ts:65; GroupInspector.tsx:54
lineCountry      holidays.ts:52 (owner); LinesTab.tsx:187; today.ts:211 (dayNote); lineRunning.ts:29
runningToday     today.ts:226 (owner); LinesTab.tsx:94 99; stationLines.ts:19
stationRows      StationsTab.tsx:174 (owner) 243 254
drawTrack guard  checks/lib/actions.mjs:223 (owner); toolbar read checks/lib/reads.mjs:61
```
Helpers keep their own `.value` reads (inspectors rely on them); only the lists' calls go under `untracked`.

## Deletes
```
LinesTab.tsx     the six useClockQuery("linesPeriods") asks keyed on w.version, and split/kindAt's parse of every line
LinesTab.tsx     RidersToday's, MoneyToday's and TrainsNow's own today.value reads (props now)
LinesTab.tsx     lineRow's inline closures per row (one handler ref)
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
  redraw after `today`. Adds one `worldDiff` per state (a pointer walk of `lineStats`, the stations by step ids) and a
  per-line compare per `today` answer. No scan inside a loop over stops, pairs or lines; no cache skipped; nothing per
  preview.
- Derived: the per-line crowding keep (LinesTab), refreshed by its four inputs and checked whole under `?patch=check`.
  `listWorld` held while nothing listed changed (a reference, not a copy). `today` entries kept by equality (no repair).

## Production files
```
trainworld/app/src/game/listScope.ts#listWorld#placeHasLines
trainworld/app/src/game/today.ts#ask#sameToday
trainworld/app/src/ui/LinesTab.tsx#LinesTab#useCrowding#LineRow#RidersToday#MoneyToday#TrainsNow#GroupFigures
trainworld/app/src/ui/StationsTab.tsx#StationsTab#StationItem#StationToday
trainworld/app/src/ui/stationLines.ts#stationLineOrder
trainworld/tools/edit_bench.mjs#play#main
trainworld/checks/lib/actions.mjs#drawTrack
trainworld/docs/ui-inspectors.md
```
No overlap with T-6563 (networkLines.ts, network.ts, clockMain.ts, clockPost.ts, protocolState.ts). Read only:
worldDiff.ts#worldDiff, clockSnapshot.ts#toWorld, lineRunning.ts, holidays.ts#lineCountry. In flight: none of these
files is marked taken; T-6675 (b6675) is in the clock client, compile risk only.

## Done command, game run, bench
- Budget row "Edit speed": typecheck, 1 game run, the bench below, plus stage 0's 10-minute master run (agents.md "Plan
  before launch": a plan that reproduces a problem shows it on master first). No Rust, no WASM build.
- `npm run check --prefix trainworld/app`; `node trainworld/checks/gates.mjs --change refactor`.
- **Game run** (play.mjs, `T-007-real-nyc.save`, `?patch=check`, DEV counters): with the Lines list open, a blueprint
  piece in open ground, then a stop click on a line in a group, then its undo; the same piece with the Stations list
  open. Show: no `T-6673 check` or `T-4150 check` line; the blueprint piece draws neither list (`twListStats` unchanged);
  the stop click draws one line row plus its group rows, and Stations rows only for that line's stations; the edited
  row's trains colour and hover match a fresh open of the tab.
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
derived state: per-line crowding kept on the page with its four inputs, checked whole under ?patch=check
visible: as asked
