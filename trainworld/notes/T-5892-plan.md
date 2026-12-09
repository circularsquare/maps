The plan file couldn't be written because Write is disabled in this session, so the whole plan is below. The orchestrator can save it as `trainworld/notes/T-5892-plan.md`.

# T-5892 plan: a one-way stop's hover offers only the way that stops there

Written against master 14a8fc7dd. Paths are under `trainworld/sim/src/track/` (Rust) or `trainworld/app/src/` (TypeScript) unless they start with `trainworld/`. Nothing here was run.

## Cause
In her 12-08 screenshot a split-station stop shows a half dot, but its hover shows both halves. It offers "Set to boarding only" for the direction whose trains don't stop there. Three places answer "which directions stop here", each in its own way:

- **The half dot** reads the sim's per-station answer, `LineStats.oneWayAt` (`line_stop_ways`). That answer skips a run where `run.passes(j)` (lines.rs:1432).
- **The hover halves** read only the line-wide flag: `const active = !oneWay || run === 0` (ui/inspector/stopOnly.tsx:61). On a two-way line every stop gets both halves.
- **The sim edit** `set_station_only` skips a run only when `ld.one_way && r == 1` (lines.rs:655). That is the stored setting, which an open line keeps but ignores (track-and-service.md:1801). So on an open line that once ran one way, a click on the run 1 half silently does nothing.

A side problem: the resting fill is always the left half (style-inspector.css:304, RelatedStops.tsx:147). The hover half for run r sits on a side set by run and driving side (stopOnly.tsx:55-58). Once only the stopping half shows, it lands on the side opposite the fill for about half of these stops. This already happens for one-way loops in left-hand cities or a reversed list.

## 1. Simplest model and invariant
**Invariant:** a stop has a boarding half for direction r exactly when run r's trains stop there, as `LineSvc::runs_at(station)` says from the service's own `Run::pass`.
- The panel draws, offers and fills only those halves, on the side `runSide(r, flip)` gives.
- `line_stop_only` reports, and `set_station_only` writes, settings only for those runs.

**Nothing new is stored and nothing is repaired.**
- The service already stores which runs pass which stops: `Run::pass`, set once per build (service/build.rs:130-138).
- This adds one reader of it, plus a named version of the check `two_way_stop_ways` already does inline.
- A stored setting on a run that has stopped stopping there (after a track edit) stays stored. It is simply not in force, and it applies again if trains stop there again. Nothing needs clearing after edits.

**Why nothing simpler works:**
- **Working it out in the app from `oneWayAt`'s heading.** That needs each run's heading at the station, which the app doesn't have. It also fails where both runs stop heading the same way, such as the ends of a line on a one-way ring.
- **`LineStats.visits` (already sent).** That is the stored per-run plan, not what trains do.
  - A line end at a one-way station is in both runs' lists (`share_ends`, runs.rs:768) but served once (T-4748).
  - Running lines pass blueprint platforms (`run_passes_as(.., built_only)`).
  - So the hover would still offer halves no train serves.
- **A third number per station on `line_stop_ways`.** It lists only stations served one way by heading. A one-way loop's stem stations are missing, so the list would still need the `oneWay` flag: two sources again. About 12 test readers would also change stride.
- **The list's half dot keeps reading `oneWayAt` on purpose.** "Served one way by heading" and "one run stops" are different facts. On a one-way loop's stem only run 0 exists, yet it stops there heading both ways. A full dot with one half offered is right there.

## 2. Steps
1. **service.rs `impl Run`**, beside `passes` (:224): add `stops_at(j)` = `!self.passes(j) || (j == 0 && self.end_back.is_some())`. This is the check now inline at lines.rs:1432, named.
2. **service.rs `impl LineSvc`:**
   - `stop_index(r, k) -> Option<usize>`: the mapping now inline in `stop_only_at` (:302-311), moved out unchanged. `stop_only_at` reads it, stays `#[inline]`, and behaves the same.
   - `runs_at(s) -> u8`: for each live run (`live_runs`, :418) and each k below `run_stop_count(r)`, set bit r if `stops.get(stop_index(r, k)?) == Some(&s)` and `runs[r].stops_at(k)`. Return 3 when `s` is not in `stops`.
   - Bus lines are covered as they are: their `pass` is empty, and a one-way bus loop has one live run.
3. **wasm/lines.rs:**
   - `two_way_stop_ways` (:1432): `if !run.stops_at(j) { continue; }`.
   - New `TrackApi::line_stop_runs(line) -> Vec<u32>` beside `line_stop_only`: `[station, runs]` for each distinct station of `ls.stops` whose mask isn't 3. Empty without `svc_line`.
   - `line_stop_only` (:685-695): keep the early return on an empty `only`. In both the bus and rail branches, mask each packed kind by the stopping runs. With `m = svc_line(id).map_or(3, |ls| ls.runs_at(s))`, the mask is `k & ((m&1!=0) as u8*3 | (m&2!=0) as u8*12)`. Drop pairs that become 0.
   - `set_station_only` (:654-657): replace `if ld.one_way && r == 1 { continue; }` with `if self.svc_line(l).map_or(3, |ls| ls.runs_at(s)) & (1 << r) == 0 { continue; }`. Fix the doc clause at :630-631 to match.
4. **wasm/touched.rs `line_stamp`** (:103): add `self.line_stop_runs(l)` after `line_stop_ways`.
5. **bin/edit_fuzz.rs** (:517): add `a.line_stop_runs(l)` to the readers it calls after each edit.
6. **wasm/oneleg_tests.rs**, new test `t5892_split_station_offers_the_stopping_run_only`, on both running sides. Fixture: `pair(right_hand, 250.0)` and `new_line(&[p, n, s, q])`, as `t3565_far_legs_each_served_one_way` (:185-192). It asserts:
   - `line_stop_runs` lists n and s with different single bits, and leaves out p and q;
   - `set_station_only(l, n, other_run, BOARD_ONLY)` returns 1 and changes nothing;
   - after storing that bit raw with `set_stop_only`, n is missing from `line_stop_only(l)` while `net.stop_only(l, n)` still holds it.
7. **workers/protocolState.ts `ClockLine`** (after `stopOnly?`, :380): `stopRuns?: number[]`.
8. **workers/stateRowsParts.ts:** `Heavy` (:143), `readHeavy` (:635) `stopRuns: [...a.line_stop_runs(id)]`, `lineRowOf` (:317).
9. **workers/clockSnapshot.ts `statsOf`** (:555-560): one local `byStation(v)` replaces the two inline pair-to-record copies (`oneWayAt` :555, `stopOnly` :559) and also builds `stopRuns`.
10. **game/types.ts `LineStats`** (:345): `stopRuns?: Record<string, number>`. Bit 0 is run 0, bit 1 is run 1; absent means both.
11. **ui/inspector/stopOnly.tsx:**
    - `runSide(run, flip)` = `(run === (flip ? 1 : 0)) === rightHand.value ? "left" : "right"`. This is the rule now at :55-58, which `SplitStopDot` then reads.
    - `oneRun(runs)`: 0, 1 or null.
    - `SplitStopDot` takes a `runs: number` prop in place of `oneWay`, with `active = ((runs >> run) & 1) === 1`.
12. **ui/inspector/LineInspector.tsx `stopRow`** (:865-885):
    - `const runs = st.stopRuns?.[s] ?? 3` and `canSplit = !editingStops && runs !== 0`.
    - The `oneway` class (:877) adds ` right` when the one stopping run's side is right.
    - Pass `runs={runs}` to `SplitStopDot`.
13. **ui/inspector/BusInspector.tsx** (:529, :557): `runs={st.stopRuns?.[sid] ?? 3}`.
14. **ui/inspector/RelatedStops.tsx:** a second gradient beside :147 (`x1="1" x2="0"`). The pill (:171-172) uses it when the one stopping run's side is right.
15. **ui/style-inspector.css** (:304): add `.stops li.oneway.right::after { background: linear-gradient(270deg, var(--c) 50%, #fff 50%); }`.
16. **Docs:**
    - **trainworld/docs/ui-inspectors.md:** at :484 the fill side follows the direction that stops there; at :489-492 a half shows only for a direction whose trains stop there.
    - **trainworld/docs/track-and-service.md** :1675-1688, one sentence: a direction whose trains don't stop there has no setting in force, and a stored one applies again once they do.
    - **trainworld/wiki/waiting-and-changing.md** :19: "in either direction that stops there". In the same sentence, fix the stale "Other lines at the same station aren't affected", which has been wrong since T-5274.
17. **Changelog:** `tools/changelog.py add --area scheduling --fix`: "A stop only one direction stops at no longer offers boarding only or disembarking only for the other direction".

## 3. Readers, from a search (each with its one owner)
- **"Run r's trains stop at its stop j"**, owner `Run::stops_at` (new).
  - Read by lines.rs:1432 (`two_way_stop_ways`) and `LineSvc::runs_at`.
  - Left on plain `passes()`, because they ask whether the train runs past: span.rs:315, span/gaps.rs:84, gap_pass.rs:570, :688, :703, wasm/demand.rs:186, wasm/service.rs:988, capacity.rs:1419, :1456, overtake.rs:140, service/build.rs:253, :297, :312, wasm.rs:694.
  - The test helpers oneleg_tests.rs:131 and :166 are unchanged.
- **"Run r's k-th stop is stops[i]"**, owner `LineSvc::stop_index` (moved from service.rs:302-311). Read by `stop_only_at` (service.rs:298) and `runs_at`.
- **"Which runs stop at station s"**, owner `LineSvc::runs_at` (new).
  - Sim: `line_stop_runs` (new), `line_stop_only` (lines.rs:685-695), `set_station_only` (lines.rs:654-657), touched.rs:103, edit_fuzz.rs:517.
  - App, through `stopRuns`: protocolState.ts:380, stateRowsParts.ts:143, :317, :635, clockSnapshot.ts:555-560, types.ts:345, LineInspector.tsx:865-885, BusInspector.tsx:529, :557, RelatedStops.tsx:116, :171.
- **`line_stop_only` output** (masked now), owner `TrackApi::line_stop_only`.
  - App: stateRowsParts.ts:635, then clockSnapshot.ts:559, then `LineStats.stopOnly`. Its readers are LineInspector.tsx:865, BusInspector.tsx:524, :556, RelatedStops.tsx:116, :169, SchedulePanel.tsx:113, StationTimetable.tsx:343, TrainTable.tsx:792.
  - Sim: touched.rs:103, edit_fuzz.rs:518.
  - Tests expected to stay as they are: bus_tests.rs:1314, :1346, :1396, :1407 and stand_in_tests.rs:136, :138, :233, :238. Open bus lines run both ways and stand-ins stop. If one moves, check it against the invariant and don't loosen it.
  - Demand doesn't read it: it reads `LineSvc::only` through `stop_only_at` (span.rs:312).
- **`set_station_only`** (lines.rs:632): called from clockEdits.ts:592, through LineInspector.tsx:885's `stationOnly` op, and from tests.rs:310-321. That T-5274 test is unchanged because every run in it stops at b.
- **Side of a run's half**, owner `runSide` (new). Read by `SplitStopDot` (replaces stopOnly.tsx:55-58), LineInspector.tsx:877 with style-inspector.css:304, and RelatedStops.tsx:147, :171-172.
- **`SplitStopDot` `oneWay` prop:** LineInspector.tsx:884, BusInspector.tsx:529, :557. `LineStats.oneWay` keeps its other readers: LineInspector.tsx:229-233, CrowdingPanel.tsx:315-316, stateRows.ts:401, busLayer.ts:527.
- **`LineStats.oneWayAt` is unchanged**, and so are its readers: stopMarkers.ts:400, busLayer.ts:527, :1363, busStops.ts:116, ferryDraw.ts:230, networkTips.ts:142, RelatedStops.tsx:116, LineInspector.tsx:877, BusInspector.tsx:209.

## 4. Deletes
```
## Deletes
- stopOnly.tsx:46, :61   oneWay prop and `const active = !oneWay || run === 0`
- stopOnly.tsx:55-58     the inline left/right run rule (now runSide)
- LineInspector.tsx:884, BusInspector.tsx:529, :557   oneWay={st.oneWay}
- lines.rs:655-657       `if ld.one_way && r == 1 { continue; }` and its doc clause at :630-631
- lines.rs:1432          the inline `run.passes(j) && !(j == 0 && run.end_back.is_some())`
- service.rs:302-311     stop_only_at's inline run-to-stop-index mapping (into stop_index)
- clockSnapshot.ts:555, :559   the two inline pair-to-record conversions (into byStation)
```

## 5. What the player will see
In a line's stop list, hovering a stop that only one direction's trains stop at shows just that direction's half. That covers a station on one leg of a split, a one-platform station the other direction passes, and a one-way loop's stops. "Set to boarding only" is offered only there; the other side stays empty and can't be clicked. The resting half dot is filled on that same side, in the plain list and the related-lines view, so the dot no longer swaps sides on hover. For one-way loops in left-hand-driving cities, or a reversed list, the fill moves from the left to the right. A boarding-only setting left on a direction that no longer stops there disappears from the stop list, the schedule panel and the timetables. It did nothing before either, and it comes back if trains stop there again. Setting boarding only at a station other lines share no longer puts it on a direction of theirs that passes without stopping. On an open line that once ran one way, clicking the second direction's half now works. There is no new or changed in-game text, and no ack is needed.

## 6. Edit time
- Nothing adds a whole-world scan inside a loop over stops, pairs or lines, skips a cache, or adds whole-save work per edit or preview.
- `runs_at` is O(stops), so `line_stop_runs` is O(stops²) per line: a few thousand steps on the longest lines.
- It runs in `line_stamp` (touched lines only) and `readHeavy` (re-read lines only).
- `line_stop_only` computes it only on lines that have a setting.
- `set_station_only` computes it only for lines stopping in the clicked complex, once per click. It already loops over all lines (lines.rs:642).

## 7. Derived state
Nothing is stored. `stopRuns` is read from the service on each state read, as `oneWayAt` is. The one thing to keep in step is `line_stamp`'s call list (touched.rs:95-107), which must name `line_stop_runs` so a change to it alone re-reads the row. That list is an existing hand copy of `readHeavy`'s calls; the builder's report should name it.

## 8. Production files
- **Sim:** service.rs, wasm/lines.rs, wasm/touched.rs, bin/edit_fuzz.rs, wasm/oneleg_tests.rs
- **App:** workers/protocolState.ts, workers/stateRowsParts.ts, workers/clockSnapshot.ts, game/types.ts, ui/inspector/stopOnly.tsx, ui/inspector/LineInspector.tsx, ui/inspector/BusInspector.tsx, ui/inspector/RelatedStops.tsx, ui/style-inspector.css
- **Docs:** trainworld/docs/ui-inspectors.md, trainworld/docs/track-and-service.md, trainworld/wiki/waiting-and-changing.md
- **Changelog:** trainworld/changelog/next.json, through `tools/changelog.py`

## 9. Done command, tests, fixture
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test` (not `--full`: no routes or capacity move)
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm` (there is a new TrackApi function), then `npm run check --prefix trainworld/app`
- One game run with `node trainworld/checks/play.mjs` on the tree's own Vite:
  - New game in one city. Lay `pair`'s shape (oneleg_tests.rs:32-63) with `window.tw.client.edit` ops, as t3094-oneway.mjs:21-60 lays its ring. Then add line P, N, S, Q.
  - Hover N's and S's dots: one half each, on the filled side. `lineStats[id].stopRuns` gives each one bit.
  - Screenshot to `artifacts/trainworld/t5892-hover.png`. If the shape doesn't build in 2 tries, stop and report the shape needed.
- `node trainworld/checks/gates.mjs --change fix`
- **Fixture:** `oneleg_tests::pair` and `new_line` (:57, :26), as `t3565_far_legs_each_served_one_way`. The scene library (wasm/tests/scenes.rs) has no split station.
- **Budget:** "App logic" plus the Rust tests. No benchmarks and no figure diff: demand reads none of what changes, and the `stop_index` move keeps behaviour identical (bus_tests.rs:1300-1307 checks the spans).
- **Overlap with open trees:**
  - t5900 changes lines.rs and BusInspector.tsx, but it is the hotfix on the 0.4.7.2 base, not master.
  - t5910 and t5950 change only bus sections of the two docs, so this is a docs-only rebase.

## On the edge (not changed)
- **Demand's check differs from the panel's.** Demand's "run r serves stop k" is plain `!passes(k)` (span.rs:315, span/gaps.rs:84, gap_pass.rs:688/703). It lacks the `end_back` first-stop exception that `stops_at` keeps from `two_way_stop_ways`. Whether `pass[0]` is ever true with `end_back` set was not checked. If it is, demand boards nobody at a stop the panel shows as served. File it only if a test shows it.
- **Two rare cases where the list's dot and its halves differ.** Both are true to what trains do:
  - both runs stop heading the same way: half dot on the left, both halves offered;
  - the one stopping run turns back there: full dot, one half offered.
- **BusInspector sends the whole packed byte** (`set_stop_only`). A hidden setting on a direction that doesn't stop there is dropped on the next click at that stop. It wasn't in force anyway.

## 10. Estimate and builder
- Similar finished fix landings of 100-180 added lines took 33-78 minutes from launch to landing, median about 50. These are from launches.jsonl joined with landings.jsonl: t5803 41, t5823 33, t5695 50, t5856 34, t5816 78, t5794 77.
- This one is about 150 lines added and 20 removed, plus a WASM build and one game run: **about 60 minutes (50-80), one landing**.
- Builder: **Gemini Neon** (track-rework line). agent_cargo.py, the npm check, play.mjs and gates.mjs are all in its allowlist.

VERDICT: simplest
edit time ok
derived state: none stored; `line_stamp` must list `line_stop_runs`
visible: a one-way stop's hover shows only its stopping direction's half, on its filled side; settings left on a passing direction are hidden
