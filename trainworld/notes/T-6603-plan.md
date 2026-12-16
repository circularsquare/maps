# T-6603 plan: an old save works out its service once

**Call made mid-build, 12-16 05:01 (orchestrator, to t6603):** The World Sandbox day-73 save is now copied to C:\Users\anita\projects\maps\artifacts\trainworld\scratch\t6603\fetched\trainsworld-world-sandbox-day-73.save, a folder the runner accepts. Rerun your baseline with that path, then build the plan. If another held save is refused the same way, say which in your report and go on without it. A failing test: fix your own code and keep going; stop and ask only before changing a test's expected result, loosening or skipping a check, or changing a rule.

**Call made mid-build, 12-16 05:26 (orchestrator, to t6603):** Neon code review: PASS (trainworld/notes/T-6603-review.md on master). Run the full Rust suite (agent_cargo.py test --full, since the change moves routes), held saves (node trainworld/checks/held-saves.mjs), and the app typecheck, then report. The perf_bench compare on four saves is the orchestrator's after your report. A failing test: fix your own code and keep going; stop and ask only before changing a test's expected result, loosening or skipping a check, or changing a rule.

**Call made mid-build, 12-16 08:08 (orchestrator, to t6603):** The close check refused the landing, and a Neon diagnosis (notes/T-6603-diagnosis.md in your tree) found why: on World Sandbox day 73, removing a station now takes 16.5 s to show instead of 4 s (seconds; the bench notes mislabelled the column as ms: fix that label in notes/T-6603.md), almost all in settle_train_counts after settle_owed, and rail trips per day move +2.9%. Its read: the save is mended at load and decoded with pace_from_save, and running rebuild_service once instead of four times leaves the settle state differently placed. First run remove_station(520) + settle_owed() natively with scans::take_steps() on master and on your tree to pin the sub-step (rounds, pace_merges, unpaced). Then fix the handoff so the mended save's pacing is settled the way master leaves it, without bringing back the three extra rebuild passes if you can avoid it. Done when that edit is no slower than master's in the native timing, rail trips per day on World Sandbox are within about 0.2% of master, and the full Rust suite and agent_cargo.py check pass. Ask with question.py before changing any test's expected result.

**Call made mid-build, 12-16 08:17 (orchestrator, answering t6603's question 1):** Yes. An old save should load and come out the same as before, so keep just the intermediate weekday fleet settles (svc.update_all + settle_unpaced, no timetable or weekend rebuild) for old saves with saved pacing that go through cycle conversion, then one final full service. Don't drop pace_from_save. Done when the World Sandbox save's state after load is byte-identical to master's and the station removal takes about master's 407 rounds; identical saved state is enough for rail trips, no figure run needed from you. Trim any stage that turns out redundant, and check Korea and day 324 keep their load gains. In your report, say in one line that train counts depend on how many settle passes run (line 22: 2/2/2 vs 8/8/9), so I can judge whether that is worth its own task. Question: "T-6603 native master sequence 5.45 s 407 rounds vs tree 16.00 s 1459 rounds. Both ~0.1 ms in pace_merges, all four master passes use identical saved line_pace. Counts change every pass, including line 22 capped 9/10/11 to 2/2/2 BEFORE mending vs 8/8/9 after one final settle. May I preserve just the intermediate weekday fleet settles (svc.update_all + settle_unpaced, no timetable or weekend rebuild) for old saves with saved pacing going through cycle conversion, then one final full service? I would verify exact saved bytes and 407 rounds vs master and trim any redundant stages. Alternative drop"

**Call made mid-build, 12-16 08:27 (orchestrator, answering t6603's question 2):** No. Don't add the headway-rail special case. Each byte-match attempt adds another condition (saved pacing, then cycle conversion, now headway rail), and that is the if/else growth CLAUDE.md says to stop at. The underlying fault is that settling train counts gives a different answer depending on how many passes ran before it. Stop here: undo the partial weekday-settle change so the tree is your Code-written state, and write what your native probe found to notes/T-6603.md (rounds per stage on master and the tree, which stages change which lines' counts, and the retime/end-wait carry in service/build.rs). Then report with Fate: left. I'll run a design round on making a settle give the same answer however many passes come first; T-6603 lands on top of that. Question: "T-6603: weekday fleet passes alone still miss the byte match (497 vs 465 load rounds). Master also updates headway train end waits in retime, retained by service/build.rs across update_all. Can I preserve intermediate retime only where needed for headway rail lines, restricting intermediate weekday settles to old cycle conversion with saved pacing and headway rail (Korea has no headways, day324 still checking), then one final full service? Alternative full rebuilds on all paced old saves would lose Korea and day324 gains. I would isolate the required stages in the native probe and use the exis"

Written 12-16 against master 17ea52724 (after T-6604 moved the join settle after the relay, T-6518 and T-6668). Paths are
under `trainworld/sim/src/track/`. Nothing here was run; the figures are T-6551's (notes/T-6551.md, last section).

## Simplest model and invariant
- **Invariant: a load works out the service and timetables once, after its last change to track or routes.** The only
  later passes are the two that decide from the built service, as on master (frequency lines given trains with water,
  `allocate_unallocated`; kept bus stops dropped, `drop_keeps_except`).
- **Why it is slow now.** `resettle` (world/load.rs) does two jobs: the network half (derive, `settle_lines`, the one-time
  spreads, ends and links) and the service half (`svc.update_all`, the count settle and pacing, departures, `retime`).
  Every load repair calls the whole of it: `TrackWorld::loaded`, the pin reload, each `mend_old_cycles` and
  `relay_load_lines` (through `reload_as_saved`), and up to three times in the line repairs. T-6551 added one more
  repair (joins settle, lines it breaks are mended), so one more full service pass: native World Sandbox spent 26.5 and
  43.3 s in two passes of a 73.8 s load. The mends themselves read no service: they sketch through
  `apply_and_derive_trial`, and `check_line` is the network's.
- **The fix.** Split `resettle` into its two halves. Every step inside `TrackApi::load` up to the joins block runs the
  network half only; the service half runs once, where master's last pass ran (just before "trains and stops").
- **The one reader that needs the service early** is `running_before_repairs` (which lines ran before the repairs, for
  the stopped list). Its rule is a network rule already: a line's `running` is `build_line(net, l).running`
  (service/build.rs: `line_ok`, not broken, both runs build, `line_constructed`). It reads that per line instead of
  `svc.lines`, so the first pass is not needed for it.
- **Why nothing simpler works.**
  - Keeping `loaded`'s pass and folding only the later ones leaves two passes on any repaired save: that is the 112 s.
  - Settling joins before the first pass: T-6604 showed joins must settle after the mend and relay place their turns,
    and those run after it. Moving all of them before it is this plan.
  - A scoped service update for mended lines only is still a second settle and `retime`, path dependent (T-4239).
- **Track rules:** none added, changed or removed. D6 and R13 name `mend_old_cycles`, `mend_one`, `relay_load_lines`
  and `load` as owners; their wording stays true.

## Changes
- **world/load.rs**
  - `resettle` splits into `settle_net` (the network half, with the "settling lines" step) and `rebuild_service` (the
    owed reset, `note_all`, `svc_rest`, "service", "departures and timetables"). `resettle` stays as the two in a row
    for its two late callers in saves.rs.
  - `reload_with` ends with `settle_net`. `reload` and `loaded` follow it with `rebuild_service`, so every other caller
    (tests, `reslot`, `flip_right_hand`) is unchanged.
  - New `opened(net, merge)`: `loaded` without `rebuild_service`, for `TrackApi::load` only.
- **wasm/saves.rs `load`**
  - `TrackWorld::loaded` becomes `TrackWorld::opened`.
  - The pin reload (`reload_with(false, true)`) stays; it is now network only.
  - The three `resettle` calls in "line repairs" become `settle_net`.
  - One `rebuild_service` right after the joins block, before the "trains and stops" step; the `allocate_unallocated`
    and kept-stop `resettle`s after it stay.
- **wasm/mend.rs**
  - `running_before_repairs` reads `build_line(net, l).running` per line in place of `self.w.svc.lines`.
  - `reload_as_saved` becomes `settle_mended(lines)`: `touch_lines` and `settle_net`. Its line setting `rates_from_save`,
    `pace_from_save` and `phases_placed` goes: the one pass must use the save's own flags (a save with no phases places
    them then). `SavedFleet` stays: it still puts the saved trains, rates and departures back over what `set_line`
    rewrote, so the one pass starts from the save.
- **service/build.rs:** `build_line` becomes `pub(crate)`, body unchanged.
- **Stop rule:** native World Sandbox shows "service" more than once after the change, or the bench below has the tree's
  World Sandbox, Korea or day-324 load slower than master's in the same compare: stop and report, don't tune.

## Readers, from a search
- **`resettle`** (owner world/load.rs): load.rs:129 `reload_with`; mend.rs:158 `reload_as_saved`; saves.rs:234, :245, :250
  (line repairs, become `settle_net`); saves.rs:286 (`allocate_unallocated` with water), :294 (kept stops), unchanged.
- **`reload_with`**: load.rs:18 `loaded`, :24 `reload`, saves.rs:200 pin reload.
- **`TrackWorld::loaded`**: production saves.rs:184 only (becomes `opened`). Tests keep the full one:
  legacy_merge_tests.rs:69, runs_tests.rs:931, save/tests.rs:56, :1971, :1982, :1992, :2235, mend_tests.rs:172, :795,
  spread_tests.rs:4113-4337.
- **`reload_as_saved`**: mend.rs:148 `mend_old_cycles`, :211 `relay_load_lines`.
- **`running_before_repairs`**: saves.rs:186.
- **The service inside `load`** (empty from `opened` to `rebuild_service`): mend.rs:99 (moves to `build_line`); after
  the pass: mend.rs:108 `record_stopped`, saves.rs:290 kept stops, :299-301 eras, load.rs:632 `allocate_unallocated`.
  The mend path's own reads are test-only (turns.rs:188 `line_running`) or `.get` (world/ops.rs:579,
  history.rs:823). `lay_old_loops` already runs with an empty service today.
- **`build_line`** (owner service/build.rs): build.rs:702, :824, :829, plus mend.rs.
- **The from-save flags** (owner: the decoder, save/blocks/early.rs:236, :420, :871, late.rs:744-745): read by the
  service half (load.rs:163-187); other writers load.rs:410 `reslot`, :740-741 flip; mend.rs:157 goes.

## Deletes
- mend.rs `reload_as_saved`'s flag line, and the function's name (it becomes `settle_mended`).
- mend.rs `running_before_repairs`'s read of `svc.lines`.
- The service half of every load-time `resettle` before the joins block: `loaded`'s, the pin reload's, each mend's and
  relay's, the line repairs' three.
- No switches, probes or save fields are added.

## What the player will see
Older saves that need repairs when they open (0.4 saves, saves from before stored joins, lines retried after an update)
load faster: World Sandbox day 73 should be back near master's 65 s from before T-6551, and Korea day 1737 and
day 324 no slower. Lines, stops, routes and crossovers come out as now (held saves). A repaired save's train counts and
departures are worked out once, from its saved ones on the repaired track, instead of before the repair and again
after it, so they can differ slightly from master's on those saves; a save that needed no repair loads exactly as
before. No new player text. Changelog (`--fix`, loading, `--note "fixes the T-6551 slowdown"`): "An older save that
needs repairs loads faster again."

## Not asked for
None.

## Edit time and derived state
- **Edit time ok.** Only the load changes. `reload` does the same two halves as before; no edit or preview gains
  whole-save work. The load gains one `build_line` per line for `running_before_repairs`, and only on old saves,
  against at least one whole service pass saved.
- **Derived state: none new.** The service is derived from the network; inside `TrackApi::load` it is empty from
  `opened` until its one `rebuild_service`, and the readers above are all after that point. No new field or flag.

## Done command, tests, saves
- Kind: refactor touching the load path. Budget row "Loading, memory".
- Before editing: `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t6179_day324_loads_in_time --ignored
  --nocapture --secs 600 --save C:\Users\anita\projects\maps\artifacts\trainworld\held-saves\saves\trainsworld-world-sandbox-day-73.save`
  prints the steps: note how many "service" steps master has today. Same run after: one, and its seconds.
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full` (the load path feeds every old-save test).
  An expected value that moves (a count or departure on a mended fixture) is a stop-and-ask, per the rules.
- One new test in wasm/mend_tests.rs, because this regression already happened once (T-6551) and is silent: an old-level
  fixture whose join settle mends a line loads with the "service" step once in the progress log
  (`crate::progress::take_log`, as real_start_tests.rs:37 reads it), and the mended line runs.
- `agent_cargo.py wasm`, then `node trainworld/checks/held-saves.mjs --new <tree WASM dir>`: zero lost or moved lines
  against the reference.
- `npm run check --prefix trainworld/app`; `node trainworld/checks/gates.mjs --change refactor`.
- **Bench the landing needs (orchestrator's builder):** `bench_hold.ps1 -Cores 4 -Run "node trainworld/tools/perf_bench.mjs
  compare <master dist> <tree dist> --saves sandbox=<world-sandbox-day-73>,korea=<united-korea-day-1737>,day324=<game-day-324>,nyc --runs 2"`,
  saves from artifacts/trainworld/held-saves/saves/. If perf_bench can't open a 0.4 save unattended, the fallback is the
  native load test above on master and the tree back to back on the same hold.
- The orchestrator's NYC figure diff beside the landing: zero shift is expected unless NYC's save is repaired on load.

## Production files
- `trainworld/sim/src/track/world/load.rs#loaded#opened#reload#reload_with#resettle#settle_net#rebuild_service`
- `trainworld/sim/src/track/wasm/saves.rs#load`
- `trainworld/sim/src/track/wasm/mend.rs#running_before_repairs#reload_as_saved#settle_mended#mend_old_cycles#relay_load_lines`
- `trainworld/sim/src/track/service/build.rs#build_line`
- Test: `trainworld/sim/src/track/wasm/mend_tests.rs` (one new test).
- **Overlap:** T-6667 holds save.rs and T-6610 world/ops.rs: no overlap. T-6617 edits loops.rs `lay_old_loops`; if it
  also touches world/load.rs `reload_with` (it calls `lay_old_loops`), this plan changes only that function's last
  call, a rebase; launch after T-6617 lands if its plan names `reload_with`.

## Estimate
- About 40 lines changed in four files, one test. Nearest finished: T-6400 (load relay, +58/-13, Astra) 36 min; T-6518
  (load path, Astra) 15 + 41 min; T-6604 (old-save conversion, +103/-54, Astra) 82 min. The full suite, WASM and the
  held-saves run (Korea and day 324 are the long ones) take about 30 of it.
- **About 60 min**, one run. Builder: Astra (every file is under sim/src/track).

VERDICT: simplest
