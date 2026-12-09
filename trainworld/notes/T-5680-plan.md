I couldn't save this as a file because Write is turned off in this session. The plan is below, for the orchestrator to save as `trainworld/notes/T-5680-plan.md`. I ran no commands: everything here comes from reading master and the notes. T-5866 landed on master as f4aa70dc3 while I was reading, so every line number is master's after it.

# T-5680 plan: delete the stored stop copies (84-5b)

Written against master f4aa70dc3, which includes T-5677, T-5678, T-5660 and T-5866. Paths are under `trainworld/sim/src/track/` unless they say otherwise. Nothing was built or run.

## Context
- The split plan's row 84-5b (artifacts/trainworld/review/track-split-plan-2026-12-07.md:193) is older than four landings that took parts of it:
  - T-5660 already deleted the five T-5197 workarounds (`restore_plats` and the re-pushes; notes/T-5660-check.md:7).
  - T-5675 deleted `back_way_stops`, `fwd_stops_of`, `picks_with` and `line_places`. T-5866 deleted `back_own`.
  - T-5677 deleted `old_picks`, `keep_old_picks` and `picks_due`. T-5678 took the save writer off the copies.
- So the task's "about -450 lines" is stale. About -40 to -60 non-test lines are left, spread over about 40 files.
- T-5484 closes when this lands. T-5687 waits on it ("the caches lose their last writers there", t5681 design :154).

## 1. Simplest model and invariant
- **Model:** a line's one-way stops, stand-ins and platform picks are stored once, in its runs (`LineData::runs` / `Network::line_runs`, saved in `LRS1`).
  - `LineData` loses `ones`, `picks` and `plats`. The network loses `line_picks`.
- **The bridge until T-5687:** the old stop router's `StopRules` is `Copy` and borrows `ones` and `plats` as slices. So for now:
  - the network keeps two read caches, `line_ones` and `line_plats`, written by one function from `line_runs`;
  - a candidate `LineData` that asks for rules works them out from its own runs (`run_rules`), for that one borrow.
- **Invariant:** for every live rail line `l`:
  - `line_ones[l] == ones_of(net, line_runs[l], line_one_way[l])`;
  - `line_plats[l] == runs_plats(line_runs[l], _)`;
  - both are written only by `write_line_views`;
  - nothing reads a line's stand-ins from anything but its runs (`picks_of`, `RunStop::serves`).
- **Why nothing simpler works:**
  - **Delete the two caches too:** about 40 `line_rules` readers in the old router (`match_run`, `legs`, `one_stop_side`, `platform_misses`) would have to read the runs instead. That is the T-5683..T-5687 chain, about 600 minutes, and T-5683 waits on her yes.
  - **Keep `LineData.ones/plats` until T-5687:** this keeps 13 `sync_views` calls as a repair step after candidate edits. It also keeps the stale reads they cause (`swap_in`'s rules, `follows` comparing untidied picks).
  - **Make `StopRules` own its vectors (`Cow`):** it would lose `Copy` across the whole router, adding clones that T-5687 then deletes.
- **On the edge:**
  - The two caches and `RunRules` exist only because `StopRules` borrows. T-5687 deletes all three, with `StopRules.ones`/`.plats`.
  - `stops` and `line_back.stops` are still derived copies of the runs. They are out of scope.

## 2. Steps
1. **net.rs, `LineData`:**
   - Delete the fields `ones`, `picks` and `plats` with their docs (:593-608). Fix the `runs` doc (:637-639: `stops` is a view written by `sync_stops`).
   - `same_service` (:673): drop the three fields from `bare`.
   - `plats_moved` (:684-704): delete the `self.plats` loop. `ones_flipped` (:708-721): delete the `self.ones` loop. Both now report run changes only.
   - `rules` (:724-726) becomes `rules<'a>(&'a self, rr: &'a RunRules, line: u32) -> StopRules<'a>`.
   - New `pub struct RunRules { ones, plats }` beside `StopRules`. Its doc says it is held for one `StopRules` borrow and that T-5687 deletes it.
   - Delete `tidy_plats` (:761-775) and the network field `line_picks` (:1282-1283).
   - Docs to fix: `line_ones`/`line_plats` (:1280, :1284) become "read cache of the runs for the old stop router (`write_line_views`), until T-5687"; `ONE_UNSETTLED` (:651) now refers to `SavedStops::ones`; :335.
2. **runs.rs:**
   - `sync_views` (:793-827) becomes `sync_stops`. It keeps `share_ends` and the `stops` merge and drops :824-826. Doc: the only writer of `stops` from the runs. Fix the module doc at :2.
   - New `LineData::run_rules(&self, net) -> RunRules`, holding `ones_of(net, &self.runs, self.one_way)` and `net.runs_plats(&self.runs, true)`. These are exactly the values `sync_views` wrote, so synced candidates read what they read today.
   - New `Network::write_line_views(&mut self, i, mid_batch)`: `line_plats[i] = runs_plats(&line_runs[i], mid_batch)` and `line_ones[i] = ones_of(self, &line_runs[i], line_one_way[i])`.
   - `refresh_line_views` (:864-877): the loop calls `write_line_views(i, false)`. The `line_picks` line (:875) goes. Fix its doc.
3. **net/edit.rs, `set_line`:**
   - :371 calls `d.sync_stops(self)`.
   - Replace :414-420. Rail lines call `write_line_views(i, true)` after `line_one_way[i]` is set at :428; bus and ferry lines clear both caches.
   - Why this changes nothing: `tidy_plats` and the `all` filter do nothing to `runs_plats` output, whose nodes are run nodes, one per node and side.
   - Delete :463.
4. **net/store.rs:** drop `line_picks` (:116, :515), its accessor (:978-981), and the three fields in `line_data` (:632-634). Fix the docs at :974 and :986.
5. **perdir.rs:**
   - Delete `pick_of` (:43-46; it has no callers) and `tidy_picks` (:48-59).
   - In `keep_backs` (:880-895), drop `picks` from the tuple and delete the arm for lines with no runs (:891-895). With no runs the stand-ins were empty: `way_stops(.., &[])` gives `(stops, stops)`, which is what `run_nodes` gives on empty runs.
   - At :904, pass `&picks_of(&self.line_runs[i])`, bound before the closure.
   - Fix the comment at :755 and the doc at :236.
6. **net/paths.rs, `way_beside`** (:621-622): the first test becomes `self.line_runs(l).iter().flatten().any(|s| s.serves != s.node)`. Drop `way_stops` from the doc (:617-620).
7. **save/migrate_runs.rs:190** (T-5533's lenient re-derive): `picks: picks_of(&self.line_runs[i])`. Keep `plats` reading the `line_plats` cache: there the cache is the pre-axis-turn value the code uses today.
8. **save/decode.rs:** rename the local `line_picks` (:100, :108, :116) to `picks`. Drop the three fields from the literal at :132.
9. **The 30 callers of `LineData::rules` (29 in production, 1 test).**
   - **Rule:** where `d` is `net.line_data(id)` with its runs untouched, call `net.line_rules(id)`. That gives the same values with no extra work.
   - Everywhere else, `let rr = d.run_rules(net);` and then `d.rules(&rr, id)`. When unsure, use this form: it is right for any `d`.
   - **Calls to `net.line_rules(id)`:**
     - wasm/lines.rs:28, :91, :239, :287, :709, :1063, :1078;
     - :112 and :117 (bind once, before the loop);
     - :1392 (`refill`: every caller passes a fresh `line_data`, at :309, :409, :421 and links.rs:1274);
     - :1406 and :1416 (`stopped_at`, caller :279);
     - wasm/detour.rs:71; wasm/onetrack.rs:260;
     - wasm/exact_tests.rs:1921, if its `d` is `line_data(l)`.
   - **Calls to `run_rules`:**
     - wasm/lines.rs:432 (`plan_removal_ops`' line) and :515 (`keep_in`, after `sync_stops`);
     - wasm/onetrack.rs:304;
     - wasm/platforms.rs:392 and :424 (after `sync_stops`);
     - wasm/standin.rs:48-49 (one `rr` for both) and :70 (`swap_in` candidates);
     - wasm/crossovers.rs:2361; wasm/vias.rs:310 and :373;
     - world/load.rs:73, :148 and :176 (after `on_track`).
   - **`turned_ones_insert`** (wasm/lines.rs:1300-1320, where `d` is `before` and fresh): `d.ones` at :1302, :1303 and :1315 becomes `net.line_ones(id)`. :1316 becomes `net.line_rules(id).with_ones(&turned)`.
10. **The other 12 `sync_views` calls become `sync_stops`**, otherwise unchanged:
    - net/cycle.rs:142, :170; passing.rs:477;
    - wasm/lines.rs:514; wasm/onetrack.rs:262;
    - wasm/platforms.rs:388, :423, :500, :561, :575;
    - world/impact.rs:313, :326.
    - Also the comment at wasm/platforms.rs:790.
11. **Small readers:**
    - wasm/links.rs:1261 and wasm/onetrack.rs:216: delete the `line_picks` test. The `line_runs` test on the next line already checks both `node` and `serves`.
    - wasm/copy.rs:351-353: delete. The runs are remapped at :355-364, and `set_line` works out the rest.
    - world/impact.rs:150-151 (`follows`): delete. The runs line at :152 stays.
    - wasm/platforms.rs `station_platforms` (:1078, :1112, :1116): take `plats: &[(u32, u8, u8)]` as a parameter. Its callers in `line_platforms` pass `net.line_plats(line)` once: :176, which is inside a loop over every node, and :191. Never work it out inside, because that would be a whole-world loop.
    - world/ops.rs:63 and :80 keep reading the caches. They are readers for T-5687. Only the doc at :123-124 changes.
12. **`LineData` literals:** drop `ones`, `picks` and `plats` at:
    - wasm/bus.rs:42, wasm/ferry.rs:63, wasm/lines.rs:57;
    - bench.rs:213; bin/realsave.rs:351, :469, :820;
    - tests.rs:1422; save/tests.rs:21, :219, :2123;
    - wasm/balloon_tests.rs:223, :293, :370; wasm/built_day_tests.rs:29.
13. **Doc comments that name the deleted fields:** legacy.rs:280, platgoal.rs:3, wasm/platforms.rs:49 and :413-414, plus those named in steps 4 and 5.
14. **Tests:**
    - wasm/tests/util.rs: new `saved_row(net, l) -> SavedStops`, built from `ones_at`, `stand_in_of` and `plat_of`. `older_save` uses it (:124). So do runs_tests.rs:347-351 and :380-384, in place of their three cache reads.
    - runs_tests.rs `t5416_views_derive_from_runs_and_edge_cases` (:166-194):
      - use `expected.sync_stops` and assert `stops`;
      - the run-1-only case asserts that `ones_at` holds `b`;
      - the one-way case asserts that `ones_of(.., &d_ow.runs, true)` is empty;
      - fix the module doc at :1.
    - save/tests.rs:1349: delete. Drop `tidy_plats` from the comment at :1024.
    - wasm/exact_tests.rs:1177: delete. Drop `line_picks` from the doc at :1133, and fix the comment at :1553.
    - world/impact_tests.rs `partner_back_of` (:787-797): its arm for lines with no runs goes, as in step 5.
    - wasm/stand_in_tests.rs `readers_agree` (:70): add two asserts of the invariant, `line_ones(l) == ones_at(n, l)` and `line_plats(l) == plat_of(n, l)`. Every T-4909, T-4938 and T-5866 sequence then checks it at each step.
    - wasm/mend_tests.rs `t5531_real_saves_hold_invariants` (:354): after load, a rail line whose caches differ from `ones_at`/`plat_of` goes into `bad`.
15. **Docs:**
    - docs/track-rules.md R18 (:96): the Code cell becomes `runs.rs` `Runs`, `RunStop`, `share_ends` and `net/cycle.rs` `CycleRuns`; drop "`(target: T-5484)` one list".
    - docs/track-rules.md R23 (:101): the Code cell becomes `runs.rs` `settle_auto` and `net/cycle.rs` `Pass::stops` (confirm both names by grep); drop "`(target: T-5484)`".
    - docs/track-and-service.md:1597: "`LineData::ones`" becomes "a pinned stop in one run (`RunStop`)".
    - docs/track-and-service.md:1632-1633: "stand-in in `LineData::picks`" becomes "stand-in (`RunStop::serves`)"; "`LineData::plats`" becomes "the run stop's `place`".
    - notes/T-5680.md gets the Deletes block below.

## 3. Readers, from a search, with one owner each
- **`LineData::{ones, picks, plats}`: deleted. Owner afterwards: `LineData::runs`.**
  - net.rs:673, :686, :710, :725;
  - net/edit.rs:414, :415, :419;
  - net/store.rs:632-634 (writer) and runs.rs:824-826 (writer);
  - wasm/copy.rs:351-353; wasm/lines.rs:1302, :1303, :1315; wasm/platforms.rs:1112, :1116;
  - world/impact.rs:150, :151;
  - the literals in step 12;
  - tests: runs_tests.rs:176-178, :186, :193 and save/tests.rs:1349.
- **`LineData::rules`: new signature. Owner: `LineData::runs`, through `run_rules`, or the cache for a stored line.** The 30 callers are in step 9.
- **`line_picks`: deleted. Owner afterwards: `line_runs`, through `picks_of`.**
  - net.rs:1283; net/store.rs:116, :515, :633, :979-980;
  - net/edit.rs:415, :419, :463; runs.rs:875;
  - net/paths.rs:622; perdir.rs:880 (passed on at :892 and :904);
  - wasm/links.rs:1261; wasm/onetrack.rs:216; save/migrate_runs.rs:190;
  - tests: runs_tests.rs:349, :382; exact_tests.rs:1133, :1177; impact_tests.rs:793;
  - a local variable name only: save/decode.rs:100, :108, :116.
- **`line_ones` and `line_plats`: kept until T-5687, one writer (`write_line_views`).**
  - Writers afterwards: `set_line` for its own line, mid-batch; `refresh_line_views` for every rail line at the end of each `derive` (called from net/derive.rs:301 and save/migrate_runs.rs:200). `set_line`'s delete branch clears them (:462, :464).
  - Readers left for T-5687:
    - net/store.rs:975-977, :984 (`line_rules`, which has 39 callers), :987-989;
    - legacy.rs:289; platgoal.rs:264, :286; world/ops.rs:63, :80; save/migrate_runs.rs:190 (`plats`);
    - `line_platforms` and `turned_ones_insert`.
  - Readers dropped here: net/store.rs:632, :634.
  - Tests: runs_tests.rs:348, :350, :381, :383 move to `saved_row`. exact_tests.rs:1176 and mend_tests.rs:107, :115 stay.
- **`sync_views`: renamed `sync_stops`, the owner of `stops`.**
  - The 13 calls in steps 3 and 10; tests runs_tests.rs:174, :192.
  - Comments: net.rs:638, runs.rs:2 and :793, runs_tests.rs:1, exact_tests.rs:1553, wasm/platforms.rs:790, world/ops.rs:124.
- **`tidy_picks`, `tidy_plats` and `pick_of`: deleted.**
  - Code: net/edit.rs:415, :419; runs.rs:875.
  - Comments: perdir.rs:755, net.rs:607, save/tests.rs:1024.
  - `pick_of` has no caller.
- **Kept: `way_stops`, `way_runs`, `pick_for` and `sister_pick`. Owner: converting older saves.**
  - Their only caller after this landing is save/migrate_runs.rs:159. It turns the stand-ins a save from before level 72 stored into run 0's nodes.
  - `has_sister_pick` and `sister_of` stay for `stop_ways` (perdir.rs:674, :694).

## Deletes
symbols: sync_views, tidy_picks, tidy_plats, pick_of, line_picks
net lines: <= -40   (non-test source)

Kept from the split row, with the reason: `way_stops`, `way_runs`, `pick_for`, `sister_of`, `sister_pick` and `has_sister_pick` (older-save conversion and the stop chip). The five T-5197 workarounds were already deleted by T-5660.

## 5. What the player will see
Nothing. Trains, routes, stop markers and saves stay as they are. The save stopped reading these copies in T-5678, and every reader now gets the same values from the runs. There is one place where a value can differ: a candidate line that swapped a stop for another node of its station. Its rules now come from its own runs instead of the old line's. The node it drops is no longer a stop of that candidate, so no route changes. There is no new text and no changelog item.

## 6. Edit time
- **Less work on every edit:** `refresh_line_views` runs at the end of every `derive`, so on every edit and preview. It no longer runs `picks_of` and `tidy_picks` for every rail line.
- **Candidate rules:** about 13 sites now run `ones_of` and `runs_plats` once on the candidate's own runs. Each costs at most the square of that line's stop count.
  - The busiest is `stand_in_tier_with` (standin.rs:70). It runs once per swap-tier station in a marker refresh, next to the `edited_stops_memo` route it already pays for.
  - The 16 sites with an untouched line read the cache, so they do no new work.
- **No whole-world scan inside a loop over stops, pairs or lines:** `station_platforms` gets its platform picks passed in (step 11).
- **No cache skipped.** The router still reads `line_rules`.
- **No whole-save work per edit or preview.**

## 7. Derived state
- `line_ones` and `line_plats` are two read caches of the runs.
  - One writer, `write_line_views`, called from `set_line` and `refresh_line_views`.
  - Checked against the runs by `readers_agree` and by the real-save test.
  - Deleted by T-5687.
- `RunRules` is worked out on each read and never stored.
- `LineData::stops` and `line_back.stops` are still derived (written by `sync_stops` and `routed_back_stops`). Unchanged here.

## 8. Production files
- **Code:**
  - net.rs, net/edit.rs, net/store.rs, net/cycle.rs, net/paths.rs;
  - runs.rs, perdir.rs, passing.rs, platgoal.rs (doc only), legacy.rs (doc only);
  - save/decode.rs, save/migrate_runs.rs;
  - world/impact.rs, world/ops.rs (doc only), world/load.rs;
  - wasm/lines.rs, wasm/platforms.rs, wasm/onetrack.rs, wasm/links.rs, wasm/copy.rs, wasm/standin.rs, wasm/vias.rs, wasm/crossovers.rs, wasm/detour.rs, wasm/bus.rs, wasm/ferry.rs;
  - bench.rs, sim/src/bin/realsave.rs.
- **Tests:** runs_tests.rs, save/tests.rs, tests.rs, wasm/exact_tests.rs, wasm/balloon_tests.rs, wasm/built_day_tests.rs, wasm/stand_in_tests.rs, wasm/mend_tests.rs, wasm/tests/util.rs, world/impact_tests.rs.
- **Docs:** docs/track-rules.md (R18, R23), docs/track-and-service.md (:1597, :1632-1633), notes/T-5680.md.
- **Read only:** save/encode.rs, net/validate.rs, wasm/route_search.rs, wasm/legs.rs.
- **Overlap with other work:**
  - T-5685 (stop clicks, next in line) rewrites `add_stop_with` in wasm/lines.rs and deletes `turned_ones_insert`. Whichever lands second rebases. If T-5685 lands first, step 9 loses four sites.
  - t5348 is in flight on track work. At launch, check its `git diff --stat` for platforms.rs, crossovers.rs and cycle.rs.
  - t5900 never lands, and t5901 touches demand only.

## 9. Done command, tests, fixtures
- **Worker (Neon):**
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py check` (realsave, bench and lanes_parity must compile)
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t5531_real_saves_hold_invariants -- --ignored --nocapture`: NYC and Tallinn must show `same=true`, `copies=false`, no new breaks, and caches equal to the runs.
  - `node trainworld/checks/deletes.mjs trainworld/notes/T-5680.md`
  - `node trainworld/checks/line-limit.mjs`
  - `node trainworld/checks/gates.mjs --change delete`
- **Not needed:** `--full`, a figure diff, benchmarks, or `t1826-saves.mjs`. By construction no route or save changes. Budget row: "Trip figures, sim", without `--full`.
- **Fixtures** (no new scene):
  - `ones_at`, `stand_in_of`, `plat_of` and `older_save` in wasm/tests/util.rs (:90-133);
  - `rig()` (stand_in_tests.rs:41), t4938's `quad()`, and `readers_agree` (:70);
  - `scenes::double_line()` (wasm/tests/scenes.rs:115) with `one_way_stop` (wasm/lines.rs:455);
  - `load_real` in mend_tests.rs.
- **Stop rules:**
  - More than 10 failures on the first test run: write the cause table and hand back.
  - A failure traced to one of these five edges: report it, and keep the runs' answer unless it breaks a rule row.
    1. `follows`: today it compares the untidied picks `sync_views` wrote with the tidied stored ones, so a carried line could read as edited.
    2. `ones_flipped`: a one-run stand-in no longer yields a no-op `Op::Line`.
    3. `picks_of` replaces the tidied copy in `keep_backs` and `migrate_runs`. Tidying only dropped stand-ins of a player's one-way stop, or stand-ins on a listed station, and the writer makes neither.
    4. `swap_in` candidates' rules now come from the candidate's runs.
    5. `way_beside` now watches a line with a stand-in that the tidied copy had dropped.
  - A shape that doesn't reproduce in 2 runs: stop and report the shape needed.

## 10. Estimate and builder
- **Similar finished work, launch to landing** (launches.jsonl, landings.jsonl):
  - T-5661, a delete: 63 min (+103/-157)
  - T-5678: 60 min (+28/-31)
  - T-5677: 77 min (+124/-143)
  - T-5660, a wide refactor: 82 min (+234/-340)
  - T-5679, tests only across 15 files: 70 min
- **This task:** about 60 edits in about 40 files. Nearly all are one to three lines and found by the compiler, plus one new helper of about 15 lines.
- **80-90 minutes, Gemini Neon** (track work), one landing. Every command above is in Neon's allowlist, as for T-5678.
- **Fallback split if the crate isn't compiling by minute 60:**
  - Land the stand-in half alone as T-5680, about 30 minutes of the work: `LineData.picks`, `line_picks`, `tidy_picks`, `pick_of`, steps 4-8, and the links/onetrack/copy lines from step 11.
  - File the `ones`/`plats` half as a new task that T-5687 waits on: `RunRules`, `sync_stops`, the 30 callers and `tidy_plats`.

No question for Anita.

VERDICT: simplest
edit time ok
derived state: two read caches (`line_ones`, `line_plats`) with one writer, checked against the runs; T-5687 deletes them
visible: nothing
gaps:
- On the edge: the caches and `RunRules` exist only because `StopRules` borrows; T-5687 owns them.
- `way_stops` stays, to convert older saves.
- `stops` and `line_back.stops` stay derived copies; out of scope.
- The split row's "-450 lines" was stale: T-5660, T-5675, T-5677, T-5678 and T-5866 took most of it.
