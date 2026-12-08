# T-5674 plan: the writers decide which run stops at a station (stage 84-2b)

Line numbers come from the main tree at c3107a215, which has T-5672 and T-5800 landed. T-5673 is being built in `.tw-trees/t5673`, and this plan assumes it lands as its plan says:
- one `autofill(.., hint)`;
- `served_both_ways` calling the new `Network::serving_station` (added after `way_station`, `perdir.rs:145`) and `unserved_heading`.

Paths are under `trainworld/sim/src/track/`.

## 1. Simplest model and invariant

**Model: one function decides. "Stale" means that function would now write something else.**

`autofill` is the only place that decides whether run r lists station st. For each interior station and run, in this order:
1. A Pinned stop the player set keeps the run's choice (`player_one`, `runs.rs:366`).
2. A stand-in the old runs already hold for st (`serves == st`, `node != st`) stays while it still serves this run's way. This is the store-once part: a stand-in is written once and kept while it works.
3. If st's own platform serves this run's way, list st.
4. Otherwise list the nearest station of st's complex that serves that way, as `RunStop { node: m, serves: st }`. This uses `serving_station`, which now returns `Option`, looks only in the complex, and drops the 300 m walk.
5. Otherwise the run passes st.

**The stale test is not a second rule.**
- `runs::resplit(net, runs, stops, one_way, path) -> Option<Runs>` runs `autofill` with the stored path as hint. It returns the new runs only where some run's list of `serves` differs.
- `split_stale` (`runs.rs:598`) goes. Today it is a second copy of the rule, and it disagrees with `autofill`: it only flags leg stations in both runs, so a one-track station kept in both runs after a flip is never re-split.
- A line whose list changed is routed by the writer, never settled on its old stored return.

**Invariant:** for a simple two-way line, `resplit(stored runs)` is None after every edit and every reload. That means the stored runs are what `autofill` writes for the current track, and each listed stop is either a Pinned choice or names a station with a platform serving the way its run arrives (R24).

**Why the stored runs are still re-checked after an edit.**
- Whether a platform serves a way depends on track, and track is also the player's input (a one-way flip, a left-hand switch, a platform removed).
- The only way to skip the check is to list every station in every run and let the router skip an Auto stop nothing serves. I rejected that:
  - the closed stop list would no longer say where trains stop, so demand, capacity and the chip would all have to read the routed cycle;
  - every layer of the router is a compulsory stop today (`cycle.rs` `Pass::new`).
- Re-running the one writer and comparing is the smallest form of the check.

**Two changes to 84-2b as the split plan wrote it.**
- **Write the serving node when the run is written** (step 4), instead of `RunStop::auto(st)` left for the router to move to a sibling.
  - Until T-5807 (84-1b) adds alternates, the router can only stand at `node` or `serves` (`stand_at`, `runs.rs:44-48`).
  - T-5807 hasn't started and waits on T-5803 and T-5543. Writing the node this way means T-5674 doesn't wait for it.
- **The stale rule is asked at six places, not three** (section 2).

**Store the player's choice where today it is only remembered.**
- A shift-click that drops a stand-in (`wasm/lines.rs:488-494`) leaves the kept stop Auto.
- Today `autofill`'s `fresh` test (`runs.rs:399-404`) happens to leave a leg station alone afterwards, but a one-track station gets its stand-in back on the next edit.
- Under the new rule both would come back. So the drop pins the kept stop, as the both-runs branch already does (`:500-509`).

## 2. Every reader and writer of "which run stops at a station" (from a search)

**Writers.** After the change there is one owner, `runs::autofill`. It goes through `serving_station` (`perdir.rs`) and one shared own-platform test.

- **`autofill_with_path`** (`runs.rs:318-501`; `autofill` after T-5673) has three branches today:
  - loop or short line (:353);
  - heavy (:372-480): `smart_picks` :405, `tidy_picks` :406, `way_stops` :407, keep0/keep1 :416-462;
  - plain (:482-500): `player_one` :366, `one_way_by_track` :494.
  - It chooses the branch with `one_way_by_track` (:372) but decides with `way_limited` (:429), two different tests.
  - It becomes one loop over the stations.
- **The same fwd_miss / back_ok test is written twice**, at `runs.rs:429-448` and `perdir.rs:612-626`.
  - Extract one `Network::own_ways(st, pin, pout) -> [bool; 2]`, used by both: whether each run can stop at st's own platform on the entries the path gives.
  - `serves_heading` stays only for complex stations off the path.
- **`smart_picks`** (`perdir.rs:796`) has one caller left after T-5673 (`runs.rs:405`). Deleted.
- **`split_stale`** (`runs.rs:598`) is asked at six places, and all six switch to `resplit`:
  - `world/impact.rs:207` (`affected_lines`)
  - `world/impact.rs:260` (Kept lines)
  - `world/impact.rs:278` (lap 1 only)
  - `world/impact.rs:291` (after routing, with the new run 0)
  - `platgoal.rs:535` (`keep_plats`, every reload)
  - `world/load.rs:64` (fill pass)
  - Which lines qualify also moves into `resplit`. Today `:207` and `platgoal.rs:535` skip asymmetric lines and the other four don't.
- **`seed_empty_lap1`** (`runs.rs:311`), called at `impact.rs:295` and `load.rs:69`: unchanged, goes through `autofill`.
- **`one_way_stop` and friends** (`wasm/lines.rs`):
  - :484-520, a stop in both runs: drop one, pin;
  - :488-494, stand-in drop: now pins;
  - :521-546, `served_both_ways` (:1353; T-5673's merged arm): `serving_station(..).unwrap_or(station)`;
  - :547-578, `one_way_insert` (:1333), then Pinned;
  - :1307 `turned_ones_insert`, :1383 `removal_runs`, :1393 `refill`.
- **Unchanged** (they call `autofill` or write a player's Pinned choice):
  - `runs.rs:252` `drop_station`, `runs.rs:274` `share_new_end`;
  - `net/edit.rs:358-370` (`set_line`'s autofill branch);
  - `wasm/stopchip.rs:31` `set_stop_pick`, `wasm/standin.rs:78` `swap_in`;
  - `save/migrate_runs.rs:93` `derive_legacy_runs` (84-4a).
- **The other `autofill` callers** (T-5673's list) are unchanged and get the new rule:
  - `net/cycle.rs:112`
  - `wasm/lines.rs:30, 56, 92, 123, 290, 512, 562, 915, 1072, 1089`
  - `wasm/crossovers.rs:1889`, `wasm/mend.rs:154`, `wasm/onetrack.rs:259`
  - `wasm/platforms.rs:425, 789`, `wasm/route_search.rs:299`

**Readers.** 84-3a moves these onto the runs; they are listed so the overlap is known.
- In `runs.rs`:
  - `:582` `ones_of`, `:624` `simple_asymmetric`;
  - `:677` `sync_views` (stops, ones, picks, plats);
  - `:728` `routed_back_stops`: simple lines rebuild run 1's list (the stored return's stops) with `back_way_stops` at :732.
- `way_stops` (`perdir.rs:549`) and `way_runs` (`perdir.rs:580`), read at:
  - `net/paths.rs:293, 440`, `net/validate.rs:416`;
  - `platgoal.rs:390, 486`, `save/migrate_runs.rs:154`;
  - `service/build.rs:73, 352`, `wasm/vias.rs:270, 345`;
  - `perdir.rs:650` (`stop_ways`), `:728` (`stand_in`), `:845` (`back_own`).
- They read `picks`, which `sync_views` fills from the runs, so they see the writer's stand-ins. Sharing `own_ways` keeps them agreeing with the writer about own platforms; that is why it is extracted in this landing.

## 3. Production files, and whether routes move

**Code:** `runs.rs`, `perdir.rs`, `world/impact.rs`, `platgoal.rs`, `world/load.rs`, `wasm/lines.rs`.

**Docs:**
- `docs/track-rules.md`: new row E11, an exception to R19: "Out-and-back leaves a station out of a run its platforms cannot serve, unless another station of its complex serves that way."
- `docs/track-and-service.md:1540-1547`: a stand-in is no longer anything within 300 m, and "a station built beside later changes nothing" goes. A station built into the complex is picked up on the next edit or reload.

**Overlap with other tasks:**
- T-5807 (runs.rs, perdir.rs, cycle.rs, complexes.rs) shares two files: run them one after the other.
- T-5803 (paths.rs, complexes.rs, service/build.rs) shares no file, but T-5674 should land after it (section 6).
- T-5543: no shared file.

**Moves routes: yes, a little.**
- Stored stand-ins are kept (step 2), so a save written by today's rule re-splits only where the two rules differ:
  - a run that passes a station which another station of its complex now serves;
  - a one-track station kept in both runs that today's `split_stale` never flagged.
- I expect few NYC lines to change (mostly double track with two-way platforms). NYC figure diff at landing.

## 4. Minutes

Launch to landing of similar track tasks today: T-5670 43, T-5671 135, T-5672 32, T-5800 103 (T-5673 is still running, planned at 55). This one changes behaviour at six places and moves routes, like T-5800.

| Step | Minutes |
|---|---|
| `autofill` loop, `own_ways`, `serving_station` returning `Option`, complex only | 35 |
| `resplit` at the six places, routing a changed line in `rederive_ops` | 20 |
| Stand-in drop pins | 5 |
| Test fallout, t4715 fixture, t3662 strict assert, one new test | 30 |
| Docs (E11, track-and-service text), gates, report | 15 |
| **Total** | **about 105** |

That is under 150, so one task. If the orchestrator wants the figure shift split in two, `resplit` over today's `autofill` could land first on its own, since it already makes edits and reloads ask one rule. I wouldn't split it.

## 5. Left guessed or patched for later stages

- **Readers still rebuild it** from `stops` + `picks` + path (`way_runs`) until 84-3a. The shared `own_ways` keeps them in step until then.
- **`keep_plats` still refills without routing.** A line whose list changes on load is settled and left for `stops_off_path`; 84-3b makes this "re-split, settle, route once".
  - On the edge: if the realsave check shows a line newly broken on NYC or Tallinn load, bring 84-3b's one route call (`CycleInput::on_track`, as `load.rs:71` uses it) into this landing rather than ship a broken line.
- **The 300 m walk stays in two readers:** `way_others` (`perdir.rs:158`, where a click adding a one-track station tries its group) and `stop_ways`' choices (:673). 84-3a removes it together with `way_group`'s walk (:133-139).
- **On the edge: building a station.** "A station built beside later changes nothing" stops being true. R23 and the new E11 allow the change, and R34 lists the lines it affects. It is a visible change: the orchestrator decides and tells Anita after.
- **The no-hint `autofill` branch still calls `net.route`** (`runs.rs:393`); stage 72-8 moves it. `resplit` never takes that branch: with no runnable stored path it returns None and the line is routed as a Kept line.
- **Storage** (84-4, 84-5): nothing here needs it, so going straight to the end state would mean doing all four later stages at once.

## 6. Before go

**Done command.** `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`, everything passing, in particular:
- `oneleg_tests`: the 9 `one_way_stop` calls, both `t3711` tests.
- `perdir_tests::t4715`, with its staggered stops linked into one complex (her 12-05 call).
- `tracksel_tests::t3662` with `!net.line_broken[l]` tried once. If it passes, T-5529 closes here; if not, leave it and don't loop on it.
- `exact_tests::t5122` (:325-333), `stand_in_tests`, `stop_pass_tests`, `impact_tests`, `legacy_merge_tests` (:200 calls `keep_plats`), the `save` tests.
- One new test in `runs_tests.rs`, on `kerbside`, left- and right-hand: after the leg flips from one-way to two-way and back, `resplit` is None for every line, and both stops are in both runs wherever they serve both ways.
- Then `node trainworld/checks/gates.mjs --change fix`, and the deletes gate with `--deletes trainworld/notes/T-5674.md`: symbols `split_stale` and `smart_picks`, net lines at most -40.

**Blast radius.**
- Six `split_stale` call sites and one `smart_picks` caller.
- The behaviour sits under about 125 tests in the files above. I expect 3-10 to fail.
- If more than 10 fail on the first run, the worker writes the cause table and hands back (the split plan's rule).

**Fixture to copy.** No scene in `docs/test-scenes.md` has a one-way leg pair or a complex. Use `kerbside` (`wasm/tracksel_tests.rs:29`, T-3647's scene) for the flip, and `t4715`'s builder for the complex stand-in. No new scene.

**Order:**
1. `own_ways` (no behaviour change, tests stay green).
2. `serving_station` and the `autofill` loop.
3. `resplit` at the six places.
4. The stand-in drop pin.
5. Tests, then docs.

**Model: Opus.** It switches a rule on (E11), moves routes and changes a fixture. Neon is for stages that copy a pattern.

**Money: no new priced step.**
- The re-split runs inside `affected_lines` and `rederive_ops`, which both the edit and its preview go through (`world/reroute.rs:153-154`), so the preview still equals the edit (I4).
- It changes stops, not track, so there is no construction cost. Running cost follows the routed cycle, as today.

**Speed, asked for at landing:**
- The stale test now runs `autofill` for each simple two-way line on every reload, and `serving_station` reaches `complex_of`, a whole-world scan. That scan is what made stop edits take 21 s in T-5803.
- To keep it cheap:
  - `resplit` first checks that some station of the line is way-limited or has a stand-in, as `way_runs` does at `perdir.rs:581`;
  - `serving_station` runs only where the own platform doesn't serve.
- Land after T-5803.
- A board worker at landing runs:
  - the NYC figure diff;
  - realsave on NYC and Tallinn: no newly broken line, and a list of lines whose runs changed;
  - one `perf_bench` NYC load and one `edit_bench` NYC.

VERDICT: PASS. The split plan's model is the simplest that works: one writer, and stale means the writer would now write something else. What I changed:
- six call sites, not three;
- the serving node is written when the run is written, so T-5807 isn't needed first;
- stand-ins already stored are kept, and a dropped stand-in is pinned.

About 105 minutes, one landing, after T-5673 and T-5803.

Ask Anita: once T-5674 lands, building a station into a complex beside a one-way stop will give lines that passed it a stop there on the next edit or reload. The docs currently say a new station beside changes nothing. This is the orchestrator's call to make and tell her after, unless she wants to weigh in first.


## Simplicity check (Neon, 12-08: "simplest")
artifacts/trainworld/review/t5674-simplicity-2026-12-08.md. Two notes for the build:
1. impact.rs :260 (Kept) and :278 (lap1_only) both resplit on d.path before route_cycle: one pre-route check (five sites, not six).
2. impact.rs :291 resplits on runs[0] after route_cycle, then apply_runs (:297) without routing again: a line whose list changed there must be routed again, per this plan's own rule. Also platgoal.rs:541-544 keep_plats updates line_ones and line_runs but not line_picks when a stand-in changes.
Orchestrator call (maps-5d 12-08): building a station into a complex beside a one-way stop gives lines that passed it a stop there on the next edit or reload; accepted (R23, E11), tell Anita after landing.


## Edit time (review 12-08, artifacts/trainworld/review/edittime-plans-track-2026-12-08.md): amendments, part of this plan
- Put the gate inside autofill itself: skip own_ways and path matching when no stop is way-limited and no old stop is a stand-in (as way_runs does at perdir.rs:598).
- Keep the touched-node filter at world/impact.rs:207; resplit must not widen which lines are checked.
- serving_station reads complex_of only (never way_group); lands after T-5814, so that is a stored lookup.

- Superseded by T-5814's redo (12-08): there is no stored complex table. serving_station takes the complexes table built once per autofill pass and passed in; never complex_of per stop.

## After T-5814 (maps-dc 12-08)
T-5814 passes station complexes down as a `ComplexesOnce` (filled the first time it is read; `complexes_in(cx)` in complexes.rs). `runs::autofill` still makes its own per call, and about a dozen callers call it inside a loop over lines (world/impact.rs, world/load.rs, net/cycle.rs, wasm/mend.rs, onetrack.rs, platforms.rs). This plan rebases on T-5814 and makes one `ComplexesOnce` per autofill pass in those loops, passed to `serving_station`, so the stale-test reload and stop edits build the table once (section on the stale test above). report r-6d70bc5e.

## T-5807 folded in (maps-dc 12-08)
T-5807 (Auto stops stand at a complex station serving their way) needs no router change once this writer stores the serving station in `RunStop.node` (step 4): notes/T-5807-plan.md. This landing also rewords R23 in docs/track-rules.md (text in that plan, section 3: "An Auto stop may move to another platform of its station when the track there changes, and stands at another station of its complex that serves the way its run arrives where its own station does not."; code column runs.rs autofill, perdir.rs serving_station; drop "(target: T-5484)") and adds its router-side claim to the new runs_tests.rs test (that plan, section 7). About 10 minutes more.
