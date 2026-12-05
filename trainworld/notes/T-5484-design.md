# T-5484 (Stage 4): design and `## Deletes` spec

All line numbers are on master `9834fe3c8`. T-5472 has not landed yet, so this is written for master minus T-5472's listed symbols. Re-grep the counts as the first step after T-5472 lands.

## 1. Short design (for Anita)

**What a line stores**
- Today a rail line stores its stops five times. The real record is the two runs: out and back, each stop with its station, side, platform, and whether you pinned it. Four copies are worked out from the runs: the station list, the one-way stops, the stand-ins (another station a run stops at instead) and the platform picks. One function rewrites the copies after every edit, and several edits still read or write the copies directly.
- After this change the two runs are the only stop record. One-way stops, stand-ins and platform picks are read straight off the runs. The station list you see stays, but it is worked out from the runs in one place and never edited on its own.
- Choosing which platform, or which leg of a split, a run uses moves into the router. An Auto stop may stop at any stop point of its own station (or station complex) that serves the way the train arrives. The router takes the cheapest full cycle and prefers the stop point the line uses now. Today a separate step makes this choice before routing.

**What players see**
- Nothing should change. All of these keep the same controls and the same results:
  - adding, removing and reordering stops
  - shift-click for a one-way stop
  - the track chip
  - tapping the other leg of a split
  - picking a platform
  - Exact stops with their own return list
  - board-only and disembark-only stops
  - waypoints
- Simple stops write the return as the way out reversed, as Auto stops. Exact lets you edit each run. Both store the same two runs, as now.
- One small difference, only if you agree (question 1): a new click would no longer make a run stop at a different station up to 300 m away. It would use another platform of the same station or complex, or pass. Lines that already do this keep running as they are.

**Saves**
- No save-level bump and no server change. The runs block (LRS1, level 72) already holds everything.
- New saves stop writing the copies: LOS1, LPF2, and the per-stop picks in the line record. The code that reads them stays for older saves.
- Every published build is older than level 72. On load, an older save's one-way stops, stand-ins and platform picks are turned into runs once, using the routes the save already holds. The next save writes them in the new form.
- Round-trip check: a save loaded and saved twice must come out byte-identical the second time. Checked on the real NYC and Tallinn saves, with every line still running and NYC rail trips within 1%.

**Your call**
1. Drop the 300 m "other station" stand-in for new clicks? NIMBY Rails and Transport Fever 2 don't have it: a line stops at a platform of the station you clicked. I'd drop it. Then this stage adds no differences from NIMBY Rails or Transport Fever 2. Keeping it means a new divergence row (D3).
2. Older saves: keep their one-way stops and platform picks (option A, my pick), or load them as plain Auto stops that re-pick (option B)? Keeping them costs about 200 lines of load code. The filed target of −1,200 lines is only reachable with B.

## 2. `## Deletes` spec (for `checks/deletes.mjs --change delete`)

The rule that should hold after this stage: **each run's stored list says exactly where that run's trains stop. Anything else about stops is read from it and never stored beside it.**

```
## Deletes
symbols: sync_views, smart_picks, way_stops, way_runs, tidy_picks, tidy_plats, pick_ops, plat_ops, autofill_with_path, pick_of, pick_for, sister_pick, has_sister_pick, picks_with, picks_gone, old_picks, keep_old_picks, picks_due, line_picks, line_ones, line_plats, runs_plats, refresh_line_views, split_stale, plats_now, line_places, keep_plats, picks_at, StopsAt, moved_at, path_serves_at, with_ones, served_both_ways, turned_ones_insert
net lines: <= -800
```

- The format must be exactly this: one comma-separated `symbols:` line and `net lines: <= -N` (`checks/deletes.mjs:28`).
- With option B, change the last line to `net lines: <= -1000`.
- There are no `files:` to delete. The test files are adapted, not removed.
- I grepped every listed symbol across `trainworld/` in `.rs/.ts/.tsx/.py/.mjs/.js/.css`, outside `notes/`. None has a hit outside `sim/src` Rust.

### What happens to each symbol and the code around it

**Router**
- `net/cycle.rs:479` (`stops()`): widen it so an Auto stop also accepts arrival at another stop node of its station or complex that serves the arrival way. This is about +8 to +15 lines.
- The router already reads only `runs` (`wasm/turns.rs:29-63`, `CycleInput::of`).
- Rule R23's code then points at this function.

**`perdir.rs`**
- Delete:
  - `pick_of` (`:42-45`), `tidy_picks` (`:47-58`)
  - `way_stops` (`:541-551`)
  - `sister_of`, `sister_pick`, `has_sister_pick` (`:561-575`)
  - `way_runs` (`:577-639`)
  - `picks_with` (`:687-698`)
  - `old_picks` (`:773-789`), `smart_picks` (`:791-811`), `picks_gone` (`:813-831`), `pick_for` (`:833-836`)
  - `keep_old_picks` (`:1137-1147`)
- Rewrite over runs:
  - `stop_ways` (`:641-685`)
  - `stand_in` (`:700-771`)
  - `way_group`'s walk branch (`:122-141`), if Anita agrees to question 1.

**`runs.rs`**
- Replace the way-stops branch of `autofill_with_path` (`:312-420`) with a short split that follows the stored or hinted path: each station that is one way by its track goes into the run its track serves. Merge it into `autofill` (`:263-268`).
- Delete `split_stale` (`:542-553`), `asymmetric` (`:629-631`), `runs_plats` (`:645-660`), `refresh_line_views` (`:662-675`).
- Turn `sync_views` (`:583-627`) into a station-list-only function called once from `set_line`.
- Keep `ones_of` (`:527-540`) as the one-way getter's code.

**`platgoal.rs`**
- Delete:
  - `picks_at` (`:42-51`)
  - `StopsAt` and `moved_at` (`:53-73`), which are dead code with no callers
  - `stops_at` (`:345-358`)
  - `path_serves_at` (`:360-377`)
  - `plats_now` (`:411-436`), `line_places` (`:438-461`), `keep_plats` (`:505-548`)
- `settle_auto` (`runs.rs:451`) already does what these did.
- Two remaining `line_places` callers switch to reading runs: `passing.rs:408` and `wasm/platforms.rs:235`.

**`net.rs` / `net/store.rs` / `net/edit.rs`**
- In `net.rs`:
  - Delete the `LineData` fields `ones`, `picks`, `plats` and their docs (`:551-566`).
  - Delete `StopRules.ones`, `StopRules.plats` and `with_ones` (`:676-706`).
  - Delete `tidy_plats` (`:709-722`).
  - Delete the columns `line_ones`, `line_picks`, `line_plats` and `picks_due` (`:1229-1236`).
  - Remove `self.plats` from `plats_moved` (`:633-637`).
- In `net/store.rs`: delete the initialisers (`:115-118`) and the accessors (`:967-987`).
- In `net/edit.rs` (`set_line`):
  - At `:356-370`, keep only the "runs empty, so autofill from stops" builder branch.
  - Delete the view writes at `:418-424`.

**Saves**
- In `save/encode.rs`:
  - Delete the LOS1 writer (`:466-483`) and the LPF2 writer (`:1166-1202`).
  - The per-stop picks at `:115-131` write `1` (no picks) for each stop, so the TWT7 body layout is unchanged. That is why no body-level or save-level bump is needed.
- In `save/decode.rs`:
  - Read LOS1, LPF1, LPF2 and the per-stop picks (`:95-137`, `:466`, `:786`, `:1104`) into a load-only table.
  - Rename the local `line_picks` at `:98`.
- `save/migrate_runs.rs:154` reads that table and resolves stand-ins from the stored paths, with no `way_stops`, then clears the table.

**`wasm/`**
- `lines.rs`:
  - Delete `turned_ones_insert` (`:1299-1321`) and `served_both_ways` (`:1345-1353`).
  - Rewrite `one_way_stop`'s `keep_in` (`:524-537`) and `refill` (`:1386-1392`).
  - `line_one_stops` (`:605-607`) uses `ones_of`.
- `platforms.rs`: the `sync_views` calls at `:392, 432, 472, 523, 589, 605` and the `autofill_with_path` call at `:434`.
- `stopchip.rs:31-76`: `set_stop_pick` writes runs directly.
- `crossovers.rs:2418-2435, 2526`, `onetrack.rs:253-261`, `copy.rs:342-344`, and the five `with_ones` calls in `route_search.rs`.

**`world/` and the rest**
- `world/impact.rs:229-230, 265-273, 294-299`
- `world/load.rs:41-60, 792`
- `world/ops.rs:72, 89, 668-672, 907-909`
- `passing.rs:460`
- `service/build.rs:342` reads runs
- `bin/realsave.rs:521, 825` (`picks_due`)

### Traps: names not to list (whole-word collisions or code that stays)

- **Common words:** `stops`, `ones`, `picks`, `plats` are fields, locals, TS `stops`, and `StopRules` members.
- **`stops_at`:** also defined in `pipeline/realcorridors.py:718` and a local at `service/build.rs:135`.
- **`asymmetric`:** a `LineSvc` field (`service/build.rs:340`, `wasm/snapshot.rs:478`).
- **`all_nodes`:** locals in `net/spread.rs:494` and onward.
- **`legs`:** also the module `wasm/legs.rs`.
- **Kept:**
  - `autofill`, which is rewritten
  - `stand_in` and `StandIn` (TS `standIn` is unrelated: `app/src/workers/demandCache.ts:76`)
  - `stop_ways`, `StopWay`, `line_stop_ways`, `line_stop_picks` (the app reads them at `stateRowsParts.ts:573, 577`)
  - `line_stops` (421 hits, including `sim/src/demand/network.rs`)
  - `ones_of`, `match_run`, `one_stop_side`
  - `one_way_by_track`, which is a different word from `line_one_way_by_track`
- **Already T-5472's:** `back_way_stops`, `fwd_stops_of`, `platform_misses`, `run_at_picks`, `exact_asymmetric`, `partner_back`, `route_legs`, `routed_back_stops`. Don't double-count them.
- **Rename-dodge check:** `checks/deletes.mjs:17` flags new names starting `legacy_`, `old_` or `compat_`. Don't call the load-only table `legacy_views`.
- **Comment-only hits the gate still counts:**
  - `net.rs:558, 565, 592`
  - `net/paths.rs:567`
  - `net/stations.rs:818`
  - `wasm/onetrack.rs:253`
  - `wasm/exact_tests.rs:740, 1350, 1540`
  - `wasm/platforms.rs:819`
  - `world/load.rs:48`
  - `save/frame.rs:10`
  - `save/tests.rs:1001`
  - `runs_tests.rs:1`
  - `runs.rs:2, 265, 312`
  - `platgoal.rs:6, 53, 347`
  - `wasm/lines.rs:1346`
  - `pick_ops` and `plat_ops` no longer exist as functions; only these comments name them.

### Non-test line target (estimates, about ±15%)

| Area | Option A | Option B adds |
|---|---|---|
| `perdir.rs` (picks family plus `stop_ways`/`stand_in` rewrite) | −240 … −280 | |
| `runs.rs` | −140 … −170 | |
| `platgoal.rs` | −150 … −160 | |
| `net.rs`, `store.rs`, `edit.rs`, `derive.rs` | −85 … −100 | |
| `save/encode.rs`, `decode.rs`, `migrate_runs.rs` | −70 … −90 | −205 … −225 (`migrate_runs.rs` drops to a stub, decode only skips old blocks) |
| `wasm/*` | −100 … −130 | |
| `world/*`, `passing.rs`, `service/build.rs`, `bin/realsave.rs` | −30 … −35 | |
| `net/cycle.rs` (widened Auto acceptance) | +8 … +15 | |
| **Total** | **−800 … −950** | **−1,000 … −1,180** |

- **Optional extra step, −80 … −110:** `service/build.rs` and `net/validate.rs` match each run's own list on its own path. That deletes the leg handling in `match_kept` (`perdir.rs:301-355`), plus `legs`, `end_once` and `path_serves`.
- **Option A, recommended:** about −880 … −1,060. Gate at −800.
- **Option B plus the extra step:** about −1,090 … −1,290. Gate at −1,000.
- **The filed −1,200 … −1,800 is too high.** About −1,800 would need deletions outside this stage.

### Test and check fixtures affected

**Rust tests: adapt them to read runs, delete none**
- **`wasm/perdir_tests.rs`:** these are the acceptance tests for moving the split and stand-in choice into the router. Keep them: `t3348_split_legs_stop_each_way_on_its_own_leg` (`:97`), `t4678_shift_click_on_each_split_leg_is_a_one_way_stop` (`:174`), `t3348_one_track_pair_on_double_stops_both_ways` (`:209`), `t4715_staggered_tram_stops_y_branch_and_straight` (`:259`).
- **`runs_tests.rs`:** rewrite `t5416_views_derive_from_runs_and_edge_cases` (`:188`). Keep `t5416_migrated_one_way_stop_is_pinned_without_place` (`:330`) under option A.
- **`save/tests.rs`:** 33 hits, including the `picks_due` cases at `:233` and `:1377-1447`. Add one test: a pre-72 save with LOS1, picks and LPF2 re-encodes as LRS1 only, and a second save is byte-identical.
- **Other test files that reference the deleted names:**
  - `wasm/exact_tests.rs` (21)
  - `wasm/plats_tests.rs` (10)
  - `wasm/stand_in_tests.rs` (9)
  - `wasm/oneleg_tests.rs` (9)
  - `derived_route_tests.rs` (5)
  - `wasm/trackflip_tests.rs` (5)
  - `overtake/tests.rs` (4)
  - `wasm/connect_tests.rs` (3)
  - `wasm/stop_pass_tests.rs` (3)
  - `wasm/lanes_tests.rs` (1)
  - `wasm/vias_tests.rs` (1)
  - `wasm/twin_tests.rs` goes with T-5476.

**App and JS checks:** no TS change is needed and no `checks/*.mjs` references these names. The WASM functions the app calls keep their signatures: `line_one_stops`, `line_stop_picks`, `set_stop_pick`, `platform_stop`, `line_visits` (`clockEdits.ts:458, 591`; `stateRowsParts.ts:573-580`).

**Real-save checks:**
- `T-007-real-nyc.save` and `tallinn-repro-day77.save`: every line's `check_line` result unchanged; load, save, load, save comes out byte-identical; NYC total rail trips within 1%, plus the 5 lines that move most.
- `checks/t1826-saves.mjs` is the save check the budget allows near a save change.

**Docs to rewrite (not gated):** `docs/track-and-service.md:1614-1701`, and in `docs/track-rules.md` rows R18 and R23.

### Problems found along the way (for the orchestrator)

1. **T-5472's Deletes blocks don't parse.** `notes/T-5472.md` and `T-5472-s1`, `-s2`, `-s3` use YAML lists and `net:`. `checks/deletes.mjs:28` reads only `symbols: a, b` on one line and `net lines: <= -N`. All four blocks come out empty, so `finish --change delete` fails with "lists no symbols, files or net lines" (`:47`). The fix is to rewrite them as one-line comma lists with `net lines: <= -2300`.
2. **T-5484 switches on the rules row check (`docs/track-rules.md:150`), and two rows will break it.** R24 (`:92`, `find_hop_strict`) and R29 (`:104`, `find_hop`) cite functions T-5472 Stage 3 deletes. Those rows need new code references before T-5484 lands.
3. **Two names in the T-5484 goal no longer exist.** `TASKS.md:645` lists `pick_ops` and `plat_ops`, but on master they only appear in comments. Deleting them saves 0 lines.

**Verdicts by area**

The draft of the design and the Deletes spec: PASS.

The −1,200 line floor as filed against this stage's own work (option A): FAIL.

The Deletes block format in the T-5472 notes: FAIL.

VERDICT: PASS — design and Deletes spec ready to send to Anita; the gate is set at −800 (option A) and moves to −1,000 if she picks option B.
