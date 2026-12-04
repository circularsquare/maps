# T-5414 Option A: free one-time cycle mend on loading a pre-v0.5 save, and the fixture migration (design, round 2)

This is a design only. No `.rs`, `.ts`, `.tsx`, `.mjs` or `.py` file changed, and nothing was built or run. Line numbers
are from this tree (branch `tw/t5414-option-a-design`, on top of 333056dc7). It follows Anita's 12-03 call: loading a
pre-v0.5 save runs a one-time free turnback/re-route pass **only on lines whose saved runs fail the full cycle**, and
valid lines are left alone. New edits enforce the full cycle strictly. It assumes T-5415a/b (`route_cycle`,
`lay_candidates`, `ensure_terminal_scissors`, `line_crossovers`) have landed, and composes with T-5416 (`LRS1`) and
T-5417 (freeze) whichever lands first.

Live baseline (12-03, today's build, which still lays `lay_old_turnbacks` on load): **`T-007-real-nyc.save` has 8 of
109 rail lines failing `cycle`** (10 ends: PATH, 6 LIRR branches, HBLR), and **`tallinn-repro.save` has 4 of 14**
(Line 6, Line 11 = id 16, Line 12, Line 13; `notes/T-5419.md:36`). Those lines run today. Under strict checking, any of
them Option A can't mend **stops running**. That is the visible cost of this design (Q-A5).

## Round 2: Neon's audit (`artifacts/trainworld/gemini/t5414-option-a-audit.md`) → fix

Every finding was checked against this tree; all hold. Where the fix lives:

| # | Audit finding (verified at) | Fix (section) |
|---|---|---|
| 1.1a | Step 4 wrote step 2's pre-split `cycle.runs`; candidates are chainage intervals, `Op::Split` re-ids hosts | After laying, `route_cycle` runs again **existing-only** on the post-lay network and that cycle is written (§1.3 steps 3-5) |
| 1.1b | `sketch(op, true)`'s bool is `checked`, not `built` (`world/history.rs:342`) | Built-ness is set by `lay_candidates(built_like_host)`, which matches the host piece as `plan_turnback_ops` does today (`wasm/crossovers.rs:2732-2733`). Blueprint ones join `net.auto_turnbacks` so the load's loop (`wasm/saves.rs:142-150`) records them. Sketches are **unchecked**: a checked sketch would reject the lay because the line being mended still fails strict. Invariant 6 is reworded (§1.3, §2) |
| 1.1c | Every `sketch` pushes onto `sketch_shares` (`history.rs:345`), only `unsketch` pops, `reload` never clears | A new `TrackWorld::keep_sketches(n)` pops `n` entries when a trial is kept. The end of `load` does `debug_assert!(sketch_shares.is_empty())` (§1.3). Today's `lay_old_turnbacks` has the same leak; it is deleted |
| 1.2 | `merge_old_stations`' `ran`/`broke` use strict `check_line` (`world/load.rs:104`, `:139`), so no line in `M` guards a merge | A **load-only lenient window** (`Network::cycle_lenient`, §1.2). `check_line` is lenient for the whole of `TrackWorld::loaded`, so `merge_old_stations` sees `M` as running and rolls back a merge that breaks one |
| 1.3a | `sync_shares_on_load` (`load.rs:65`, `:456-483`) calls `share_plan`, whose `check_route_with` (`shares.rs:449`) is strict, so shares on `M` are reset to 1 before Option A | The lenient window covers `sync_shares_on_load`. Option A mends each **share route** too, and only a share route it can't mend drops its share, which is reported in `load_unshared` (§1.3 step 6) |
| 1.3b | Reloading with `phases_placed` "as saved" re-places `V`'s phases. Leaving it `true` skips the mended lines | `M`'s lines run during the lenient `loaded`, so `place_departures(&all)` (`load.rs:82-87`) places them **once**, together with `V`, and sets `phases_placed = true`. The final reload keeps it `true`. No second placement happens (§1.4) |
| 1.3c | The fleet restore was gated on "anything changed", which skips it for an unmendable-only `M` | `SavedFleet` is taken **after** `loaded` for every line. Whenever `M` is non-empty it is restored, followed by the strict final reload, even when nothing was laid (§1.4) |
| 1.4 | `reroute_against_ways` (`saves.rs:63-79`), `stop_every_pass`, `straighten_legs` run after Option A with no full-cycle check, and don't keep `runs` | Each of the three keeps a line change only if that line's strict `check_line` is no worse than before and no Pinned `(side, place)` moved. Otherwise the change is reverted, or on an old save the line goes through the same mend (§1.5) |
| 1.5 | `shonei-server/trainworld_savecheck.go` `twSaveLevel` not mentioned | Added to the landing checklist (§1.1) |
| 2.1a | G1's `lay_turns` + `line_data` still fail: `line_data` emits only `Op::Line`, and `kept = None` derives run 1 via `partner_back` (`perdir.rs:824-857`) | G1's helper emits `Op::Batch([Op::Line, Op::Back])` from `lay_cycle_free`'s existing-only cycle, one undo (§3 G1) |
| 2.1b | `capacity/tests.rs:987-1010` pins edge `wide` by id | A test-local recipe that disables candidates on `wide`'s corridor (§3 G1) |
| 2.2 | Count errors: "72 files"; `daily.rs:415/435/480/557` | Re-measured: 89 lines in 59 files under `sim/src` (1 is the doc comment `wasm.rs:89`). `daily.rs` opt-outs are at :358, :436, :558 (§3) |
| 3.1a | The NYC test loads at `OLD_CYCLES`, which skips `OLD_NODE_STATIONS` (≤47) and `OLD_STATION_WAYS` (≤18). NYC predates 48 (`notes/T-2064.md:5`) | Both loads use the **save's header level** (`T5414_LEVEL`). Baseline `B` is the same level with the mend switched off (§4.1) |
| 3.1b | Deleting `lay_old_turnbacks` puts up to ~109 NYC lines into `M`. `load_stopped = 0` is unverified, and the 3× timing is at risk | Expectations are restated against the 8/109 live baseline (§4.1). A hard timing figure, plus a grouped-commit fallback (§1.6) |
| 3.2a | A 4th reason `noTurn` breaks `t5407`'s `why === 'noRoute'` (`checks/t5419-tallinn-invariants.mjs:393`) | If Q-A1 is approved, `t5407` accepts `noTurn` when the line's issue is `NoWayBack` (§4.2) |
| 3.2b | The `cycle` check only reads running lines (`t5419…mjs:70`, `:115`), so a stopped line passes vacuously | `t5414_option_a_tallinn` asserts Lines 6, 11 (id 16), 12 and 13 are each **mended and running**, with `load_stopped` empty. The mjs `cycle` case gains the same named-line assert (§4.2) |

## 0. Code facts this rests on

- **Load order** (`wasm/saves.rs:90-170`): decode (:93); `TrackWorld::loaded(net, level <= OLD_NODE_STATIONS)` (:121).
  `loaded` → `reload_with(merge, load=true)` (`world/load.rs:27-94`): derive (`line_broken[l] = check_line(l).is_err()`),
  `keep_backs` (:46), `merge_old_stations` (:48), `keep_plats` (:57), `sync_shares_on_load` (:65), settle (:66-78),
  `place_departures(&all)` if `!phases_placed` (:82-87). Then `load` runs `OLD_STATION_WAYS` (:126),
  `OLD_TURNBACKS` → `lay_old_turnbacks` (:131), then `reroute_against_ways | stop_every_pass | straighten_legs` (:134),
  `auto_turnbacks` → `placed_turnbacks` (:142-150).
- **Strict checks inside `loaded`.** `merge_old_stations` (:104, :139) and `share_plan` (`shares.rs:449`, through
  `check_route_with` → `check_route_back` with `kept = None` → `back_run_with`) both call the checker that T-5414
  Stage 2 makes strict. With no window, every line in `M` counts as broken there: no merge guard, and its shares are
  reset.
- **Sketch API** (`world/history.rs:342-414`). `sketch(op, checked)` is `apply_and_derive_trial` (the touched part only)
  plus, when `checked`, `self.check(&t, &der)`. Every variant pushes onto `sketch_shares`, and only `unsketch` pops.
- **Built-ness today.** `plan_turnback_ops(.., built, ..)` lays `xo_built = built && edge_built[host]`
  (`wasm/crossovers.rs:2732-2733`). A blueprint turnback goes on `net.auto_turnbacks` (:3946-3948), and `load`
  (`saves.rs:142-150`) records it in `placed_turnbacks` for `finalize_line_crossovers` (:5133).
- **Levels.** `LEVEL` = `save-levels/BASE` 59 + one per `*.level` file = **70** here. T-5416 takes it to 71.
  `OLD_TURNBACKS = 63`, `OLD_NODE_STATIONS = 47`, `OLD_STATION_WAYS = 18` (`save.rs:326-333`) are fixed literals.
- **The enforcement** (`notes/T-5414.md` Stage 2) is one `if` in `check_route_back` (`net/validate.rs:324-390`): the
  return run must satisfy `runs_join` (`steps_on(path.last, back.first) && steps_on(back.last, path.first)`;
  `steps_on` at :306).
- **Brokenness in the app.** `brokenReason` (`app/src/game/oneWay.ts:19-29`) says `noRoute` for an intact path that
  isn't against a one-way, which is untrue for a line that fails only the turnaround (§1.7).

## 1. The Option A load pass

### 1.1 Trigger and level

- New `save.rs` const **`OLD_CYCLES: u32 = <L>`**, a fixed literal: the last level written before strict checking. The
  landing that switches strict on (T-5414 Stage 3a, or T-5415b if they land together) adds `save-levels/T-5414.level`
  ("T-5414: lines are saved as full cycles (no bytes)"). `<L>` is that tree's `LEVEL` minus 1: 70 before T-5416, 71
  after. It is written as a number, never as `LEVEL - 1`.
- **Why a level** rather than running on every load: a post-strict save can hold a line the player broke on purpose
  (T-5416 removals store `path = []`, T-5417 reports `Broken`). Mending it would be an edit nobody made (Rule 2;
  T-5417 Q7). The bump also makes an older build refuse such a save. T-5415 §7.2 has the same reason, so the two share
  one `.level` file when they land together (Q-A4).
- **`OLD_TURNBACKS` is merged into it.** After T-5415b, `lay_old_turnbacks` is "loop `route_cycle`" (T-5415 §5), which
  is Option A over every line. `OLD_TURNBACKS < OLD_CYCLES`, so one gate covers both. `lay_old_turnbacks`,
  `OLD_TURNBACKS` and `t5049_old_turnbacks_pinned_below_current_level` (`crossover_tests.rs:1359-1380`) are deleted.
  The last is replaced by `t5414_current_level_no_mend` (§4.3).
- **Landing checklist, outside this repo:** `shonei-server/trainworld_savecheck.go` `twSaveLevel` goes to the new
  `LEVEL`, as `notes/T-5416.md:367-371` already asks for `LRS1`. If both land, this is one bump. The report must say
  so, because the orchestrator can't edit that repo.

### 1.2 The lenient load window, and the set `M`

**Fix for audit 1.2 and 1.3a.** Instead of a second checker threaded through callers, `Network` gets a transient
`pub(crate) cycle_lenient: bool`. It isn't saved (it is not in `save.rs` encode), defaults to `false`, and is read in
one place: the new `runs_join` `if` in `check_route_back` is skipped while it is set. That is +4 lines in
`validate.rs` and still one copy of the rule.

- `TrackApi::load` sets `net.cycle_lenient = level <= save::OLD_CYCLES` on the decoded net, **before**
  `TrackWorld::loaded`. The whole `loaded` (derive, `merge_old_stations`' `ran`/`broke`, `sync_shares_on_load`'s
  `share_plan`, the settle, `place_departures`) then judges lines as the save's own build did. That is what that build
  did on every load. `OLD_STATION_WAYS`' reload (:126-128) runs inside the window too.
- Right after that, the window closes (`cycle_lenient = false`). `M` is every `l` with
  `line_ok(l) && !is_share(l) && !is_bus(l) && !is_ferry(l) && !net.line_broken[l]` (broken as derived **under the
  window**, i.e. it ran by the old rule) **&& `check_line(l).is_err()`** (strict, window closed). `V` is the lines that
  pass strict. A line broken in the save (lenient fails: `path = []`, a deleted piece, against its way) is in neither
  set and stays as saved. T-5417's `Mended` rule handles it on a later edit.
- The window closes inside `load`, before it returns, on every path. In debug, `apply` asserts `!cycle_lenient`, so no
  edit ever runs with it on. `TrackWorld::new` and the other loaders never set it.

### 1.3 What it does per line (free, deterministic, never fails the load)

`fn mend_cycles(&mut self, lines: &[u32]) -> MendOut` lives in a new `wasm/mend.rs` (≤ 160 lines; `saves.rs` is
near 400). `MendOut` holds `{ mended, stopped: Vec<(u32, Issue)>, unshared: Vec<(u32, u8, u8)>, laid }`. It runs in
line id order, one line at a time, so a crossover laid for line *i* is existing track for *i+1* and is shared
(`XO_TIE_S`), not laid twice. Per line `l`:

1. **Runs.** Build `CycleRuns` from the stored runs: after T-5416, `LineData.runs` (Pinned aimed at strictly, Auto by
   cost); before T-5416, T-5415's `Stop` adapter. `vias` and `one_way` are taken as stored.
2. **Plan.** `ensure_terminal_scissors` for Terminal termini (T-5415 §3), then `route_cycle(&runs, &mut cands)`
   **with candidates**. `None` → step 6.
3. **Lay (trial 1).** Dry-run `lay_candidates(cycle.laid, built_like_host = true)` (T-5415 §1.5). If the placer refuses
   a candidate, disable it and go back to step 2, at most `CYCLE_SETTLE_MAX` rounds. Commit the accepted set through
   **`self.w.sketch(Op::Batch(ops), false)`**: unchecked, because a checked sketch runs `check(&t, &der)` over the
   touched lines, and that includes `l`, which still fails strict until step 4. Built-ness comes from `lay_candidates`,
   not the sketch: each crossover is built iff its host piece is built (as `crossovers.rs:2732-2733`). A blueprint one
   is pushed onto `net.auto_turnbacks`, so `load`'s existing loop puts it in `placed_turnbacks` and
   `finalize_line_crossovers` charges it when the player builds the host. Nothing is charged here, and nothing goes to
   undo history.
4. **Re-route on the laid network (trial 2).** `Op::Split` gave the hosts new ids, so step 2's `cycle.runs` are stale.
   Run `route_cycle(&runs, &mut Candidates::none())` (**existing-only**) on the post-lay network and write that cycle:
   `Op::Batch([Op::Line { path: run 0 }, Op::Back { run 1 }])` through `sketch(.., false)`. After T-5416, add
   `settle_auto` + `sync_views` for line `l` only. If existing-only returns `None` (it shouldn't: the laid set is what
   it needs), go to the rollback.
5. **Verify, then keep or roll back.** Keep only if `check_line(l)` (strict) is `Ok`, **and** every line whose path held
   a piece split in step 3 has the same strict `check_line` ok-ness as before (Invariant 1). Kept:
   `self.w.keep_sketches(2)` pops the two `sketch_shares` entries (new, 4 lines in `history.rs`). Otherwise:
   `unsketch` trial 2, then trial 1 (each pops its own entry), release the placer's nodes/edges as
   `lay_old_turnbacks` does (`crossovers.rs:3951`), and go to step 6.
6. **Unmendable:** leave `path`/`line_back`/`runs` **exactly as saved** (never `path = []`), so the app still draws the
   route and T-5417 rule (b) can mend it when the player adds track. Push `(l, NoWayBack)` onto `stopped`. There is no
   `unwrap` on routing, and `CYCLE_SETTLE_MAX` bounds each search.
7. **Shares** (fix for audit 1.3a). If `line_share_n(l) > 1` and `l` was kept: for each route of `share_plan(l)`, worked
   out with the window briefly reopened (`cycle_lenient = true` for that call only, then closed), that fails the
   strict check, run steps 1-5 on that route's stops and platforms (`StopRules { plats: s_plats, .. }`, as
   `shares.rs:445` builds them). A share route that can't be mended is left, and the final reload's
   `sync_shares_on_load` drops it honestly (`rescale_shares`). `(l, old_n, new_n)` goes into `unshared`.

`TrackApi` gets `load_mended: Vec<u32>`, `load_stopped: Vec<(u32, Issue)>` and `load_unshared` from `MendOut`, all
cleared at the start of every `load`. They are not put in `impact` (`load` clears `impact` under T-5417 §2.2).
After the load, `debug_assert!(self.w.sketch_shares.is_empty())`.

### 1.4 Fleets, phases and the final reload (fix for audit 1.3b, 1.3c)

- Because `M` ran under the window, `loaded`'s first settle and `place_departures(&all)` saw `M` running, which is
  exactly what the save's own build saw. Saved rates come in through `rates_from_save`/`pace_from_save` as now, and
  phases are placed **once** for every line together when the save had none. `phases_placed` is then `true`.
- `SavedFleet` (`line_tph`, `line_tph_rest`, `line_trains`, `line_auto`, `line_phase(_rest)`, `line_split(_rest)`,
  `line_share_n`) is snapshotted **after** `loaded` and the `OLD_STATION_WAYS` reload, for **all** lines.
- **If `M` is non-empty**, whether or not anything was laid: after `mend_cycles` and §1.5, restore the whole
  `SavedFleet`, then reload as `reslot` does (`load.rs:196-204`):
  `(rates_from_save, pace_from_save, phases_placed) = (rates_settled, rates_settled, true)` and keep `eras`/`shifts`.
  This reload is strict (window closed): it re-derives `line_broken`, so the stopped lines become broken here with
  their saved trains kept for when they are fixed, and mended lines run with the trains and departures they were
  saved with. `place_departures` doesn't run again, so `V`'s phases are untouched.
- If `M` is empty, the load path is today's, with no extra reload.

### 1.5 The three post passes under strict checking (fix for audit 1.4)

The order stays as T-5049 requires: the mend runs where `lay_old_turnbacks` is now (:131), **before**
`reroute_against_ways | stop_every_pass | straighten_legs` (:134), so mid-run reversals keep their crossovers. These
three run on **every** load (they have no level gate), so they need the guard at every level:

- Each pass snapshots `(check_line(l).is_ok(), pinned(l))` for a line before `set_line`. `pinned` is the line's
  Pinned `(stop, side, place)` after T-5416, or `[]` before. After `set_line` (which under T-5416 runs `sync_views`
  and rewrites `runs` from the new path), the change is kept only if the line is not newly strict-broken and `pinned`
  is unchanged.
- `reroute_against_ways`' `back_path_of(..).is_some()` filter (`saves.rs:73`) stays as a cheap pre-filter. Its
  acceptance becomes the guard above, which includes `runs_join` through `check_line`.
- On a newly strict-broken line: at `level <= OLD_CYCLES`, if it passes lenient (checked with the window reopened for
  that one call), it is queued for a second `mend_cycles(&queued)` run after the passes; otherwise the change is
  reverted to the saved `LineData`. At current level the change is always reverted, so a post-strict save never gets
  a line broken by a load. The one helper `keep_if_no_worse(net, l, d) -> bool` (≤ 20 lines in `saves.rs`) is shared
  by the three passes.

### 1.6 Composition and cost

- **T-5416 `LRS1`.** `migrate_runs` runs inside `reload_with` right after `keep_backs` (T-5416 §3), so it runs inside
  the window and before the mend. A level-70 save gets both. A level-71 pre-strict save gets the mend only. A
  post-strict save gets neither. The mend never writes a Pinned `(side, place)`: an unreachable Pinned stop makes the
  line unmendable, never redirected.
- **T-5417 freeze.** The mend goes through `sketch` (`apply_raw`, no follow-up passes), so `back_watch`/`pick_ops`
  never run on other lines. A split re-ids `V`'s entries through `Op::Split` only, which is T-5417's "frozen", and step
  5's ok-ness check enforces it.
- **`TrackWorld`-only loaders.** `bin/realsave.rs` builds fresh networks, not old saves, so it adds its lines through
  the game's line-add with auto-crossovers on (the same fix as G1).
- **Cost.** Each kept line costs ≤ 2 `route_cycle` calls (bounded by `CYCLE_SETTLE_MAX`) and 2 touched-part derives
  (`apply_and_derive_trial`; not whole-network derives). For NYC, |M| can be up to all 109 rail lines (every line
  `lay_old_turnbacks` serves today, plus the 8 it fails; not measured). Budget: `A` ≤ 3× `B` and ≤ 2 s native release on NYC (printed and put in the note).
  **Fallback** if missed: lines whose `cycle.laid` corridors are disjoint from every pending line's are batched into
  one trial-1 sketch (one derive), and steps 4-5 still run per line. Sharing order is unchanged, because a later line
  only reuses an earlier line's crossover on the same corridor, and those lines are never in one batch.

### 1.7 What the player sees (proposed, not added; needs Anita's OK)

- `brokenReason` gets a 4th value, `noTurn`, fed by a new sim getter `line_issue(id) -> String` (the `Issue` variant
  name of `check_line(id).err()`, about 6 lines in `wasm/snapshot.rs`). Proposed `lineInspector.brokenNoTurn`:
  "Trains can't turn back at the end of this line. Add a crossover near the end station." `TroubleList.tsx:74` reads
  the same function.
- Optionally, a one-time notice after the load when `load_mended`/`load_stopped` is non-empty (Q-A2).

## 2. Invariants (these are the tests in §4)

"Pass-off" means **the same bytes at the same level with `mend_off = true`** (a `#[cfg(test)]` switch on `TrackApi`).
The window, the strict final reload and the §1.5 guards all still run, and only steps 2-5 lay nothing. So every
difference from pass-off comes from the mend.

1. **Valid lines frozen.** For every `l ∈ V`: `line_stops`, `runs`, `vias`, `line_tph`, `line_trains`, `line_auto`,
   phases, `line_share_n`, and the path's node sequence and per-entry `(track key, dir)` equal pass-off. Compare
   `path_nodes` and world-space `line_path_windows`, not raw edge ids (splits re-id).
2. **No cash, no undo.** `cash` and the `undo`/`redo` stacks equal pass-off, and `sketch_shares` is empty.
3. **Every line in `M` ends either running or in `load_stopped` with `NoWayBack`.** No line leaves `V`, none of `M`
   gets `path = []`, and every line in `M` keeps its `SavedFleet` values.
4. **Idempotent.** Save after the load, then load at `LEVEL`: no mend, the same lines run, identical paths. Loading
   the original bytes twice gives bit-identical networks.
5. **No placed track moves** (T-5419 `shift`): every pre-existing edge keeps its endpoints, `pis` and offsets. New
   pieces are only crossover singles and split halves.
6. **Laid crossovers are used and built like their host.** Each has `edge_tracks == 1`, is in `line_crossovers(m)` for
   some mended `m` (or a mended share route), and `edge_built[xo] == edge_built[host]`. Each blueprint one is in
   `placed_turnbacks`.

## 3. The 554 failures, grouped, and the minimal fixture change

Measured in Stage 2 (`notes/T-5414.md`): **554 failed / 977 passed**, of which **238 through `tests.rs` `line_data`**
and **17** in crossover/turnback/oneway tests with auto-turnbacks on. The rest (about 299) were attributed to the
Stage 1 `api()` opt-outs. **Stage 3 step 0:** apply the Stage 2 patch, run `agent_cargo.py test`, and write the
failing names to `notes/T-5414-failures.txt`, bucketed by the groups below. Then fix.

| Group | Where | Count | Root cause | Minimal fix |
|---|---|---|---|---|
| **G1** sim fixtures | `tests.rs` `edge()` (`Tracks::new(2)`, :24-29) → `corridor`, `straight`, `simple`, `y_junction`, `fleet_line`, `full_corridor`, `hsr_world`; lines through `line_data` (:1385), which routes run 0 only (`net.route(.., StopRules::NONE)`) and is applied as a bare `Op::Line`. Builders `new_line` :1377, `line_with` :82, `rate_line` :63, plus 1 direct `line_data` call in `capacity/tests.rs:989` | **238** (measured) | One-way double with dead-end termini: no legal turn. And with `kept = None`, run 1 comes from `partner_back` (`perdir.rs:841`), which maps run 0 onto the partner track and doesn't close the cycle | **One helper, `cycle_line(w, stops, id, trains) -> Op`** in `tests.rs`. It wraps `TrackApi::of_world` (`wasm.rs:676`), calls the **same** `TrackApi::lay_cycle_free(runs)` as §1.3 steps 1-5, and returns `Op::Batch([Op::Line { path: run 0 }, Op::Back { run 1 }])` from its **existing-only** post-lay cycle. `new_line`/`line_with`/`rate_line` apply that batch, so a builder stays one undo (`line_with`'s `w.undo()` still undoes the line; the laid crossovers are track, made outside history, like `edge()`). `line_data` stays for the data shape. `edge()` is unchanged. About +25 lines |
| G1′ `capacity/tests.rs:987-1010` | Builds two lines on tracks `k`/`2+k` of 4-track `wide` and asserts by `wide`'s id (`path_edge(*p) == wide`, `held(wide)`) | 1 | `wide` mustn't be split | Test-local: call `lay_cycle_free` with `wide`'s corridor disabled in `Candidates` (the turns go on `s1–a` / `b–s2`), assert `edge_ok(wide)` after it, rewrite run 0's entries on `wide` as now, then take run 1 from an existing-only `route_cycle` over the rewritten run 0 and apply `Op::Line` + `Op::Back`. If no turn fits off `wide`, lengthen `s1–a`/`b–s2` in the fixture; never re-pin the asserts |
| **G2** wasm `api()` opt-outs | Stage 1's helper opt-outs and the per-test ones. `set_auto_crossovers(false)`: **89 lines in 59 files under `sim/src`** (grep, 12-03; 1 is the doc comment `wasm.rs:89`; Neon's `git grep` gave 88 code calls in 57 files, and step 0 re-counts) | ≈ **285** (554 − 238 − 17 − 14) | `set_line_with_trains` with auto-crossovers off lays no turn | Delete the helper's opt-out where the test isn't about bare routing: the game's line-add then lays the cycle. Where a test pins edge ids or `SplitPoint { edge: 0 }`, keep the opt-out and **draw the turn** with `crossover()` (`crossover_tests.rs:52`) or `add_crossover` (`diamond_tests.rs:40`), then re-pin ids. File by file: read only the failing tests' asserts |
| **G3** `daily.rs` exact | `test_api` :350 (opt-out **:358**) and the inline APIs with opt-outs at **:436** and **:558**: 6 `exact_daily_*` tests | ≈ **6** | 0 trips per day with auto-crossovers on (Stage 1), suspected `partner_back` (T-5414 item 3) | Root-cause, not fixture: `route_cycle` replaces `partner_back`, then the 3 opt-outs go. The asserts stay |
| **G4** old-save / offer | `t5049_old_save_loads_with_free_built_turnbacks` :1271, `t5049_unfixed_terminus_does_not_block_editing_other_end`, `old_crossover_keeps_its_figures` :14, the t3975 `NoRoomForCrossovers` offers, save `t5005` | **17** + `t5005` | They pin `lay_old_turnbacks` | They become §4.3 tests (t5049 → `t5414_old_save_mends_failing_only`). The t3975 offers → `Cycle.laid` (T-5415b §6). `old_crossover_keeps_its_figures` holds if its line is in `V` |
| **G5** suspected real divergences | twin `t3333`/`t3970`/`t5003_*`, demand `t3978`/`t5166`, tram `tram_tests.rs:582` | ≈ **8** (in G2) | not fixture shape | One by one, each cause written in `notes/T-5414.md`. Never re-pin blind |

**Pinned figures.** G1 run times move by the crossover S curves. Most G1 asserts compare within one test. Literal pins
are re-pinned once from the step-0 list, with old/new values written in the note.

**Budget.** Stage 3a (about 240-300k): the `.level` file, `OLD_CYCLES`, `cycle_lenient`, `lay_cycle_free`,
`mend_cycles` + `SavedFleet` + `keep_sketches`, the §1.5 guard, `save_net.py --level`, deletion of
`lay_old_turnbacks`/`OLD_TURNBACKS`, G1/G1′/G3/G4 and the §4 tests. Strict goes on here. G2 is done mechanically in 3a.
If more than 40 G2 tests need hand work, Stage 3b (120-160k) takes them, and 3a lands them
`#[ignore = "T-5414b: fixture turn"]` (Q-A3).

## 4. Verification plan

### 4.1 `T-007-real-nyc.save`: ignored test `t5414_option_a_nyc` (pattern of `t4811_real_save`, `runrows_tests.rs:190-196`)

`checks/save_net.py` gains `--level`, which prints the header JSON's `level` (+3 lines). `T5414_NET`/`T5414_LEVEL` come
from it. **Both loads use `set_load_level(T5414_LEVEL)`**, the save's own level (< 48, `notes/T-2064.md:5`), so
`merge_old_stations` and `pin_station_runs` run as in the game. `A` is the mend on; `B` is `mend_off` (pass-off, §2).
Assert:
1. Both loads return true. `B.load_stopped == M` (pass-off stops all of `M`), and `A.load_mended ∪ A.load_stopped == M`.
2. Invariants 1-6 between `A` and `B` (Invariant 5 by id or by split halves' ends, Invariant 6 on edges in `A` not
   in `B`).
3. Round trip `A.save()` → a fresh `TrackApi` at `LEVEL`: the running set and paths equal `A`.
4. Print `|M|`, mended, stopped (with each name and `Issue`), unshared, crossovers laid (built/blueprint), and the load
   times of `A` and `B`. **Expectations, from the 12-03 live baseline:** `|M|` is about the lines today's
   `lay_old_turnbacks` serves plus the **8** it fails (PATH, 6 LIRR branches, HBLR). Hard assert: `load_stopped ≤ 8`
   (never worse than today's failing set). Target: 0. **Each stopped line is sent to Anita before landing**, because
   today it runs and after landing it won't (Q-A5). Timing: soft assert `A ≤ 3× B` and ≤ 2 s; if missed, apply the
   §1.6 fallback before landing.

### 4.2 `tallinn-repro.save`: ignored test `t5414_option_a_tallinn` + `checks/t5419-tallinn-invariants.mjs`

The same as 4.1, at its header level, with these additions:
- **Named lines:** Line 6, Line 11 (id 16), Line 12 and Line 13 are each in `load_mended`, `!line_broken`, and pass
  strict `check_line`. `load_stopped` is empty. This closes the vacuous pass: the mjs `cycle` case reads running lines
  only (`t5419…mjs:70`, `:115`).
- **Pink line** (two-way double, no crossover, failure (f)) is in `V` with 0 crossovers laid for it.
- **Line 4** (exact, Pinned after `LRS1`): in `V`, its loop stays (bridging it is T-5417's job). In `M`, every Pinned
  `(side, place)` is unchanged.
- **mjs updates in Stage 3a** (named here; this task edits no `.mjs`): `cycle` gains `--landed T-5414` mandatory mode
  and asserts the 4 named lines' `status === 'running'`. If Q-A1 adds `noTurn`, `t5407` (:393) accepts
  `why === 'noRoute' || (why === 'noTurn' && issue === 'NoWayBack')`; without it, it is unchanged. Then
  `node trainworld/checks/t5419-tallinn-invariants.mjs --landed T-5414`: `continuity`, `cycle`, `shift`, `d`, `e`, `f`
  and `t5407` all pass.

### 4.3 Unit tests (`wasm/mend_tests.rs`, auto-crossovers on)

1. `t5414_old_save_mends_failing_only`: a one-way double A–B–C line with no crossover, plus a two-way double D–E line.
   Load at `OLD_CYCLES`: A–C runs with built crossovers, cash is unchanged, saved `line_trains`/`line_tph` are kept,
   and D–E equals pass-off.
2. `t5414_unmendable_stops_truthfully`: a one-way single-track loop-less terminus. The load is true, the line is
   broken with `Err(NoWayBack)`, `path` equals the saved one, it is in `load_stopped` with its `SavedFleet` kept, and
   no edge was added.
3. `t5414_unmendable_only_restores_fleet`: test 2's line plus a `V` line, with saved rates. Nothing is laid, the strict
   reload still runs, and both lines' fleets equal the save's (audit 1.3c).
4. `t5414_current_level_no_mend`: test 1's bytes at `LEVEL`. The line is broken, no edge is added, and `load_stopped` is
   empty (replaces the T-5049 current-level test).
5. `t5414_already_broken_not_mended`: `path = []` stays as saved.
6. `t5414_mend_shares_crossover`: two lines ending at the same dead end get exactly one crossover.
7. `t5414_mend_keeps_pinned`: an exact line whose Pinned platform is reachable only by turning on the other track
   keeps its `(side, place)` or is stopped. It is never redirected.
8. `t5414_mend_with_lrs1`: a level-70 fixture gets `migrate_runs`, then the mend. Runs are as T-5416 Q4 says, and it
   runs.
9. `t5414_mend_idempotent`: Invariant 4.
10. `t5414_merge_guard_lenient`: a pre-48 fixture whose only line is in `M`, with a station merge that would break
    it. `merge_old_stations` rolls back (audit 1.2).
11. `t5414_mend_keeps_shares`: an `M` line with `line_share_n = 2` keeps 2 after the load and both routes pass strict.
    A variant whose share route can't turn gets `load_unshared == [(l, 2, 1)]` (audit 1.3a).
12. `t5414_old_save_phases_once`: a phase-less old save with `V` and `M` lines. `V`'s phases equal pass-off, and the
    mended line's phases are those `loaded` placed (audit 1.3b).
13. `t5414_blueprint_host_blueprint_xo`: an `M` line on blueprint double track. The laid crossover is a blueprint, is in
    `placed_turnbacks`, and cash is unchanged. `finalize_line_crossovers` charges it once the host is built.
14. `t5414_post_pass_no_worse`: a current-level save whose against-way line `reroute_against_ways` would re-route onto a
    cycle-less path. The change is reverted and the line keeps its saved data (audit 1.4).
15. Stage 2's invariant tests: a two-way double on separate tracks with 0 crossovers → `NoWayBack`; the same track both
    ways → valid; a one-way double with both turnbacks → valid, and with either missing → `NoWayBack`.
16. `t5414_fixture_turns`: `corridor(3)` + `new_line` builds a running line with exactly `lay_cycle_free`'s crossovers
    and a single undo entry (audit 2.1a).

## 5. Questions for Anita

- **Q-A1.** Is "Trains can't turn back at the end of this line. Add a crossover near the end station."
  (`brokenNoTurn`) the right wording, or should a stopped line reuse an existing message?
- **Q-A2.** After the load, a one-time notice naming the mended and stopped lines, or nothing?
- **Q-A3.** If more than 40 G2 tests need hand fixes, may Stage 3a land with those tests ignored and listed, for
  Stage 3b?
- **Q-A4.** One `.level` file for both T-5414 (full cycles) and T-5415 §7.2 (stub paths) when they land together?
- **Q-A5 (new).** A line the mend can't fix **stops running**. Today it runs: NYC has up to 8 such lines, and Tallinn's
  4 are expected to be mended. Is stopping right (strict, truthful), or should such a line run on as it was saved
  until its next edit? That second option is a saved per-line grandfather flag, which the Q7 "no hidden state" rule
  argues against.
