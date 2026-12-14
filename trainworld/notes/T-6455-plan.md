# T-6455 plan (landing 3): one edit-commit entry per layer (Finding 1)

Written against master `105b6e7fe`. Paths are under `trainworld/sim/src/track/`. Nothing here was run.

## Named problem, simplest model, and invariant
- **Named problem:** a player edit passes down ~25 wrapper functions with positional `bool` flags across `wasm/edits.rs` (10 wrappers, 4 copies of the 6-line prologue), `world/history.rs` (12 wrappers including a dead `service: bool` in `commit_with`), and `world/reroute.rs` (7 wrappers). Commit rules land in one rung and miss the others (e.g. `f1fc40b25`'s `no_purchase` fleet shortfall rule sits only in `commit_off_history`; `TrackFull` sits only on the non-`off_history` branch of `commit_priced`).
- **Simplest model:** one data-driven commit entry per layer, with named enums/structs replacing positional bool ladders:
  - **Layer 1 (`wasm/edits.rs`):** `EditMode { history: EditHistory, price: EditPrice, clear_offer: bool }` passed to one `TrackApi::commit(&mut self, op: Op, mode: EditMode) -> u32`:
    - `EditHistory`: `Recorded` (honours `self.join` -> `HistoryMode::Off { with_edit: true }`), `Final` (`HistoryMode::Final`), `Off { with_edit: bool }` (`HistoryMode::Off { with_edit }`).
    - `EditPrice`: `Paid` (default construction + `trains_to_buy`), `Fixed(f64)` (fixed construction + `trains_to_buy`), `Replacement(f64)` (`r.replacement_charge(moved)` + `trains_to_buy`), `FreeAll` (0 construction + 0 extra).
    - Convenience constructors: `EditMode::recorded()`, `free(final_)`, `priced(charge, final_)`, `charged()`, `charged_with(moved)`, `off_history(with_edit)`, `free_off_history()`.
    - One prologue (`clear_offer`, `dry_commit`, `pay_owed`, `fleet`, `edit_start`, `before_edit`, `spendable`), one `self.w.commit_edit(...)` call, one epilogue (`settle`, plus `no_purchase` fleet restore keyed on the *requested* `EditHistory::Off`, never the resolved `HistoryMode::Off`, so `run`/`run_free` with `join` on don't start restoring the fleet; whether `no_purchase` or `clear_offer` should unify is flagged as a separate behaviour question).
    - `run(op)` stays (258 callers: `fit_kind` + `commit(op, EditMode::recorded())`). `run_answered(op)` stays (distinct local-first flow; its two `run_free(op, false)` calls become `commit(op, EditMode::free(false))`). `run_free_off_history(op)` stays as a 1-line delegate to `commit(op, EditMode::free_off_history())` so `wasm/mend.rs` is untouched. The other 7 wrappers (`run_unrecorded`, `run_off_history`, `commit_off_history`, `run_free`, `run_priced`, `run_charged`, `run_charged_with`) are deleted.
    - **Exact mode mapping (no behaviour change):**

      | Wrapper today | History | Price | Clears offer |
      |---|---|---|---|
      | `run` | `Recorded` (`Off { with_edit: true }` when `join` is on) | `Paid` | yes |
      | `run_free(op, f)` | `Final` if `f`, else `Recorded` (honours `join`) | `Fixed(0.0)` | yes |
      | `run_priced(op, c, f)` | `Final` if `f`, else `Recorded` (honours `join`) | `Fixed(c)` | yes |
      | `run_charged` | `Final` (ignores `join`) | `Replacement(0.0)` | no |
      | `run_charged_with(m)` | `Final` (ignores `join`) | `Replacement(m)` | no |
      | `run_unrecorded` | `Off { with_edit: false }` (ignores `join`) | `Paid` | no |
      | `run_off_history(w)` | `Off { with_edit: w }` (ignores `join`) | `Paid` | no |
      | `run_free_off_history` | `Off { with_edit: false }` | `FreeAll` (charge 0, trains 0) | no |

  - **Layer 2 (`world/history.rs`, re-exported from `world.rs`):** `pub enum HistoryMode { Recorded, Final, Off { with_edit: bool } }` and one `TrackWorld::commit_edit(&mut self, op: Op, mode: HistoryMode, cash: f64, extra: &dyn Fn(&TrackWorld) -> f64, price: Option<&dyn Fn(&TrackWorld, &EditResult) -> f64>) -> Result<(EditResult, f64), ChargeError>` replacing `apply_paid`, `apply_priced`, `apply_off_history`, `apply_off_history_priced`, and `commit_priced`. `Recorded` and `Final` clear `redo`; `Off` never clears `redo`, pushes its undo step only when `with_edit && (!undo.is_empty() || !redo.is_empty())`, charges only the `extra` increase, and skips the `TrackFull` check. `commit` (4 callers) stays. `commit_with` drops its dead `service: bool` (always `true`). `apply_checked_core` collapses its two `if trial` branches into direct `apply_rerouted_inner(op, checked, trial, manual_xo, mend, info)` calls.
  - **Layer 3 (`world/reroute.rs`):** make `apply_rerouted_inner` `pub(super)` and delete `apply_rerouted_checked` and `apply_rerouted_trial` (no `RerouteOpts` struct — only two callers remain). `apply_rerouted(op, rerouted)` and `apply_and_derive*` stay.
- **Invariant:** every caller executes the exact same history update, charge calculation, `crossover_offer` clearing, `TrackFull` check, `no_purchase` fleet restore, and reroute options as master (zero behaviour change; NYC figure diff identical).
- **Why nothing simpler works:** the three layers are distinct ownership boundaries (`TrackApi` owns cash/fleet/dry/offers, `TrackWorld` history owns undo/redo/pricing/rollback, `reroute` owns op apply + line re-derivation). Merging the layers would tangle those boundaries; replacing each layer's bool ladder with one data-driven entry is the minimal cut.

## Places that change
- **`wasm/edits.rs`** (and `wasm.rs` re-export `pub(crate) use edits::EditMode;` at the `edits` import line, untouched near `TrackApi`'s fields): add `EditHistory`, `EditPrice`, `EditMode`, `TrackApi::commit`; simplify `run`, `run_answered`, `run_free_off_history`; delete `run_unrecorded`, `run_off_history`, `commit_off_history`, `run_free`, `run_priced`, `run_charged`, `run_charged_with`.
- **`world/history.rs`** (and `world.rs` `pub use history::HistoryMode;`): add `HistoryMode`, `TrackWorld::commit_edit`; drop `apply_paid`, `apply_priced`, `apply_off_history`, `apply_off_history_priced`, `commit_priced`; keep `commit`; drop dead `service: bool` from `commit_with`; simplify `apply_checked_core` to call `apply_rerouted_inner` directly.
- **`world/reroute.rs`**: make `apply_rerouted_inner` `pub(super)`; delete `apply_rerouted_checked` and `apply_rerouted_trial`.
- **Callers updated mechanically:** `wasm/bus.rs`, `wasm/crossovers.rs`, `wasm/ferry.rs`, `wasm/joins.rs`, `wasm/lines.rs`, `wasm/links.rs`, `wasm/move_plan.rs`, `wasm/onetrack.rs`, `wasm/oneway.rs`, `wasm/platforms.rs`, `wasm/platpic.rs`, `wasm/rebuild.rs`, `wasm/schedule.rs`, `wasm/stations.rs`, `wasm/upgrades.rs`, `wasm/oneleg_tests.rs`, `world/impact_tests.rs`, `spacing.rs`, `tests.rs`.

## Readers, from a search
- **Deleted `wasm/edits.rs` wrappers** (new owner: `wasm/edits.rs` `TrackApi::commit`):
  - `run_free`: `wasm/bus.rs:111`, `wasm/crossovers.rs:1734, 1808, 2307, 2371, 2485`, `wasm/edits.rs:83, 92`, `wasm/lines.rs:1056`, `wasm/oneleg_tests.rs:101`, `wasm/oneway.rs:435`, `wasm/platforms.rs:909`, `wasm/stations.rs:262, 312`, `wasm/upgrades.rs:71`, `world/impact_tests.rs:177, 414, 432, 476, 479`, `tests.rs:1977`
  - `run_priced`: `wasm/upgrades.rs:69`
  - `run_charged` / `run_charged_with`: `wasm/bus.rs:77`, `wasm/crossovers.rs:2415`, `wasm/ferry.rs:91`, `wasm/joins.rs:95`, `wasm/links.rs:177, 200`, `wasm/move_plan.rs:421`, `wasm/onetrack.rs:143, 164`, `wasm/platpic.rs:207`, `wasm/stations.rs:1300`, `wasm/upgrades.rs:86`
  - `run_unrecorded` / `run_off_history`: `wasm/schedule.rs:375`, `wasm/stations.rs:1425`, `wasm/upgrades.rs:235`
  - `run_free_off_history` (kept as 1-line delegate to avoid `wasm/mend.rs`): `wasm/mend.rs:372`
- **Deleted `world/history.rs` wrappers** (new owner: `world/history.rs` `TrackWorld::commit_edit`):
  - `apply_paid` / `apply_priced` / `apply_off_history` / `apply_off_history_priced`: `wasm/edits.rs:62, 64, 263, 265, 292, 294, 311`, `wasm/rebuild.rs:1963`, `spacing.rs:563`, `tests.rs:1683, 1731`
  - `commit_with`: `world/history.rs:540` (sole caller; `service` always `true`)
  - `commit` (kept): `world/history.rs:49, 112, 359, 518`
- **Deleted `world/reroute.rs` wrappers** (new owner: `world/reroute.rs` `TrackWorld::apply_rerouted_inner`):
  - `apply_rerouted_checked` / `apply_rerouted_trial`: `world/history.rs:1109, 1111, 1131, 1133`

## Deletes
- `wasm/edits.rs`: `run_unrecorded`, `run_off_history`, `commit_off_history`, `run_free`, `run_priced`, `run_charged`, `run_charged_with` (3 duplicated prologues gone).
- `world/history.rs`: `apply_paid`, `apply_priced`, `apply_off_history`, `apply_off_history_priced`, `commit_priced`, dead `service: bool` branch in `commit_with`.
- `world/reroute.rs`: `apply_rerouted_checked`, `apply_rerouted_trial`.
- Net production delta: about -30 to -50 lines.

## What the player will see
Nothing. Pure internal refactor of edit-commit plumbing; zero behaviour change, zero WASM signature changes, no new player text, no changelog item.

## Edit time and derived state
- **Edit time:** unchanged (exact same work per commit; dead `service == false` branch removed).
- **Derived state:** none added or changed.

## Production files and overlap
- `trainworld/sim/src/track/wasm.rs#edits`
- `trainworld/sim/src/track/wasm/edits.rs#run#run_answered#run_free_off_history#commit#EditMode#EditHistory#EditPrice`
- `trainworld/sim/src/track/world.rs#history`
- `trainworld/sim/src/track/world/history.rs#HistoryMode#commit_edit#commit_recorded#commit_with#apply_checked_core`
- `trainworld/sim/src/track/world/reroute.rs#apply_rerouted_inner`
- `trainworld/sim/src/track/wasm/rebuild.rs#rebuild_apply`
- Callers: `trainworld/sim/src/track/wasm/bus.rs#set_bus_line#set_bus_brt`, `wasm/crossovers.rs#*`, `wasm/ferry.rs#set_ferry_line`, `wasm/joins.rs#join_stations`, `wasm/lines.rs#set_line_one_way`, `wasm/links.rs#link_stations#unlink_stations`, `wasm/move_plan.rs#construct_move_group`, `wasm/onetrack.rs#set_station_one_track#set_station_one_track_ex`, `wasm/oneway.rs#set_tracks_way`, `wasm/platforms.rs#set_station_platforms`, `wasm/platpic.rs#drag_platform_to`, `wasm/schedule.rs#set_line_auto_trains`, `wasm/stations.rs#*`, `wasm/upgrades.rs#*`, `wasm/oneleg_tests.rs#*`, `world/impact_tests.rs#*`, `spacing.rs#*`, `tests.rs#*`
- **Overlap with avoided files:** none. `sim/src/bin/realsave.rs`, `wasm/mend.rs`, `wasm/route.rs`, `wasm/draw.rs`, and `wasm/ends.rs` are untouched.

## Done command, fixture, budget
- **Done commands:**
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py check` + `agent_cargo.py test answer_tests` (Code written stop point for review)
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`
  - `node trainworld/checks/gates.mjs --change refactor`
- **Stop rule:** all tests pass with zero new warnings; NYC figure diff identical at landing.
- **Budget:** "Trip figures, sim" (`agent_cargo.py test --full`; no figure diff in the tree).

## Estimate
- **Similar work:** Finding 2 (-244 lines across 6 files, ~25 min) and Finding 3 (-61 lines in 1 file, ~30 min); Finding 1 is ~3 core files + mechanical caller rewrites.
- **Estimate:** **45-60 min**, builder: **Gemini Neon**.

VERDICT: simplest

---

# T-6455 plan (landing 2): one follow-fitting and retry loop in timing.rs (Finding 3)

Written against master `de5b68cba`. Paths are under `trainworld/sim/src/track/`. Nothing here was run.

## Named problem, simplest model, and invariant
- **Named problem:** `lead_in`, `following`, and `tail_follow` in `timing.rs` each carry their own copy of the follow-resource grouping, per-train follow-and-cap fit, `starts` bucketing + clustering, and hold-building retry loop. Past fixes (e.g. T-4546 lost-stand accounting) had to be made in all three copies, and they have drifted (`lead_in` checks shared-terminal `throat` for `Slow.3`, retries 8 times, and enforces T-5527's `want` target; `following` and `tail_follow` set `Slow.3 = f64::INFINITY`, retry 4 times, and omit `want`).
- **Simplest model:** four private follow helpers in `timing.rs` own the shared pipeline; each of the three passes supplies only its own plan gathering, `xs` / `slow` construction, pass-specific skips, and retry config:
  - `follow_by_owner`: groups `cap.is_follow(r)` resources by `(owner.line, owner.run)`.
  - `fit_one`: given `(xs, e, at, d, slow, spacing, room)`, finds the slower train ahead with `slow_ahead(slow, at, d)`, runs `follow_one`, and caps `(stand, delay)` to `room` (shrinking `delay` first, then `stand`). **Gap (a):** `fit_one` never returns early on `room <= 0.0` (so `lead_in` and `following` still run `follow_one` and pick `x0` as before); `tail_follow` keeps its own `if room <= 0.0` early return outside `fit_one`. The 3-line map over `deps` stays inline in `lead_in` and `following`.
  - `cluster_follow`: folds `starts` sorting/deduping, key encoding (`[step(st), -pos(x0), step(dl), step(lost), v0]`), `cluster` with `k[3..]` preserved on merge, and representative decoding back into `(stand_s, x0, delay_s, lost_s, v0)` plus `which`.
  - `fit_variant`: runs the hold-building retry loop using `FollowRetry<'a>` (**Gap (b):** carries `base_sh`, `base_holds`, `stand_at`, `span_end`, `base_dur`, `max_tries`, `want_at`; chosen per variant by `v0` in `tail_follow`, and **Gap (c):** `following`'s `base_dur` is `frun.prof[lev].duration`, not its local `e0.duration`). Skips `reach(&prof, ...)` when `want_at` is `None`.
- **Invariant:** every pass computes the exact same floating-point holds, variants, pairs, and patterns as master (zero behaviour change; NYC figure diff identical).
- **Why nothing simpler works:** the three passes genuinely differ in how they collect plans (`FOLLOW_PASSING` first passing station vs `FOLLOW_TIMED` single stretch vs `FOLLOW_PASSING` last passing station to end), whether they emit a `Timed` when all trains have zero loss (`following` must, to drop `d_mean`), whether they call `note_follow`, and their retry caps (`max_tries` 8 + `want_at` vs 4 without). Parameterising those differences keeps the shared loop in one place without changing any rule.
- **Note on the `slow_ahead` vs `partition_point` drift:** `following` already builds `Vec<Slow>` with `Slow.3 = f64::INFINITY` and already passes it to `note_follow` (which calls `slow_ahead`). When every `Slow.3` is `f64::INFINITY`, `slow_ahead(slow, at, d)` is bit-for-bit identical to `slow.partition_point(|s| s.0 <= at)`. The real drift is that `following` never checks shared-terminal `throat` when populating `Slow.3` (unlike `lead_in`); keeping `f64::INFINITY` preserves identical figures and flags whether `following` should also check `throat` as a separate behaviour question.

## Places that change
- **`timing.rs`**
  - Add private helpers `follow_by_owner`, `fit_one`, and `fit_variant` (with `FollowRetry<'a>` carrying `base_sh`, `base_holds`, `stand_at`, `span_end`, `base_dur`, `max_tries`, `want_at`).
  - Fold `starts` bucketing and key encode/decode into `cluster_follow` so all three passes pass `(st, x0, dl, lost, v0)` and receive decoded `(stand_s, x0, delay_s, lost_s, v0)` representatives.
  - `lead_in`: use `follow_by_owner`, inline map calling `fit_one`, `cluster_follow`, and `fit_variant` (`base_holds = &frun.holds[lev]`, `base_sh = &frun.stop_holds[lev]`, `base_dur = e0.duration`, `max_tries = 8`, `want_at = Some((p1_fat, reach(e0, p1_fat)))`); keep slot-level `room <= 0` skip and post-`note_follow` all-zero skip.
  - `following`: use `follow_by_owner`, inline map calling `fit_one`, `cluster_follow`, and `fit_variant` (`base_holds = &holds`, `base_sh = &frun.stop_holds[lev]`, `base_dur = frun.prof[lev].duration`, `max_tries = 4`, `want_at = None`).
  - `tail_follow`: use `follow_by_owner` (then retain `!has_waits`), keep `slow.is_empty()` skip and per-departure `room <= 0` early return outside `fit_one`, store `Slow` (with `f64::INFINITY` in slot 3), call `fit_one`, `cluster_follow`, and `fit_variant` (choosing `base_holds` / `base_sh` per variant by `v0`, `base_dur = e_base.duration`, `max_tries = 4`, `want_at = None`).

## Readers, from a search
All modified items are private to `timing.rs` (owner: `timing.rs`):
- `lead_in`: `timing.rs:336` (`time`)
- `following`: `timing.rs:342` (`time`)
- `tail_follow`: `timing.rs:346` (`time`)
- `follow_one`: `timing.rs:1053` (`lead_in`), `timing.rs:1231` (`following`), `timing.rs:1416` (`tail_follow`) -> after: `fit_one` only
- `slow_ahead`: `timing.rs:1049` (`lead_in`), `timing.rs:1504` (`note_follow`) -> after: `fit_one` and `note_follow`
- `cluster_follow`: `timing.rs:1073` (`lead_in`), `timing.rs:1249` (`following`) -> after: `lead_in`, `following`, and `tail_follow`
- `note_follow`: `timing.rs:1062` (`lead_in`), `timing.rs:1240` (`following`) (unchanged)

## Deletes
- `timing.rs`: three inline copies of the follow-resource grouping loop, three inline copies of the follow-and-cap fit, three inline copies of `starts` bucketing, `tail_follow`'s separate `cluster` call, and three inline copies of the hold-building retry loop.
- Net production delta: about -100 to -125 lines in `timing.rs`.

## What the player will see
Nothing. This is a pure internal refactor of `timing.rs` with identical outputs and identical NYC trip figures. No new player text and no changelog item.

## Edit time and derived state
- **Edit time:** unchanged (exact same loops, profile builds, and memo lookups).
- **Derived state:** none added or changed.

## Production files and overlap
- `trainworld/sim/src/track/timing.rs#lead_in#following#tail_follow#cluster_follow#follow_by_owner#fit_one#fit_variant`
- **Overlap with open tasks:** none. T-6441 (`links.rs`, `oneway.rs`, delete paths), T-6447 (`net/spread.rs`, `tracks.rs`, `params.rs`), and T-6451 (`bin/realsave.rs`, `wasm/mend.rs`) do not touch `timing.rs`.

## Done command, fixture, budget
- **Done commands:**
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py check` (Code written stop point for review)
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full` (covers all 20+ tests in `timing/tests.rs` — including `every_local_waits_for_its_express`, `an_express_with_nowhere_to_pass_follows_its_local`, `t4858_single_passing_station_times_express_after_it`, `t4858_different_destinations_two_locals_on_trunk_timed_cleanly`, `a_moved_morning_hour_is_timed_too` — plus the full sim suite)
  - `node trainworld/checks/gates.mjs --change refactor`
- **Stop rule:** all tests pass with zero new warnings; NYC figure diff run by the orchestrator at landing is identical.
- **Budget:** "Trip figures, sim" (`agent_cargo.py test --full`; no figure diff in the tree).

## Estimate
- **Similar work:** Finding 2 took ~25 min of agent time; `timing.rs` is a single-file refactor with tighter floating-point fidelity checks.
- **Estimate:** **40-50 min**, builder: **Gemini Neon**.

VERDICT: simplest

---

# T-6455 plan: one owner for whole reads in boarding and kept checks (Finding 2)

Written against master `13489b6d8`. Paths are under `trainworld/sim/src/track/` unless they start with `app/`. Nothing here was run.

## Simplest model and invariant
- **One owner per read:** every incremental read's "whole" check runs the same implementation with nothing kept, never a hand-copied pre-cache duplicate.
  - **Boarding hour:** `Boarding::hour_whole` runs the same per-line build (`line_hour`), trip-load fill, and `assemble` in `boarding/hour.rs` that `hour_blocks` already uses, with no cache lookup and `&self` (preserving `TrackApi::boarding_hour_whole(&self)`). Same one-owner trade as below: `hour_whole` no longer independently checks `assemble`'s offset re-indexing (`boarding/tests.rs` still reads the assembled layout directly).
  - **Kept money and guard reads:** `TrackApi::kept_check` compares incremental `self.kept` bit-for-bit against `Kept::from_whole` (plus `flags_differ` and `take_unnamed`), keeps one tolerance check (`1e-9`) of `kept.costs` against `Network::total_and_built_cost` (both are live production code: HUD reads `kept.costs`, edits charge from `total_and_built_cost`), and drops the third column everywhere else along with the seven hand-copied `*_whole` mirrors. Judgement call: the remaining rows lose their check that per-unit splits add up to an independent whole sum; T-4299 has agreed for two weeks and the part sums keep their own unit tests.
- **Invariant:** `boarding_hour_kept(h)` equals `boarding_hour_whole(h)` bit-for-bit, and every read in `self.kept` equals `Kept::from_whole` bit-for-bit with no unnamed mutations.
- **Why nothing simpler works:** `boarding_hour_whole` and `kept_check` are live `?patch=check` and test entry points, so they stay; only their duplicated pre-cache bodies go. Calling `hour_blocks(.., None)` directly from `hour_whole` would require `&mut self` on `hour_whole` and `boarding_hour_whole` (changing the WASM binding); extracting the pure `&self` trip-load fill keeps `&self` intact with zero extra complexity.

## Places that change
- **`boarding/hour.rs`**
  - Extract a `&self` helper `fill_trip_loads` from `hour_blocks` for populating each freshly built `LineHour`'s `tr` and `loads` from `trips`.
  - `hour_blocks`: call `fill_trip_loads` when any line was rebuilt.
  - Move `Boarding::hour_whole(&self, ...)` here: build every line `0..nb` with `line_hour`, call `fill_trip_loads`, and return `Self::assemble(trips, &fresh)`. Update the module doc comment to reflect that `hour_whole` shares `line_hour` and `assemble`.
- **`boarding.rs`**
  - Delete the duplicated 137-line `Boarding::hour_whole` implementation (now owned by `boarding/hour.rs`).
- **`wasm/money.rs`**
  - `kept_check`: drop the third column from `pairs` and the calls to `crossings_whole`, `profile_meta_whole`, `guard_conflicts_whole`, `guard_platforms_whole`, `self_whole_upkeep`, `shares_whole`, `upgrade_upkeep_whole`; compare `kept` against `whole` (`Kept::from_whole`) bit-for-bit, keep one `1e-9` tolerance check of `k.costs(h)` against `h.net.total_and_built_cost()`, and keep `flags_differ` and `take_unnamed`. Update its doc comment.
  - Delete `self_whole_upkeep`, `shares_whole`, and `upgrade_upkeep_whole`. Keep `upkeep_shares_of`, `cars_needed`, `running_cost_with`, and the per-item upkeep helpers (all have live callers).
- **`wasm/kept_tests.rs`**
  - Update the module doc comment (no longer checks every row against independent whole sums).
- **`wasm/service.rs`**
  - Delete `profile_meta_whole`, `guard_conflicts_whole`, and `guard_platforms_whole` (and any imports only they used).
- **`wasm/snapshot.rs`**
  - Delete `crossings_whole` (and any imports only it used).

## Readers, from a search
- **`Boarding::hour_whole` / `TrackApi::boarding_hour_whole`** (owner: `boarding/hour.rs` `Boarding::hour_whole`):
  - `trainworld/sim/src/track/wasm/boarding.rs:91-92` (`TrackApi::boarding_hour_whole`)
  - `trainworld/sim/src/track/wasm/trip_memo.rs:215` (`kept_boarding_hours_are_the_whole_walks_through_edits`)
  - `trainworld/app/src/workers/clockDemand.ts:298` (`?patch=check`)
- **`TrackApi::kept_check`** (owner: `wasm/money.rs` `TrackApi::kept_check`):
  - `trainworld/app/src/workers/clockMain.ts:692` (`?patch=check`)
  - `trainworld/sim/src/track/wasm/kept_tests.rs:10, 135, 149`
  - `trainworld/sim/src/track/wasm/diamond_tests.rs:67`
  - `trainworld/sim/src/track/wasm/lanes_tests.rs:1208, 1220, 1233, 1239, 1268, 1281, 1288`
  - `trainworld/sim/src/track/wasm/spread_tests.rs:592`
  - `trainworld/sim/src/track/wasm/station_join_tests.rs:207, 229, 253, 259, 370, 376`
  - `trainworld/sim/src/track/wasm/tests/line_tests.rs:221, 232, 240, 246, 281, 285`
- **The seven `*_whole` copies** (owner: none — deleted; only caller was `wasm/money.rs:234-242` `kept_check`):
  - `self_whole_upkeep`: `wasm/money.rs:237, 270`
  - `shares_whole`: `wasm/money.rs:241, 297`
  - `upgrade_upkeep_whole`: `wasm/money.rs:242, 309`
  - `crossings_whole`: `wasm/money.rs:234`, `wasm/snapshot.rs:220`
  - `profile_meta_whole`: `wasm/money.rs:234`, `wasm/service.rs:128`
  - `guard_conflicts_whole`: `wasm/money.rs:234`, `wasm/service.rs:614`
  - `guard_platforms_whole`: `wasm/money.rs:234`, `wasm/service.rs:663`
- **Live helpers previously called by the third column** (kept; other callers exist):
  - `Network::total_and_built_cost` (`world/history.rs:290, 303, 1031, 1045`, `passloop_tests.rs:389` tests `costs()` against it)
  - `cars_needed` (`wasm/edits.rs:134, 366`, `wasm/money.rs:47-135`, `fleet_tests.rs`)
  - `running_cost_with` (`wasm/kept.rs:915`, `wasm/money.rs:342`, `kept_tests.rs:114`)
  - `Network::upgrade_upkeep_by_node` (`wasm/money.rs:410`)
  - `upkeep_shares_of` (`wasm/money.rs:346`)

## Deletes
- `boarding.rs`: duplicated `Boarding::hour_whole` body (137 lines; replaced by ~12-line `&self` method in `boarding/hour.rs`).
- `wasm/money.rs`: `self_whole_upkeep`, `shares_whole`, `upgrade_upkeep_whole`, and the third column in `kept_check` (keeping the single `total_and_built_cost` check on `costs`).
- `wasm/service.rs`: `profile_meta_whole`, `guard_conflicts_whole`, `guard_platforms_whole`.
- `wasm/snapshot.rs`: `crossings_whole`.
- Net production delta: about -260 lines.

## What the player will see
Nothing. This is a pure internal tidy of `?patch=check` and test comparison paths; live gameplay reads (`hour_blocks`, `Kept`), WASM signatures, and app code are unchanged. No new player text and no changelog item.

## Edit time and derived state
- **Edit time:** unchanged (live edit and read paths are untouched; `kept_check` gets faster when `?patch=check` is enabled because it drops the redundant third walk).
- **Derived state:** none added or changed.

## Production files and overlap
- `trainworld/sim/src/track/boarding.rs#hour_whole`
- `trainworld/sim/src/track/boarding/hour.rs#hour_blocks#hour_whole#fill_trip_loads`
- `trainworld/sim/src/track/wasm/money.rs#kept_check#self_whole_upkeep#shares_whole#upgrade_upkeep_whole`
- `trainworld/sim/src/track/wasm/kept_tests.rs` (doc comment)
- `trainworld/sim/src/track/wasm/service.rs#profile_meta_whole#guard_conflicts_whole#guard_platforms_whole`
- `trainworld/sim/src/track/wasm/snapshot.rs#crossings_whole`
- **Overlap with open tasks:** none. T-6441 (`links.rs`, `oneway.rs`, delete paths), T-6447 (`net/spread.rs`, `tracks.rs`, `params.rs`), and T-6451 (`bin/realsave.rs`, `wasm/mend.rs`) touch none of these files.

## Done command, fixture, budget
- **Done commands:**
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test` (runs `boarding`, `trip_memo`, `kept_tests`, `diamond_tests`, `lanes_tests`, `spread_tests`, `station_join_tests`, `line_tests` — all existing fixtures, no new fixture needed).
  - `node trainworld/checks/gates.mjs --change refactor`
- **Stop rule:** every existing test in the affected modules passes with zero warnings; no behaviour change, no WASM signature change, so no app typecheck or game run is required.
- **Budget:** "Trip figures, sim" without `--full` or NYC figure diff (live service/boarding/demand paths are untouched).

## Estimate
- **Similar work:** `landings.jsonl` pure Rust refactors (e.g. T-5505, T-4442 post-audit) and `agent_tokens.py` sim median (28 min); Finding 2 is mechanical deletions plus one ~12-line helper extraction across 5 files.
- **Estimate:** **30-40 min**, builder: **Gemini Neon**.

VERDICT: simplest
