**World data's run tonight (12-28, 22:00–morning):** T-7838 changes **nothing** it writes (`joint_gravity.rs`, `cross_everyday.rs`, `market_zones.py`, `trip_bands.rs`, `start_difficulty.rs` all run with no rail lines). It **does not need to wait** for the run (only avoid starting a full Rust run in the 22:15–job-start CPU window, [handoff.md](file:///C:/Users/anita/projects/maps/trainworld/notes/handoff.md#L29)).

**Recent landings / near-landings (none changes the model or its fit):**
- **T-7600 & T-6730** (long trips, trips abroad, `near_open`): all run through [intercity/pass.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/intercity/pass.rs#L434-L518) `self.pairs` (`cols(..., true)` -> `re`, planned wait), which T-7838 leaves untouched. `T-7789` already landed (`intercity/t7789.rs`), so plan L76's "after T-7789" note is stale.
- **New modes' train figures (T-7581):** no demand model change; [tripText.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/tripText.ts#L154-L157) `rideTip` switches on `bus` (`true`/`boat`/`tram`/`other`), so keep those select tokens when editing `tripText.rideTip`.
- **T-8157** (boarding at both end platforms): track-side only (`track/service.rs#Run::stands`, `service/build.rs#rail_line`; `demand_islands` dropped); only affects `-1`/`-2` stop marks in `span`.

**File, function, and line corrections against master:**
- `everyday.rs#Columns::pack` moved to [everyday/assign.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/everyday/assign.rs#L32) (`Columns::pack`). In [everyday.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/everyday.rs), `pass` is `:895`, `probability` `:697`, `mode_totals` `:1140`, `lengths` `:2044`, zone shares `:2214`, `walk_lost`/`unr_lost`/`rail_d` `:1041-1048`.
- [kernel/mode.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/kernel/mode.rs#L104) (`ExpRows::ensure`): reads `sk.cost_at` (not `r` at `:41, 122`).
- [kernel/choice.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/kernel/choice.rs#L145): `sk.r` (was `:135`).
- [kernel/fans.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/kernel/fans.rs#L83-L162) (`FanCosts::new`): `g.rn_left` `:83` (was `:59`), `sk.cost`/`sk.cost_at` `:120, 152, 162` (was `:87, 93, 122, 132`), now subtracting `base_extra`.
- [intercity/logsum.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/intercity/logsum.rs#L242-L248) (`Columns::fill`): `sk.cost_at` `:242` (was `:268`), `sk.entry` `:248` (was `:254`).
- [intercity/pass.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/intercity/pass.rs#L549-L670) (`pass_window`): `c_frac` `:549`, `c_rail` `:552`, `c_cor` `:553`, `e_frac` `:608`, `e_rail` `:611`, `e_walk_lost` `:612`, `put_z` `:572-575, 630-633`, finished column `:647-670`.
- [trip.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/trip.rs#L114-L822): `sk.cost_at`/`sk.cost` `:114, 130, 822` (was `:115-818`), `rn_span` `:497, 511` (was `:495, 509`).
- [docs/demand-kernel.md](file:///C:/Users/anita/projects/maps/trainworld/docs/demand-kernel.md#L187-L190): "logit's own form" is `:187-190` (plan's `:192-216` now holds `-1`/`-2`/`2+phi` marks and bus/ferry rules — do not delete those).

**Earlier checks & simplicity:**
- `T-7838-check.md` fixes are in the plan. **`T-7838-check2.md`'s 4 gaps are NOT in the plan** (parked right after check2): (1) `everyday.rs` double-counts removed riders (`mode_totals` `:1140`, `lengths` `:2044`, zone shares `:2214` read unthinned `probability`; `selection.rs:162` has no single pair share); (2) `intercity/pass.rs` accumulates 7 readers (`c_frac`, `c_rail`, `c_cor`, `e_frac`, `e_rail`, `e_walk_lost`, `st`/`put_z`) before the column finishes at `:647`, cannot redirect `dst -> dst2`, and thins return commutes (`:569`) by return share; (3) `api/pass.rs:81-130` station-ratio scaling can exceed 1 or `/0` when step 3 moves riders `a -> a2`, and misses `ModeOut::rail_band`; (4) `search.rs:1477` (`ent[src] < col[src]`) drops long-trip `re` entries when capped `col < ent`, `fans.rs:162` caps onward waits after a ferry while `fans.rs:83` keeps `rn_span`, and `run_by` only walks accepted departures so "all together" misses unaccepted frequent lines.
- **Anita's 12-25 hard rule** (plan L5-6: rare faster train must not visibly lower a place's riders) is **still broken** (89 -> 74 beside a busy station).
- **Simpler way?** Post-choice thinning on `od` is the simplest outer-loop model, but thinning after `mode_choice` is precisely what creates the 3 reader/double-count repair steps and the 89 -> 74 drop (no simpler model avoids both without touching `mode_choice_with`, which check1 showed slows late/hourly solves).

**Production files:**
- `trainworld/sim/src/demand/kernel/soon.rs#*` (new)
- `trainworld/sim/src/demand/kernel/search.rs#Graph#build_graph#Skims#skims_extend#run_by#walk_column_in#SkimKey`
- `trainworld/sim/src/demand/kernel/fans.rs#FanCosts::new`
- `trainworld/sim/src/demand/api/pass.rs#pass`
- `trainworld/sim/src/demand/everyday/assign.rs#Columns::pack`
- `trainworld/sim/src/demand/everyday.rs#pass#mode_totals`
- `trainworld/sim/src/demand/everyday/selection.rs#*`
- `trainworld/sim/src/demand/intercity/pass.rs#pass_window`
- `trainworld/sim/src/demand/intercity/logsum.rs#Columns::fill`
- `trainworld/sim/src/demand/intercity/market_trip.rs#*`
- `trainworld/sim/src/demand/purpose.rs#*`
- `trainworld/sim/src/demand/mem.rs#*`
- `trainworld/sim/src/demand/trip.rs#*`
- `trainworld/app/src/game/trip.ts#TripLeg`
- `trainworld/app/src/game/tripText.ts#rideTip`
- `trainworld/app/src/ui/inspector/TripInspector.tsx#RouteLegs`

VERDICT: FIX check2's 4 reader/wiring gaps (everyday `probability` double-counting, intercity 7 pre-column readers + `dst` redirect + return share, commute station-ratio `>1`/`/0` + `rail_band`, `d.entry`/`fans.rs`/unaccepted-line wiring), Anita's 12-25 no-rider-drop hard rule (89->74), and the moved `everyday/assign.rs#Columns::pack` & `docs/demand-kernel.md` line refs (or close the task if step 1 cannot meet the hard rule without calc time).
