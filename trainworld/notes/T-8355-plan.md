# T-8355 plan: undoing an edit is a plain apply, and an edit's follow-ups go through one function

Read from master on 12-29 (334951c3b); nothing was run. Source: notes/code-health-2026-12-29-track.md, findings 2 and 4.

**Half worth doing, in another shape than the finding's.** The shared station struct is dropped, and no options struct is needed.
**The rule afterwards:** `apply_rerouted` always means a new edit with all its follow-ups. Going back is `apply_and_derive_raw`.
Whatever an edit lays after itself goes through `follow_up`, which adds it to the edit's one undo step.

## Claims checked
- Nine wrappers with bools in a row: right. But five of them are one-line named choices, each with its reason. A struct with
  named constructors is as many lines again, so they stay. The 45 lines saved are not there.
- The real cost is `apply_rerouted_inner`'s `rerouted: bool`. With false every follow-up is skipped, and what is left is
  `apply_and_derive_raw(op, true)`: checked against each use of it. Four callers and a test pass false, only to roll back; undo and redo do through `Apply::Restore`.
- Not in the finding: "apply these ops, merge what they touched, put their inverse first" is written out nine times (six in
  `apply_rerouted_inner`, once in `lay_joins`, twice in `apply_spread_updates`).
- **Finding 4, `StationData` and `Station`: dropped.** The ten shared fields last changed on 11-22, so net.rs's many commits are
  about other things. Sharing them saves about 10 lines, costs as many for the struct and its `Deref`, and nests the literals in about 80 places.

## Steps
1. reroute.rs: `follow_up(ops, watch, note, inv, t, der) -> Result<(), Vec<Issue>>`, the closure in `lay_joins` made a method: nothing for no
   ops, else `apply_and_derive_with`, `merge_derived`, the new inverse first. `lay_joins` passes its error on, as now.
2. The six blocks in `apply_rerouted_inner` become `let _ = self.follow_up(..)`: a refused follow-up is ignored, as now. In
   `apply_spread_updates` the `holds` block returns the error and `apply_batch` ignores it, as now. The `moved` batch there merges later, so it stays.
3. history.rs `apply_checked_core`: after `drawn_xos` is taken (a restore empties it too), `Apply::Restore` returns `apply_and_derive_raw(op, true)`
   with no impact rows. `checked` and its four tests go; `info` is always there.
4. The false callers call `apply_and_derive_raw(inv, true)`, made `pub(crate)`: loops.rs `lay_old_loops`' group, passing.rs (two), wasm/mend.rs, and passloop_tests.rs's undo.
5. `apply_rerouted_inner(op, how: Apply, drawn_xos, info)`: `trial` and `mend` come from `how` through two small methods on `Apply`, used by
   `apply_checked_core` too. `apply_rerouted` and `_except` pass `Apply::PutBack` (checked by the caller, mends no line, as today's `false, false`) and their `op_info`;
   that variant's comment says so. Deleted: `rerouted`, `allow_mend`, `pre_info`, and every `if rerouted`, `rerouted.then` and `Option` round `pre`, `laid`, `spread_plan`.
6. The follow-ups keep their order and their arguments. No other caller changes.

## What must stay the same
| Case | Test |
|---|---|
| Undo and redo put back exactly what was there | `tests.rs` `split_keeps_geometry_and_times_and_undoes_exactly`, `undo_and_redo_put_back_the_rates_each_edit_moved`, `undo_puts_back_an_edit_that_set_weekends_apart` |
| Undo leaves a broken line's trains alone | `tests.rs` `undo_leaves_a_broken_lines_trains_alone` |
| Passing tracks and their undo, called directly | `wasm/passloop_tests.rs` (the call changed in step 4), `overtake/tests.rs` `t4858_shared_stop_at_passing_station_separates_local_to_outer` |
| A waypoint goes with its track; undo returns it | `wasm/vias_tests.rs` `a_waypoint_moves_the_route_and_the_save_keeps_it` |
| Stations' curves are laid with the edit | `wasm/spread_tests.rs` `t6443_tracks_between_two_stations_curve_in_all_or_none` |
| Old saves get the same loops and passing tracks (loops.rs, passing.rs roll back what fails) | `held-saves.mjs` |

- One difference: a restore's `Touch::laid` is no longer emptied. Only `apply_rerouted_inner` and `sketch_ended` read it, and `Op::Laid` has an empty inverse, so an undo has none.
- Expected results that change: none. If one does, stop and report it.

## Proof
`agent_cargo.py test --full`, then `held-saves.mjs` once, in the tree (master's result is the reference it holds), then `edit-work.mjs t8355 --saves typical`,
which counts master beside it: the same work within its noise. No big save and no game run, since no step adds or removes work.

Lines, my estimate: reroute.rs -40, history.rs and ops.rs -8, loops.rs, passing.rs and mend.rs 0: about 48 fewer. About 60 minutes. Astra.
Docs: track-and-service.md and track-rules.md name `apply_rerouted`, which keeps its name and meaning: none. Player: notices nothing, no strings, no changelog line.
**Waits for T-8362**, which edits history.rs and reroute.rs and matters more. T-7911's landing 6 touches none of these files. T-8272 changes `preview_fit` in ops.rs, 600 lines
away: either order. T-7229 comes after this.

## After the check (this wins over the steps)

- Build the tree's WASM (`agent_cargo.py wasm`) before `held-saves.mjs` and `edit-work.mjs`: both load it, and `held-saves.mjs` doesn't notice an old one.
- Step 6: the four `apply_rerouted(..., true)` callers in the same files also change, they drop `, true`.

## Production files
- `trainworld/sim/src/track/world/reroute.rs`
- `trainworld/sim/src/track/world/history.rs`
- `trainworld/sim/src/track/world/ops.rs`
- `trainworld/sim/src/track/loops.rs`
- `trainworld/sim/src/track/passing.rs`
- `trainworld/sim/src/track/wasm/mend.rs`
