# T-6577 plan: a station changes its curve only when you edit it (rework task B)

Read-only plan, 12-15, on master 3c350564b plus T-6576 landing 1 as notes/T-6576-plan.md writes it (not on master yet).
Paths under `trainworld/sim/src/track/` unless they start with `trainworld/`. Rework: artifacts/trainworld/scratch/
orchestrator/simplify-track/rework-plan.md sections 1, 3 (B), 6; her 12-14 decisions there. Nothing was run.

**Settled 12-15 mid-build (orchestrator 11), landing 2 (T-6634):** the shared station-edit function follows the game:
a built station alone changes nothing, a held-only side validates the held side, and the I3 check forgives laid sides
only. Gates stay cheap: capture platform differences on previously live keys via the shared comparison, resolve
surviving keys after, one pre-edit held-neighbour scan. spread.rs splits for the line limit into a file named for what
it holds (not "legacy"), re-exported from net.rs. only_lost_gone_tracks stays for followed stations (T-6610). In a mixed batch, definite edits keep
the edited-root exclusion; a conditional held platform candidate is excluded only from its own proximity test, and the
post-edit pv_roots exclusion removes confirmed held edits (so a held candidate whose platform goes with its track is
still found as another edit's neighbour; T-6634 adds a test case for it). After its review: Op::JoinSpread is
handled in StationEdit::before (join-carried stations neither re-spread nor forgiven); on a partial split delete, old
platform keys read the actual snapped split (the post-edit home piece in the split group), new keys their specified
part; joins reuse TrackRemap::Join.platform.

**Settled 12-15 mid-build (orchestrator 11), held Construct quote:** the plan's "Quotes still equal charges" holds for
held Construct too: `construct_quote` prices Construct's neighbour refresh through the existing Construct trial;
`blueprint_cost()` stays static (no trial, total minus built). In `blueprint_cost_items()` the held difference is one
signed amount in the existing kind 18 "Track moves" row (the neighbour's rails move), never a new kind or label, excluded
from OffCost as kind 18 is; count 1 when held-only, the existing count in mixed batches; shown only when |difference|
is above the existing construction rounding threshold (now shared as CHARGE_EPSILON from world/history.rs) and a built
held station is in construct_all_ops. Neon review T-6577-review2.md drove the split.
**Two landings, Astra. Localized, not structural**: no field of Network, Tracks/TrackRec, LineSvc or Cycle, no router or
cycle writer, no shared test helper. It shares `apply_spread_updates` and `station_owners` with T-6576 landing 1.

## Model and invariant
**A station's stored pushes are written only by its own edit (place, change platforms, lengthen, delete, Construct),
and once more by the same edit of a station whose platforms or curves meet them: that station's curve lengths are
worked out again (`refresh_stored_spread_s`), and nothing that refresh finds goes further. Which stations "meet" an
edit is one function, `Network::edit_neighbours`, read by the game and by the moved-rail check (I3).**
`edit_neighbours(spreads, plats, pushes, before, met)` (`before`: candidates' pushes before the edit): the owners of stored pushes on the pieces of the edited stations'
platforms and pushes (old and new) and the pieces meeting those at an end (what the I3 probe samples), kept where
`spread_affected_by` holds for the owner's pushes before or now (curve under the platforms, a zero-length end meeting a push, a curve
tip walking onto a platform), or the owner is in `met` (the edited solve's seams). Each comes with `under`: its curve
runs under an edited platform (`throat` overlap), which makes its refresh strict (refuses) as `hit_others` is today.
**Why nothing simpler works.** With no neighbour step the two curves pinch or the second station is refused; she chose
to keep the step (rework "Decided after asking"). Storing the neighbour set would be a save field for a lookup that
reads stored pushes at the act. The check keeping its own wider set (`owners_on` alone) would forgive the 2nd-hop
moves this task removes, and is the second copy T-6519 asked to fold (r-e291f55b).

## Split
- **Landing 1, T-6577, about 90 min.** The one-step neighbour rule, shared with I3. The game's test of which edits are
  a station's own stays as today (`laid_validate`, `PendingTrackDrop`).
- **Landing 2, new task {after:T-6577}, about 50 min**, line track-simplify. Title: "The game and the moved-rail check
  agree on which edits are a station's own". Context: the game decides it before the edit (`track_only_diff`,
  join-carry, `PendingTrackDrop` resolved after), the check after (`own_station_edit`); two copies of one rule.
  Goal: one rule decides it after the edit, both read it, and the track-delete special case goes. Moves `StationEdit`,
  `own_station_edit` (returning laid and held changes) and `split_parts` to net/spread.rs; `plan_spread_edits` keeps
  only the before-capture. It does T-6578's "PendingTrackDrop goes" note, so C's planner can drop it.
  Stop rule: suite and edit table equal master's in the same run; any expectation change, stop and report.

## Changes, landing 1
1. **net/spread.rs** new `Network::edit_neighbours` (above) and `Network::platform_spans(node, held)`, the
   `(piece, key, lo, hi)` list now built twice (ops.rs `record_neighbors` b_plats loop and `spread_zone_hits`).
   `owners_on` moves here from invariants.rs as `Spreads::owners_on`. `spread_affected_by` takes the owner's pushes as
   an argument, so it can be asked of pushes as they were before the edit. `spread_seamed_with` goes (its two uses are
   `edit_neighbours` now).
2. **world/ops.rs `plan_spread_edits`**: `record_neighbors` keeps `surviving_nodes` and `old_partners` and loses its
   scan of every station; in its place it stores the station's owner, `platform_spans` and stored pushes as they are
   before the edit (new `SpreadPlan::was`). Only `record_neighbors` writes `was`, so a rename, a join carry or a track
   delete whose platforms all went with the track (`all_gone`) adds nothing and moves no neighbour. A pending track
   drop carries its `was` in `PendingTrackDrop` (in place of `s_refresh`) and adds it to the plan only when it is not
   `all_gone`, as today. `s_refresh` goes from `SpreadPlan` and `PendingTrackDrop`. `apply_spread_updates`' early
   return also needs `plan.was` empty, so deleting a one-node station (nothing else in the plan) still runs batch 2.
3. **world/ops.rs `apply_spread_updates`**, after the edit:
   - Batch 1 (own solves) as today, but the clearance skip list is the `under` part of `edit_neighbours` (replacing
     `hit_others`). Each solve's `seamed` goes into one `met` list.
   - `under` is tested against the edited stations' platforms **now** only. `was` platforms and pushes count only for
     whether a neighbour meets the edit, so a neighbour that lay under a deleted or shortened platform is refreshed
     without refusing, as master's `s_refresh` does.
   - Batch 2, once: `edit_neighbours` over `was` plus the changed owners' pushes and platforms now, with `met`, minus
     batch 1's owners; each gets `refresh_stored_spread_s(n, false)` once, strict where `under`, otherwise an error leaves
     it as stored. `old_partners` stays in this batch (T-6578 removes it). The refreshes' own `seamed` are dropped: the
     `seamed_neighbors` wave loop and `record_result`'s `spread_seamed_with` call go.
   - T-6576 landing 1's re-ease runs after batch 2 over both batches' owners (it said "after all three batches").
   - Held check: `planned_neighbors`, pv/pn solves and the pairwise clearance stay. Construct's pre-check of others
     (`spread_zone_hits(.., true)` then strict refresh) becomes the `under` part of `edit_neighbours` asked with each
     held plan's platforms (held), pushes and seams, refreshed with `planned`, so it is the same step Construct will run.
   - `spread_zone_hits` goes.
4. **invariants.rs `station_owners`**: `own` as today (`own_station_edit`); the neighbour half calls `edit_neighbours`
   once, with the edited stations' platforms and pushes before and after together, and tests each candidate's pushes
   both as they were and as they are against that union (a closed seam meets only before, an opened one only after; a
   curve a new station shortened may meet its platform only before it was shortened). `EditProbe::before` also keeps the edited stations' `platform_spans`. T-6576's end-ramp forgiveness in
   `station_owners` and `rails_kept` stays as it lands.
5. **Docs** track-rules.md R91: "Placing, changing, deleting or constructing a station may shorten or restore the
   closing curve of a station whose curve meets its platforms or curves, once, in that same edit; it never reaches a
   station beyond that one." Code column adds `edit_neighbours`. R8 code column the same.

## Depends on T-6576 landing 1's exact shape
- `SpreadPlan::refused` and its raise are gone (this plan's `apply_spread_updates` has no `refused` arm).
- Its re-ease reads "the changed owners' old pushes before the batches": batch 1's `was` capture can feed it; if it
  keeps its own read, that is fine as long as batch 2's owners are in it.
- `station_owners` / `RailPoint` carry its end-ramp forgiveness; this edit must keep it.
- Its `holds_own_shift` stop makes a refresh of a neighbour with track drawn off its far end stop at that joint;
  without the stop the refresh would re-walk that track. Batch 2 relies on it for "far side unchanged".

## Deletes
- symbols: `spread_zone_hits`, `spread_seamed_with`, `SpreadPlan::s_refresh`, `PendingTrackDrop::s_refresh`,
  `hit_others`, `seamed_neighbors`, `extra_seamed`, `fit_s_only` (folded into batch 2), invariants.rs `owners_on` (moved).
- code: the wave `while` loop, `record_neighbors`' every-station loop, Construct's zone-hit loop, `record_result`'s
  seam scan. About 150 lines out, 90 in.
- Landing 2: `track_only_diff`, `face_sides_only`, `laid_sig`, `planned_sig`, `PendingTrackDrop`,
  `pending_track_drops`, join-carry test, invariants.rs `StationEdit`, `own_station_edit` (moved).

## Readers (search of master 3c350564b)
```
spread_zone_hits      world/ops.rs:458 (owner) 234 444
spread_seamed_with    net/spread.rs:653 (owner)  world/ops.rs:255 291
spread_affected_by    net/spread.rs:614 (owner)  world/ops.rs:1144
refresh_stored_spread_s  net/spread.rs:600 (owner)  world/ops.rs:301 445  wasm/spread_tests.rs:1926
zero_seam_meets       net/spread.rs:146 (owner) 628 665
SpreadPlan            world/ops.rs:982 (owner) 1046 1095 1264  world/reroute.rs:58 126 146 182  world/history.rs:469 471 487
  .s_refresh          world/ops.rs:994 (owner) 199 208 322 342-343 1145 1275
PendingTrackDrop      world/ops.rs:970 (owner) 183 996 1269   (all_gone :184-191, early-return guard :204-213, join_carry :1249)
record_neighbors      world/ops.rs:1095 (owner) 1245 1266 1282
apply_spread_updates  world/ops.rs:172 (owner)  world/reroute.rs:182  world/history.rs:471 487
owners_on             invariants.rs:427 (owner) 340 546 620
station_owners        invariants.rs:597 (owner) 643
own_station_edit      invariants.rs:466 (owner) 608       StationEdit  invariants.rs:459 (owner) 516 537
track_only_diff       world/ops.rs:1188 (owner) 1260      planned_neighbors  world/ops.rs:987 (owner) 200 210 370 382 1276 1296
R91, R8               trainworld/docs/track-rules.md:71 77
```
Owners after: a push, `Station::spread`, written by its own edit's batch 1 or once by batch 2; which stations meet an
edit, `edit_neighbours` alone.

## What the player will see
Placing, changing, deleting or constructing a station moves that station's tracks and, where a station right beside
it has a curve meeting it, that one curve, in the same edit. A station two along no longer re-fits: its curves stay as
you left them. Quotes still equal charges. Changelog (track, fix): "Placing or deleting a station no longer moves the
curves of stations further along". No new or changed text.
A station beside one with a gap left by a deleted track can still have that gap closed by the one-step refresh, as
today; T-6578's `spread_delta` fixes that and should be used in batch 2 too (tell its planner).

## Not asked for
Nothing: each visible change is "never tidies up" and "the one step kept" from her 12-14. Ideas, for later tasks:
`find_planned_neighbors` (every held station within 1 km, a full solve each) could ask `edit_neighbours` in held mode
too, faster station edits on big saves; `slice_lateral` could look owners up by piece once the spread index is kept
valid inside a batch (today it is cleared only at derive, so a lookup mid-batch could be stale).

## Edit time and derived state
Faster: three every-station scans per station edit go (`spread_zone_hits` twice, `record_neighbors` with a way walk per
spread station), and the unbounded chain of solves. Added: `spread_all().on` lookups on the edited pieces and their
end pieces, and `spread_affected_by` per candidate (walks under 60 m). Unchanged: `find_planned_neighbors`' scan,
`slice_lateral`'s per-split scan. No whole-world scan in a loop, no cache skipped, no whole-save work per edit or preview.
Derived state: none new; the neighbour set is read from stored pushes at the act.

## Tests, landing 1 (wasm/spread_tests.rs; fixture: `t6443_tracks_between_two_stations_curve_in_all_or_none`'s
`route(6)`, `six_island_shifts`, `s160`, `place` islands, `other_anchor`; a middle track deleted as in
`t6554_delete_track_at_station_keeps_old_rails_and_pushes`; quote as in `t6472_held_edge_add_hover_quote_charge_agree`)
- **New, failing today**: islands A and B `mixed` apart (seamed), a middle track deleted (gap left at both), then C placed
  `mixed` past B. A's stored pushes equal to the byte; B's curve toward C closes to the seam as in t6443; I3 clean. Then
  delete C: B's closing curve back as in t6443, A equal to the byte. Then C placed held and Construct: the same.
  Quote equals charge for the place, the delete and Construct. On master the wave refreshes A and closes its gap.
- **New**: in that fixture, renaming B and deleting a track at B leave A's and C's pushes equal to the byte (no
  `was`, no batch 2); deleting C, a one-node station, still gives B its closing curve back.
- **New**: `edit_neighbours` for C's placement in that fixture is B alone (A shares the piece but meets nothing), and
  the probe's neighbour set for that edit is the same.
- **Kept as written**: both t6443 tests, `t5170_edits_never_respread_a_neighbour`,
  `t5170_r2_station_placement_and_edit_check_neighbors_held_spreads`, `t5170_r3_laid_edit_of_station_with_held_sides_checks_held_plan`,
  both t5461 tests, `t6472_held_edge_add_hover_quote_charge_agree`, the five t6519 tests,
  `t6551_old_save_0502_passing_tracks_stay_joined`.
- **Least sure of**: that A's refresh closes its gap on master (so the first test fails first). If A comes out equal
  on master, report it; the stronger fixture is a track drawn off A's far curve after T-6576.
- **Stop rule**: any other expectation change, or a new I3 from the tighter check: stop and report the test, expected, got.

## Done commands
```
venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full
venv/Scripts/python.exe trainworld/tools/agent_cargo.py test edit_table_tests
venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm
node trainworld/checks/gates.mjs --change fix
```
Edit table: failures no more than master's in the same run. Budget: "Trip figures, sim"; no figure diff, no benchmarks.

## Production files
Landing 1:
```
trainworld/sim/src/track/net/spread.rs#edit_neighbours#platform_spans#spread_affected_by#spread_seamed_with#Spreads
trainworld/sim/src/track/world/ops.rs#apply_spread_updates#spread_zone_hits#SpreadPlan#PendingTrackDrop#plan_spread_edits
trainworld/sim/src/track/invariants.rs#station_owners#owners_on#EditProbe
trainworld/sim/src/track/wasm/spread_tests.rs#t6577_a_station_two_along_keeps_its_curves#t6577_a_rename_or_track_delete_moves_no_neighbour#t6577_the_game_and_the_check_name_the_same_neighbours
trainworld/docs/track-rules.md
```
Landing 2:
```
trainworld/sim/src/track/net/spread.rs#StationEdit#own_station_edit#split_parts
trainworld/sim/src/track/world/ops.rs#plan_spread_edits#apply_spread_updates#SpreadPlan#PendingTrackDrop
trainworld/sim/src/track/invariants.rs#StationEdit#own_station_edit#split_parts#station_owners#EditProbe
```

## Goals, order, estimate
- T1: after landing 1, true for stations two along; still untrue: platform edits close gaps (T-6578), a linked single
  follows live (T-6580), adding back or widening (T-6610, T-6611), followed stations re-solved (T-6610).
- After T-6576 landing 1. T-6578 and T-6579 after landing 1 here; landing 2 before T-6578.
- Landing 1 about 90 worker min (shared function 15, planner and batches 30, held check 10, I3 10, tests 15, runs 10);
  landing 2 about 50. Nearest: T-6443 84 and T-6414 101 launch to land; T-6519 (I3, same files) 148. Builder: Astra.

VERDICT: simplest

**Settled 12-15 mid-build (orchestrator 8):** the new test t6577_a_station_two_along_keeps_its_curves splits in two: the six-track t6443 pair keeps place, delete, held Construct and quotes; a second test checks station A stays byte-stable after deleting a middle track and placing C, with no five-track shape asserted (the game can't make it).
