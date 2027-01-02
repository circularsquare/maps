# T-8738: platforms.rs is split in two

Planned 2027-01-01 from reading only, on `.tw-trees/round179` (d1488b3ad plus its changes, which hold T-8716). Nothing built or run. **[counted]** by a script over that file, **[R]** read.
Its check ([T-8738-check.md](T-8738-check.md)) passed with two fixes to the "Check" list, both worked in.

**Order: after round179 is on master, before T-7973.** See "Order" for the three tasks the head line names.

## Model

**Invariant: `platforms.rs` says what a platform's button means; the new `line_commit.rs` turns a changed line into routed, committed track. Every item is in one of them, its text unchanged.**

| | Lines [counted] | Holds |
|---|---:|---|
| `platforms.rs` | about 1,155 | sides and places, `TurnEnd` and its signs, `lights`, which visit a click moves, the button rows sent to the page, reach and its refusals, `platform_stop`, `put_stop_by`, `plan_click` |
| `line_commit.rs` (new) | about 850 | routing an edited line, settling it, one-way slots, free platforms at a new end, what a commit keeps for the next, all the `commit_*` |

Why here: the line between them is already thin. What stays calls four of the moved items; what moves uses two of the staying ones. **All six are `pub(super)` or wider already, so no visibility changes** [counted].

| Direction | Items |
|---|---|
| `platforms.rs` uses | `finish_line_edit`, `commit_line`, `commit_order`, `with_runs` |
| `line_commit.rs` uses | `PlatReach`, `refuse_reach` |

Nothing simpler: moving only the kept-answer types (`StopMemo` and the rest, as notes/T-8655-plan.md does) frees about 50 lines, and the next rule fills it again.
Turned down: leaving the free platforms (about 210 lines) in `platforms.rs`. It works too, but leaves 1,360 lines, over the task's goal of about 1,300. They run while crossovers are laid, never from a button.

Track rules: no row added or removed. Five rows name a moved function and get the new file name (below).

## Changes

1. **New `wasm/line_commit.rs`**, `pub(super) mod` beside `platforms` in `wasm.rs`. In their present order, with their comments and attributes:
   - `unrouted`, `end_past_turn`, `on_track_ok`, `routes_simply`, `simple_split`
   - `SlotPrice`, `RouteMemo`, `StopPick`, `CommitKey`, `CommitOutcome`
   - `FREE_PLATFORMS_S`, `FREE_PLATFORM_TRIES`, `platform_limit`, both `new_end`, `turn_stop`, `pick_before_laying`, `pick_free_platforms`, `second_platforms`, `second_platform`, `lay_way_out`, `free_platforms`, `light_end`, `move_end`, `sketch_line`
   - `route_on_track`, `near_limit`, `routing_base`, `route_base`, `route_existing`, `unset_moved_kind`, `settle_edit`, `settled`
   - `one_way_variants`, `one_way_slot`, `one_way_end`
   - `commit_unrouted`, `commit_line_edit`, `finish_line_edit`, `plan_removal_ops`, `removal_line`, `plan_lost_stop`, `commit_runs`, `commit_line`, `commit_line_in`, `commit_order`, `commit_order_with`, `commit_order_body`
   - `with_runs`
2. **`platforms.rs`** keeps the rest: everything above `unrouted`, then `reach_buttons` to `refuse_reach`, `dry_platform_stop` to `plan_click`, `promoted_stand_in`, `station_platforms`. Its `impl TrackApi` blocks are closed and opened around the gaps. The `#[wasm_bindgen]` block doesn't move, so the JavaScript bindings stay as they are.
3. **Callers** name the new path. No `pub use` in `platforms.rs` to keep the old one: one path per item.
4. **Docs**: one line in code-map.md; the file name in rows R33, R36 (`commit_order` only), R49, R77, R100.

Do it by moving whole blocks with a script, never by retyping. The compiler finds a missed caller or import. It doesn't find a changed line: check 1 does.

## Readers (round179, grep for `platforms::`)

Methods on `TrackApi` need nothing: they are found by type.

| File | Moved names it takes by path |
|---|---|
| `track/world.rs` (`StopMemo`) | `CommitKey`, `CommitOutcome`, `StopPick` |
| `wasm/crossovers.rs` | `new_end`, `on_track_ok`, `routes_simply`, `simple_split` |
| `wasm/lines.rs` | `routes_simply`, `settle_edit`, `with_runs` |
| `wasm/onetrack.rs` | `routes_simply` |
| `wasm/order_table.rs` | `RouteMemo` |
| `wasm/route_search.rs` | `route_existing`, `settle_edit` |
| `wasm/slot_price.rs` | `RouteMemo`, `SlotPrice`, `near_limit`, `on_track_ok`, `route_base`, `routing_base`, `settled`, `unrouted` |
| `wasm/stop_places.rs` | `StopPick`, `settled`, `with_runs` |
| `wasm/turns.rs` | `unrouted` |
| tests: `plats_tests.rs`, `stop_edit_tests.rs`, `tests/reach_tests.rs` | `routes_simply`; `CommitOutcome`, `settled`; `settle_edit` |

Names that stay (`PlatReach`, `move_visit`, `TurnEnd`, `NO_PLACE`, `slot_fits`, `move_target` ...) keep their path, also in files listed here.

## Order

Only one of the three tasks in the head line touches this file [R, from their plans and trees tonight]:

| Task | Touches `platforms.rs`? |
|---|---|
| T-8607 (tree sometracks) | No: not in its plan, and its tree hasn't changed it. Both add a `mod` line to `wasm.rs` and touch `world.rs`, in different places |
| T-8684 | No: not in its production files |
| T-8655, landing 1 | No: `net/propose.rs` and the waypoint answers in `world.rs` and `vias.rs` |
| T-7973 (T-8655's plan, landing 2) | Yes: `plan_click` (stays), the kept answers and `commit_order_with` (move) |

**Cheapest order: round179, then T-8738, then T-7973.** T-8607, T-8684 and T-8655's landing 1 can go at any time. T-7973 then **drops its own first step**, the new `stop_memo.rs`: the room is there, and the types sit beside the commit that writes them.
T-7973 last also saves redoing it: a move across an edited file has to be made again, while an edit onto a moved file is a few hunks.

Before it starts: `git diff HEAD --stat -- trainworld/sim/src/track/wasm/platforms.rs` in each open tree. Tonight three show changes, and only round179 is waited for (the orchestrator, 01-01): `turnsigns` holds a tidy-up that lands with round179 or not at all, and `stack126` is an old kept tree that will be redone on master if it ever comes back. Any other tree that shows a change: ask.

## Deletes

Nothing. No code goes, and no old path is kept.

## What the player will see

Nothing. No changelog line. Not asked for: nothing. Goals: none nearer or further.

## Edit time and kept state

Same calls, same work, no new kept state. Both files are in one crate, so the compiler may still join calls across them. No count of edits' work is needed.

## Check

1. **Only moved.** The lines of the old file, and those of the two new ones together, sorted and compared without blank lines: the only differences are `use` lines, each file's head comment, and `impl TrackApi {` with its `}`. Paste that difference in the report. Any other line in it stops the task.
   **And in order.** Sorting misses a line that moved into the wrong block. So the script that moves the blocks also puts them back: the blocks of both files, in their old order and without those same lines, give the old file's text line for line. It reads the two finished files, after the last edit and any formatting, and the old file from `git show` of the tree's base.
2. `agent_cargo.py test --full` in the tree: the same tests pass as master's last full run, by count and by name. No expected result changes, no test is added.
3. `node trainworld/checks/gates.mjs` (line limit, rule rows) and `node trainworld/checks/track-rules.mjs`.
4. `agent_cargo.py wasm` in the new tree before the move, a copy of `trainworld/app/src/wasm/track/sim.d.ts` to scratch with `venv/Scripts/python.exe trainworld/tools/worker_copy.py` (a worker's plain `cp` is refused), and the build again after it: the two are the same (git ignores that folder, so `git diff` says nothing).

No game run and no benchmark: row "Trip figures, sim" asks for Rust tests, and no route changes.

## Production files

In the eleven caller files and tests after StopMemo, only the path of a moved name changes; `#use` is the import line at the top.

trainworld/sim/src/track/wasm/platforms.rs#*
trainworld/sim/src/track/wasm/line_commit.rs (new)
trainworld/sim/src/track/wasm.rs#line_commit (new)
trainworld/sim/src/track/world.rs#StopMemo
trainworld/sim/src/track/wasm/crossovers.rs#free_ends_on_track#build_pending_line
trainworld/sim/src/track/wasm/lines.rs#listed_data#end_line_at#one_way_stop_in#edited_stops_in#line_without_in
trainworld/sim/src/track/wasm/onetrack.rs#adjust_lines_for_platform_change
trainworld/sim/src/track/wasm/order_table.rs#use
trainworld/sim/src/track/wasm/route_search.rs#circle_data#turn_data#turn_offers
trainworld/sim/src/track/wasm/slot_price.rs#use
trainworld/sim/src/track/wasm/stop_places.rs#use
trainworld/sim/src/track/wasm/turns.rs#lay_afresh
trainworld/sim/src/track/wasm/plats_tests.rs#t6543_normal_end_clears_pick_then_removes
trainworld/sim/src/track/wasm/stop_edit_tests.rs#t7618_a_bound_drops_no_winner#t6972_refused_click_after_hover_reuses_its_answer#t6972_accepted_click_after_hover_replays_its_op
trainworld/sim/src/track/wasm/tests/reach_tests.rs#t6932_short_crossover_room_refusal_names_stations#t6934_platform_filled_part_offers_no_through_crossover
trainworld/docs/code-map.md
trainworld/docs/track-rules.md

Estimate: 40 minutes, most of it the full Rust run [guess: no finished move of this size found to compare with]. One landing. Builder: Gemini Neon.

VERDICT: simplest
