# T-8065 landing 2 plan: the way back stores its path only

Written 2026-12-28 by the track lead against master c2b63f3cb, from `notes/T-8065-plan.md` (its count, its trials and the verdict at its top). Read only. Starts when landing 1 is on master.

**Plan check, 12-28: pass with fixes** (`notes/T-8065-check-L2.md`), all taken in below; I confirmed the old-save one in the code. Item 1 is new since that check, so run the check again when
landing 1 is on master, against the code as it is then.

**Brought up to date with landing 1, 12-29** (branch `claude/t-8065`, `notes/T-8065.md`):
- Still on the merged list after landing 1: `stop_spread`, `line_spines`, `turn_offers`, `keep_backs`. The first keeps the line's own list and isn't touched. `line_spines` and `turn_offers` get the same rows from `return_rows`: the app
  and the turn rows count by the line's list. `keep_backs` stops storing its answer's stops.
- `sync_stops` alone writes the list. Its branch that carried the way back's list along goes, and `sync_kept`, `sync_back`, `routed_back_stops`, `listed_stops` and `back_run` with it.
- The review's fault 2 (the way back's list left behind when the order changes) can't happen without a second list. What stays of it: `keep_backs` puts an old order right on load, and `own_hop` finds the hop of a waypoint whose row spans two.
- `asked_hop` is gone (T-8216), so only the reader of `LRW1` and `LRW2` makes a `SavedVia`.

## Model

**Invariant: a line's stops are stored once, as each way's own stops (`Circuit`) and the line's row list; the stored way back is a path.**

`RoutedBack.stops` is a copy worked out from those and refreshed by hand after an edit. It was stale at 73 line writes in the suite, and T-7902 came from that. Landing 1 leaves it with no
reader that decides anything, so it goes. Nothing simpler: `LineData.stops` has to stay, since it is the player's rows and the only record of the order when a line has no route.

Rule rows: no wording changes, none added or dropped. One code cell changes: R48 names `runs.rs` `sync_kept`, which becomes `sync_stops`.

## What changes, in this order

1. **Old saves first.** `migrate_runs` empties `load_table.lines` at its start, before the old waypoints are placed (`with_saved`, then `own_vias`, both through `own_hop`). So nothing may look
   the list up there later:
   - `own_hop` needs only how many rows its way listed. `SavedVia` gets that number when it is read (`read_lrw`), and `asked_hop`, which asks `own_hop` during a live edit, gives its own rows' number.
   - `decode_read_at` puts the saved list itself in `load_table.lines[i]` (`SavedStops`). `derive_legacy_runs_raw` gets it with the rest of `saved`; the branch of `migrate_runs` that makes a fresh `SavedStops`
     for a line with stored stops copies it from the table. `read_lpf2` reads it from the table while the save is read.
   - A save converted without being loaded (`convert_frame`) has no stored stops yet: `write_lines` and `write_lpf2` then write the list from the table, as `saved_stops` does for the other blocks.
   If another reader needs the list after the table is emptied, stop and tell the track lead. `t6022_unreachable_…` is the test that shows it.
2. `RoutedBack` holds the path only. What makes one (`settle_runs`, `end_at_turns`, `ops_for`) stops filling a list. `partner_offer` hands
   its stops back beside the path, since `derive_legacy_runs_raw` and `keep_backs` compare them.
3. `back_run` becomes `back_path`, which exists; its callers that want only the path take it (`turn_count`, `set_line_exact`). `line_parts` asks the way back's own stops.
4. Readers that ask "does either way stop here" use the stored runs (`line_runs`): `back_built`, `write_lpf2`, `post_split_removal_ops`, `adjust_lines_for_platform_change`, `crossover_users`.
5. `rail_line` takes the way back's stops from `return_rows`, once, not twice. `unrouted` still leaves an empty stored way back on a line with two ways (`Some`, path empty), as today: saves and two tests tell the two apart.
   If landing 1 left `turn_offers` or another reader as it was, it takes `way_rows` or `return_rows` here, whichever gives today's result.
6. `listed_stops` goes. The waypoint rows (`migrate_runs`, `vias.rs`, `asked_hop`) use `return_rows` for the way back and the line's list for the way out.
7. `write_lines` writes the list from `return_rows`, so a save has the same bytes except where the copy was stale. No new block, no new save level.

## Readers

`RoutedBack.stops` and `back_run()`, by search on master c2b63f3cb (tests left out):
- net/cycle.rs:267, 302, 306; net/paths.rs:352, 375, 443; net/validate.rs:1092, 1098 (and `check_route_with`, landing 1)
- perdir.rs:697, 718, 736, 741, 772; ring.rs:416, 417; runs.rs:1440, 1448, 1455, 1478; vias.rs:68, 166
- save/blocks/late.rs:116, 145; save/blocks/mid.rs:640; save/decode.rs:116; save/encode.rs:132; save/migrate_runs.rs:29, 316, 369, 371 (the partner's list)
- service/build.rs `rail_line`; wasm/copy.rs `ops_for`; wasm/detour.rs:150; wasm/lines.rs:156, 176; wasm/links.rs:429 and `post_split_removal_ops`
- wasm/onetrack.rs:243 and the list read in `adjust_lines_for_platform_change`; wasm/route_search.rs `turn_offers`; wasm/platforms.rs `unrouted`; wasm/polylines.rs:370; wasm/turns.rs `crossover_users`; wasm/vias.rs:183

The app reads none of them (section 4 of the first plan), so no app file changes.

## Deletes

- `RoutedBack.stops`, `sync_back`, `sync_kept` (callers use `sync_stops`), `routed_back_stops`, `listed_stops`, `back_run`
- the branch at the end of `sync_stops` that calls `sync_back`, and the block in `keep_backs` that mends old lists
- the part of `t7152_exact_toggle_…` that writes a stale list by hand and asserts that it stops the line

## What the player will see

Nothing. A line that was stopped by a stale list runs again; if one is in a current save, it gets a changelog item.

## Not asked for

None.

## Edit time and derived state

Edit time: one refresh fewer after an edit. `return_rows` is asked by the service once a line, where it is asked twice now. No scan of the whole world.
Derived state: one piece fewer. Nothing new is kept.

## Tests

The existing suite. About 45 uses in 15 test files change form (`back_run`, the way back's `.stops`), with the same expected results. One expected result goes, the stale list in `t7152_…`.
Any other change of an expected result: stop and ask.

Done command: `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`, then `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm` and
`node trainworld/checks/edit-work.mjs <tree> --saves typical`, and once `--saves big`.
At the landing, by the orchestrator: `node trainworld/checks/held-saves.mjs --landing`. The same lines run, with the same stops and paths. A line that ran and no longer does stops the landing.

## Production files

- `trainworld/sim/src/track/net.rs#RoutedBack#SavedStops`
- `trainworld/sim/src/track/runs.rs#sync_stops#sync_kept#sync_back#routed_back_stops`
- `trainworld/sim/src/track/vias.rs#listed_stops`
- `trainworld/sim/src/track/perdir.rs#partner_offer#keep_backs#back_run`
- `trainworld/sim/src/track/ring.rs#end_at_turns`
- `trainworld/sim/src/track/net/cycle.rs#settle_runs`
- `trainworld/sim/src/track/net/paths.rs#stop_platforms_built#back_built#back_path`
- `trainworld/sim/src/track/net/validate.rs#turn_count#check_route_with`
- `trainworld/sim/src/track/save/decode.rs#decode_read_at`
- `trainworld/sim/src/track/save/encode.rs#write_lines`
- `trainworld/sim/src/track/save/migrate_runs.rs#SavedVia#migrate_runs#derive_legacy_runs#derive_legacy_runs_raw#own_hop`
- `trainworld/sim/src/track/save/blocks/late.rs#write_lpf2#read_lpf2`
- `trainworld/sim/src/track/save/blocks/mid.rs#read_lrw`
- `trainworld/sim/src/track/service/build.rs#rail_line`
- `trainworld/sim/src/track/wasm/copy.rs#ops_for`
- `trainworld/sim/src/track/wasm/detour.rs#snapshot_line_hops`
- `trainworld/sim/src/track/wasm/lines.rs#set_line_exact`
- `trainworld/sim/src/track/wasm/links.rs#line_parts#post_split_removal_ops`
- `trainworld/sim/src/track/wasm/onetrack.rs#adjust_lines_for_platform_change`
- `trainworld/sim/src/track/wasm/platforms.rs#unrouted`
- `trainworld/sim/src/track/wasm/polylines.rs#line_spines`
- `trainworld/sim/src/track/wasm/turns.rs#crossover_users`
- `trainworld/sim/src/track/wasm/vias.rs#asked_hop`
- `trainworld/sim/src/track/wasm/exact_tests.rs#t7152_exact_toggle_unrouted_and_stop_passed`
- `trainworld/docs/track-rules.md` (R48's code cell)
- `trainworld/docs/track-and-service.md` (the paragraph on the stored return, `back_run` and `keep_backs`)

Estimate: about 110 minutes, most of it the test files. Builder: Gemini Neon.

VERDICT: simplest
