# T-6557 plan: money and flags updated only for what changed (edit speed, landing 2 of 12)

One landing, Astra, about 90 minutes. Read-only plan against master 6034b0940, on top of landing 1's plan (notes/edit-speed-L1-plan.md, checked in
notes/edit-speed-L1-check.md). Design: notes/edit-independent-of-save-size-2026-12-14.md section 4. Sim paths are under `trainworld/sim/src/track/`.

## Plan check findings, folded (notes/T-6557-check.md, point 5; each read against master)
1. **Built stations with held sides: right.** `spread_split` of a built, planned station prices a fresh spread (`held_members`, `held_price` ->
   `spread_groups`), which walks track out to the S length, past any box. Fix: Kept keeps the set of held stations (built and planned faced
   stations, normally none, one or two while she edits one) and re-prices them with their `held_members` on every refresh that names an edge or node.
2. **An anchor station named with no edge: right.** An anchor has no ports, so "the pieces at named nodes" gave nothing for it. Fix: a named
   station seeds its anchor piece now and as kept (`NodeK::piece`) and its `platform_cover` pieces; the group step below also takes it in.
3. **Group members outside the box: right.** A lane drawn beside a far member, or beside a distant stop node of a hub, can change its owner's
   `store_split`. Fix: every faced station found (and every named one) brings its group, `stored_spread_group(m)`, and the group of the owner it
   was in at its last pricing. That owner is kept per station (`NodeK::owner`, replacing `NodeK::faced`), since after the edit nothing else knows it.
4. **A platform spilling onto a piece from an anchor outside the box: can't happen.** A platform reaches at most half its length (`platform_clear`)
   along track from its anchor, and track distance is never shorter than straight-line distance, so the anchor's piece lies within the box's
   `PLATFORM_MAX / 2` padding, and `grid.in_box` returns every piece with a 1 km cell meeting the box. No `platforms_on` search needed; the
   "track beside a platform" test lays the beside track off the anchor's piece to show it.

**Why the stored values beat working them out again.** Each holds what was true before the edit, which the model no longer has after it:
- `EdgeK::bbox`: a deleted piece's shape is gone, and a moved or refit piece's old shape is overwritten. Its old neighbours are found only from the box kept.
- `Kept::spreads` (the last `Arc<Spreads>`, shared, not copied): `set_station_spread` and `leave_station` replace the pushes in place. The other way
  is a namer at every push writer (both of those, load, `init_legacy_spreads`, undo), a second path to keep in step by hand.
- `NodeK::owner`: a member that left a group no longer points at its old owner, whose price still changes.

## Measured first (new, this plan)
Her North America save (day 640: 2,810 stations, 221 lines), the 8800 simulation build in Node (`.tw-snap`), medians of 6, an open-ground blueprint double
as in the design's table. Script: `artifacts/trainworld/scratch/t6557/split.mjs` (save path and WASM folder as arguments; a rerun gave 132 and 1.6 ms).
- The first read after a click (`costs()`, which brings the kept money up to date): **143 ms**.
- The same read after a price factor moved on one line (a line named, no edge or node): **1.6 ms**. Nothing named: 0 ms.
- `line_upkeep_periods` after the click: 0.1 ms. `take_changed_lines` after the click: 1 ms. `take_flag_changes`: 0 ms.

So at least 141 of the 143 ms is the step only an edge or node starts: `Kept::refresh` adds **every faced station in the save** to the nodes it
works out again (kept.rs, "a spread station ... any edit may move it"). Each one then gets `beside_node` (a track search near it and its loops),
`node_now` (its price, whose spread part looks up its spread group), its flags, its lines' platform spans (`platforms_noted`), its junction pairs
and the building test in `extras`. The line passes (every line's money, the fleets, ten running-cost passes, the track limits) are the 1.6 ms.

## Model and invariant
**A refresh works out again only the records whose inputs an edit named, and after it every kept part equals what working it out from nothing
gives (`kept_check`). A faced station's price is named by the pieces its spread price reads, not by every edit.**
- What a faced station's spread price (`Network::spread_split`) reads: its station's faces, the stored pushes of its spread group's owner and the
  pieces under them, and the lanes beside its platforms (`lanes_around_in`, for which group it is in). R8: pushes change only with the player's
  platform edits or an old save, so they change inside edits.
- One new function owns that rule, beside `spread_split` in net/spread.rs: `Network::spread_readers`, the faced stations whose spread price can
  read a given set of pieces. Kept asks it with the pieces the edit named; it replaces the "every faced station" line.
- The fleets and running costs (`lines_moved`'s second half) are worked out only when a line was noted or its money moved. Today they run after any
  named edge or node, though nothing they read is on a record no line note follows (the service notes every line it rebuilds, reschedules,
  re-times or sets a weekend for; a blueprint changes no capacity).

**Why nothing simpler works.** Re-pricing only the stations at the named nodes misses the group members an owner's push reaches and a station whose
neighbour lane came or went (unconnected track drawn beside its platform). Keeping a list of pieces each station read, per station, is more kept
state for the same answer. Making the faced pass cheaper still costs the save: 2,810 stations a click. The trial pricing (`trial_light`) has its
own copy of the same rule ("whole price when a spread piece is touched"); folding it onto `spread_readers` is landing 7's (`partial_cost`).

## Changes
1. **net/spread.rs, new `spread_readers`.** Given the named pieces (each with its box now, and for a piece gone or moved its box before) and the
   spread index Kept last read:
   - the owners of pushes on those pieces, in today's index and the kept one; each owner's push pieces join the set (both indexes), once;
   - every faced station cut on, or standing at an end of, a piece in a box around each piece in the set (`grid.in_box`), padded by the lane
     reach `lanes_around_in` uses (`MAX_TRACKS * LANE_GAP_M`, scaled by `k_at`) and half of `PLATFORM_MAX`: those constants, no new number;
   - each found station's group (`stored_spread_group`) and the group of the owner the caller says it had (finding 3);
   - each answer as its `spread_node`, plus the owners. A cfg(test) switch makes it give nothing, for the self-test below.
2. **wasm/kept.rs#EdgeK, #edge_now**: an edge keeps its box while alive (the union of `geom::Piece::bbox` over its arcs), so a piece deleted or
   moved still names what lay beside it.
3. **wasm/kept.rs#NodeK, #node_now**: `faced` goes; `owner` (the station's spread group owner when last priced, none for an unfaced one) comes.
   Kept keeps the held stations (`station_built` and `station_planned`) as a small sorted set, moved as `node_now` results are stored.
4. **wasm/kept.rs#Kept, #whole, #everything**: Kept keeps the spread index (`Arc<Spreads>`) it last read; a whole build takes today's.
5. **wasm/kept.rs#refresh**: the "every faced station" line goes. In its place: the pieces are the named edges, the pieces at named nodes, each
   named station's anchor piece (now and kept) and `platform_cover` pieces, and, when today's spread index is not the kept one (`Arc::ptr_eq`),
   the pieces of every push that differs between the two, compared owner by owner. `spread_readers` of those pieces (with each found station's
   kept `owner`) joins the nodes, and so do the held stations and their `held_members`, before the `beside_node` loop, as the line did. Then Kept
   keeps today's index.
6. **wasm/kept.rs#lines_moved** splits: the money compare (every line's `LineMoney`, the net for a change nothing named, about 30 numbers a line)
   stays where it is; the fleets, the running costs and the limits they take go in a new `fleets_and_running`, which `refresh` runs only when
   `noted` is not empty after the compare, and `whole` always.
7. **wasm/kept.rs** module doc, **docs/architecture.md** (the kept money paragraph) and **notes/T-4299.md** "What names a change": the faced rule,
   the held stations and the fleet rule, one sentence each.

## Traps
- **A push changed outside the index's view.** The index is dropped when a station, a spread piece or a removed node is touched
  (net/derive.rs, the "drop_spread" test); `set_station_spread` and `leave_station` drop it too. A pointer compare is enough; don't add a namer.
- **Tests write pushes directly** (`a.w.net.set_station_spread` in spread_tests.rs, outside any edit). That names nothing today either: no change.
- **A refresh that names nothing returns early** and must not call `spread_all` (it would rebuild the index on reads that follow no edit).
- **`stamped_kept` and the limits.** Limits stay keyed by `gen`. With the fleets skipped, they are worked out only when a stamped line asks.
- **The design said landings 1 and 2 share snapshot.rs (`stamped_kept`).** This plan leaves `stamped_kept` as it is (the limits are inside the
  1.6 ms), so the two landings share no file. Landing 1's `across.rs#spreads_of` reads the same index and is untouched here.

## Readers, from a search
```
NodeK::faced          kept.rs:79 (owner) 264 607
Kept::lines_gen       kept.rs:146 (owner) 206 918            no reader: deleted
Kept::lines_moved     kept.rs:894 (owner) 633 676
Kept::fleet/running   kept.rs:1339 1343 (owner)   money.rs:131 (fleet_needed) 208 (running_cost_period) 241 242 (kept_check)
take_limits/put_limits kept.rs:923 929 (owner) 909 911   snapshot.rs:62 64 (stamped_kept)   schedule.rs:484 492
Kept::refresh         kept.rs:542 (owner)   touched.rs:206 (kept_with, the only caller)
spread_all / Spreads  net/spread.rs:1551 199 (owner)   compile.rs:346 359  drawn.rs:230  ends.rs:394  net/spread/parting.rs:177
                      net/spread/way.rs:143 284  net/spread.rs:482 654 1023 1461 1602  wasm/across.rs:520  wasm/beside.rs:229
                      wasm/draw.rs:663  wasm/move_plan.rs:605  world/history.rs:295  world/load.rs:264 290
Grid::in_box          cross.rs:280 (owner)   net/edit.rs:643  net/spread.rs:291 1326  wasm/wedge.rs:167 475 577
kept_check            wasm/money.rs:229 (owner)   clockMain.ts:692 (?patch=check)  checks/incremental-state-rows.mjs:366
                      kept_tests.rs  spread_tests.rs:592  lanes_tests.rs  station_join_tests.rs  diamond_tests.rs
```

## Deletes
- The "every faced station" line in `refresh`, and `NodeK::faced` with it (`NodeK::owner` takes its place).
- `Kept::lines_gen`, written and never read.
- Nothing else: the whole build (`whole`, `from_whole`) stays as the check's twin and for loads.

## What the player will see
Nothing different in any figure, list or flag. On a big save each edit's money and lists come sooner: about 140 ms on her North America save,
the 143 ms measured, about a fifth of the simulation's part of a blueprint click there today (with the click and landing 1's two table reads).
Changelog: none for this landing alone; one item when landing 4 is in (as landing 1).

## Not asked for
Nothing.

## Edit time
Takes out the per-edit pass over every faced station (each with a track search and a spread group lookup) and, on edits that move no line, the
fleets, running costs and limits. Adds: one `in_box` per named piece and per owner's push piece, local; a group lookup per faced station found;
the held stations' fresh spread on every edge or node edit (none in a save at rest, one or two while she edits a held station); a compare of the
stored pushes (about 290 on her North America save) only after an edit that rebuilt the spread index. No scan in a loop over stops, pairs or
lines; no cache skipped.
Still whole, small, for landing 3's guard to list: the line money compare (221 lines), the passages and buildings in `extras`, `brt_upkeep_m`
in `shares_named` (0.1 ms), `profile_meta`'s copy, the limits when a stamped weekend line asks (within the 1.6 ms).

## Derived state
Four kept things, all refreshed in `refresh` and built in `whole`: each edge's box, the spread index last read, each station's group owner
(`NodeK::owner`, replacing `faced`) and the held stations. Why storing beats working out again: "Plan check findings, folded" above.
Proof that they stay in step: `kept_check` against a whole build, in the tests and on real saves below.

## Tests and done
- **Rust, in wasm/spread_tests.rs** beside `kept_same` (fixtures there: `api`, `route`, `place` with `TEMPLATE_ISLAND`, `station`):
  - after each of these, `kept_same` holds: blueprint track in open ground; unconnected blueprint track laid beside a faced station's platform, then
    deleted; a push piece constructed and given a speed limit; a station placed so it spreads another's tracks, then removed; a non-owner
    member of a group switched off and constructed (finding 2); a lane drawn beside a group member far from its owner (finding 3); a built
    station given held sides, then track drawn near its S (finding 1); undo of each.
  - with the cfg(test) switch giving no readers, the "track beside a platform" case must fail `kept_same` (the test can tell).
  - the open-ground click works out the same number of nodes (a `scans::count("kept.nodes", ...)` in `refresh`) on the scene with one faced
    station as on the same scene with eight more placed 5 km away: the count does not grow with faced stations.
- **kept_tests.rs** `kept_money_is_what_a_whole_rebuild_gives_after_each_edit` must still pass: it covers the fleets and running costs.
- **Real saves:** `node trainworld/checks/incremental-state-rows.mjs` (nyc), then `... 4 10 asia`: it runs `kept_check` after every random edit.
- **Stop rule:** a `kept_check` difference in a node's parts with the whole build right: name the station, the edit and what its price read that
  `spread_readers` did not give, and stop. Don't widen the box or add a case before saying why. A fleet or running-cost difference after an edit
  that noted no line: name the input that moved without a service note, and stop (the gate stays; the note is what's missing).
- **Commands:** `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`; `agent_cargo.py wasm`; `npm run check --prefix trainworld/app`;
  the two checks above; one game run with `?patch=check` (blueprint in open ground, track beside a station, a station on built track, construct,
  undo; no "T-4299 check" console error); `node trainworld/checks/gates.mjs --change refactor`.
- **Bench builder (the orchestrator's, allowed 12-15):** the budget's one `edit_bench` run on NYC, tree and master back to back (NYC's refresh is
  11 ms, so expect a small gain there); then `node artifacts/trainworld/scratch/t6557/split.mjs C:/Users/anita/Downloads/trainsworld-north-america-day-640.save
  <tree>/trainworld/app/src/wasm/track` and the same with master's build, about a minute each. Good when "costs after click" drops from about
  135 ms to a few, and "costs, one line named" stays near 1.6 ms.

## Production files
```
trainworld/sim/src/track/wasm/kept.rs#EdgeK#NodeK#Kept#default#edge_now#node_now#refresh#whole#everything#lines_moved#fleets_and_running
trainworld/sim/src/track/net/spread.rs#spread_readers
trainworld/sim/src/track/wasm/spread_tests.rs#t6557_faced_prices_follow_their_reach#t6557_open_ground_click_names_the_same_nodes
trainworld/docs/architecture.md
trainworld/notes/T-4299.md
```
Overlap: none with landing 1 (T-6556), whose files are snapshot.rs, crossings.rs, across.rs, touched.rs, net.rs, net/store.rs, net/derive.rs and
the app, so the two can run side by side; whichever lands second rebases. The orchestrator checks open trees for kept.rs and net/spread.rs.

## Builder
Astra: every file is under sim/src/track (wasm/kept.rs, net/spread.rs), no app code. Opus review, as the task says. Track rules: none changed;
R8 (a station spreads again only for the player's platform edits) is what makes the index compare enough.

## Goal
goal P1 still untrue: a blueprint click still does train work (the 350 ms click itself), and undo, panels' rows, hover and apply, the map's
redraw, branches, crossovers, stations on built track and Construct still scale with the save; held by T-6556, T-6558 to T-6567.

## Estimate
90 minutes, about 250 lines with tests (the check's fixes add the held set, the owner and three test cases). Closest: T-5771 (kept.rs loop pricing, +101/-34) 47 minutes launch to landing; T-5801 (kept.rs platform
spans, +240/-21) 90 minutes.

VERDICT: simplest
