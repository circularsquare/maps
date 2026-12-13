Size: about 30 min, one landing (just over the 20 min trivial bar: the core is a one-word change, but its cousin and a check on master add about 10 min)

**Call (orchestrator 15, 12-13 16:55):** the plan check's fixes (notes/T-6423-check.md section 5) are part of the plan.

# T-6423 plan: a 0.4 ring with no return keeps its one-way mark

Written against master dbc328a73, read only. Source: artifacts/trainworld/claude-reviews/t6419-review.md (landing 0d68975fc). Paths under `trainworld/sim/src/track/`. Row enforced: R49 ("A stop the player sets to one way stays in its run until the player sets it both ways or it becomes an end").

## What happens today
On a 0.4 ring set both ways whose return lap is refused at migration (`partner_offer` None, or the route check in `save/migrate_runs.rs` `derive_legacy_runs` clears lap 1), stop B keeps `one` in lap 0 while lap 1 is empty. When lap 1 is next made (the load fill in `world/load.rs`, which calls `autofill_in` with lap 1 empty, or the line's next edit), `autofill_in`'s `player_one` closure honours a `one` mark only when `had_r1` (lap 1 was non-empty), so B goes into both laps and still carries `one` in lap 0: trains stop both ways and the order table (`wasm/order_table.rs`, `Station::only`) treats B as lap 0 only.

## Simplest model and invariant
- **Invariant: a stop marked `one` in a lap is never put into the other lap when that lap is made from nothing.** `RunStop::one` stays the only place the mark lives; nothing is derived or repaired later.
- The `had_r1` condition in `player_one` is what breaks it. With lap 1 empty, "not in the other lap" is already true and the mark is the player's, so it should hold.
- **Same fault, two more places:** lap 1 is also made from nothing by reversing lap 0 in `runs.rs` `seed_empty_lap1` (exact lines) and in `wasm/lines.rs` `set_line_one_way` (a ring set back to both ways). Both copy every lap 0 stop, `one` ones included. By reading: a ring with a one-way stop, set one way and back to both ways, serves that stop both ways with a stale `one` mark (the check on master below confirms or drops this part).
- **What this deliberately keeps:** a ring set one way and back keeps its one-way stops, and a one-way 0.4 ring whose migration marked a stop `one` serves it one way once set both ways. Both are the player's own marks coming back (player act first). A player cannot set a mark on a one-way ring (`one_way_stop` returns early there), so no new mark appears from nowhere.
- **Not in scope:** the lap 1 mark (C in the review) is lost at migration because no lap holds it once lap 1 is cleared. Keeping it would mean migration builds lap 1 itself before placing marks, a larger change to every refused-return 0.4 line. None of our saves has such a mark; I would not file it.

## Changes
- **runs.rs `autofill_in`:** `player_one` drops the `had_r1 &&` term. `had_r1` stays for `flipped` and `keep_split`, whose meaning is about an existing lap 1.
- **runs.rs:** one small helper owns "the stops a lap made from nothing reverses from lap 0": lap 0 in reverse with `one` stops left out. `seed_empty_lap1`'s exact branch and `set_line_one_way` both use it, each keeping its own mapping (the exact branch keeps each stop's node as Auto, `set_line_one_way` keeps `RunStop::auto(serves)`), so nothing else they do changes.
- **docs/track-rules.md R49:** tests column adds the new test; code column adds `runs.rs` helper name and `wasm/lines.rs` `set_line_one_way`.

## Readers, from a search
- `player_one` (owner runs.rs:569-571): runs.rs:583 (`old_ones` for the split rules), :595-596 (`keep` lists for routing), :679, :681 (which lap a stop goes in).
- `had_r1` (runs.rs:518): :519 `flipped`, :570 `player_one`, :720 `keep_split`.
- `autofill_in` with lap 1 possibly empty: world/load.rs:82 (load fill), runs.rs:492 `seed_empty_lap1`, world/impact.rs:291, :330, :337; edit paths wasm/lines.rs:1354, :1388, :1497, onetrack.rs:222, order_table.rs:525, platforms.rs:1081, :1106 (their lap 1 is normally non-empty). lines.rs:1070 passes one stop (the early return, unaffected).
- Lap 1 made by reversing lap 0: runs.rs:493 (`seed_empty_lap1`, exact), wasm/lines.rs:938 (`set_line_one_way`). No others (search for `.rev().map(|s| RunStop`).
- `one` read for display and search: wasm/order_table.rs:472.

## Deletes
- The `had_r1 &&` term in `player_one`.
- The two inline reversals at runs.rs:493 and wasm/lines.rs:938 become calls to the helper.

## What the player will see
On an old ring line set both ways whose return lap had to be made again after the save opened, a stop the player marked one way stays one way, instead of quietly being served both ways while the line's stop table still says one way. A ring with a one-way stop that is set one way and then back to both ways keeps that stop one way. Nothing else changes; no new strings. Changelog: none (no save we hold has such a mark; too fiddly to describe).

## Edit time and derived state
No new work per edit: one boolean term removed and a filter on a list the code already walks. Derived state: none.

## Production files
- trainworld/sim/src/track/runs.rs#autofill_in#seed_empty_lap1 (plus the new helper)
- trainworld/sim/src/track/wasm/lines.rs#set_line_one_way
- trainworld/sim/src/track/runs_tests.rs#t6423_a_ring_lap_made_again_keeps_its_one_way_stop
- trainworld/docs/track-rules.md (R49)

## Test and done command
- **Fixture:** copy `t6419_old_one_way_mark_on_a_ring_keeps_it_in_one_lap` (runs_tests.rs), `scenes::double_ring()`. After its reload the laps are B one way in lap 0 and C one way in lap 1.
- **Part 1 (the task):** then clear lap 1 and `line_back` as a refused return leaves them, and reload. Lap 1 is made again (non-empty), lap 0 still holds B with `one`, lap 1 holds no B, the line is not broken and `runs_off_path` is false. Run it on master first: it must fail there with B in lap 1. If it passes on master (for example the load fill leaves lap 1 empty because the ring's routing fails), stop and report the laps.
- **Part 2 (the cousin):** from the part 1 start, `set_line_one_way(l, true)` then `(l, false)`; B is in lap 0 only, with `one`. Run part 2 on master first: if it already passes there, drop the `set_line_one_way` and `seed_empty_lap1` change and part 2, and say so in the report.
- Done: `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`, `node trainworld/checks/gates.mjs --change fix`. Budget: "Trip figures, sim", no `--full`, no figure diff (only lines with such a mark move; none in our saves). If any other runs test fails, stop and report it with what it expected.

## Estimate
T-6419 (same file pair, +48/-4 with its test) took 61 min launch to landing. This is the same size plus the cousin: **about 30 min of worker time, Sonnet** (every call is settled here; no track geometry). Fits 20 min only if part 2 is dropped.

VERDICT: simplest
