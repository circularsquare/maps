I'm passing this change. Using one step rule for every track count is the simplest model that works, and it removes the duplicate rule instead of adding a fix-up. I only read the code; I didn't run the tests.

**What changed** (`trainworld/sim/src/track/ways.rs`)
- `track_trace` now uses one step for singles and doubles (ways.rs:288). The `single` flag, the doubles-only step and both `single &&` guards are deleted (ways.rs:277, :290).
- `single_step` was renamed to `way_step` (ways.rs:435), not `track_step` as the plan says. `Network::track_step` already exists in `net/corridor.rs:75`, and the builder noted this in `notes/T-7176.md`. The deviation is fine.

**1. One rule: who calls what**
- `way_step`: `track_trace` (ways.rs:288) and `run_through` (ways.rs:457). Nothing else.
- `crossover_through`: `past_crossover` (ways.rs:423), `flip_reversals` (ways.rs:155), the node check at ways.rs:640.
- `crossover_across`: ways.rs:159, :277, :290, :404, :447, :458; tests at oneway_tests.rs:266, :267, :296.
- `track_trace`: `agreed_way` (ways.rs:312), `trace_track` (oneway.rs:230), `spread_ways` (oneway.rs:441); tests at oneway_tests.rs:190, :239 and tracksel_tests.rs:46.
- `run_through` (ways.rs): ways.rs:628, :646, :659. The `run_through` in wasm/beside.rs:363 is a different function for placing lines beside track, not a way rule.
- No copy of the next-end choice is left inside `track_trace` or `run_through`. One older copy remains in node-pair form, in `flip_reversals` (ways.rs:150-156): "two-end node, else `crossover_through`". It is singles-only and outside this diff, so it is not a finding. It is worth a later fold onto `way_step`.

**2. On a double**
- At a two-end node the step is unchanged.
- At a three-end node it passes only when exactly one end is a crossover single and the other two ends are on opposite sides. A double never counts as a crossover, so a double fork stops the walk.
- A scissors (four ends) stops it, as the plan says.
- A double narrowing to single stops it through the same-track-count check (ways.rs:272).
- It never steps into the crossover: `crossover_through` returns only the two non-crossover ends.
- Loops end through the `seen` set (ways.rs:290).
- Stations: the walk carries through station nodes. That matches her decision 10 and the docs ("stations included"); it is not a gap.
- On the edge, already open with her: a one-piece branch curve joined to another line counts as a crossover, so a double's set way now carries past that junction. This is the T-7117 question extended to doubles, and the plan's "Not asked for" names it. Not a finding.

**3. Other track and crossover.** `joint_slot` pairs only the host piece's slots, and the crossover's join at that node doesn't match. So the other track's slots and the crossover piece are never part of the trace. The test checks both before and after the change of way. It also covers both kinds of crossover node: one where the crossover lands on the track being set, one where it lands on the other track.

**4. Readers and singles**
- `spread_ways`, `oneway_plan` (`set_slot_way`), the double-click pick and `agreed_way` (votes at the two ends) all handle a longer stretch in order with no change.
- Singles behave exactly as after T-7117: for one track the removed guards were always true and the step is the same function.

**Nits** (not blocking)
- The `way_step` doc comment (ways.rs:433-434) still says "past a single crossover". It now serves any track count.
- oneway.rs:423 still says "`track_trace` carries slot i on as slot i". That has been wrong since `joint_slot` (T-6551), and the diff edits the same doc block without fixing it.

**Unverified:** t6069's premise ("main meets a double-track piece at each scissors") depends on the West and East terminals laying scissors (four ends) and not single crossovers. If they lay single crossovers, the trace now runs on to the track's ends and that test panics. The plan's stop rule covers this; the full test run will show it.

VERDICT: PASS
