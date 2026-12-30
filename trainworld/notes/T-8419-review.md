I read the diff, plan, notes and surrounding code. I ran nothing. Paths are under `trainworld/sim/src/track/` unless given, with line numbers from the branch.

**Faults**
1. **"No room" becomes "a crossover is missing" where laying one can't help** (`net/turn_end.rs:633`, `:345`).
   - `lacks_room` counts the new place as room for every cut-off platform and never asks if a crossover there would open a way. With automatic crossovers on, the game has already tried that place and taken the pair off, so what remains is mostly the wrong case. The notes' scene 24 is one: platforms 5 and 6 lack both ways.
   - The place can also be out of reach. `past_joints` keeps a start up to 450 m out, but `spot_on_side` counts another 450 m from that start (`net/xo_room.rs:1007`, `shunt.rs:140`). A spot up to about 900 m out counts as room, though `track_ways` takes no crossover starting past 450 m unless the line's own turn is farther (`net/turn_end.rs:452`).
   - **What the player sees:** the Terminal button's hover warns only on "no room" (`app/src/ui/inspector/StationUpgrades.tsx:96`), so its warning disappears. They pay for a Terminal, with no refund on a constructed station, and still get fewer platforms. The map dot and the full-turning alert then tell them to add a crossover that does nothing.
   - **How often:** every end still cut off with a joint in reach and space past it. That is worse than "no room", which at least doesn't send them building.
   - **Fix:** count this try only for a platform lacking exactly one way, and only where the spot starts within 450 m of the platform. Pass the start's distance into the walk, which also makes the "within 450 m" in `docs/track-and-service.md` true.
2. **The pair is kept when one crossover would do, and three callers never drop the spare** (`wasm/turns.rs:1588-1597`). Only `lay_used` drops it. These call `lay_lit_turns` outside it:
   - **Offer with automatic crossovers off** (`wasm/crossovers.rs:402`): by the notes, scene 21 needs only the leaving one. Clicking platform 4 would draw and price three crossovers where two do the job. The spare is laid on accept and removed only when Edit stops closes (`finalize_line_crossovers`).
   - **Terminal turned on** (`wasm/crossovers.rs:612`): on constructed track a spare is built within the quoted price. Cleanup takes only blueprints, so it stays.
   - **Load repair** (`mend_one`, `wasm/mend.rs:333`): the same, a constructed spare left in the save.
   - **Fix, and simpler:** at each joint try the leaving one alone, then the arriving one alone, then both, through the same keep-or-`unlay_to` test. In scenes 21 and 22 the final layout uses only the leaving one, so the first try should settle them.

**Checked, no fault found**
- **Walk:** joints are bounded at 450 m and the walk stops at the next station. Different pieces, opposite order and a joint partway along a piece come out right. Level changes are left to the placer. Circles are skipped, and an end that doesn't reverse never asks.
- **Second lookup by joint number:** the first crossover adds no joint and the order holds, so it finds the same place.
- **Specs and singles:** `lay_plan` pushes both and `unlay_to` cuts both to the mark, so they stay in step. The pair stays only if fewer ways are missing.
- **Crossovers the player took off:** checked for each of the two separately, but only against this line's own list, as before.
- **Planned track, other Terminals, undo:** same placer and obstacle checks as today's tries, and one batch, so one undo.
- **Cost:** only at an end still lacking a way after today's tries. Per joint: two crossovers laid and the ways asked twice. The first ask (`wasm/turns.rs:1592`) needs only the end, so `line_ends` would do. A platform left cut off pays again on each edit that lays its line, hovers included.
- **Old saves:** `relay_old_ends` takes only lines this load already laid again, and `keeps_mend` checks that neighbours on split track still run. I found no way for a line the load leaves alone to be rerouted.

VERDICT: FIX 2
