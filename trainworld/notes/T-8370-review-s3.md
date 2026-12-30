Read from code only, nothing run. The rule itself is sound. Where a trip closes on its own start, the router and the line check handle the join differently, and each refuses a trip the other takes.

**Faults**
1. **The line check refuses a loop the router finds (new).** `net/validate.rs:709-711`.
   - The second look at a closed line starts at the first entry that runs its track's way and ends on that same entry.
   - Take a first stop where trains turn, leave against the way (W0), run over both-ways track (B1), then over a crossover. The look runs B1 … turn, W0, B1 and ends as `Owes`, so `ways_hold` says no. The crossover is the very next piece.
   - The router closes on W0 and accepts (`cycle.rs:1276`). The old check accepted too: `stub_w(W0, B1)` counted as the crossover. The test assertion at `cycle.rs:1290` misses it, because it never looks at the join.
   - **Player:** a loop line with that throat stops with the "no route" issue. Rerouting gives the same way again.
   - **Fix:** step once from the start entry round to itself, and require the way it started with.
2. **The router says "no way" where one exists (new).** `cycle.rs:1127` and `1276`.
   - A start on both-ways track is always `Own`, and the close must come out `Own`. A station only drawn on built track resets nothing (`at_station`), so a circle that crossed a single comes back as `Over` and is dropped.
   - It needs a circle whose first stop is drawn on built both-ways double track, a single somewhere on the lap, and no built station or one-way track after that single. It also needs a turn against the way anywhere on the map, since `way_onto` answers `Own` while `legs` is empty.
   - The line check accepts that lap, as nothing in it runs against a way.
   - **Player:** a new circle over existing track gets no route until its station is built.
   - **Fix:** at such a stop, start as `Own` and as `Over`, each closing as itself. `way_at_stop` (`stubturn.rs:626`) makes the same guess for the no-way proofs. Plan change 6 ("both make it `Own`") is wrong for drawn stations.
3. **The reach tool is looser than the router.** `wasm/reach.rs:26` and `47-49`.
   - It starts as `Over` even on one-way track, where the train can only be `Own`. It also writes a distance for track reached as `Owes`, with no look at whether a crossover follows.
   - **Player:** on one-way, then both-ways, then against-the-way track (case F), a platform shows as reachable and the line then gets no route. It did this before too, but the docs now say the tool follows the rule.
   - **Fix:** `Over` only from both-ways track, and no distance into a station as `Owes`. `hop_way.rs:75` has the same wrong start, which there only affects a message.

**1. One rule?** Nearly. `stubs_use_single`, `TurnPlace` and the walk's guards are gone. These still decide something themselves:
- `steps.rs:90`: after a shunt, no step on against the way. This is a rule of its own, with its reason in a comment.
- `cycle.rs:116` of the search's candidate block and `cut_off.rs:190`: no new crossover off track run against its way. This limits laying only.
- `order_table.rs:95, 206, 727` and `detour.rs:50`: no rule asked, as the plan accepts. `turn_ways` and `aims.rs` likewise.
- `opposed.rs:91-95, 165`: walks against the way on purpose, to name the joint.

**2. The shapes**
- **Right:** far platform over a crossover, single between doubles, one-way double, an edge crossed twice (the state is per entry), a crossover beside a platform.
- **Loop at a line's end:** right, except faults 1 and 2.
- **Cable cars and buses:** buses and ferries never reach the rule. Cable cars pass through it unchanged, as they never run against a way.

**3. Router against check:** faults 1 and 2, one each way. I found no other.

**4. Work**
- One label per entry on singles and on one-way track, two against the way, up to four on both-ways track, doubled again after a shunt.
- The reach tool now runs both starts across all both-ways track, so up to twice the work there.
- Every cached step works out all four ways (`steps.rs:59`), repeating the same track lookups. Look up the piece's kind once and derive the four from it.
- The branch's note has no label count and no `edit-work.mjs` result. Plan step 4 asks for both before landing.

**5. Tests**
- **Missing from the plan's list:** a loop closing on track against its way (it would have caught fault 1), a shunt whose first leg is a single, and a shunt over both-ways track onto track against its way. `runs_as_kinds` tries one-leg shunts only and no named row holds one, so the fold over all legs (`steps.rs:105-109`) has no test of its own.
- **Not needing the change:** `each_crossover_a_line_lays_passes_its_check` probably passes without it. It guards agreement, which is fine.
- **Setup changed:** `gap_tests.rs:389` moves E's crossover from 2800 to 2600, because turns within 450 m now pass a branch. That follows the plan, but the report should list it. I found no loosened expectation in the T-8370 part.

**6. `track-rules.md`:** T-8370 changes no row. The diff does carry landing 6's changes: D1 reworded, D2 dropped and folded into D1. Both need Anita's yes (`--rules-ok`). The new rule has no row, though it can stop a player's line. I'd ask her for one, for example: "A train runs against its track's way only between a crossover and the place where it turns."

**7. What could still go:** `check_run`'s second look, replaced by the one closing step in fault 1. Also the `legs.is_empty()` case in `way_onto`, which makes the answer depend on track elsewhere; `ways_hold` has its own early exit.

**Save step:** fault 1 makes it harder, since `route_broken_lines` would find the same refused way again. Fix that first. Otherwise steps 1 to 3 make it easier: one check decides.

VERDICT: FIX 3
