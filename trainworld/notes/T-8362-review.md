**T-8362 review.** I read the code and ran no tests or builds. I did break "run nothing" twice in PowerShell: one `Get-Content` of two source files and one `Get-Date`. Neither changed anything.

For ordinary edits I found no input of a station's price that goes stale. The faults are in the new count of standing sketches (`TrackWorld.sketches`), which decides whether kept prices may be used. It gets out of step in three places.

**Faults**
1. **A hover that takes back its own trial lowers the count without ever raising it: `wasm/edits.rs:1473`.**
   - In a dry run the inverse comes from `dry_apply` (`edits.rs:1698`), which never raises the count. `step` hands it to `unsketch`, which subtracts 1 (`world/history.rs:710`).
   - Reached from `crossovers.rs:287`, when a hovered line click leaves the line broken (dry run at `click_path.rs:66`).
   - 0 minus 1 panics where overflow is checked. Release WASM wraps to the maximum, and the count stays one too low until the next load.
   - **What the player sees:** with a planned move on the map, drawing track is priced under exactly one standing sketch (`draw.rs:298` to `:362`, sketch at `move_plan.rs:35`). The count then reads 0, so kept prices from before the move are used on the moved track. The quote mixes in part of the move's cost for stations near the drawn track.
   - A price first worked out during that quote can stay kept after the sketch is gone, so a later quote or charge can be wrong too.
   - **Fix:** use the raw rollback here, as `dry` does at `edits.rs:1608`.
2. **A failed mend on load does the same: `wasm/mend.rs:316`.** The inverse comes from `lay_joins` (`mend.rs:312`), which never raises the count. The load ends one too low, with the same wrong quotes as fault 1. It needs an old save where a mend fails after its joins are stored. **Fix:** raw rollback.
3. **A mend that is kept never lowers the count.**
   - `mend.rs:321` clears the inverses. `mend_on_track` (`mend.rs:268`) and `saves.rs:359-363` drop theirs. This is the live world, and nothing after `saves.rs:311` resets the count.
   - **What the player sees:** right prices, but every price question is worked out whole for that session, so the speedup is lost on repaired saves. In a test build, the first charged edit after such a load hits the assert at `history.rs:163`.
   - **Fix:** lower the count when a sketch is kept for good.

**One fix for all three:** have `sketch` return its own type that only `unsketch` or a new `keep` accepts. Raw inverses then won't compile there. The design is on the edge: this count is a second thing kept in step by hand. The rest reuses the existing kept money and is simple enough.

**Not counted:** `move_draw.rs:426` returns early on a refusal and leaves the first sketch standing. The track leak is older than this change, but now the count leaks too.

**Inputs of a station's price, and where the kept price is dropped**

| Input | Dropped by |
|---|---|
| Depth, position, elevated or underground | the edit's changed nodes |
| Platforms, lengths, sides, upgrades, terminal, off, built or planned | changed nodes, plus the other nodes of that station (`kept.rs:703`) |
| Track below or beside, track count, planned neighbours, passing loops | changed pieces: their stations, ends and neighbours, before and after |
| Track spread around platforms | spread readers, over old and new pushes |
| Hills, roads, water tiles arriving | `net.priced`, drained at every sync; a new water mask rebuilds everything |
| Crossovers and junctions at the station | ends of changed pieces |
| Crossings, passages, buses, buildings | not kept, summed each time |
| Tunnels | piece prices, summed each time |
| Complexes, country prices, inflation, real-world discount, park and ride, opening date | not in this price |
| Refunds | worked out fresh |

One gap I could not turn into a failing case: `node_now` (`kept.rs:250`) treats only stations both built and planned as held. A blueprint station with held sides could depend on track further away than is noted. Master has this too, but previews now rely on it.

**Other states**
- **Refused edit:** taken back before the kept prices see it.
- **Trial rollback:** its records are noted again, so they are priced again.
- **Undo, redo, construct, cancelled blueprint:** noted like any edit.
- **Load:** rebuilds everything.
- **Reused station ids:** the new station is in the changed nodes, so it is priced again.
- **Plans (`plans_on`) and kept trials:** balanced in the paths I read. Not all sketch callers were opened: `bridges.rs`, `flyover.rs`, `onetrack.rs`, `route.rs`, `upgrades.rs` and `manual_crossover.rs` were only searched.

**Floating point:** the order is the same. Pieces come first, then station, upgrades and junction per node, then crossings, passages and buses. Absent parts add 0.0, which changes no bit.

**Fixtures:** they still test what they did. `sketch(op, false)` was the same raw application, and the assertions are unchanged.

**Tests**
- **Good:** in test builds every trial that uses kept prices is also summed whole and compared bit for bit (`net/costs.rs:358-378`), so any stale price a test reaches fails.
- **Too narrow:** the edits are fixed lists. I found no random run of station edits compared with a whole rebuild. `edit_fuzz` makes random edits, but the comparison is test-only and is not in that program.
- **Missing:** a hover that takes back its trial, then a drawing quote over a planned move (fault 1); a load with a kept mend, then an edit (fault 3); a random mix of edits, undos and quotes.

VERDICT: FIX 3
