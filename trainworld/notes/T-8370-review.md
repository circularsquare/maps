**T-8370 at f1114a917: two faults. The routing rule itself holds.**

I read `t8370.diff` and the checkout in `.tw-trees/t8370c`, which is a few commits behind the tip. I applied the later diffs by eye and used no `git show`. Line numbers are for the tip, worked out from the diff's hunk headers. Nothing was run.

**Fault 1. Drawing a station, before Construct, can take a running line's turn away.**
- **Where:** `sim/src/track/stubturn.rs:547-549` (`meets`), `:594` (`if blocks && !built.is_empty() { continue }`), `:574` (`turned = Some(m)`), and `turn_behind` (about `:512-536`).
- **Cause:** `stub_end` says yes to a turn at an unbuilt station on built track. The guard treats that like a built one and drops the walk past a built crossover, where other unbuilt things only get marked in `Passed`.
- **Case A, station behind the crossover:** a line turns at R over built X, passing built Y.
  - The player draws a station behind X, within 450 m of Y. `turn_behind` becomes finite, the X to R walk is dropped and its stored steps leave the table.
  - In Anita's throat, X ends at -5 and one Y is at 224. A station drawn at about -200 gives roughly 229 + 195 = 424 m, so it blocks.
- **Case B, station between X and Y:** `turned` is set there, and Y is refused if it is within 450 m of the drawn station.
- **Effect:** the line reroutes, breaks, or loses a platform's way before anything is built. That goes against R33 (a built line keeps its route until Construct), and against `stub_end`'s own comment that running lines keep their turn until Construct.
- The plan does say "built or planned", so the plan needs correcting too.
- **Fix:** where only an unbuilt station makes the guard bite, let this walk go on and mark it `Passed::Station(n)`. Work out the distance to built turning places separately. The opposite walk (Y to the drawn station) is still stopped at X by built R, so no run between the two crossovers opens up.
- **Test to add:** the seven-track scene with its ladder built and the line running, then a station drawn at -200. The ways must stay the same until Construct.

**Fault 2. The clean-up in `relay_broken` can't work when the crossovers are laid built.**
- **Where:** `sim/src/track/wasm/turns.rs:1257-1266` (1253-1262 in the tree as it stands now), through `lay_used` to `lay_specs` (`wasm/crossovers.rs:988-1004`).
- **Cause:** `lay_specs` always lays blueprint (`false` is hard-coded). The other non-test callers of `lay_used` lay blueprint too, but `relay_broken` also runs with `relay.built = true`, from `construct_batch` (`links.rs:339`) and from lengthening a platform (`stations.rs:1494`).
- **Effect:** the second try puts the kept crossovers down unbuilt. `lit_turns` and `lay_input` then look with `View::AsBuilt`, don't see them, and lay built ones again.
  - Usually the count is no lower, so the first laying goes back and the player still gets, and pays for, the crossover the line doesn't need.
  - If the built one no longer fits beside the blueprint copy, the try can be accepted, leaving a blueprint where a built one was due. I see nothing that rules this out, but I have no scene for it.
- **Fix:** pass `built` through `lay_used` and `lay_specs`.

**What you asked me to check**
- **Wrong way or reversing on a main line: PASS.** A run from one crossover to the other needs each walk to pass the other's crossover.
  - The two guard sums can differ, but when one walk is let past, the other is over 450 m and is cut because it passed a built single. That holds with forks and with a third crossover.
  - It is blocked in the table itself, so every reader is covered.
- **Passing a platform it should stop at: PASS.** Every walk still ends at the first built station, whether or not that track has a platform.
- **`net/steps.rs`: PASS.** After a shunt, only non-reversing steps onto track against its way are dropped. The proper way out still comes from `shunt_out`.
- **`relay_broken` taking off something needed: PASS.**
  - It only considers singles laid after this line's own mark, so the player's drawing and other lines' crossovers are never candidates.
  - A try must keep the planned round trip, stay within 20 s and lose no platform. Waypoints are in that route.
- **Undo: PASS.** Removed layings are unsketched before the edit is committed, so undo sees one batch. `lay_back` restores the first laying with the same ids.
- **Table growth on long quads: PASS on bounds.** Once a walk passes a built crossover it ends at 450 m, so growth depends on the crossovers in one throat, not the quad's length. I have not seen the 10% count on the big save, so please confirm it was run.
- **Old saves on opening: PASS by reading.** Walks are only added and marks only removed, so stored steps stay valid, and the added walks cost no slow seconds. The "0 lines changed" count is also for you to confirm.
- **`straight_start` and the last try in `turn_tries`: PASS.** The last try comes after all the others, so it can't displace a better place.
- **`own_turn_end`: not dead code.** `turn_reach_m` calls it, and it matters when a line turns over a crossover more than 450 m out: without it the other platforms there lose their ways. It has no test of its own, so its report line should say why it stays.

**The three tests whose setup moved**
- **`sikora_branch...`: PASS.** The turn is now about 480 m, past the 450 m limit, so the branch still breaks the line and the ring's place is still checked.
- **`a_crossover_bought_at_the_other_end_stays`: PASS.** Only the drawn crossover moved. Every assertion is the same.
- **`a_platform_with_no_room_alone_says_so`: PASS, but narrower.** The message, hover and click agreeing, and the line staying put are still tested. It now starts from a state set by hand, and "no room because drawn crossovers are in the way" is no longer covered.

**Simplicity: on the edge.** The guard exists only because the table stores pairs of steps, not whole turns. Storing whole turns would remove it but would touch every reader, so I would keep the guard and fix fault 1.

VERDICT: FIX 2
