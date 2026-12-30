The mends do what the plan asks, except at a stop with a list of platforms (a Terminal end). I read the code only; nothing was run.

**1. FIX: a stop with a platform list isn't held where it stands** (`passing.rs:321`, `runs.rs:271`)
- `hold()` sets the pin but keeps a list of two or more. `RunStop::stand` (`runs.rs:325`) then passes the whole list, and `Stand::fixed()` (`runs.rs:105`) is false for it.
- So that end can still go to either platform, and the 1.5 s against 0.05 s pull applies there (`cycle.rs:1015-1026`). That is the HSR5 fault again.
- If the end switches platform, `matches` fails at `:330`. The retry holds it even less, and any switch is refused there too, so the whole line's move is dropped.
- **Player sees:** a local ending at a Terminal can stay on the express's platform at every passing station on its way, on opening the save and after each edit.
- **Mend:** in the hold pass set `s.lit = 0` before `s.hold()`. Line 329 already gives the list back, and a kept stop stands on its old `place`, so the list still fits. `track-and-service.md` "The first search holds every platform" is then true.

**2. FIX: two parts of the mend have no test**
- The plan asks for "every stop is Auto again, with its list as before". `passloop_tests.rs:143` only checks `lit == 0` on a line that never had a list. Add a moving line that ends at a Terminal with two platforms, where the other one is quicker or less run through. It fails today and covers fault 1.
- Nothing reaches a retry that is kept. In the 500 m case `same_way` refuses both searches. Deleting the retry, or its "no unaimed stop moved" check, would pass every test. Add one line with two aims, one of them impossible.

**What I checked**
- **(1) Restore:** PASS apart from fault 1. A failed search drops its own copy `d`. Pin and list go back before `moved.insert`, so nothing held reaches the stored line, the undo, `edit_impact` or round 2. Ends shared by both runs, and loops, are visited once in the same order. A loop whose stops get rotated, or a platform that is gone, ends in no move.
- **(2) Retry:** PASS. It needs one landed aim and every unaimed stop in place. An aimed stop may land on a third platform, which the plan's words allow.
- **(3) `same_way`:** PASS against the plan's rule.
  - Stations passed without stopping count, since paths are cut at every station on the piece. Joined stop nodes count as one station.
  - Waypoints can't be skipped, because the search itself holds them. A loop round past another station, or over 100 m longer, is refused.
  - It accepts a parallel branch past the same stations, or a turnback moved, within 100 m. The plan chose that.
  - It refuses a passing track laid as its own piece that skips the node of a station the line runs through. The line just stays.
  - Not blocking: round 2 compares with round 1's result (`:295`, `:324`), so the two rounds together can reach 200 m. Comparing with `net.line_data(l)` would keep the plan's limit.
- **(4) Old saves:** PASS; the plan names both steps.
  - Landing should watch `reroute_off_passing_sides` (`saves.rs:166-169`). It searches with nothing held, so an Auto stop far from the passing stretch can now change platform over a crossover. `undo_worse` only puts back broken lines and moved pins.
  - A line with no stored way back is still refused there, as before.
- **(5) Work:** PASS by reading, not counted. At most two searches per line and round, so four per edit. A line that can't move repeats them on every edit and preview touching its stations, and a failed held search may look further than one that succeeds. Fault 1 adds such lines. `edit-work --saves big` at landing has to settle it.
- **(6) Tests:** PASS for what they cover. By reading, the 160 m approach fails without the hold or without `same_way`, the 500 m one without the limit, and the turnback case without holding the unaimed stop. `t4796` is not in the diff. R117 and R32 are not in it either.

The model is the simplest that works: the hold is temporary and nothing new is stored.

VERDICT: FIX 2
