Checked by reading only: I ran nothing, so the plan's probe counts (nodes pinched, coordinates) are unverified. Paths are under `trainworld/sim/src/track/` unless noted.

**1. Simplest model**

simpler exists: two landings, with stations first in `loops.rs` only, and `convert_network` dropped.
- **`convert_network` does nothing for players.** The app converts non-Mercator saves before `load` (`app/src/workers/clockSaveOpen.ts:338-341`), and `held-saves.mjs:184-186` does the same. `load`'s own conversion branch (`wasm/saves.rs:231-237`) is never reached. The plan itself says no held save has this shape.
- **The batch the plan wants already exists.** `with_loops` (`wasm/stations.rs:973-1005`) splits and widens all parts together, then links them. `lay_old_loops` should share that code, not get a second version.

**2. Edit time**

edit time ok
- The side-join list is empty after load (`wasm/saves.rs:345`).

**3. Derived state**

derived state: `old_side_joins`, keyed by piece and end, goes stale during the load, and this plan makes that matter.
- Nothing remaps the list when `merge_old_stations` joins pieces or `loop_splits` cuts them.
- After a cut, the old id keeps only the a-end part (`loops.rs:487-494`), so a side saved at end b now names the new loop's end.
- Today the `carries_on` condition hides this (`net/conns.rs:349-353`). Without it, that loop end is locked to one track and stored that way, and the real split loses its side.

**4. What the player sees**

visible: stations in current 0.5 saves change too, and switching a station to both platforms can lay and charge for a loop.
- `lay_old_loops` runs on every load with no save-level check (`world/load.rs:20-25, 138-140`).
- `with_loops` is also called by the live platform switch, which charges (`wasm/onetrack.rs:148-156`). The plan says "zero impact on live edits" and doesn't list this caller.

**4b. Limits**

limits: the plan removes the `carries_on` condition without saying what it held up.
- It keeps a two-way single joined to both tracks of a double.
- No rule rows are added, and there are no fixed speed or memory numbers.

**5. Gaps**

gaps:
- **Stopped lines are not covered.** The task's goal is "lines still running". The plan only shows that L87, L102, L169 and L48 touch these nodes. It then says "verify" and "note if" they need `Join::Link`. That is neither a cause nor a done condition.
- **The side-join half resembles a change that already failed.**
  - T-7286 paired side-joined singles one to one and got 13 held-save failures, including New York L0 stopped and rail lost (`notes/T-7286.md:29-49`).
  - Helsinki node 315 there is exactly this shape, one double to two singles (`notes/T-7286-diagnosis.md:6`).
  - That attempt also used `Join::Link`, so this one may behave differently, but the plan never mentions it.
  - In 0.4 a side join never changed which moves trains could make (`notes/T-3974.md:202`).
- **A lone single meeting a double (`1s-1d`) must not be locked.** The double's other track would have no way on, so a two-way line loses a direction. Lock only when two singles cover both tracks.
- **The Middle Village fix won't work as written.** It matches a "plain-joint neighbour", but `plain_joint_other` returns nothing at a node with a platform (`net/conns.rs:1474-1478`), and `n3` is the station itself.
- **Saves already converted stay wonky.** 48th Av's pinch is stored in them, including her converted save. The plan should say whether that is accepted.
- **The done command misses the affected saves.**
  - `--landing` runs 10 saves (`held-saves.mjs:301-312`). Day-324, sandbox day-73, Korea and Polska are not among them, so run the full set.
  - The Singapore save is not in the held folder.
  - There is no stop rule for a changed route.
- **`held-saves.mjs` won't show moved track.** It flags only lost rail and routes more than 8 m off. The proposed `stationPinches` check could fail on pinches already stored in newer saves. Use the Rust test and add her 0.4 save instead.
- **Readers table errors.** `net/conns.rs:893, 921` are in `store_joins`, not `drop_cross_pairs`. The app callers of `convert_save_frame` are missing.
- **Docs and changelog are missing.** `docs/track-and-service.md:851-869` describes when loops are laid and needs rewriting. No changelog item is named.

Claims about today's code that hold:
- `wants_loop` skips Middle Village.
- Loops are widened one piece at a time, which pinches 48th Av.
- Old ramps are 40 m and straight.
- Side joins are ignored at one double to two singles, so both singles fan and the double pinches.

Does it move track in saves that convert well today? Yes:
- Every two-platform station on a double-to-single joint gets new double track, at any save level.
- Every newly laid loop's ramps change shape.
- Side-joined splits change their joins, which can change routes.

**6. Goals**

The task's head has no goal tag.

goal T1 further away: opening a current save would re-lay track at a placed station nobody edited. Mixed track counts at a joint station are allowed in 0.5 (T-5978). Limiting the new case to old saves (`ends_state == None`) and keeping it out of `with_loops` removes this.

No other goal is further away, and L2 improves at Middle Village.

**Estimate**

75-90 minutes is not believable for the whole plan. From launch to landing:

| Task | Time | Lines |
|---|---|---|
| T-6574 | about 70 min | +52/-32 |
| T-7209 | about 2 h 40 | +8/-7 |
| T-7286 | about 11 h, with two diagnoses | +124/-252 |

Split it:
1. **Stations (about 75-90 min):** both shapes in her screenshots, old saves only.
2. **Side-joined splits:** first find why L87, L102, L169 and L48 stop. Then plan the lock, with the side list following merges and cuts, and those lines running as the done condition. T-7350 stays open until this lands.

VERDICT: FAIL - redo simpler: land the station loops alone, for old saves only, through the batch `with_loops` already uses; drop `convert_network`; plan side-joined splits separately once the stopped lines' cause is known.

CHECK: FAIL
