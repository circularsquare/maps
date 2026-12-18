VERDICT: simplest
- The room gate (`tight <= room`) in [propose.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/propose.rs#L140) drops short crossovers silently; running `propose_cycle` once with `any_room` only inside the two refusal paths (`TrackApi::short_room`, reusing T-6933's `crossing_at` and `stops_beside`) avoids polluting normal routing or guessing in `no_route`.

2. edit time ok
- Normal/successful hovers and clicks do zero extra work: `short_room` runs only on refusal paths (`refuse_no_insert` in [lines.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/lines.rs#L1110) and `plan_crossovers_for_edit_inner` in [crossovers.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/crossovers.rs#L1970-L1977)).
- On already-slow refused hovers (T-6934), `refuse_no_insert` adds one `slot_cands` rebuild and one `CYCLE_SETTLE_MAX`-capped `propose_cycle` on top of the N+1 `price_slots` already ran; see gap 1 below for avoiding a second full worker run on click.

3. derived state: none
- `Candidate.short`, `Candidates.any_room`, and `Pass.any_room` live only for a single relaxed `propose_cycle` call; `lineToolAhead.ts`'s third header number sits in the existing transient `read` cache ([lineToolAhead.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/lineToolAhead.ts#L19-L35)).

4. visible: Clicks the placer already refused for room now show that refusal on hover too (R36), and waypoint edits short of crossover room now say so instead of a generic route refusal.
- Existing `issues.noRoomForCrossoversBetween` is reused; no new player text.

4b. limits: ok
- No fixed speed/memory stop rule; no penalty, rule, or test limit removed (`any_room` stays false on every normal search).

5. gaps: four small fixes needed
- **Missing reader / click wait (`stopMarkers.ts:1268`):** [stopMarkers.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/stopMarkers.ts#L1268-L1285) (`activate`) reads `hoverTier(...)?.[0]` and short-circuits tiers 9 and 11, but is absent from the plan's readers table ([T-6932-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6932-plan.md#L57)). Without handling `!shift && hv[0] === 12` in `activate`, clicking a hovered tier-12 station sends a second full `toggleStop` to the worker (100+ s on the Seoul save) instead of refusing immediately with `noRoomForCrossovers(hv[1], hv[2])`.
- **Duplicate-line filter in `refuse_no_insert`:** `price_slots` skips duplicate lines with `net.new_dup_refused(id, target, false)` ([platforms.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platforms.rs#L874)), but the plan's `refuse_no_insert` ([T-6932-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6932-plan.md#L41-L43)) only checks `settle_edit`. Skip `new_dup_refused` too so a duplicate line never gets mislabelled `NoRoomForCrossovers`.
- **Run-end turnbacks in `short_room`:** the plan has `short_room` always return `stops_beside` ([T-6932-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6932-plan.md#L20)), which would violate T-6933's invariant if the `short` candidate is a run-end turnback at a platform ([T-6933-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6933-plan.md#L36-L38)); share `lay_candidate`'s run-end turnback check.
- **Minor omissions:** `docs/track-rules.md` (updated for E25's test column at [T-6932-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6932-plan.md#L29)) is missing from `Production files`; `Candidates::turnbacks()` at [mend_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/mend_tests.rs#L264) is missing from the `Candidates` readers list (compiles via `..Self::default()`). Done command, fixture (`scenes.rs` `straight(3, ...)`), and test index updates (`click[2..]` -> `click[3..]` in `stop_edit_tests.rs:139` and `route_tests.rs:51, :149, :156, :175`) match master.

6. goals: none further away
- `T-6932` ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L944)) carries no goal tags. It adds no new refusal, rollback, or track rule row (only reclassifies already-refused clicks), and adds no overhead to normal edits (P1/P2 unaffected).

CHECK: PASS WITH FIXES
