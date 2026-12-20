VERDICT: simplest
Storing the stretch end once on `User` in `build_sections` (where `entry` and `exit` are already computed, fitting in `User`'s 4-byte tail padding at [capacity.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/capacity.rs#L52-L62)) and reading it in `holds_with` reuses `plan_holds`'s existing spread-hold path ([profile.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/profile.rs#L672-L733)) without circular Terminus `occ` feedback or post-edit repair.

2. edit time ok
`build_sections` already iterates each section's `(line, run)` users with `entry` and `exit` ([capacity.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/capacity.rs#L554-L584)); adding one near-stop check and platform-clearance read per outbound-from-turn user is O(log stops) + O(1), and spread holds are already memoized in `plan_holds` ([profile.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/profile.rs#L693-L700)).

3. derived state: none
The new `User` field is built alongside `at` and `occ` during `Capacity`'s incremental section rebuild and never repaired separately; `line_split` remains the only stored split value.

4. visible: trains leaving a busy terminus onto double track depart on time and run slower to the junction instead of standing at the platform (stopping arrivals from queueing outside), and ride times from busy termini count those previously-uncounted hold minutes so trips there may drop slightly (flagged for the landing NYC diff; no UI, text, price, capacity figure, fleet, or route changes).

4b. limits: ok
No stop rule uses a fixed speed or memory number; no new penalty, rule, or test limit is removed (the kind-14 and M-siding deletes in `t2980-terminus.mjs` were approved in round 1); 0 track rule rows are added or rewritten (`docs/track-and-service.md` only).

5. gaps: three small fixes needed (readers table, done command, fixture, mode/setting, and pricing otherwise match `git grep` of `User {`, `hold_back`, `HOLD_MARGIN_M`, `HOLD_NEAR_STOP_M`, `plan_holds`, `.span`, and `.at`):
- **`holds_with` must guard `u.end > 0.0` (negative `u.at` bug):** The plan states `(a 0 end gives span 0, today's point hold)` for `stretch end - at, at least 0` ([T-7106-plan-r2.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7106-plan-r2.md#L67-L68)), but `at = entry - hold_back(lines, l)` ([capacity.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/capacity.rs#L582)) is **negative** whenever `entry == 0.0` (e.g. single track out of a terminus, circle `carries_on`, or an empty-stretch section). Without `if u.end > 0.0 { (u.end as f64 - u.at).max(0.0) } else { 0.0 }`, a `0.0` end turns every negative-`at` point hold into a bogus spread hold of `-u.at` metres. Also check `!single` and `exit > start + 1.0` in `build_sections` (matching `z1 > z0 + 1.0` in [profile.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/profile.rs#L677)).
- **First-stop node and empty-stops guard:** In `build_sections`, read the first stop's node via `ls.stop_node(r as usize, 0)` ([service.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service.rs#L476)) rather than `run.nodes[0]` (handles stub-turn/tail-track starts where `stop_idx[0] != 0`), and return `None` from the shared near-stop helper when `stops.len() < 2` (matching [profile.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/profile.rs#L663)).
- **Likely test hit to watch:** `express_behind_local_takes_about_its_time` ([capacity/tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/capacity/tests.rs#L838)) asserts `run.holds[0].iter().filter(|h| h.span > 0.0).count() == 1` assuming only `Follow` produces spread holds; if `express`'s outbound shared double-track section from `n[1]` has delay `>= HOLD_MIN_S`, it will now have 2 spread holds and trip the stop rule ([T-7106-plan-r2.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7106-plan-r2.md#L163-L164)). (Note also that `CLEAR_OUT_M` past T's throat in test (a) may still overlap the crawl zone on Scene A's zero-slack 30 s clear-out; the plan's stop rule at lines 165-166 already covers this cleanly.)

6. goals: none further away
T-7106 has no goal tag in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L1126). No refusal, rollback, undone edit, track/drawing regression, or whole-save scan is added, so no goal in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md#L1-L44) becomes less true.

CHECK: PASS WITH FIXES
