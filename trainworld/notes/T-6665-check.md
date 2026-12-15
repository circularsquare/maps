VERDICT: simplest
Replaces one comparison (`>` at [runs.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/runs.rs#L1051)) with the existing round-trip helper `net::quicker` ([cycle.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/cycle.rs#L393)), removes row E20 ([track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L157)), and updates two doc phrases and test comments; deleting the gate outright would let `resplit_routed` accept slower round trips.

2. edit time ok
`resplit_routed` ([runs.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/runs.rs#L1044-L1053)) already computes both `base_cost` and `cand_cost`; calling `quicker` is O(1) arithmetic with no new scan, loop, or per-edit work.

3. derived state: none
Only changes a pure cost comparison inside `resplit_routed` ([runs.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/runs.rs#L1051)); no state is added or synced.

4. visible: as asked
Matches Anita's 12-15 approval of Candidate 4 ([proposals.md](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/orchestrator/track-rules-trim/proposals.md#L47-L53)): on an exact tie (within 0.001 s) an out-and-back stop stays in its current run instead of moving; no new UI, text, or changelog item.

4b. limits: ok
The stop rule uses no fixed speed or memory number (stops if any test fails because a required validity-fix stand-in move ties on seconds). Removes rule E20 ([track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L157)) and names what it held up ("a re-split that ties is taken", replaced by the page header's tie rule at [track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L30)).

5. gaps: none
- Readers verified by search: all code callers of `resplit_routed` match the plan ([impact.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/impact.rs#L273), [impact.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/impact.rs#L317), [load.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/load.rs#L237), [runs_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/runs_tests.rs#L789)); all callers of `quicker` match ([runs.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/runs.rs#L647), [route_search.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/route_search.rs#L133), [cycle_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/cycle_tests.rs#L706-L720)); all live E20 references match ([track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L157), [runs_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/runs_tests.rs#L767-L769), [runs_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/runs_tests.rs#L833-L834); `ARCHIVE.md` is at `:565` vs `:562`, untouched). Both "no slower" phrases in [track-and-service.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-and-service.md#L1654-L1656) are caught, and `wiki/` has no hits.
- Done commands (`agent_cargo.py test --full`, `gates.mjs --change fix`) are allowed in [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L62-L86) and match the "Trip figures, sim" budget row ([CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L180)); `held-saves.mjs` ([held-saves.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/held-saves.mjs#L16-L17)) does not trigger on `runs.rs`.
- Callers/tests/fixtures/pricing: signature unchanged, existing tests ([tracksel_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/tracksel_tests.rs#L62-L98), [runs_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/runs_tests.rs#L772-L846)) remain compatible, no new fixture needed, no edit pricing/charging step added.

6. goal T8 still untrue: removes 1 rule (E20), leaving ~116 rows against the 82-or-fewer target (30% fewer than 118, [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md#L16)); held by T-6666..T-6672 and the other T8 tasks ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L918-L935)).
goals: none further away

CHECK: PASS
