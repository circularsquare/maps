VERDICT: simplest

1. Simpler model: ~8 lines in [held-saves.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/held-saves.mjs#L133-L147) reading `EDGE_COL.a`, `b`, `tracks` from the `edges` array it already receives, plus one unit test in [held-saves.test.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/held-saves.test.mjs), avoiding a WASM build/new export unless step 1 actually hits the single-into-two-doubles known limit.
   rule: Where a multi-track line carries on past a node, a single track joins one track without drawing a diagonal lead across to another track; exceptions: none (at a passing loop's end the multi-track line ends there rather than carrying on).

2. edit time ok
   Touches only [held-saves.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/held-saves.mjs) and [held-saves.test.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/held-saves.test.mjs) (no sim or app code). The unknown (whether any held save has such a link or hits the single-into-two-doubles limit) is step 1 itself, run against master's WASM before anything lands, with explicit branches for both outcomes in [T-7524-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7524-plan.md#L51-L61).

3. derived state: none
   `diagonalLeads` computes a pure count per run from `api.track_rows()` ([snapshot.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/snapshot.rs#L191-L198)) and `edges` (`EDGE_COL` in [infoRows.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/infoRows.ts#L6-L18)); nothing is stored or kept in sync.

4. visible: as asked
   Check-only change; nothing player-visible.

5. limits: ok
   No fixed speed/memory stop rule, no penalty/rule/refusal loosened or removed, and no track rule row added or edited in [track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md).

6. gaps: two minor fixes before launch
   - **Verified — diagonal count & passing loop ends:** [ends.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/ends.rs#L680-L695) emits `(true, false) => true` and `(false, true) => false`, so a single-onto-wider lead always has `rows[i + 5]` = single (1 track) and `rows[i + 1]` = 2+ piece ([snapshot.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/snapshot.rs#L196)). At a passing loop's end (1 or more singles meeting one 2+ piece ending at `node`), no other 2+ piece ends at `node` and `piece.a === node || piece.b === node`, so it is never counted (0). Where a 2+ piece carries on (another 2+ piece ends at `node`, or a planned junction partway along it where `piece.a !== node && piece.b !== node`, per `piece_nodes` in [derive.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/derive.rs#L507-L510)), it is counted (1). (Counting 2+ piece *ends* at `node`, `>= 2`, also handles a self-loop cleanly.) The one false positive (a single splitting into two doubles on its far side) is documented and gated by step 1.
   - **Verified — step 1 is allowed and master won't break:** `node trainworld/checks/held-saves.mjs --new C:/Users/anita/projects/maps/trainworld/app/src/wasm/track` is allowed by [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L293-L305) (`checks_scripts`, `agy_checks`), [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L501-L506) (`codex_rules` outside sandbox, so verdict writes under `artifacts/trainworld/held-saves/verdicts/` work), and [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L684-L698) (`_node_refusal`). Step 3 explicitly forbids landing if step 1 finds any failure on master.
   - **Verified — readers & master claims:** `diagonalLeads` has one caller ([held-saves.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/held-saves.mjs#L222)); [stateRowsParts.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/stateRowsParts.ts#L385-L393) stops at `1 + 7 * tr[0]` and never reads lead rows; [track-and-service.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-and-service.md#L318-L323), `STORED_JOINS_LEVEL = 94` ([save.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/save.rs#L487)), `drop_cross_pairs` under `conns_old` ([saves.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/saves.rs#L291-L301)), [publish.md](file:///C:/Users/anita/projects/maps/trainworld/docs/orchestrator/publish.md#L44), and [T-8019.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8019.md#L10) all match.
   - **Fix 1 (Astra test command):** `codex_rules` ([worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L501-L506)) allows `node trainworld/checks/held-saves.test.mjs` outside the sandbox, not `node --test trainworld/checks/held-saves.test.mjs`, and [held-saves.test.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/held-saves.test.mjs#L227) spawns `git diff` and writes to `tmpdir()`. Change the done command in [T-7524-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7524-plan.md#L69) to `node trainworld/checks/held-saves.test.mjs` (allowed on all three runners).
   - **Fix 2 (docs heading in new test comment):** Name `docs/track-and-service.md` "Where tracks are drawn" in [T-7524-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7524-plan.md#L68-L69) as the docs heading the new `held-saves.test.mjs` test comment will cite.

## Goals

goal T7 still untrue: [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md#L24) ("Every crossover mark is a real crossover you can select and delete.") is only checked on the held saves by this plan (if step 1 finds any, fixing them is held by the follow-up fix task; and single-onto-single or live-edit cases are outside this count); held by T-7524's follow-up fix task (if step 1 finds any) or nobody yet for non-held-save verification.

goals: none further away

CHECK: PASS WITH FIXES
