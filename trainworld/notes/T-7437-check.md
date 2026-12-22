VERDICT: simplest

1. **Simplest model:** Replaces `PairSides`'s greedy `open`/`close`/`side` state machine in [slots.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/places/slots.rs#L156-L197) with the existing `cheapest_sides` DP in [order.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/places/order.rs#L92-L115), deletes `PairSides::close` and `side_in` ([order.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/places/order.rs#L53-L59)), and keeps no old path, switch, or fallback.

2. **edit time ok**
   `own_look` runs in the background layout worker ([mod.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/places/mod.rs#L218), [slots.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/places/slots.rs#L204)), not on the edit path, and adds only a 2-state linear pass per unbroken pair stretch inside the existing pair loop with no whole-world scan or skipped cache.

3. **derived state: none**
   `OwnLook` is computed whole in each layout run ([mod.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/places/mod.rs#L205-L224)); nothing is persisted in saves or synced across edits.

4. **visible: as asked**
   `?places=1` remains off for players; under `?places=1`, it removes short, shallow crosses as Anita asked (12-22) and approved in `a-2026-12-22-8` ([asks-log.jsonl](file:///C:/Users/anita/projects/maps/trainworld/notes/asks-log.jsonl#L2729-L2730), [DECISIONS.md](file:///C:/Users/anita/projects/maps/trainworld/DECISIONS.md#L438)). No new UI, text, or changelog item.

5. **limits: ok**
   Stop rules compare only against step 1's counts from the same tree; no fixed speed/memory numbers, no penalties/refusals/test limits removed, and 0 track rule rows added or rewritten.

6. **gaps: none**
   - **Readers:** All readers of `PairSides`, `own_looks`, `own_look`, `cheapest_sides`, `side_in`, `SAME_TRACK_M`, `turn_m`, and `groups_at` match master ([slots.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/places/slots.rs), [mod.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/places/mod.rs), [order.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/places/order.rs), [table.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/places/table.rs#L487-L493), [places_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/places_tests.rs)); nothing in `app/` reads them. Existing `places_own_look_keeps_the_bundles_order_on_a_shared_track` ([places_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/places_tests.rs#L976-L996)) uses ±6 m (> 5.5 m) so it still passes unchanged.
   - **Commands, scripts, and budget:** `agent_cargo.py` (`check`, `test`, `test <name> --ignored --nocapture`, `wasm`), `worker_copy.py`, `node <scratch>/...mjs`, and `gates.mjs --change fix` are all allowed by [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L276-L335) and [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L682-L696). `artifacts/trainworld/scratch/t7437b/{grab.mjs,count.mjs,list.mjs,places.json}` exist; the plan's pictures call copies them to the builder's scratch folder, adds zoom 18.5 / Forest Hills / Mott Haven to `places.json`, and separates before/after outputs (since [grab.mjs](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t7437b/grab.mjs#L14) writes to `HERE/shots`). Budget matches `CLAUDE.md` "Trip figures, sim" (no `--full`) and flags the two extra game loads for the brief to grant.
   - **Tests & baseline:** `wasm/places_tests.rs` is in `UNKEYED` ([track-rules.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/track-rules.mjs#L154)) and the cited heading exists ([ui-map.md](file:///C:/Users/anita/projects/maps/trainworld/docs/ui-map.md#L248)). Fixture copy and 2-run stop rule are present ([T-7437-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7437-plan.md#L116-L125)); master's 194 short crosses at 16.5 matches [T-7437-compare.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7437-compare.md#L25), and step 1 sets the ignored-test baseline.

## Goals
- **goal L3 still untrue:** `?places=1` is still off for players, 5.5–11 m crosses and other redraw items remain; held by T-7374, T-7375, T-7427, T-7433, T-7450, T-7451, T-7452, T-7453 ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L516-L541)).
- **goals: none further away** (the slight close-up relaxation of L3's first sentence for ≤5.5 m / ≤300 m crosses was explicitly asked with L3 quoted and approved by Anita in `a-2026-12-22-8`, [asks-log.jsonl](file:///C:/Users/anita/projects/maps/trainworld/notes/asks-log.jsonl#L2729-L2730), recorded in [DECISIONS.md](file:///C:/Users/anita/projects/maps/trainworld/DECISIONS.md#L438)).

CHECK: PASS
