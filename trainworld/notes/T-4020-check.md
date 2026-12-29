1.
VERDICT: simplest
- Measurement-only plan producing [T-4020.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-4020.md) only; no new demand model, stored figures, rebuild, or permanent check ([T-4020-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-4020-plan.md#L7-L8), [T-4020-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-4020-plan.md#L76-L80)).
- rule: players meet no rule change (measurement only); exceptions: none.

2. edit time ok
- No production code, edit path, cache, or sim loop changes ([T-4020-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-4020-plan.md#L76-L80)).

3. derived state: none
- Reads existing query owners directly (`purposeModes("airport", zone, true)`, `flows`, `intercitySelection`) and writes only a one-off note ([T-4020-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-4020-plan.md#L28-L36), [demandQueries.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandQueries.ts#L548-L573), [demandSums.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandSums.ts#L148-L169), [selection.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/everyday/selection.rs#L138-L145), [selection.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/intercity/selection.rs#L507-L522)).

4. visible: as asked
- Nothing visible to the player changes ([T-4020-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-4020-plan.md#L68-L70)).

5. limits: ok
- No fixed speed/memory stop rule, no removed penalty/refusal/test limit, and 0 track-rule rows added or removed ([T-4020-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-4020-plan.md#L80)).

6. gaps: `--timeout 300` fails immediately in `play.mjs`, and `window.twDemand.cellModes()` does not take purpose/terminal arguments
- [T-4020-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-4020-plan.md#L22) runs `node trainworld/checks/play.mjs do --file <scratch>/air.js --timeout 300`, but [play.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/play.mjs#L89) caps `MAX_S = 170` and [play.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/play.mjs#L153) immediately exits with `--timeout 300 is over 170 s`. Fix: use `--timeout 170` and repeat `wait.final()` in a second call if a save takes longer.
- Minor probe detail: [demandClient.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClient.ts#L778) exposes `window.twDemand.cellModes = () => c.queries.cellModes()` with no arguments, so the scratch probe should call `window.twDemand.client.queries.purposeModes("airport", undefined, true)` ([demandClient.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClient.ts#L776-L778)) rather than `twDemand.cellModes("airport", ...)`.
- Verified: all four real saves (`lon.save`, `sha.save`, `seo.save`, `hon.save`) exist under `trainworld/data/packs/real/`; `play.mjs` opens with `debug=1` ([play.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/lib/play.mjs#L140)); all cited master code lines match; `node trainworld/checks/play.mjs ...` is allowed by [gemini_agent.py](file:///C:/Users/anita/projects/maps/trainworld/tools/gemini_agent.py#L161) (read-only reviewer rules disallow running `worker_allowlist.py` via python, so verified by reading the regex rule directly); budget is explicitly noted as four measurement runs with no builds/tests/benchmarks ([T-4020-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-4020-plan.md#L84-L86)).

## Goals

- No goal tag is in T-4020's head tag ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L103-L105)).
- goals: none further away (read-only measurement; no code, rules, refusals, or saves change against [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md#L1-L58)).

CHECK: PASS WITH FIXES
