VERDICT: simplest
Single pointer in the test's own comment (`docs/<file>.md "<Heading>"` or `SPEC.md "<Heading>"`), checked against the doc's `#` headings at landing time; no doc edits, no second list of tests, and reuses `sourcePairs` ([line-limit.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/line-limit.mjs#L51-L60)), `RUST_QUOTED`, `parseDoc`, `tokens`, `resolveFile`, and `trackRulesGate` ([track-rules.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/track-rules.mjs#L124-L164), [gates.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/gates.mjs#L155-L173)).

2. edit time ok
Tooling-only landing gate; no sim or app runtime code changes. Reads only the landing's changed files plus the doc files named in new tests' pointers.

3. derived state: none
The comment pointer is the sole link; nothing is stored or synced elsewhere.

4. visible: as asked
No game code, player text, or changelog item changes.

4b. limits: ok
No fixed speed or memory numbers; removes no penalty, rule, or test limit.

5. gaps: two small `track-rules.mjs` matching fixes needed (readers table, done commands, and existing `gates.test.mjs` fixture verified against master; `checkNames` also has an unlisted internal call at [track-rules.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/track-rules.mjs#L161)):
- `tokens(cell)` at [track-rules.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/track-rules.mjs#L137) matches `/\.(rs|mjs|ts)$/` and omits `.tsx`. Widen to `/\.(rs|mjs|tsx?)$/` so a `*.test.tsx` file named in a `docs/track-rules.md` Check cell is recognized as promised by [T-6808-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6808-plan.md#L30).
- `unpointedNewTests` must normalize Check file tokens through `resolveFile(root, tok)` (as `codeFiles` does at [track-rules.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/track-rules.mjs#L169-L171)) before matching against `pair.file`, because [docs/track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L153) cites `` `app/src/game/exactRows.test.ts` `` while [docs/track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L200-L203) omits `src/` (e.g. `` `app/map/railHit.test.ts` ``) and `sourcePairs` returns `trainworld/app/src/...`.
- Verified clean: existing [gates.test.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/gates.test.mjs#L56-L77) (`sim/src/foo_tests.rs`) will now enter `trackRulesGate`, which still passes because `docs/track-rules.md` is seeded at `:67` and `foo_tests.rs` has no `#[test]`. No new mode/option starting off; no pricing/charging step.

6. goals: none further away
[TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L976) carries no `{goal:...}` tag for T-6808, and the change is a landing check only (no goal in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md) is affected).

CHECK: PASS WITH FIXES
