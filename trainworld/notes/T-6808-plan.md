# T-6808 plan: new tests outside track name the rule they check

Written 12-17 against master 83ef26326 from her 12-17 "lets do cheap step now yes" and T-6768's gate
(checks/track-rules.mjs `unnamedNewTests`, checks/gates.mjs `trackRulesGate`). Nothing was run.

## What exists today
- **Rule rows exist only in docs/track-rules.md** (106 rows). No other doc has keyed rows: fares and costs are prose in
  docs/track-and-service.md 6.4 ("Construction prices", "Blueprint, trains and running costs", "Fares and the ledgers",
  "Starting money, loan and the economy's scale"); demand is prose with headings in docs/demand-worldwide.md,
  demand-mode.md, demand-kernel.md, demand-market.md, demand-timing.md and the rest. GOALS.md has ids but holds goals, not rules.
- **Saves are already covered.** Every save Rust test lives under sim/src/track/ (save/tests.rs, wasm/saves.rs, mend,
  frame, derived), none of it in `UNKEYED`, so T-6768's gate already refuses a new save test no row names. The approved
  save row (a-2026-12-17-8, "A game saved and loaded again has the same track, stations, lines, trains and money") is
  not in docs/track-rules.md yet; it goes in with T-6768's L4 or the orchestrator's row edit, not here. No app save tests exist.
- **Track-side prices are covered the same way**: sim/src/track/cost.rs (17 tests), wasm/cycle_price_tests.rs. App-side
  money and fares (app/src/game/moneyRules.test.ts and two worker tests) and demand fares (demand/api, kernel) are not gated.
- **Tests outside the gate**: Rust under sim/src outside track/: about 330 `#[test]`, nearly all in sim/src/demand/
  (plus shared/frame.rs 6, diagram.rs 10, bin/joint_gravity.rs 13, bin/realsave.rs 1). App: 35 `*.test.ts` files under
  app/src, each a script of asserts (one file is one test; no test() blocks); 6 are already named by track rows through
  `app/...` tokens. Pipeline: 53 `test_*.py`.
- **Habit already in the code**: demand tests carry a `///` comment above `#[test]` ("T-434: ..."), and demand code
  already cites docs that way (routes.rs: `docs/demand.md 4.3, "Routed walking and driving"`; fans.rs: `docs/demand-mode.md`).

## Simplest model and invariant
- **Track keeps its one store** (a row's Check cell names the test). Areas with no rows get the short pointer the code
  already half-uses: the test's own comment names the doc section whose rule it checks, as `docs/<file>.md "<Heading>"`
  (or `SPEC.md "<Heading>"`). The pointer is the only link; the doc is not edited and holds no list of tests, so there is
  no second copy. When an area later gets rows (L6 for prices), its pointers are the draft list for the Check cells.
- **Invariant (checked at every landing that touches sim/src or app/src):** every `#[test]` a landing adds under
  sim/src outside track/ and bin/, and every `*.test.ts`/`*.test.tsx` file it adds under app/src, either is named by a
  docs/track-rules.md row's Check cell, or carries a pointer to a heading that exists in that doc. A pointer to
  docs/track-rules.md does not count (track tests go in a row). Existing tests are untouched and need nothing.
- **Why nothing simpler:** a bare doc file name (`docs/demand-mode.md`) is cheaper still, but it names an area, not a
  rule, and demand-worldwide.md alone is 1,300 lines. Rows for demand and fares are the full answer and would be the same
  mechanism as track, but the brief rules out adding rows, and drafting them is L6-sized work, not 40 minutes.
- **Rows:** adds 0, removes 0, changes 0.

## Areas
- **Covered:** saves (already, through track rows; needs only the approved row), fares and costs (track-side already
  through rows; app money/fare tests and demand fare tests through the pointer), demand (Rust under sim/src/demand and
  app demand tests, through the pointer), and by the same rule anything else new under sim/src outside track (diagram.rs,
  shared/) and any new app test file. One rule for "a test outside track/" is simpler than sorting paths into areas.
- **Left out, and why:**
  - `UNKEYED` service, capacity, boarding and bus modules under track/: her 12-16 "leave services, capacity, boarding
    and buses for now". Unchanged.
  - sim/src/bin/: benches and data tools (joint_gravity fitting, realsave), not game rules.
  - pipeline/ Python tests: they check data builds (parsers, joins, pack writers), not a rule a player reasons about,
    and T-6808's goal names Rust and app. Same pointer would work later (Not asked for).
  - checks/ and tools/ tests: tooling, no rule doc.

## The change
- **checks/track-rules.mjs**
  - `testNames` stays the Rust test reader; a sibling reads, for each test, the comment lines directly above it and its
    attributes (contiguous `//` or `///` lines; a blank line ends the block), so the pointer is found in the comment the
    code already writes. A `#[test]` inside a string or comment still does not count (`RUST_QUOTED`).
  - `rulePointer(text)` (new): the first `docs/<name>.md "<Heading>"` or `SPEC.md "<Heading>"` in a comment block.
    `docs/<name>.md` is one level (no subfolders).
  - `unpointedNewTests(pairs, rows, root)` (new, exported): for Rust pairs, tests new by the same rule as
    `unnamedNewTests` (name not in any `before` text, so a move is not new; not named in any row's Check); for app test
    pairs, files whose `before` is empty (`sourcePairs` already maps a rename to its old text) and that no row's Check
    names as a file token. Of those, the ones with no pointer, a pointer to docs/track-rules.md, a doc file that does not
    exist under `root`, or a heading not among that file's heading lines (text after the `#`s, trimmed, compared whole)
    are returned as [{file, name}] (name = the file for an app test). For an app test the pointer is read from the file's
    top comment, before the first import.
  - Header comment (line 1): it also asks new tests outside track for a rule pointer.
- **checks/gates.mjs `trackRulesGate`**: its trigger widens from `sim/src/track/` to `sim/src/`. After the existing
  track half, it calls `unpointedNewTests` on `sourcePairs` with keep = `.rs` under `trainworld/sim/src/` outside
  `track/` and `bin/`, or `*.test.ts(x)` under `trainworld/app/src/`. On any hit it throws:
  "New tests with no rule pointer: <file> <name>, .... In the comment directly above each test (for an app test file,
  its top comment), name the doc section whose rule it checks, as docs/<file>.md "<Heading>". Track tests go in a
  docs/track-rules.md row's Check cell instead." The summary line keeps "track rules ok (N words)".
- **trainworld/CLAUDE.md "Unit tests" bullet**: one clause at its end, so agents know before writing a test: "a new one
  names its rule: a track test in a docs/track-rules.md row's Check, any other sim or app test with a
  `docs/<file>.md "<Heading>"` pointer in its comment (gates.mjs checks both)." (The orchestrator may prefer the gate
  message alone; then drop this line.)

## Readers, from a search
| Thing | Owner | Readers |
|---|---|---|
| `unnamedNewTests` | track-rules.mjs | checks/gates.mjs:15, :167; checks/track-rules.test.mjs:8, :35 (unchanged) |
| `testNames` | track-rules.mjs | track-rules.mjs:153, :160, :163 (internal) |
| `RUST_QUOTED` | track-rules.mjs | track-rules.mjs:148, :154; checks/gates.mjs:15, :109 |
| `checkNames`, `tokens` | track-rules.mjs | track-rules.mjs:110, :133, :143-144, :169, :180 |
| `trackRulesGate` | gates.mjs | gates.mjs:155, :184 (`sourceGates`; agent-tree.mjs and gates.test.mjs call `sourceGates`) |
| `sourcePairs` | line-limit.mjs | reused unchanged (line-limit.mjs, deletes.mjs, gates.mjs) |

## Deletes
None.

## What the player will see
Nothing. A landing check and its tests change, plus one clause in the agents' notes; no game code, no player text, no
changelog item.

## Not asked for
- Pipeline tests: should a new `test_*.py` name its doc section the same way (in its docstring)? About 10 more minutes.
- Renamed headings: should a landing that edits a doc heading also check every pointer in sim/ and app/ still resolves?
  It is a whole-repo grep on doc landings only. Without it a rename leaves a stale pointer until someone reads it.
- Track price tests: until L6 drafts price rows, a new construction-price test under track/cost.rs has no row to go in
  (true since T-6768). Should those few price modules take a pointer to "Construction prices" until then?
- Service, capacity, boarding and bus tests: should new ones take a pointer too, instead of being fully exempt?

## Edit time and derived state
- Edit time: untouched (landing check only). The gate reads only the landing's changed files plus the few docs its
  pointers name.
- Derived state: none. The pointer is the one link; nothing is stored or synced.

## Goals
None less true (tooling only).

## Production files
- trainworld/checks/track-rules.mjs#rulePointer#unpointedNewTests#testNames
- trainworld/checks/gates.mjs#trackRulesGate
- trainworld/checks/track-rules.test.mjs, trainworld/checks/gates.test.mjs (new cases)
- trainworld/CLAUDE.md (one clause, "Unit tests" bullet)

## Done command and tests
- `node --test trainworld/checks/track-rules.test.mjs trainworld/checks/gates.test.mjs`
- `node trainworld/checks/track-rules.mjs` prints `track-rules: ok`
- `node trainworld/checks/gates.mjs --change tooling`
- track-rules.test.mjs must show: a new demand-path Rust test with no pointer is listed; one with a pointer to an
  existing heading is not; a pointer to a missing heading, a missing doc, or docs/track-rules.md is listed; a test
  moved between two non-track files is not listed; a blank line between the pointer and `#[test]` breaks it; a
  `bin/` file is ignored; a new app test file with a top-comment pointer is not listed, one without is, one a row's
  Check names by file token is not.
- gates.test.mjs (copy its temp tree, `put` and `git`): a new `sim/src/demand/x.rs` `#[test]` with no pointer throws
  with the message; adding `/// docs/a.md "New"` above it (with `## New` in docs/a.md) passes; the existing track case
  still throws and passes as before.
- Budget: tooling. No cargo, no game checks, no benchmarks (no Rust or app code changes).

## Estimate
Similar: T-6768 L1's gate plus 130 cuts (Astra, 16.8 min), T-6616 (Astra, 5.5 min). This is the gate half only, a
bit wider (two file kinds, a heading lookup): about 20-25 min, Astra.

VERDICT: simplest
