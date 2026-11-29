### 1. Workflow changes (biggest gain first)

1. **Wire fast linters and unit tests into `agent-tree.mjs finish`; delete unwired ones.**
   - *Evidence*: [lint.cmd](file:///C:/Users/anita/projects/maps/trainworld/checks/lint.cmd) has 0 runs in [INDEX.md](file:///C:/Users/anita/projects/maps/trainworld/checks/INDEX.md) and is never named in [CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md) or [orchestrator.md](file:///C:/Users/anita/projects/maps/trainworld/docs/orchestrator.md). `ruff` is broken (11 errors), 33 pipeline unit tests (2.5 s) never run ([code-health-2026-11-28-pipeline.md](file:///C:/Users/anita/projects/maps/trainworld/notes/code-health-2026-11-28-pipeline.md#L122-L128)), and [doc_lint.py](file:///C:/Users/anita/projects/maps/trainworld/checks/doc_lint.py) checks an obsolete task format ([code-health-2026-11-28-tools.md](file:///C:/Users/anita/projects/maps/trainworld/notes/code-health-2026-11-28-tools.md#L51-L52)).
   - *Change*: Run path-scoped checks in `finish` (`tsc` for `app/`, `ruff` + `unittest` for `pipeline/` and `tools/`, fast Node unit tests for `app/src`). Any linter not wired into `finish`, `smoke`, or a scheduled chore gets deleted.
   - *Cost*: ~30 min once; 5–15 s per landing.
   - *Risk*: A pre-existing failure on master blocks unrelated landings—fix all 11 ruff errors first and scope checks to touched directories.

2. **Add a hard split/data-separation gate for hot monoliths.**
   - *Evidence*: [orchestrator.md](file:///C:/Users/anita/projects/maps/trainworld/docs/orchestrator.md#L44-L53) pushes 4–10 parallel agents into feature tasks while monoliths grow unchecked: `demandClient.ts` (7,393 lines, 163 commits/mo, 6/7 T-4220 agents compacted; [code-health-2026-11-28-demand.md](file:///C:/Users/anita/projects/maps/trainworld/notes/code-health-2026-11-28-demand.md#L10-L13)), `clock.worker.ts` (208 commits/mo, 5 fix rounds in a week; [code-health-2026-11-28-workers.md](file:///C:/Users/anita/projects/maps/trainworld/notes/code-health-2026-11-28-workers.md#L3)), `world_plan.py` (3,753 lines, ~20 country-data commits; [code-health-2026-11-28-pipeline.md](file:///C:/Users/anita/projects/maps/trainworld/notes/code-health-2026-11-28-pipeline.md#L33-L38)). [agent-tokens.jsonl](file:///C:/Users/anita/projects/maps/trainworld/notes/agent-tokens.jsonl#L1057-L1136) shows edit-speed agents (`T-4542`, `T-4284`, `T-4442`, `T-4614`) repeatedly compacting and needing continuation runs.
   - *Change*: When a file exceeds ~1,500 lines *and* causes 2+ compactions or 20+ commits in a month, pause new feature briefs on it until a pure-move split (or data extraction like `country_rules.py` / `editTraits.ts`) lands in a quiet window.
   - *Cost*: 1–2 days of deferred feature work per hot file.
   - *Risk*: Splits done mid-feature still collide; enforce a brief freeze on that file while the split runs.

3. **Require pure-module Node unit tests for `App logic`/`Edit speed`, and stop keeping one-off task scripts in `checks/`.**
   - *Evidence*: The budget table ([CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L168-L174)) tests `App logic` only via typecheck + browser run. The whole app has 1 unit test ([code-health-2026-11-28-workers.md](file:///C:/Users/anita/projects/maps/trainworld/notes/code-health-2026-11-28-workers.md#L43)), while `checks/` has 326 task-named Playwright scripts (45.6k lines, ~3,000 `window.tw.*` refs, 307 never run in smoke; [code-health-2026-11-28-tools.md](file:///C:/Users/anita/projects/maps/trainworld/notes/code-health-2026-11-28-tools.md#L16)). Pure modules (`demandPlan.ts`, Rust demand's 285 tests) are the healthiest code in the repo.
   - *Change*: Add Node `--experimental-strip-types` unit tests to the `App logic`/`Edit speed` rows for state machines and worker ordering. Put one-off verification scripts in scratch/artifacts, never `checks/`.
   - *Cost*: ~10 min per task to keep logic pure; slight upfront decoupling in `clockState.ts`.
   - *Risk*: Agents over-mocking instead of extracting pure functions—require unit tests to import zero DOM/WASM.

4. **Ban hand-kept parallel lists and parsers across boundaries.**
   - *Evidence*: All four areas suffer the same drift: 112 edit ops across 7+ files (`T-4617` missed `OWN_STATE_OPS`; [code-health-2026-11-28-workers.md](file:///C:/Users/anita/projects/maps/trainworld/notes/code-health-2026-11-28-workers.md#L9-L17)), 1 network field across 12 files ([code-health-2026-11-28-demand.md](file:///C:/Users/anita/projects/maps/trainworld/notes/code-health-2026-11-28-demand.md#L59-L68)), `pack_country` written 5 ways ([code-health-2026-11-28-pipeline.md](file:///C:/Users/anita/projects/maps/trainworld/notes/code-health-2026-11-28-pipeline.md#L106-L115)), `TASKS.md` parsed 8 ways (`T-4645` hit 3 files), `cores.py` scraped by 4 regexes, `write_atomic` copied 15 times without Windows retries ([code-health-2026-11-28-tools.md](file:///C:/Users/anita/projects/maps/trainworld/notes/code-health-2026-11-28-tools.md#L9-L31)).
   - *Change*: Add a rule in [CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md): cross-boundary unions/formats must use exhaustive `Record<Union, ...>`, `--json` CLI output, shared helpers, or startup stride asserts—never a second copy.
   - *Cost*: Slightly larger PRs when adding the first shared module.
   - *Risk*: Premature abstraction; limit strictly to formats/unions that already have 2+ consumers.

5. **Enforce expiry and same-commit cleanup for flags, probes, and replaced tools.**
   - *Evidence*: 25 unchecked `perfOff` switches (6 dead ones still in docs), 18 `#[ignore]` probes of closed tasks, paused `?split=1` code riding master across 58 hot-file commits ([code-health-2026-11-28-demand.md](file:///C:/Users/anita/projects/maps/trainworld/notes/code-health-2026-11-28-demand.md#L88-L182)), and replaced `mark_taking.py` still allowlisted 4× in `.claude/settings.json` ([code-health-2026-11-28-tools.md](file:///C:/Users/anita/projects/maps/trainworld/notes/code-health-2026-11-28-tools.md#L58-L60)).
   - *Change*: Replacing a tool must delete the old file and its allowlist/doc lines in the same commit. Every `perfOff` switch and `#[ignore]` probe gets a closing task or 2-week expiry swept at release prep.
   - *Cost*: 5–10 min per task/release.
   - *Risk*: Deleting a real measuring baseline—keep a tiny explicit allowlist of permanent baselines (`chunks`, `periods`).

6. **Stop silent doc corruption and selective deferral of money/state bugs.**
   - *Evidence*: [agent-tree.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/agent-tree.mjs#L17) auto-merges `DECISIONS.md` and `notes/*.md` as append-only though they are edited in place ([code-health-2026-11-28-tools.md](file:///C:/Users/anita/projects/maps/trainworld/notes/code-health-2026-11-28-tools.md#L37-L38)). Meanwhile, [orchestrator.md](file:///C:/Users/anita/projects/maps/trainworld/docs/orchestrator.md#L137-L140) defers findings to [release-findings.md](file:///C:/Users/anita/projects/maps/trainworld/notes/release-findings.md#L6-L16), which now holds silent clip-loss (`T-1447`) and cash-charging bugs (`T-4624`, `T-4520`) alongside 4 `T-4617` findings.
   - *Change*: Restrict `APPEND_ONLY` to `ARCHIVE.md` (stop or loudly warn on others). Require a quick Gemini diff review on hot-file edits (`clock.worker.ts`, `demandClient.ts`) until split, and don't defer cash/data-loss findings.
   - *Cost*: Occasional manual doc conflict resolution; ~5 min Gemini pass on hot-file landings.
   - *Risk*: Slightly slower landing cadence—acceptable until hot files are split.

---

### 2. Findings I disagree with

- **Tools #2 (`checks/sweep.mjs` running all 326 checks)**: Overrated—burning hours of Playwright/cores to grade 307 internal-coupled legacy scripts isn't worth it; archive checks unrun in 30 days and keep only `smoke` + unit tests.
- **Tools #9 (splitting `board.js`)**: Overrated—max function is 90 lines and 27 commits/mo is low; internal admin page doesn't justify module churn yet.
- **Workers #10 (splitting `saveFile.ts`)**: Overrated—1,293 lines fits in one read; its churn is mostly header-field appends, which a file split won't reduce.
- **Pipeline #7 (unifying ~9 downloaders into `netget.download`)**: Overrated—`T-4027` was a Geofabrik URL move, not a `.part` bug; only `netget.worldbank` (`WB_STANDIN`) is worth doing.
- **Workers #4 (`QueryAnswer` TS decoders without Rust layout asserts)**: Incomplete—centralizing TS decoders over an untyped `Float64Array` still lets Rust shift offsets silently unless paired with exported layout constants.
- **Demand #9 (pulling `?split=1` off master into `split6`)**: Wrong default—45 min to strip it out and re-merge later doubles conflict cost; decide to resume T-3373 soon or cancel it.

---

### 3. Changes to the code health review procedure

1. **Pre-compute metrics once in a shared script** (`lines`, brace-matched function lengths, 30-day churn excluding data files, fix-commit counts, `perfOff` uses): `health-demand` compacted at 371k tokens ([agent-tokens.jsonl](file:///C:/Users/anita/projects/maps/trainworld/notes/agent-tokens.jsonl#L1155)) spending a third of its run building tables, and three agents rewrote the same scripts from scratch.
2. **Fix area boundaries and split oversized areas**: Assign every `workers/` file explicitly to `demand` or `workers`, split `tools` into "orchestrator/board" vs. "checks/benches", and assign `realnet.py` et al. after T-4521.
3. **Allow fast read-only checks**: Update [code-health.md](file:///C:/Users/anita/projects/maps/trainworld/docs/code-health.md#L9) to permit `lint.cmd`, fast unit tests (<10 s), and `cargo test -- --list`.
4. **Include an active-flags/paused-branches list** in the brief so reviewers don't burn tokens grepping `TASKS.md` to separate dead code from paused work.
5. **Run monthly or post-milestone, not weekly**: Four Opus runs cost ~936k tokens ([agent-tokens.jsonl](file:///C:/Users/anita/projects/maps/trainworld/notes/agent-tokens.jsonl#L1155-L1158)); weekly reviews will outpace how fast P2 refactors can land without colliding with feature work.

END OF REVIEW
