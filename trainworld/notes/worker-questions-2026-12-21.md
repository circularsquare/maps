Survey of the **60 newest** answered worker questions (2026-12-20 17:59–2026-12-21 11:33, of 205 recorded since 12-19 via `git grep` in `trainworld/notes/`; `T-4486-plan.md` skips q9; no newer unanswered `question.json` found under `artifacts/trainworld/*/agents/`).

**Counts:** **A: 7** · **B: 0** · **C: 31** · **D: 10** · **E: 12** (total **60**).
Anita's intuition is right about the *routine* questions, not the whole pile: **only 7/60** were pure A, and **15/60** were answerable from the plan before any fixes. **31/60** were plan/check gaps and **12/60** were tool/sandbox faults.

| # | Task | Grp | What was asked (<=15 words) |
|---|---|---|---|
| 1 | [T-7357](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7357-plan.md#L5) | C | Edge case: 155 m click snaps to stop inside 120 m station reach? |
| 2 | [T-7363](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7363-plan.md#L3) | D | No plan: fetch 25 public shares, baseline WASM, review path, Downloads read-only? |
| 3 | [T-7347](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7347-plan.md#L13) | E | Copy Zachodnia best shot from scratch to unwritable `artifacts/trainworld/review/`? |
| 4 | [T-7347](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7347-plan.md#L11) | C | Edge case: Keep legacy dialog hid Woodside; repeat both NYC sweeps? |
| 5 | [T-7347](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7347-plan.md#L9) | C | Missed test/edge case: `Stop mid-piece` loss and `W 4 St` extra knot? |
| 6 | [T-7347](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7347-plan.md#L7) | C | Edge case: step 7 distinct lines (`Bastioni/1/1`), `fit 1` empty z15 rows? |
| 7 | [T-7347](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7347-plan.md#L5) | C | Missed tests: uniform zig bend, 18 m `count(10)>count(7)`, z15 loss splits? |
| 8 | [T-7334](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7334-plan.md#L11) | C | Disagree: new `prop.cycle.past == cycle_past` assert fails 6 tests in `View::Planned`. |
| 9 | [T-7334](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7334-plan.md#L9) | A | Apply 3 test-scene fixes after try 2; mid-build note forced asking. |
| 10 | [T-7347](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7347-plan.md#L22) | A | Approve plan's "Changed on purpose" expectations and sweep over brief's 1 shot? |
| 11 | [T-6558](file:///C:/Users/anita/projects/maps/trainworld/notes/edit-speed-guard-plan.md#L49) | D | Refresh stale 12-20 sim pairs in `reach-known.json` or keep HEAD verbatim? |
| 12 | [T-6558](file:///C:/Users/anita/projects/maps/trainworld/notes/edit-speed-guard-plan.md#L47) | C | Disagree: cfg-gated `save_size_tests.rs` won't compile; brief forbids `sim/` edits. |
| 13 | [T-7237](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7237-plan.md#L17) | E | Stale Vite cache closed `:6186` game; worker cannot run `play.mjs start`. |
| 14 | [T-4486](file:///C:/Users/anita/projects/maps/trainworld/notes/T-4486-plan.md#L19) | C | Missing file: sibling `t3137-way-switch.mjs:36` outside plan's nine checks uses old `join`. |
| 15 | [T-4486](file:///C:/Users/anita/projects/maps/trainworld/notes/T-4486-plan.md#L17) | A | Rerun `t1898` after fixing own typo, despite "run nothing twice"? |
| 16 | [T-4486](file:///C:/Users/anita/projects/maps/trainworld/notes/T-4486-plan.md#L15) | C | Pre-existing failure: `t3166-quad` fails 18 assertions on master, missed by plan. |
| 17 | [T-4486](file:///C:/Users/anita/projects/maps/trainworld/notes/T-4486-plan.md#L13) | C | Pre-existing failure: `t3153` level-0 road crossings break 1.8x price assertion. |
| 18 | [T-4486](file:///C:/Users/anita/projects/maps/trainworld/notes/T-4486-plan.md#L11) | C | Gate conflict: generation tests inside `track/params.rs`; R109/R10 full, 0 rules. |
| 19 | [T-4486](file:///C:/Users/anita/projects/maps/trainworld/notes/T-4486-plan.md#L9) | C | Pre-existing failure: `t3078` never picks tram station tool on master. |
| 20 | [T-4486](file:///C:/Users/anita/projects/maps/trainworld/notes/T-4486-plan.md#L7) | A | Finish plan's Hudson tag/hover read after empty DOM selectors (1-run budget)? |
| 21 | [T-4486](file:///C:/Users/anita/projects/maps/trainworld/notes/T-4486-plan.md#L5) | C | Missed stale field: `t3153`/`t3166` `previewKey` still expects removed `quad:true`. |
| 22 | [T-4486](file:///C:/Users/anita/projects/maps/trainworld/notes/T-4486-plan.md#L3) | C | Invalid value: plan wrote changelog area `build` (brief: `building`), not in `AREAS`. |
| 23 | [T-7335](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7335-plan.md#L5) | C | Edge case (no plan): `edge_lines` stale mid-batch; add callback or `paths_ch`? |
| 24 | [T-7335](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7335-plan.md#L3) | D | No plan: replace `platform_line` scan with `lines_on_edge` (check T-7329 overlap)? |
| 25 | [T-7237](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7237-plan.md#L13) | E | `play.mjs reload` timeout left null `page/ctx`; worker cannot restart `:6140`. |
| 26 | [T-7080](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7080-plan.md#L13) | D | Found partial-cache long-lived estimate path; test it or drop feature? |
| 27 | [T-7080](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7080-plan.md#L11) | D | NYC/Tokyo showed no focus solve; drop mark feature or report left? |
| 28 | [T-7237](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7237-plan.md#L9) | E | Pre-opened `:6172` game closed; worker cannot run `play.mjs start`. |
| 29 | [T-6260](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6260-plan.md#L9) | A | Scratch probe wrongly asserted before-paint on master; check saved records offline? |
| 30 | [T-7237](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7237-plan.md#L7) | E | No delete tool / `Remove-Item` denied for untracked `owed_tests.rs`. |
| 31 | [T-7237](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7237-plan.md#L5) | C | Gate conflict: plan put test in `wasm/tests/owed_tests.rs`, not exempt `scope_tests.rs`. |
| 32 | [T-6260](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6260-plan.md#L5) | A | Timed out creating kept-slot fixture; one extra NYC load for required check? |
| 33 | [T-7336](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7336-plan.md#L3) | D | No plan: theoretical failed in-place load leaves `packs.ahead`; fix or leave? |
| 34 | [T-7332](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7332-plan.md#L7) | C | Disagree: `t3395` timed out twice; resume says `done`, brief says `left`. |
| 35 | [T-7332](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7332-plan.md#L5) | C | Disagree: brief says stop on failure, resume says fix (stale Vite). |
| 36 | [T-7333](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7333-plan.md#L3) | C | Pre-existing failure: `t1826` import checks fail on master too; proceed? |
| 37 | [T-7331](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7331-plan.md#L3) | D | No plan: tests need internal off sides; delete only WASM exports? |
| 38 | [T-7219](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7219-plan.md#L13) | C | Plan drifted: T-7253 landed after plan; narrowing breaks T-7253's test. |
| 39 | [T-7324](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7324-plan.md#L9) | C | Missed tests/edge case: obsolete `conflict-stops-all` test plus `removeRefusal` check. |
| 40 | [T-7324](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7324-plan.md#L5) | E | Windows CIM process listing returns empty inside sandbox; mock in fixture? |
| 41 | [T-7324](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7324-plan.md#L3) | C | Disagree: plan step 4 sets suspect aside; test 4 expects zero. |
| 42 | [T-7294](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7294-plan.md#L13) | E | No delete tool for 3 modify/delete rebase conflicts (`bin/*_bench.rs`). |
| 43 | [T-7294](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7294-plan.md#L11) | E | No delete tool / `Remove-Item` denied for `t756-reach.mjs` rebase conflict. |
| 44 | [T-7288](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7288-plan.md#L9) | E | Neither `git rm` nor `Remove-Item` allowed for `net/copy.rs` rebase conflict. |
| 45 | [T-7286](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7286-plan.md#L13) | C | Plan drifted: T-7253 test depended on deleted legacy Left/Right join code. |
| 46 | [T-7289](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7289-plan.md#L13) | E | `cores.py` lock contention printed misleading "inside the sandbox" error (T-7321). |
| 47 | [T-7305](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7305-plan.md#L11) | D | Widen beyond review verdict for `frefine` bypass and `applyCache` edge? |
| 48 | [T-7307](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7307-plan.md#L3) | C | Missing callers (no plan): `track/bench.rs` used by tests; dead `snapshot.rs` fns. |
| 49 | [T-7308](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7308-plan.md#L3) | D | Survey missed readers; delete 3 zero-reader or also 2 doc-cited checks? |
| 50 | [T-7305](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7305-plan.md#L7) | D | Keep `roughSoon` during `hold` only with `cacheShown` (latency vs duplicate)? |
| 51 | [T-7305](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7305-plan.md#L5) | C | Edge case: removing eager `fpool` lets `roughSoon` run during `hold`. |
| 52 | [T-7305](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7305-plan.md#L3) | C | Missing caller: section 4 omitted second eager `startFocus` in `demandClient.ts`. |
| 53 | [T-7299](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7299-plan.md#L5) | C | Missing file: plan named nonexistent `boot-smoke.mjs`; use NYC `openGame` probe? |
| 54 | [T-7300](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7300-plan.md#L3) | C | Missing test/doc expecting 7 plus plan-named excluded ops script `disk.py --prune`. |
| 55 | [T-7292](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7292-plan.md#L3) | C | Edge case: terminal empty anchor-to-joint hop breaks branch check in `line_polylines_by`. |
| 56 | [T-7294](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7294-plan.md#L7) | A | 15 tests within `1.2e-7` float noise (plan allowed `1e-6`); loosen `==`? |
| 57 | [T-7291](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7291-plan.md#L7) | E | No delete tool / `git rm`/`Remove-Item` denied for `net/copy.rs`. |
| 58 | [T-7268](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7268-plan.md#L3) | C | Disagree: brief says no game runs, plan names live `--only` comparison. |
| 59 | [T-6558](file:///C:/Users/anita/projects/maps/trainworld/notes/edit-speed-guard-plan.md#L43) | E | Frozen worker allowlist lacked newly added `edit-size.mjs`; orchestrator run instead? |
| 60 | [T-7288](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7288-plan.md#L5) | C | Gate conflict: new test in `save/tests.rs` claiming 0 rules; R103 full. |

**Why group A happened (exact rules quoted):**
- [trainworld/CLAUDE.md:138-141](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L138-L141): `"Stop and ask only before you change a test's expected result, loosen or skip a check, or change a rule"` (#56, #29).
- [trainworld/tools/brief.py:371](file:///C:/Users/anita/projects/maps/trainworld/tools/brief.py#L371): `'Follow trainworld/CLAUDE.md "A failing test". Ask before changing an expected result, loosening or skipping a check, or changing a rule.'` (Note [brief.py:439-441](file:///C:/Users/anita/projects/maps/trainworld/tools/brief.py#L439-L441) already contradicts this for old tests of removed rules.)
- [trainworld/tools/brief.py:410](file:///C:/Users/anita/projects/maps/trainworld/tools/brief.py#L410): `"Budget, from the table in trainworld/CLAUDE.md: {kind} | {row}. Add no measuring beyond it."` (#20, #32, #10, #58).
- Per-plan / mid-build stop lines: `"Changed on purpose, one question.py at launch:"` ([T-7347-plan.md:150](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7347-plan.md#L150), #10), `"If a scene needs more than 2 tries, ask with question.py."` ([T-7334-plan.md:5](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7334-plan.md#L5), #9), `"If another fails, run nothing twice:"` ([T-4486-plan.md:15](file:///C:/Users/anita/projects/maps/trainworld/notes/T-4486-plan.md#L15), #15).

**Three smallest changes for A and C (19 of 60 saved, no overlap):**
1. **Plan pre-authorizes its own tests, tolerances, retries, and budget (saves 8: #9, #10, #15, #20, #29, #32, #56, #58):** Stop putting `"one question.py at launch"` in plans, fold [brief.py:439](file:///C:/Users/anita/projects/maps/trainworld/tools/brief.py#L439) in, and reword the two standing lines:
   - [CLAUDE.md:139](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L139) & [brief.py:371](file:///C:/Users/anita/projects/maps/trainworld/tools/brief.py#L371) old: `"Stop and ask only before you change a test's expected result, loosen or skip a check, or change a rule"` -> new: `"Stop and ask only before changing an expected result, loosening/skipping a check, or changing a rule that the plan does not already approve. Fixing your own scratch probe, test setup, or typo and rerunning a timed-out or edited check needs no ask; list every changed assert old -> new in your report."`
   - [brief.py:410](file:///C:/Users/anita/projects/maps/trainworld/tools/brief.py#L410) old: `"Add no measuring beyond it."` -> new: `"Add no measuring beyond this row unless the plan explicitly asks for it (the plan wins on required checks and sweeps); retrying a failed setup or read once needs no ask."`
2. **Plan check places every new track test against `gates.mjs` before launch (saves 3: #18, #31, #60):** Check every new test path against `track-rules.mjs` (`UNKEYED`, outside `sim/src/track/`, or a row under 5 tests) when a plan claims 0 rule changes.
3. **Plan check validates named scripts, areas, allowlist, and baseline checks (saves 8: #16, #17, #19, #21, #22, #36, #53, #54):** Confirm every plan-named file, `changelog.py` area, and worker command exists and is allowed, and mark named checks that already fail on master. *(Not counted in A/C: the 12 **E** faults — 5 refused deletes, 3 dead/stale hosted games, 1 unwritable `review/`, 1 `cores.py` message, 1 empty CIM listing, 1 frozen allowlist — need sandbox/tool fixes, not a plan-reading model.)*

**Left after those three changes (41/60):** **3** that another model could answer from the plan (#7, #14, #52) and **38** that need the orchestrator (**0** needed a new ask to Anita; #38 applied her existing T-7253 yes). Before the three changes: 15 answerable from the plan, 45 orchestrator.
