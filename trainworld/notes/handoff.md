# Orchestrator handoff, trainworld

Previous: session 5ee19413-0b88-4eeb-85f5-bc18ab41f4bb, name gemini-orch, handing over 2026-12-06 10:35 UTC
Updated: 2026-12-06 10:35 UTC. Master at `0dbc35c60` + handover bookkeeping commit (26 landings in 2026-12-06 UTC; gross decisions `+351/-595` net `-244`, gross lines `+2,270/-2,913` net `-643`; `landing.lock` free, no mid-flight landing); `8800` at `d7072243` (11 commits behind master; `v0.4.7.2` published; `snap8800.py` stops without `--broken-packs` because `pack_integrity.py` finds 4,844 pack zones vs 4,915 committed zones + `jer`/`ram` diff). Diary: `notes/handoff-log.md`. Current knobs: `docs/orchestrator.md` "Current settings". Watchdog **ENABLED** (`T-5308`).

## Immediate first steps for incoming successor
1. **Verify `landing.lock` free**, claim `Orchestrator:`, clear `Previous:` (AFTER noting the two running tasks in `5ee19413-0b88-4eeb-85f5-bc18ab41f4bb` — do NOT kill that tab until they finish), run `tasks.py set --orchestrator "<id> (gemini-orch)"`, start `board/watch.py --session <id>` (`serve.py` and `reserve_cores.ps1` are already running).
2. **Run `node trainworld/checks/smoke.mjs` (`TW_CORES=4`) on `master`** (`0dbc35c60` has not had a post-land full `smoke.mjs` run yet). Check 1 remaining unread report (`r-e6e97f27`, `checks-slim-finish T-3457` on parked `checks-slim-s2`).
3. **Adopt the 2 running agents from `5ee19413-0b88-4eeb-85f5-bc18ab41f4bb`:**
   - **Lane 1 (`T-5414`, `.tw-trees/strict-cycle-option-a`, `t5414-opus-stage-e`, Claude Opus `--timeout 90`, started `10:06 UTC`):** Stages B (`r-beb87ba4`: `1578/4`, filed `a-2026-12-06-3`), C (`r-14512b6a`: `1582/0`, filed `a-2026-12-06-4`), and D (`r-c3f5a25b`: `1582/0`, solved `oneleg assert_served_once` & `exact :127`/`t5420`, traced `passloop` to `impact.rs:262`) finished. Stage E fixes `passloop` `impact.rs:262` + remaining ~9 `notes/T-5414-test-audit.md` items + `check`/NYC(109/109)/Tallinn/NYC figure diff. **Next after Stage E reports:** check Anita answers on `a-2026-12-06-3` & `a-2026-12-06-4` -> adversarial review -> land & archive `T-5414` -> launch `T-5490` and `notes/T-4442-retime-plan.md` (`sim/`).
   - **Lane 2 (`T-4442`, `.tw-trees/t4442-apply-audit`, `t4442-apply-audit`, Gemini Neon `--timeout 25`, started `10:34 UTC`):** Read-only audit (`notes/T-4442-apply-plan.md` only) of `apply` (`58–99 ms`) + `rows` (`93–97 ms`). Earlier `T-4442` JS/clock fixes already cut Asia `clickrun` `later clicks` `10.6 s -> 918 ms` (p90 `1,152 ms`, `answer` p90 `1,161 ms`), isolating `704–798 ms` to `sim/` `settle: timing` (scoped in `notes/T-4442-retime-plan.md` for post-`T-5414`). Open follow-up `T-5506` (`checkDrawn` deferral cleanup) also in Lane 2.
4. **Items waiting on Anita (repeat ALL open `For you` items in every reply until answered!):**
   - **`a-2026-12-06-1` (`T-5504` Belgrade speed vs memory trade-off, `.tw-trees/belgrade-pool-balance` ready to land on OK):** Measured on 4c `bench_hold` (`belgrade-df9whrkk-r1-converted`): `trips` dropped **`-26.5%` (`1133.9 -> 834.0 s`, `-5.0 min`)**, bit-exact `1,312,237` rail/day, `45/45` unit checks pass. Trade-off: `tabPeak +457 MB` (`+13.4%`, `3421 -> 3878 MB`, still `1.5 GB` below `v0.4.7`'s `5383 MB`), `demandWasm +640 MB` (`1796 -> 2436 MB`). Recommended: yes.
   - **`a-2026-12-06-2` (`T-5505` Part 2 `lowerOverCap`, `notes/T-5505-p2-design.md`):** Option A keep exact sequential (`~5–6 s` first load on Tokyo, unstable on reload; close `T-5505`) vs Option B (Rec) Rust fixed-point batching (`~0.3 s` on Tokyo, reload-stable, ~45 lines of Rust, may end 1 train lower).
   - **`a-2026-12-06-3` (`T-5414` Stage B):** `t5446` inward drag past throat.
   - **`a-2026-12-06-4` (`T-5414` Stage C):** `profile::same_limit` `0.1%` rule.
   - **`8800` & uncommitted `app/src/game/*.json`:** `pack_integrity.py` shows `4,844` zones fit `data/packs` vs `4,915` on `master` (`71` zones + `jer`/`ram` mismatch); `8800` left at `d7072243` pending Anita's word.
   - **`RECONSIDER WORKFLOW + NOTIFY ANITA` summary:**
     - *Overnight changes (`T-5503`, `bf727b5f4`, `e833098c4`, `8fb3fcc2f`, `d249aea1c`) & triggers:* `T-5476`/`T-5494` S3 doc drift, `T-5494` S2 reboot stop, `T-5414` rebase/timeout splits, `T-5505` 2-round Opus split, `--timeout >= 50` for full Cargo/NYC.
     - *Added in `07:26–10:35 UTC` session:* `claude_agent.py` worktree blocks `node --check` & `node trainworld/checks/t4170-one-path.mjs` even with `--game nyc` (Sonnet `T-5508` hit sandbox/allowlist block twice while `gemini_agent.py` ran cleanly); workers cannot invoke `powershell`/`edit_bench.mjs` so orchestrator must run `bench_hold.ps1` `edit_bench` post-implementation; Hydrogen (`T-5507`, 3 min, 1 nit) vs Sonnet (`T-5508`, 37 s `$0.09`, 0 nits but blocked on `node`) on trivial tooling edits.

## Next (3-lane parallel runway)

### Lane 1 — Track core (strictly 1 writer; ALL prep/gate notes reconciled post-`T-5476`!)
1. **Finish & land `T-5414`** (`strict-cycle-option-a`, currently in Stage B `t5414-opus-q1-q3` -> Stage C 1A weakenings + full suite + NYC/Tallinn mend -> adversarial review -> land & rebuild `8800`).
2. **`T-5490`** (`notes/T-5490-plan.md`, reconciled to `b71f85ab5`; test helper dedup across 84 files -> `wasm/tests/util.rs`, ~-1.25k; run strictly after `T-5414`).
3. **`T-5472`** integration tree (`<= 3 days`, served beside `8800`, 1 writer in Track core): Stages 1–3 (`notes/T-5472-s1..s3.md`, 90 symbols verified on `b71f85ab5`, ~-2.6k..-3.15k).
4. **`T-5484`** (`notes/T-5484.md`, reconciled to `b71f85ab5`, Anita Option A preserving `LOS1` + drop 300 m stand-in, `>= -800L`) -> flip `checks/track-rules.mjs` to `--enforce`.
5. **`T-5486`** (`notes/T-5486.md`, keep detour/crossover offer + `R30`) + **`T-5475` S1** (`notes/T-5475.md`) -> **`T-5475` S2** (`notes/T-5475-s2.md`).
6. **Track Rust cleanup tail (all mapped in `notes/rust-tail-prep.md` & `notes/T-5423-rust-prep.md`):**
   - Worker 1: `T-5496` Rust half + `T-5442` Remove track R1 (`oneway.rs`/`links.rs`).
   - Worker 2 (parallel with Worker 1): `T-5498` P5 + `T-5499` P19–20 (`route_search.rs`/`conns.rs`/`lines.rs`).
   - Worker 3 (solo, after `T-5472`/`T-5484`): `T-5501` Rust half (retire dead `purpose.rs`/runtime keeping save decode).
   - `T-5423` Rust Batch 2 (`notes/T-5423-rust-prep.md`), last `map/ -> ui/` import (`ui/trackPrice.ts` + `snapshot.rs:664`), and follow-up UX task for `Add a track` laying turnbacks when doubling built single track.

### Lane 2 — App / Workers / UI
- **Running:** `t4442-apply-audit` (`T-4442` read-only `apply` + `rows` plan in `notes/T-4442-apply-plan.md`); `notes/T-4442-retime-plan.md` (`sim/` retiming) queued for after `T-5414`; `T-5506` (`checkDrawn` deferral cleanup).
- **Done tonight (`07:26–10:35 UTC`):** `T-5507` (`1010a2054`), `T-5508` (`4a0825433`), `T-5509` (`0dbc35c60`) fixed & archived; `T-4442` cut Asia `clickrun` later clicks `10.6 s -> 918 ms`.
- **Holding for Anita's OK:** `.tw-trees/belgrade-pool-balance` (`T-5504`, `a-2026-12-06-1`, ready to land as soon as she approves).
- **Held post-cleanup:** `T-5464` (`lineBands.ts`), `T-5382` Stages 3–5 (opt-in ghosting), `save/upgrade/` refactor skipped before v0.5.

### Lane 3 — Checks / Benches / Specs
- **`T-5270`** preliminary pass DONE (`notes/T-5270-prelim.md`); **`T-4151`** verified & archived (NYC `--calculating only` `finalAtS = 122 s`, 59 rows in `notes/edit-ledger.jsonl`, NYC `clickrun` later clicks `82 ms`). `T-5270` stays open for final post-freeze pass before v0.5 ship.

## Landed this session (`2026-12-06 07:26–10:35 UTC` — 7 commits + `T-4151` archived)
- `fa3873e80` **`T-4442` incremental per-edge `oneWayTrack` cache** + `SAME_FIELDS`/`BY_REFERENCE` (Opus PASS; NYC `20/20` & Asia `11/11`; Asia `clickrun` `first click` `225 -> 116 ms`, `later clicks` `10.6 -> 9.2 s`)
- `1346b8109` **`T-4442` `clockPatch.ts` `movedPaths` (`line_back_path` while `owed`) + `clockInvariants.ts` deferred `checkDrawn`** (Opus PASS; Asia `later clicks` `10,612 -> 998 ms`, `-90.6%`, `answer` `11,700 -> 1,164 ms`; filed `T-5506`)
- `76d4f1a54` **`T-4442` `networkLines.ts` WeakMap `rowsOfLine` + `cache.bandIn`/`c.sides` reuse** (Opus PASS; Asia `later clicks` `998 -> 918 ms` p90 `1,152`, `answer` p90 `1,869 -> 1,161 ms`, isolating `704–798 ms` to `sim/` `settle: timing`)
- `7da1d77f2` `notes/T-4442-retime-plan.md` (read-only `sim/` plan scoping `own_ends` `settle_unpaced` + `settle_counts` after `T-5414`)
- `1010a2054` **`T-5507`** updated `reads.mjs` & `edit_bench.mjs` from removed `doubleUp*` to `addTrack*` (NYC panel edits `72–97 ms`; `T-5507` archived)
- `4a0825433` **`T-5508`** replaced `doubleUp` in `t4170-one-path.mjs` + fixed NYC station setup (`notes/T-5508.md`, `--self-test` PASS; `T-5508` archived)
- `0dbc35c60` **`T-5509`** stopped `pieceAhead.ts` `case "rebuild":` from drawing refused edges at click via `q.looks` in `rebuild.ts` (`decisions -9`; `t4170-one-path.mjs` + `--self-test` PASS; `T-5509` archived)
- *Prior overnight session (`03:39–07:25 UTC`, 19 commits — see `notes/handoff-log.md`):* `T-5503`, `T-5476` (archived), `T-5494` S2/S3 (archived), `T-5495` S1 (archived), `T-5505` P1 (`centreOffsetWalker` + P2 design), `T-2762`/`T-4310` archived, `T-5270` prelim, `networkLines.ts` mirror fix, `notes/rust-tail-prep.md` + `notes/T-5423-rust-prep.md` (note: abandoned `t4442-subsecond` experiment failed Opus review + did not improve `edit_bench` `999 ms` -> removed unlanded).

## Her words (2026-12-05 — tonight's calls)
- **`T-5414` rulings (`notes/T-5414-rulings.md`):** Q1 2-platform single-track end -> define validity by actual reachability (Y-split is effectively a crossover); Q2 25.6 tph Regular limit fine; Q3 17–18 s split-vs-anchor gap NOT acceptable (trace & fix underlying difference, don't call it "1% error"); Q4 express vs local 300 s vs 120 s fine.
- **`T-5494`:** Approved 700 ms (~11 game min at top speed) edit-to-hold gap; Stage 3 now landed & archived.
- **Workflow (`docs/orchestrator.md` line 87):** Every `RECONSIDER WORKFLOW + NOTIFY ANITA` ping must make the orchestrator reconsider workflow/tooling and report what triggered it, what workflow change to consider, and what was changed. Approved guarded worker `git rm`, `--review` + post-landing retry reset, and sharper file-overlap briefs.

## Only a person knows
- **Active daemons/workers in outgoing session (`5ee19413-0b88-4eeb-85f5-bc18ab41f4bb`):** `serve.py` (`8800`, HTTP 200), `reserve_cores.ps1`, `t5414-opus-stage-e` (Opus, `strict-cycle-option-a`), `t4442-apply-audit` (Neon, `t4442-apply-audit`). Do NOT kill outgoing Antigravity tab until those 2 workers finish; adopt their reports from `reports.py`.
- **Uncommitted on purpose:** `TODO.md` (hers), `notes/asks-log.jsonl`, `notes/board-live.json`, `notes/orch-messages.jsonl`, `changelog/roadmap.json`, `.claude/settings.json`, `app/src/game/{market-rows,registry,zone-aliases,zone-names}.json`, `pipeline/{world_plan,borders}.json`, `notes/T-4214.md` (old pre-existing diff). Keep Spain backup `pre-T4659/20261130-032912`.
- **Parked post-0.5 trees:** `busmerge-subzones`, `checks-slim-s2`, `diagram-water-cache`, `mode-filtering-fixes`, `ofm-tile-style-cache`.
