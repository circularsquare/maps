# Orchestrator handoff, trainworld

Orchestrator: session 308ef185-ab4b-4ea4-aa14-6395ede7332f, name gemini-orch, active since 2026-12-06 03:39 UTC
Previous: session 308ef185-ab4b-4ea4-aa14-6395ede7332f, name gemini-orch, handing over 2026-12-06 07:25 UTC
Updated: 2026-12-06 07:25 UTC. Master at `3212b563c` + handover bookkeeping commit (19 landings in 2026-12-06 UTC; gross decisions `+276/-586` net `-310`, gross lines `+1,733/-2,767` net `-1,034`; `landing.lock` free, no mid-flight landing); `8800` at `d7072243` (live with `T-5476`, `T-5494`, `T-5495`, `T-5505` Part 1, `networkLines.ts` mirror fix; `v0.4.7.2` published). Diary: `notes/handoff-log.md`. Current knobs: `docs/orchestrator.md` "Current settings". Watchdog **ENABLED** (`T-5308`).

## Immediate first steps for incoming successor
1. **Verify `landing.lock` free**, claim `Orchestrator:`, clear `Previous:`, run `tasks.py set --orchestrator "<id> (gemini-orch)"`, start `board/watch.py --session <id>` (`serve.py` and `reserve_cores.ps1` are already running from this session).
2. **Adopt the 2 running agents from this session:**
   - **Lane 1 (`T-5414`, `.tw-trees/strict-cycle-option-a`, `t5414-opus-q1-q3`, Claude Opus `--timeout 90`, started ~01:24 local / ~61 min in):** Focused Stage B pass (previous Opus pass got post-`T-5476` tree compiling cleanly, bumped `OLD_CYCLES = 73` / `TW_SAVE_LEVEL = 74`, cleaned twin leftovers). This pass finishes `onetrack_tests` + Anita's Q1 (`loops.rs` reachability) & Q3 (`split`-vs-`anchor` bug, `notes/T-5414-rulings.md`) and stops cleanly around ~65–70 min with exact remaining failure list. **Next after it reports:** launch focused **Stage C Opus pass** for the rejected 1A test weakenings (`notes/T-5414-test-audit.md`: `fleet_tests.rs:285`, `oneleg_tests.rs:324`, `exact_tests.rs:127`, `buildings.rs:221`, `onetrack_tests.rs:109,160`, `saves.rs:220`) + full `agent_cargo.py test` + NYC (109/109) & Tallinn mend verify -> Opus/Neon adversarial review -> land & archive `T-5414` -> rebuild `8800`!
   - **Lane 2 (`T-4442`, `.tw-trees/t4442-rest-post-audit`, `t4442-rest-post-audit`, Gemini Neon `--timeout 30`, started ~02:24 local):** Pinned Asia clickrun `edit_bench` on `329515d69` showed `apply` is already `79–98 ms` (`< 100 ms`), while later clicks confirm in **`10.6 s` (`p90 14.9 s`)** because each edit queues `2.0–3.3 s` behind `network: rest and post` (`1.9–2.4 s`) and `blueprintQuote` (`0.3–0.6 s`). Neon is pinpointing/fixing `network: rest and post` in `app/` (disjoint from `T-5414`).
3. **Morning items waiting on Anita (she went to bed at 23:28 local — repeat in every reply once she returns until answered!):**
   - **`a-2026-12-06-1` (`T-5504` Belgrade speed vs memory trade-off, `.tw-trees/belgrade-pool-balance` ready to land on OK):** Measured on 4c `bench_hold` (`belgrade-df9whrkk-r1-converted`): `trips` dropped **`-26.5%` (`1133.9 -> 834.0 s`, `-5.0 min`)**, bit-exact `1,312,237` rail/day, `45/45` unit checks pass. Trade-off: `tabPeak +457 MB` (`+13.4%`, `3421 -> 3878 MB`, still `1.5 GB` below `v0.4.7`'s `5383 MB`), `demandWasm +640 MB` (`1796 -> 2436 MB`). Recommended: yes.
   - **`a-2026-12-06-2` (`T-5505` Part 2 `lowerOverCap`, `notes/T-5505-p2-design.md`):** Option A keep exact sequential (`~5–6 s` first load on Tokyo, unstable on reload; close `T-5505`) vs Option B (Rec) Rust fixed-point batching (`~0.3 s` on Tokyo, reload-stable, ~45 lines of Rust, may end 1 train lower).
   - **`RECONSIDER WORKFLOW + NOTIFY ANITA` overnight summary (she explicitly asked for: what triggered pings, what we changed, what to consider):**
     - *Changed & landed tonight:* `T-5503` (`c67f9ce97`, guarded worker `git rm`, `tasks.py launch --review`, post-landing retry reset); `bf727b5f4` (`RECONSIDER WORKFLOW + NOTIFY ANITA:` banner); `e833098c4` (added deleted/moved-symbol `docs/`/`wiki/` grep reminder to `brief.py` + allowed net decision decreases `net <= +3` under `--change refactor`); `8fb3fcc2f` (`agent_cargo.py` wasm32 corrupt-incremental-cache auto-recovery); `d249aea1c` (`run_history.py` excludes orchestrator-stopped runs like computer restarts from retry counts).
     - *Triggered pings & workflow takeaways:* `T-5476` & `T-5494` S3 doc/wiki drift (fixed by `brief.py` reminder); `T-5494` S2 reboot stop (fixed by `d249aea1c`); `T-5414` rebase & 90-min overscoped timeout (multi-commit rebases split across orchestrator+worker because workers can't run `git add`/`agent-tree.mjs continue`; fixed timeout by splitting `T-5414` into focused 2-deliverable Opus passes); `T-5505` 2-round Opus cap (cleanly split Opus-passed `centreOffsetWalker` onto a fresh tree); `T-5270`/`T-4442` pre-`landings.jsonl` legacy counts; minimum `--timeout >= 50` for workers running full Cargo tests or NYC saves.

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
- **Running:** `t4442-rest-post-audit` (`T-4442` `network: rest and post` 1.9–2.4 s bottleneck on Asia clickrun).
- **Holding for Anita's OK:** `.tw-trees/belgrade-pool-balance` (`T-5504`, `a-2026-12-06-1`, ready to land as soon as she approves).
- **Held post-cleanup:** `T-5464` (`lineBands.ts`), `T-5382` Stages 3–5 (opt-in ghosting), `save/upgrade/` refactor skipped before v0.5.

### Lane 3 — Checks / Benches / Specs
- **`T-5270`** preliminary pass DONE (`notes/T-5270-prelim.md`: all 10 `*-converted.save` measured, `fps_bench` Belgrade `+14%`, `T-5505` Part 1 cut NYC `firstMap 19.1 -> 10.5 s` `-45%` and Tokyo `23.0 -> 14.9 s` `-35%`, faster than `v0.4.7.2-rc1` & `pre-v05` with 400–1,960 MB less memory); stays open for final post-freeze pass before v0.5 ship.

## Landed this session (2026-12-06 03:39–07:25 UTC — 19 commits!)
- `e653f6a53` Bookkeeping (`T-5502` tail, `T-5503` filed, `T-5414` rulings, `T-5270` 10-save prelim `perf-ledger.jsonl`)
- `c67f9ce97` `T-5503` Guarded worker `git rm` (`git_rm_guard.py`), `tasks.py launch --review`, post-landing retry reset (`T-5503` archived)
- `bf727b5f4` Rename retry banner to `RECONSIDER WORKFLOW + NOTIFY ANITA`
- `7bea119fc` **`T-5476` Delete hidden parallel-track twin-line backend** (`decisions -406`, `flags -2`, `case-comments -88`, ~`-5,000` lines, Opus saves review PASS, `T-5476` archived)
- `17bf51542` + `7c2ade99a` **`T-5494` Stages 2 & 3: clock worker computes fare income, points, region shares, upkeep split, stars** (`-107` net decisions, `-324` net lines in S3, Neon R2 money review PASS, `T-5494` archived)
- `e833098c4` `workflow-polish` (`brief.py` docs/wiki symbol-grep reminder + `--change refactor` allows `net <= +3`)
- `b71f85ab5` **`T-5495` Slice 1: typed `CLOCK_MSG_CLASS` table + exhaustive Node test** (`T-5495` archived)
- `c0463c5b2` Reconcile all 9 upcoming deletion-wave gate notes post-`T-5476`
- `46bd5202a` **`T-5505` Part 1: `centreOffsetWalker`** (Opus R1/R2 PASS; verified `-45%` NYC `19.1->10.5s` & `-35%` Tokyo `23.0->14.9s` `firstMap` on 4c `bench_hold`)
- `8fb3fcc2f` Extend `agent_cargo.py` corrupt-incremental-cache auto-recovery to `wasm32`
- `98f1102f2` `notes/T-5505-p2-design.md` (Opus design for Rust `lower_over_cap` -> `a-2026-12-06-2`)
- `ae42b4342` `T-2762` verified & archived (NYC `icSel` p50 `37.1 ms`, NA383 `96.5 ms` `3.1x` faster)
- `5b0b6e270` `T-4310` verified & archived (NYC `clockHeap` `48-49 -> 37-39 MB` `-22%`, bands/sweep pass)
- `28708ea7b` Fix stale `api.double_up` in `t4153-net.mjs` (`20/20` NYC pass)
- `d249aea1c` Exclude orchestrator-stopped runs (`status: "stopped"`) from retry circuit-breaker
- `d7072243e` Fix `networkLines.ts` `StrokeBuilder.copy` bug on mirrored partner strokes (`5/5` Asia + `20/20` NYC pass)
- `329515d69` `notes/T-5270-prelim.md` preliminary v0.5 benchmark summary
- `6c62166f6` `notes/rust-tail-prep.md` + `t5423-rust-prep` (`notes/T-5423-rust-prep.md`, landing in `task-850`)

## Her words (2026-12-05 — tonight's calls)
- **`T-5414` rulings (`notes/T-5414-rulings.md`):** Q1 2-platform single-track end -> define validity by actual reachability (Y-split is effectively a crossover); Q2 25.6 tph Regular limit fine; Q3 17–18 s split-vs-anchor gap NOT acceptable (trace & fix underlying difference, don't call it "1% error"); Q4 express vs local 300 s vs 120 s fine.
- **`T-5494`:** Approved 700 ms (~11 game min at top speed) edit-to-hold gap; Stage 3 now landed & archived.
- **Workflow (`docs/orchestrator.md` line 87):** Every `RECONSIDER WORKFLOW + NOTIFY ANITA` ping must make the orchestrator reconsider workflow/tooling and report what triggered it, what workflow change to consider, and what was changed. Approved guarded worker `git rm`, `--review` + post-landing retry reset, and sharper file-overlap briefs.

## Only a person knows
- **Active daemons/workers in outgoing session:** `serve.py` (`8800`, HTTP 200), `reserve_cores.ps1`, `t5414-opus-q1-q3` (Opus, `strict-cycle-option-a`), `t4442-rest-post-audit` (Neon, `t4442-rest-post-audit`). Do NOT kill outgoing Antigravity tab until those 2 workers finish; adopt their reports from `reports.py`.
- **Uncommitted on purpose:** `TODO.md` (hers), `notes/asks-log.jsonl`, `notes/board-live.json`, `notes/orch-messages.jsonl`, `changelog/roadmap.json`, `.claude/settings.json`, `app/src/game/{market-rows,registry,zone-aliases,zone-names}.json`, `pipeline/{world_plan,borders}.json`, `notes/T-4214.md` (old pre-existing diff). Keep Spain backup `pre-T4659/20261130-032912`.
- **Parked post-0.5 trees:** `busmerge-subzones`, `checks-slim-s2`, `diagram-water-cache`, `mode-filtering-fixes`, `ofm-tile-style-cache`.
