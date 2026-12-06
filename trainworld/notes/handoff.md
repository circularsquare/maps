# Orchestrator handoff, trainworld

Orchestrator: session 158a3dd5-c914-4c67-8aa3-78fe7d09fab4, name gemini-orch, started 2026-12-06 12:55 UTC
Updated: 2026-12-06 13:09 UTC. Master at `180963b10` (40 landings in 2026-12-06 UTC; gross decisions `+382/-619` net `-237`, gross lines `+2,661/-3,224` net `-563`; `landing.lock` free, no mid-flight landing); `8800` at `d7072243` (26 commits behind master; `v0.4.7.2` published; `snap8800.py` stops without `--broken-packs` because `pack_integrity.py` finds 4,844 pack zones vs 4,915 committed zones + `jer`/`ram` diff). Diary: `notes/handoff-log.md`. Current knobs: `docs/orchestrator.md` "Current settings". Watchdog **ENABLED** (`T-5308`).

## Current state & active work
1. **`T-5519` landed (`80aa05362`, `c384`, archived):** `snap-real-japan-r3` verified all 5 Opus review fixes (`patientFetch.ts`, `realGraph.ts`, `regionsJson.ts`, `realStations.ts`, `realNetwork.ts`, `realSnap.ts`, `realRoute.worker.ts`) with `play.mjs` `tyo` checks (`context.route`).
2. **Lane 1 prep notes landed (`180963b10`):** `t5490-t4442-reconcile` (Opus) reconciled `notes/{T-5490-plan,T-4442-retime-plan,T-4442-apply-plan,rust-tail-prep,T-5423-rust-prep}.md` against `t5414-diff.patch` + `t5414-review.md`, filed `a-2026-12-06-9`, and flagged `runs_join` conflict in `notes/T-5472-s1.md` (fixed).
3. **Running (`1`):** `t5414-opus-fix` (`T-5414`, `.tw-trees/strict-cycle-option-a`, Claude Opus) fixing R1 Neon review `FAIL` findings (`capacity.rs:485`, `net/validate.rs:432`, 3 test weakenings in `fleet_tests.rs`/`nudge/tests.rs`/`tracksel_tests.rs`, `mend.rs`/`saves.rs` warnings) + `save_net.py`/`agent_cargo.py figures` NYC diff.
4. **Items waiting on Anita (`a-2026-12-06-1`..`9` + `T-5515` strings + `RECONSIDER WORKFLOW` — repeat ALL in every message until answered!):**
   - `T-5515` 6 mode-fare tooltip strings (`en.json` in `08a5a2c52`, `moneyTab.{busFareTip,brtFareTip,ferryTip,ferrySmallTip,ferryLargeTip,hsrTip}`).
   - `a-2026-12-06-1` (`T-5504` Belgrade speed `-26.5%` vs `+457 MB` peak; `.tw-trees/belgrade-pool-balance` ready to land on OK).
   - `a-2026-12-06-2` (`T-5505` Part 2 `lowerOverCap`: Option A sequential ~5-6 s vs Rec Option B Rust fixed-point ~0.3 s).
   - `a-2026-12-06-3` (`T-5414` Stage B: `t5446` inward drag past throat), `a-2026-12-06-4` (`T-5414` Stage C: `0.1%` same-limit rule), `a-2026-12-06-7` (`T-5414` Stage E2: `timing/tests.rs` express overtaking local on first leg out of far terminus).
   - `a-2026-12-06-5` (`T-5511` / `1796531446-3f18fa00` save for 12/11 single-track error).
   - `a-2026-12-06-6` (`T-5513` / `1796526361-baf555af`: keep `keepPlacing` saved + flip `say()`/chip/focus guard vs reset per session).
   - `a-2026-12-06-8` (`T-5520` / `1796336752-d2a241da`: failing road-network share save/id, or Option A log which cap fired).
   - `a-2026-12-06-9` (`T-5490` prep `r-a0bcd657`: leave `set_auto_crossovers(false)` opt-outs in 58 test files alone and consolidate helpers only, or try removing?).
   - `8800` (`d7072243`, 26 behind) & `app/src/game/*.json` (`4,844` vs `4,915` zones + `jer`/`ram`).
   - `RECONSIDER WORKFLOW + NOTIFY ANITA` summary (overnight + `T-3457`/`T-5414` Stage E/F + `T-5414` R1 review/figures + `T-5519` R2 probe loop + worker python allowlist for `T-1992`/`T-5059`).

## Next (3-lane parallel runway)

### Lane 1 — Track core (strictly 1 writer; ALL prep/gate notes reconciled post-`T-5476`!)
1. **Finish & land `T-5414`** (`t5414-opus-fix` -> NYC figure diff -> Anita `a-2026-12-06-3/4/7` -> land & rebuild `8800`).
2. **`T-5490`** (`notes/T-5490-plan.md`, reconciled post-`T-5414`; test helper dedup across 84 files -> `wasm/tests/util.rs`, ~-1.25k; run strictly after `T-5414`; `a-2026-12-06-9` asks on `set_auto_crossovers(false)` opt-outs).
3. **`T-5472`** integration tree (`<= 3 days`, served beside `8800`, 1 writer in Track core): Stages 1-3 (`notes/T-5472-s1..s3.md`, `runs_join` clash resolved in `s1`, ~-2.6k..-3.15k).
4. **`T-5484`** (`notes/T-5484.md`, reconciled to `b71f85ab5`, Anita Option A preserving `LOS1` + drop 300 m stand-in, `>= -800L`) -> flip `checks/track-rules.mjs` to `--enforce`.
5. **`T-5486`** (`notes/T-5486.md`, keep detour/crossover offer + `R30`) + **`T-5475` S1** (`notes/T-5475.md`) -> **`T-5475` S2** (`notes/T-5475-s2.md`).
6. **Track Rust cleanup tail (all mapped in `notes/rust-tail-prep.md` & `notes/T-5423-rust-prep.md`, plus `T-5511` `capacity.rs`):**
   - Worker 1: `T-5496` Rust half + `T-5442` Remove track R1 (`oneway.rs`/`links.rs`).
   - Worker 2 (parallel with Worker 1): `T-5498` P5 + `T-5499` P19-20 (`route_search.rs`/`conns.rs`/`lines.rs`).
   - Worker 3 (solo, after `T-5472`/`T-5484`): `T-5501` Rust half (retire dead `purpose.rs`/runtime keeping save decode).
   - `T-5423` Rust Batch 2 (`notes/T-5423-rust-prep.md`), `T-5511` (`capacity.rs` 12/11), last `map/ -> ui/` import (`ui/trackPrice.ts` + `snapshot.rs:664`), and follow-up UX task for `Add a track` laying turnbacks when doubling built single track.

### Lane 2 — App / Workers / UI
- **Queued / traced (`notes/`):** `notes/T-4442-apply-plan.md` + `notes/T-4442-retime-plan.md` + `T-5506` (wait on `T-5414`); `T-5513` (`notes/T-5513.md`, waits `a-2026-12-06-6`); `T-5520` (`notes/T-5520.md`, waits `a-2026-12-06-8`).
- **Holding for Anita's OK:** `.tw-trees/belgrade-pool-balance` (`T-5504`, `a-2026-12-06-1`, ready to land on OK).
- **Held post-cleanup:** `T-5464` (`lineBands.ts`), `T-5382` Stages 3-5 (opt-in ghosting), `save/upgrade/` refactor skipped before v0.5.

### Lane 3 — Checks / Benches / Specs
- **`T-5270`** preliminary pass DONE (`notes/T-5270-prelim.md`; final post-freeze pass before v0.5 ship).
- **Daily/ops (`12:16-12:17 UTC`):** `requests.py` sorted 115/119 new reports (`253` groups, `4` unassigned); `check_resources.py` flagged `11/49` (`OVER`: `r2/anitamaps` 14.9/10 GB, `pages/repo` 1.1/1.0 GB; `MISSING`: `google/Google sign-in`, `city packs`; `HIGH`: `traffic out` 52.3%, `biggest account` 90.7/128 MB).

## Landed this session (`2026-12-06 10:37-13:09 UTC` — 14 commits)
- `180963b10` `T-5490`/`T-4442`/`T-5423` reconciled prep notes against `T-5414` (`t5490-t4442-reconcile`, Opus)
- `80aa05362` **`T-5519`** fixed Japan real-track snapping fetch caching/retry (`c384`, Opus R1 + Neon R2/R3; archived)
- `df4a2875b` `T-4442` `notes/T-4442-apply-plan.md`; `b9593e41c` `T-5511` `notes/T-5511.md`; `39f7a858d` `T-5513` `notes/T-5513.md`; `10a2c3f08` `T-5520` `notes/T-5520.md`
- `7eb1e5057` **`T-5510`** fixed 5 master `smoke.mjs` failures (`trackBuild.ts:17` `?.`, `t133`/`t144` fresh `net` objects, `t3192` multi-chunk, `vite.config.ts` `/packs/outlines/`, `smoke.mjs` `4510.3 km`; archived)
- `93cb60379` **`T-3457`** renamed 15 `smoke.mjs` checks descriptively & refreshed `INDEX.md` (`boot-smoke` ok; archived, removed stale `checks-slim-s2`)
- `3622775f9` **`T-5512`** stacked top-centre HUD bars + `.demand-stopped-note` in `.map-top-center` (`c382`, Opus PASS + Hydrogen R2 trimmed `style.css`; archived)
- `08a5a2c52` **`T-5515`** clarified 6 mode fare multiplier tooltips apply above base fare (`en.json`/`context.json`, archived)
- `70fc1d4d5` **`T-5514`** shared `cellLegs.ts` + same-zone 1 km empty-cell snap in `tripView.ts` (`c383`, Opus R1 fail -> Neon R2 `decisions +3`; archived)
- `0b9d0c58c` **`T-5516`** removed dead `t1964-station-joints.mjs` & wired `t5495-clock-msg-table.mjs` into `smoke.mjs` (Hydrogen, archived)
- `1361be56e` **`T-5517`** (`notes/T-5517.md`, closed unreproducible) & `766b98328` **`T-5518`** (`notes/T-5518.md`, closed fixed post-`T-5494`; `requests-sort-1206` updated `board-requests.json`)
- *Prior sessions (`03:39-10:35 UTC`, 26 commits):* see `notes/handoff-log.md`.

## Her words (2026-12-05 — tonight's calls)
- **`T-5414` rulings (`notes/T-5414-rulings.md`):** Q1 2-platform single-track end -> define validity by actual reachability (Y-split is effectively a crossover); Q2 25.6 tph Regular limit fine; Q3 17-18 s split-vs-anchor gap NOT acceptable (trace & fix underlying difference, don't call it "1% error"); Q4 express vs local 300 s vs 120 s fine.
- **`T-5494`:** Approved 700 ms (~11 game min at top speed) edit-to-hold gap; Stage 3 now landed & archived.
- **Workflow (`docs/orchestrator.md` line 87):** Every `RECONSIDER WORKFLOW + NOTIFY ANITA` ping must make the orchestrator reconsider workflow/tooling and report what triggered it, what workflow change to consider, and what was changed. Approved guarded worker `git rm`, `--review` + post-landing retry reset, and sharper file-overlap briefs.

## Only a person knows
- **Active daemons/jobs in outgoing session (`93896990-ff94-435e-a3c1-492eda54f24c`):** `serve.py` (`8800`, HTTP 200), `reserve_cores.ps1`, `t5414-neon-review` (`gemini_audit.py` on `strict-cycle-option-a`), `snap-real-japan-r2` (`T-5519` Neon on `snap-real-japan`). Do NOT kill outgoing Antigravity tab `93896990` until those 2 jobs finish!
- **Uncommitted on purpose:** `TODO.md` (hers), `notes/asks-log.jsonl`, `notes/board-live.json`, `notes/orch-messages.jsonl`, `changelog/roadmap.json`, `.claude/settings.json`, `app/src/game/{market-rows,registry,zone-aliases,zone-names}.json`, `pipeline/{world_plan,borders}.json`, `notes/T-4214.md` (old pre-existing diff). Keep Spain backup `pre-T4659/20261130-032912`.
- **Parked post-0.5 trees:** `busmerge-subzones`, `diagram-water-cache`, `mode-filtering-fixes`, `ofm-tile-style-cache`.
