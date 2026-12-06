# Orchestrator handoff, trainworld

Orchestrator: session cefcf48e-8f42-4c67-8aa3-78fe7d09fab4, name gemini-orch
Updated: 2026-12-06 14:17 UTC. Master at `a7d2cef99` (47 landings in 2026-12-06 UTC; gross decisions `+401/-619` net `-218`, gross lines `+2,877/-3,274` net `-397`; `landing.lock` free, no mid-flight landing); `8800` at `d7072243` (34 commits behind master; `rebuildq.py run` unpaused & rebuilding `t4686-ph-build` -> `t4686-ph-succ` -> `t4659-es` Spain so `8800` can rebuild cleanly once packs freeze). Diary: `notes/handoff-log.md`. Current knobs: `docs/orchestrator.md` "Current settings". Watchdog **ENABLED** (`T-5308`).

## Immediate first steps for incoming successor
1. **Verify `landing.lock` free**, claim `Orchestrator:`, clear `Previous:` (keep tab `158a3dd5` alive until `t4442-retime-opt`, `t3872-panama-water`, and `rebuildq.py run` finish; tab `93896990` still hosts `serve.py` and `reserve_cores.ps1`), run `tasks.py set --orchestrator "<id> (gemini-orch)"`, start `board/watch.py --session <id>`.
2. **Adopt active runs from `158a3dd5` (`2/5` agents + `rebuildq`):**
   - `t4442-retime-opt` (`T-4442`, Claude Opus on `.tw-trees/t4442-retime-opt`, started `14:05 UTC`; Carbon's cleanest non-colliding `sim/` slice: `world/settle.rs`, `timing.rs`, `world/load.rs`, `world/history.rs:460,468`, tests in `world_tests.rs`). Land right after `T-5414` (or keep ready).
   - `t3872-panama-water` (`T-3872`, Gemini Neon `--game nyc` on `.tw-trees/t3872-panama-water`, started `14:05 UTC`; thin land / Panama isthmus schematic water).
   - `rebuildq.py run` (`task-521`, started `14:02 UTC` after Anita approved unpausing; `t5056-ph-edit` done, now running `t4686-ph-build` -> `t4686-ph-succ` -> `t4659-es` Madrid/Barcelona). Once Spain & Philippines finish & freeze cleanly, run `snap8800.py <master>` to bring `8800` current!
3. **IMMEDIATE PRIORITY — Anita APPROVED Exit A for `T-5414` (`"yeah lets do exit A"`, 14:16 UTC)!**
   - **What happened:** `t5414-gate-run` (`r-a18ad3cf`, 7 min) applied `fleet_tests.rs` `a.set_load_level(0)` (passed!) + `timing/tests.rs` `(12, 9)->(12, 10)` and hard-stopped on 5 failures (`1577 passed, 5 failed`): `#1` `timing/tests.rs` `(12, 10)` still failed `run 1`; `#2–#5` (`gap_pass_tests`, 2 `timing/tests.rs`, `transition_tests`) broke from run #37's uncommitted `capacity.rs`/`validate.rs` review edits.
   - **Execute Exit A immediately:**
     1. In `.tw-trees/strict-cycle-option-a`, revert run #37's uncommitted edits back to Stage F's committed green `1,582/1,582` state (`HEAD`), keeping ONLY `fleet_tests.rs` `a.set_load_level(0)` (use a 1-shot worker with `--anita-ok "Anita: yeah lets do exit A"` or apply cleanly).
     2. Run `agent_cargo.py test` + `agent_cargo.py check` + `agent_cargo.py wasm` + NYC figure diff (`artifacts/trainworld/scratch/t5414-nyc.net` already extracted!).
     3. Land `T-5414` (`--change feature --max-branches 75` + `--branches-why` if needed for the 2 flags), report the NYC figure diff to Anita, and immediately file the 2 Gemini review bugs (`capacity.rs:485` arrival stub rails, `validate.rs:432` `runs_join` track-key check) + 3 test follow-ups (`tracksel`, `timing` run-1, `nudge`) as separate `[P1]` tasks on master!
     4. Unblock Lane 1 (`T-5490` -> `T-5472` -> `T-5484`) and land `t4442-retime-opt` right after `T-5414`.
4. **Bookkeeping & zero old asks:** All 10 asks (`a-2026-12-06-1`..`10`) and all strings (`T-5515`, `T-5513`, `T-5511`) were answered/acknowledged by Anita (`0` open in `asks.json`)! Uncommitted clean updates in main tree: `DECISIONS.md`, `TASKS.md`, `ARCHIVE.md`, `changelog/next.json`, `notes/asks.json`, `notes/handoff.md`, `notes/{landings,launches,line-counts,task-history}.jsonl` — commit folded bookkeeping at end of next round (avoiding `Only a person knows` files).

## Playtest scoreboard (Anita 12-06 step-back)
- Waiting fixes (`T-5126`, `T-5127`, `T-5265`, `T-5278`, `T-5348`, `T-5349`, `T-5401`, `T-5443`): **0 of 8 confirmed fixed by Anita yet** (awaiting `T-5523` agent pre-check + first post-`T-5414` `8800` playtest); new bugs: —.

## Next (3-lane parallel runway — Anita 12-06 step-back: stable point first, target 3 / floor 2)

### Lane 1 — Track core (strictly 1 writer; stable point BEFORE `T-5490` -> `T-5472` -> `T-5484`)
1. **Land `T-5414` Exit A** (`1,582/0` pass, checking `t5414_option_a_real_saves`), then **land `T-4442` Stage 6** (`t4442-retime-opt`, Gemini audit `PASS`, checking NYC figures), then **bring `8800` current** as soon as `rebuildq` packs allow.
2. **Stable-point Track core fixes (in sequence, 1 writer):** Exit A follow-ups (2 review bugs `capacity.rs:485` + `validate.rs:432`/`invariants.rs:123`; 3 test follow-ups `tracksel`, `timing` run-1, `nudge`; plus `demand_mem` Option A mend), then **`T-5496`**, **`T-5498`**, **`T-5499`**, **`T-5511`**.
3. **Verify 8 pending fixes (`T-5523`)** (`T-5126`, `T-5127`, `T-5265`, `T-5278`, `T-5348`, `T-5349`, `T-5401`, `T-5443`) with read screenshots before asking Anita to confirm, followed by 1–2 batched sweep-and-fix rounds.
4. **Refactor chain (after stable point — GUARD AGAINST `T-5414`-STYLE GRIND per Fable/Anita 12-06):** Run a 1-run blast-radius failure-grouping triage BEFORE any fix loop on `T-5472` and `T-5484`, land `T-5472` in separate small stages (`s1`/`s2`/`s3`), enforce the 6-run cap, and file non-blocking review findings separately on master. Sequence: **`T-5490`** (switch invariants I1–I4 on in shared test helpers first, timed once; consolidate helpers; migrate/delete — never loosen — pinning/forbidden-layout and `set_auto_crossovers(false)` tests) -> **`T-5472`** Stages 1–3 -> **`T-5484`** (unblocked by `T-5522`) -> **`T-5522` pick (`a-2026-12-06-12`)** -> **`T-5486`** + **`T-5475`** S1/S2. (Plus `T-5501`, `T-5506`, `T-5423` Batch 2, `T-5442` R1.)

### Lane 2 — Stable-point supporting work & Map/UI
- **Running:** `t3872-panama-verify` (`T-3872`), `t5521-track-rules-spec` (`T-5521` docs-only single track spec), `t5522-stable-track-refs` (`T-5522` read-only design look before `T-5484`).
- **`T-5504`** (`66f3f155d` landed): needs 1 pinned 4c `bench_hold` `perf_bench` verify (Belgrade + NYC) once `rebuildq` clears, then archive `T-5504`.
- **`T-5520`** (`notes/T-5520.md`): Option A (log share cap; `shonei-server` currently has uncommitted `T-5214` edits).
- **Held post-cleanup:** `T-5464`, `T-5382` Stages 3–5, `save/upgrade/` refactor.

### Lane 3 — Checks / Benches / Specs
- **`T-1992`:** Run cold `zone_outlines.py --jobs 4` bench orchestrator-side once heavy runs clear (worker python allowlist blocks `cores.py`/`pipeline/`).
- **`T-5059`:** 5 non-IND/CAN `plan_edit.py` dry-runs (`BLR`, `EGY`, `IDN-ktt`, `RUS-pls`, `COL`) ran cleanly (`RUS-pls` drops `hull 0.74 -> 0.13` across Arctic islands); 9 `state.pkl` lookups remain orchestrator-side.
- **`T-5270`:** Final post-freeze pass before v0.5 ship.

## Landed this session (`2026-12-06 12:55-14:16 UTC` — 10 commits)
- `a7d2cef99` **`retry-hard-cap-6`** 6-run / 6-h hard retry ceiling requiring `--anita-ok` in `tasks.py` (`20/20` unit tests)
- `66f3f155d` **`T-5504`** Belgrade station-based share + Auto working-memory budget + Option (b) conservative first-load cap (left open for 1 `perf_bench`)
- `a60a45873` **`T-5511`** app half: `tphRow` rounding + held-train wording (`c386`, 15 locales, Anita text ack'd; left open for Rust `capacity.rs`)
- `ac201ea5f` **`play-cap-3-10`** soft-3 / hard-10 `play.mjs` call cap per worker run (`2/2` unit tests)
- `f97021015` **`fix-retry-left-reset`** partial `--left` landings no longer reset open task retry/hour counts (`14/14` unit tests)
- `ba2879ae2` **`T-5513`** CapsLock `keepPlacing` `say()` notice, muted off chip, typing focus guard (`c385`, 15 locales, archived, Anita ack'd)
- `2260f4011` **`T-2511`** diagram sea fallback investigation notes (`notes/T-2511.md`)
- `86e1cc61d` folded orchestrator bookkeeping + `notes/T-5472-s1.md` `runs_join` conflict fix
- `180963b10` reconciled `T-5490`/`T-4442`/`T-5423`/rust-tail prep notes against `T-5414` (`t5490-t4442-reconcile`, Opus)
- `80aa05362` **`T-5519`** Japan real-track snapping fetch retry/caching fixes (`c384`, archived)
- Archived **`T-5505`** (Anita chose Option A exact one-by-one for legacy save conversion).

## Her words (2026-12-06 — recorded in `DECISIONS.md`)
- **`T-5504`:** Speed-vs-memory trade-offs fold into `Cores: Auto` vs manual `Cores`; Option (b) conservative low-memory on unmeasured first load.
- **`T-5505`:** Keep Option A exact one-by-one `lowerOverCap` for one-time legacy save conversion.
- **`T-5414`:** Refuse throat drag; 0.1% curve merge fine; timing test `(12, 9)` bump fine; wants to land `T-5414` cleanly and file remaining fixes separately rather than grinding 37 runs.
- **`T-5490`:** Consolidate helpers first, then migrate ~50 legacy `set_auto_crossovers(false)` tests to `true` and delete redundant ones.
- **Process:** `--left` never resets task retry counts; hard retry ceiling at **6 runs / 6 h** (no file-count cap); `play.mjs` cap **3 soft / 10 hard** per worker; skip codifying vague test-assertion audits; always show rendered plain English for string reviews (never raw ICU `{select, ...}` syntax); unpause `rebuildq` to fix packs cleanly for `8800`.

## Only a person knows
- **Active jobs in outgoing tab `158a3dd5-c914-4c67-8aa3-78fe7d09fab4`:** `t4442-retime-opt`, `t3872-panama-water`, `rebuildq.py run` (`task-521`). Tab `93896990` still hosts `serve.py` (`8800`) and `reserve_cores.ps1`. Do NOT kill those tabs while jobs run!
- **Uncommitted on purpose:** `TODO.md` (hers), `notes/asks-log.jsonl`, `notes/board-live.json`, `notes/orch-messages.jsonl`, `changelog/roadmap.json`, `.claude/settings.json`, `app/src/game/{market-rows,registry,zone-aliases,zone-names}.json`, `pipeline/{world_plan,borders}.json`, `notes/T-4214.md`. Keep Spain backup `pre-T4659/20261130-032912`.
- **Parked post-0.5 trees:** `busmerge-subzones`, `diagram-water-cache`, `mode-filtering-fixes`, `ofm-tile-style-cache`.
