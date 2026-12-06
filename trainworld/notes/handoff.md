# Orchestrator handoff, trainworld

Orchestrator: session 4d8ecf2d-6c05-46f1-b797-ca0d61dd651c, name gemini-orch
Previous: session 4d8ecf2d-6c05-46f1-b797-ca0d61dd651c, name gemini-orch
Updated: 2026-12-06 23:16 UTC (18:16 local). Master at `40f15a91c` (93 landings in 2026-12-06 UTC; `landing.lock` free, WASM current, **0 mid-flight landings** — successor may clear `Previous:` immediately); `8800` at `512ca4db` (HTTP 200; complete stable point live; 5 commits behind master — swap `8800` once `T-5540` lands so Anita gets `T-5536` + `T-5540` `I0` fix + `T-5541` + `T-5542`!). Diary: `notes/handoff-log.md`. Current knobs: `docs/orchestrator.md` "Current settings" (`CYCLE_AT = 450_000`). Watchdog **ENABLED** (`T-5308`).

## Immediate first steps for incoming successor
1. **Claim board accurately (verbatim UUID from `SessionStart`):** Update `Orchestrator:` above, clear `Previous:` (0 mid-flight landings, `landing.lock` free), run `venv\Scripts\python.exe trainworld/tools/tasks.py set --orchestrator "<id> (gemini-orch)"`, and start `board/watch.py --session <id>`.
2. **Adopt 3 running agents (keep outgoing tab `4d8ecf2d` open until their reports land in `notes/agent-reports/` and `artifacts/trainworld/claude-reviews/`):**
   - **`t5540-fix` (Gemini Neon, tree `t5540-i0-dead-derived`, `T-5540`):** Addressing Claude Opus's `FAIL` review (`artifacts/trainworld/claude-reviews/t5540-i0-dead-derived-opus-review.md` — fixing the real `lines_touched` run-1 gap directly instead of `services_begin` scan + removing unconditional `svc_live` hot-path overhead + non-vacuous test). When done: verify `1,596+/0` Rust tests + `t5531` + `branch-delta`, land with `--task T-5540` (closing `T-5540`; note `trainworld/notes/T-5540.md` is currently untracked in main tree — check/remove or reconcile before fast-forward if needed), and optionally rebuild `8800` (`snap8800.py <master> --live --broken-packs`) so Anita has `T-5540` + `T-5541` + `T-5542`!
   - **`t5539-border-slice` (Gemini Neon, tree `t5539-border-slice`, `T-5539`):** Coding Anita-approved border-commuter slice for job-magnet hubs (solve-only first, Monaco stays in Nice, with Carbon v2's `named` 20x guard + `0.5 * o_g` cumulative feeder cap; zero solves). When done: run `cargo test --manifest-path .tw-trees/t5539-border-slice/trainworld/sim/Cargo.toml --features demand --bin joint_gravity`, run **Claude Opus adversarial review** (`claude_audit.py --tree t5539-border-slice --model opus`), then land closing `T-5539`!
   - **`t5544-fable-plan` (Fable / Claude Opus, `--review` -> `artifacts/trainworld/claude-reviews/t5544-fable-plan.md`):** Writing the unified helper blueprint for `T-5544` (preserving `TrackRec::off` & `TrackEase` across all 4 Rust holdover sites in `notes/T-5544.md`: `wasm/rebuild.rs`, `loops.rs`, `passing.rs`, `wasm/flyover.rs`, plus `app/src/game/oneTrack.ts:68`). When done: check verdict (have Carbon review if it proposes any major architectural shift), present briefly to Anita, then launch Gemini Neon on `T-5544` as soon as `T-5540` lands!
3. **Resume `T-5490` cleanly after `T-5540` + `T-5544` land:**
   - Tree `.tw-trees/t5490-i14-helpers` is parked cleanly at Fable Stop Rule #8 (`1,439/153` across 7 exact causes in `.tw-trees/t5490-i14-helpers/trainworld/notes/T-5490.md`).
   - `T-5540` kills Cause #2 (2 `I0` tests) and `T-5544` kills Cause #1 (16 `I3` rebuild tests). Remaining causes in `T-5490` Step 1: Cause #3 (9 `I2` pinned first-stop tests), Cause #4 (1 `I2` `delete_station_track` at node station), Cause #5 (18 `I1` crossover-less test fixtures), Cause #6 (106 raw `Op::Edge` test fixtures), Cause #7 (1 numeric side test). Finish Step 1 -> Opus review -> land Step 1, then run Steps 2–3 (`wasm/tests/util.rs` + Bucket A deletes) as Pass B!
4. **Right after `T-5490` lands, start `T-5472` (S1+S2 -> S3a) -> `T-5484` (C1 -> C2) -> `T-5537` (Stage 3b):**
   - Fable ALREADY settled all 3 `T-5472` open points in `artifacts/trainworld/claude-reviews/t5472-s2-open-points-fable.md`: fold validators into `check_route_with` and drop `check_route_back` in S2; realistic net line gates **`S1 -150`, `S2 -350` (with S1), `S3a -130`, union `-480`**; drop load-time `straighten_legs` in S3b (`T-5537`). Pass that file in `T-5472`'s brief!
   - Also queued `{after:T-5472}`: `T-5543` (`[P2]` expand `R27` so trains can reverse right past a switch on two-way track).

## Playtest scoreboard (Anita 12-06 17:33–17:46 on `8800` `512ca4db`)
- **Confirmed good:** Edit speed feels fast (`T-5278` / `T-5442`), track removal seems fine (`T-5496`).
- **New bugs hit & acted on:**
  - `I0` dead derived IDs (`x29` on 6 IDs) + `I3 (preview)` 30–79 cm -> `T-5540` (fix in flight) & `T-5544` (Fable blueprint in flight).
  - Double-click 5 m alert -> **FIXED & LANDED** (`T-5541`, `0c0d83cd0`, `c390`).
  - Finicky single-track selection for two-way -> **FIXED & LANDED** (`T-5542`, `40f15a91c`, `c391` — All/One track toggle, `Ctrl`-click, Shift-click span).
  - Reversing right past a switch on two-way track -> filed `T-5543` `{after:T-5472}`.
- **Pending strings awaiting Anita text-ack:** `T-5541` (`Add point` hover) and `T-5542` (`Hold Ctrl to select all/one track`, `Ctrl+click to select one/all tracks`). **0 open asks in `asks.json`!**

## Key landings this session (`fdad5d6a4 -> 40f15a91c`, 10 commits)
- `40f15a91c` **`T-5542`** (`c391`, Select bar All/One track toggle, Ctrl-click single track, Shift-click single-track span; NYC verified).
- `0c0d83cd0` **`T-5541`** (`c390`, stop double-click bend-point split & 5 m alert; `decisions -8`, NYC verified).
- `f6e407e97` **`T-5538`** (cross-unit commute rescale `K_h` + parked-pack guard, unified `longhaul.json`/`borders.py`/`intercity.rs`/`marketRule.ts` with `OnceLock` legacy fallback, `FI|RU = 0`, NE `--touching`; WASM rebuilt, `t1148-market-rule.mjs` PASS `5.9e-8`).
- `2aa989b2f` **`T-5536`** (`c389`, preserve `end_wait` on moved headway lines, `cluster_key` includes `end_wait`, all-moved per-train `floor`; `decisions -4`, WASM rebuilt, `T-5536` archived).
- `9bbab9983` **`T-4053` Part A A2–A3** (opt-in near-line domestic taper `taper_km=0` default, US off, 5–10 km river-gap seams ramp; `10/10` bin tests, `17/17` `test_seams.py`, WASM rebuilt).
- `512ca4db9` **`T-5496` + `T-5442` R1 + `T-4358`** (Opus 9/9 PASS, `1,594/0`, `decisions +5`, WASM rebuilt, **`8800` swapped to `512ca4db`**).
- `6152c15a3` **`T-4053` Part B Step 1** (border commuting + hub jobs-vs-workers table in `notes/T-4053.md`).
- `1a9e7efab` + `7f5e7e93d` **`T-5524`** (all 47 deletions + K1–K11 applied across all docs; `T-5524` archived).
- `af82e09ff` **`t5472-t5484-fable-notes`** (folded Fable S3b & `T-5484` blueprints + filed `T-5537`).
- `bd0112e81` **`T-4053` Step A0** (f64 seamless precision, `cross::border` dedup, multi-region `seams.py`, WASM rebuilt).

## Her words (2026-12-06 evening — recorded in `DECISIONS.md`)
- **`T-5442` R1 money:** Deleting one track of a double track can go through and let cash go negative (matches 11-25 rule).
- **`T-4053` borders:** Approved published cross-border worker counts (border-commuter slice, solve-only first); leave Monaco inside Nice; set `FI|RU` commutes and long trips to `0`.
- **Scheduling (`T-5536`):** Keep scheduling by train count alongside headways (players want low-frequency count schedules like 1 train/day); keep the averaged fallback at rare boundary counts like `(11, 12)`; do NOT queue a headways-only rewrite.
- **Track edits & `R3`/`I3` (`T-5544`, `T-5541`, `T-5543`):** Do NOT re-center existing rails on track-count change (no `R3` exception — enforce `I3` strictly across `rebuild.rs`, `loops.rs`, `passing.rs`, `flyover.rs`); no auto-making 2-way on manual crossovers; double-clicking not adding a bend point is fine; expand `R27` after `T-5472` (`T-5543`) so trains can reverse right past a switch on two-way track.

## Only a person knows
- **Persistent external processes (do NOT kill):** `serve.py` (`8800`), `reserve_cores.ps1`, and `rebuildq.py run` (Kuwait `t4656-kw-w2` and Qatar `t4656-qa` FINISHED; currently running `t4823-kg`). Once `rebuildq` clears, run pinned 4c `perf_bench`/`edit_bench` for `T-5504`, `T-4442`, `T-5442`, plus `T-4053` Part A A1–A2 census fitting & combined Europe/Japan/China re-solve.
- **Uncommitted on purpose:** `TODO.md` (hers), `notes/T-5540.md` (lands with `t5540-i0-dead-derived` tree — check/remove main-tree copy before landing `t5540-i0-dead-derived`!), `notes/asks-log.jsonl`, `notes/board-live.json`, `notes/orch-messages.jsonl`, `changelog/roadmap.json`, `.claude/settings.json`, `app/src/game/{local-splits,market-rows,registry,zone-aliases,zone-names}.json`, `pipeline/{world_plan,borders}.json`, `notes/T-4214.md`.
- **Parked trees:** `t5490-i14-helpers` (Step 1 paused cleanly at Stop Rule #8 pending `T-5540` + `T-5544`), plus post-0.5 `busmerge-subzones`, `diagram-water-cache`, `mode-filtering-fixes`, `ofm-tile-style-cache`.
