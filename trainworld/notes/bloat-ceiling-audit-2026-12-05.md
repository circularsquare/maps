## Bloat and deletion-ceiling audit: sim/track, app, tools, checks (read-only)

**Short answer for Anita:** For sim production code, 10-12k is about the right size for v0.5. The planned stages remove 5-7k non-test sim lines, which is 10-14% of the +49.6k growth. Most of that growth is real features (timetables, incremental caches, per-track records, waypoints, bus lanes), and deleting it would remove behaviour. As a whole-repo target, 10-12k is too small. The cheap lines are in tests, `checks/` and agent tooling. A realistic v0.5 total is **about 40k** (planned 10-12k plus a Phase 2 of 28-43k). After 0.5, the single-rail work (T-5489, T-5481) adds 14-21k more.

**How I counted:** line counts come from grep over the working tree. The tree matches master exactly: 96,276 non-test lines, the same as the `9834fe3c8` row in `notes/line-counts.jsonl`. The baseline is `.tw-trees/hotfix-0472`, which is `6692949a3` plus 13 cherry-picks. It has 46,682 lines against the 46,845 recorded, so it is 0.3% off.

### 1. sim/track non-test by subsystem (46,682 → 96,276, +49,594)

| Subsystem | Then | Now | Growth | Main files now |
|---|---|---|---|---|
| Line routing, stops, cycles, turnbacks, twins | 3,576 | 17,697 | **+14,121** | wasm/crossovers 2,869, lines 1,612, net/paths 1,568, perdir 1,199, platforms 1,151, route_search 872, net/cycle 770, runs 680, platpic 644 |
| Service, timing, timetables, capacity, boarding | 10,990 | 19,940 | +8,950 | capacity 2,751, boarding 2,828, service 3,455, timing 1,601, gap_pass 1,414, wasm/service 1,338 |
| Drawing and edit tools (wasm API) | 6,214 | 14,116 | +7,902 | wasm/route 2,725, rebuild 1,992, links 1,507, edits 1,426, draw 1,335, stroke 936 |
| Stations, platforms, spread | 1,902 | 9,071 | +7,169 | net/spread 1,922, wasm/stations 1,764, net/stations 1,389, wedge 874, overtake 769 |
| Track model and geometry | 7,933 | 14,172 | +6,239 | net.rs 1,673, compile 1,222, cost 1,158, store 1,050, ways 687 + bundle_ways 293, conns 681 |
| Bus, ferry, money, save, misc | 9,395 | 12,721 | +3,326 | save/ 4,334, kept 1,362, bus 1,513 |
| World, edit pipeline, API shell | 6,672 | 8,559 | +1,887 | world/ 6,027, snapshot 745 |

Caveat: the old `wasm.rs` (2,690 lines) was split up across the first four rows. That makes the World row's growth look smaller and the others look bigger, by up to about 2.7k in total.

- **About 4.4k of the "96k non-test" is actually test code.** It sits in inline `mod tests` blocks and `#[cfg(test)]` helpers inside production files, for example `wasm/buildings.rs:158-505`, `spacing.rs:384-720`, `cost.rs:798-1158`, `wasm/demand.rs:224-496` and `daily.rs:345-600`. The honest production figure is about 91.9k.
- **Accidental complexity beyond the plan:**
  - `wasm/crossovers.rs` has six `run_line_turnbacks*` entry points (1888-1919). It also has offer, reconstruct and clean-up machinery (1573-1837, 2253-2343, 2606-2843), and a separate detour offer in `wasm/detour.rs`.
  - The old `exact` stop flag is still read in 28 non-test files, alongside `runs.rs` Pinned/Auto.
  - `wasm/route.rs` carries piece-level end pairing (`bundle_ends` 2115, `pair_route_ends` 1984, `drawn_tail_merge` 682, `drawn_crossover` 287). That is about 1.7k lines that only exist because a piece is a bundle of tracks.
  - Two rules work out which way track runs: `ways.rs` and `bundle_ways.rs`.
  - `net/conns.rs` keeps an `Auto` fallback for junctions that were never converted.
  - `save/decode.rs:56-1289` is one 1,234-line function. It should be split up, but that removes few lines.
- **Legacy compatibility:** about 2.3k lines. This covers `legacy.rs` (511), the TWT4-6 old-format reader (`decode.rs:1322`), the Equirect and Lcc frames with `save/frame.rs` (165), the LPF1 and LTW1 branches, `migrate_runs.rs` (186), and `names.rs`, which tidies names on every load.

### 2. sim/track tests (26,138 → 63,435, +37,297)

There are 1,621 tests, and 644 of them (40%) are named after a ticket.

| Domain | Lines | Share | Cut in v0.5 | Cut after 0.5 |
|---|---|---|---|---|
| Geometry, stations, track edits (spread 2,863, offset 2,341, conns 1,195, lanes 1,167, trackflip 997, anchor 899) | 24,864 | 39% | −4.2k to −6.2k: T-5490's −1.2k, plus folding ticket pins into I3/I5 property tests | −5k to −7k with T-5489 and T-5481 |
| Routing, stops, cycles (exact 2,435, twin 1,339, oneleg 1,110, branch 855, vias 791) | 13,753 | 22% | −5k to −6k, mostly deleted along with T-5472, T-5484 and T-5476 | — |
| Service, capacity, boarding, timing, world (`tests.rs` 2,484) | 13,471 | 21% | −0.5k to −1k (shared fixtures) | — |
| Crossovers, turnbacks, loops | 5,439 | 9% | −1.2k to −1.8k with T-5486 | — |
| Save, frames, bus, ferry, tram | 5,908 | 9% | −0.8k only if old saves are cut | — |

The v0.5 total is −10.9k to −15.8k. About 5.3k of that is already in the plan (T-5490, twin, exact, perdir). One caution: the T-5423 Stage 1 agent found that the ticket files test different scenarios. So the order is invariant first: write the property test, then delete the pins it covers.

### 3. app, tools, checks

| Area | Then → now | Finding |
|---|---|---|
| `checks/old/` | 9,076 lines in 72 files | Retired scripts that count nowhere. **Delete them all.** |
| `checks/t####-*` | 315 scripts, about 49.7k lines | 15 are in smoke. 72 have run at most twice since 10-30. 230 were last committed before 11-20, so before save levels 70-72. T-3457 already listed 31 as obsolete. |
| tools/ | 13,848 → 26,941 | Duplicate launchers: `claude_agent.py` (672), `gemini_agent.py` (543), `agy_session.py` (319). Two audits: `claude_audit` and `gemini_audit`. Two successor tools: `next_orchestrator` and `next_gemini_orch`. Three agent play/read APIs: `mcp_server.mjs` (484), `claude_play.py` (358), `checks/lib/reads.mjs`. Plus `app/src/game/bridge.ts` (833), which ships in the game. |
| app/workers | 33,736 → 41,400 | The demand worker files grew 14,454 → 18,629 when two big files became 37. That looks like split overhead, but I can't prove it, so I'd audit it rather than set a number. |
| app/game | `complexes.ts` (192), `buildings.ts` (249) | These are second copies of the rules in `complexes.rs` and `building.rs`. The header of `complexes.rs` says so. |
| app/map | 52.0k → 64.2k | Mostly features and speed work. Station and platform geometry is still worked out in TypeScript (`stationGeometry.ts` 895, `terminalBays.ts` 463, `stopCircleLayout.ts` 309), against rule R37. |

### 4. Recommended Phase 2, beyond the planned 10-12k

Ranked by lines deleted per unit of risk:

| # | Item | Lines | Risk | When |
|---|---|---|---|---|
| 1 | Delete `checks/old/` | −9.1k | none | v0.5 |
| 2 | Test-only code in sim production files (`wasm/crossings.rs:475-714` double_up, `legacy.rs:144-200`, `save/encode.rs:50-66` plus `old_body`, `gap_pass.rs:931-972`), and `checks/_tmp_t5222.mjs` | −0.5k | none | v0.5 |
| 3 | Prune stale ticket checks, starting with T-3457's list | −8k to −15k | low | v0.5 |
| 4 | Sim test folds beyond the plan | −5.6k to −10.5k | low to medium | v0.5, after each stage lands |
| 5 | Fold the agent tooling to one launcher, one audit, one play API | −1k to −2k | low | v0.5 (orchestrator's call) |
| 6 | Read complexes and building members from the sim | −0.3k | low to medium | v0.5 |
| 7 | **Widen T-5486 to delete the crossover offer path** in sim, app (`crossoverOffer.ts`) and the worker | −1.5k to −1.9k non-test, −1.2k tests | medium | v0.5, **her word** |
| 8 | **Stop loading old saves in the game; convert them with `tools/convert_legacy_saves.mjs`** | −1.5k to −2.5k non-test, −0.8k tests | medium | v0.5 or later, **her word** |
| 9 | T-5489 single-rail primitives (route.rs end pairing, ways/bundle_ways, corridor, conns fallback) | −5k to −8k non-test, −5k to −7k tests | high | after 0.5 |
| 10 | T-5481 PlatformAt Slot/On as one model | −1.5k to −2.5k, −1k tests | high | after 0.5 |
| 11 | Station geometry worked out by the sim (R37 for stations) | −1k to −1.5k | medium | after 0.5 |
| 12 | Replace the derived-edge layer (`derived.rs`) with plain track splits | −0.5k to −1k | medium | after 0.5, with T-5489 |

**Target:** v0.5 should aim for about 40k in total: the planned 10-12k plus about 30k from items 1-8 (28-43k). That would bring sim production code to about 85-88k. Moving the inline tests out of production files would bring the reported figure down another 3.9k. The tests would drop to about 50k. After 0.5, items 9-12 remove another 14-21k.

VERDICT (sim/track production scope of the roadmap): PASS. 10-12k fits the v0.5 risk budget, since most of the growth is features.
VERDICT (tests, checks, tools scope): FAIL. Leaves about 25-35k of low-risk deletions unplanned.
VERDICT: FAIL — 10-12k is not ambitious enough as a whole-repo target; aim for about 40k in v0.5 and 14-21k more after 0.5.

**For Anita (via the orchestrator)**

Questions
- Remove the crossover offer prompt when a line's own edit leaves it with a long detour, and rely on the automatic crossover proposer instead (track-rules D1 and R34)? I'd say yes: it deletes about 1.5-1.9k lines and the rules already describe it.
- Stop loading pre-rework saves (TWT4-6 format, old frames, LPF1/LTW1) inside the game, and convert them with a separate tool instead? I'd do it for v0.5: about 2.3-3.3k lines, and her rule says keeping old saves loading is a nicety.

Read-only audit: no files edited, no commands run, 0 benchmark runs, 0 minutes of game checks.
