# Docs review: architecture share (2026-12-24)

Files: SPEC.md, docs/architecture.md, code-map.md, code-tour.md, memory-breakdown.md, ops-checks.md, test-scenes.md,
code-health.md, localization.md, aws.md, changelog-style.md. All read in full. Scripts and their output:
`artifacts/trainworld/scratch/docs-review/architecture/` (`names.py` files named, `place.py` files named under the wrong
folder, `missing.py` source files the map leaves out, `syms.py` names no code has, `packs.py`).

## Summary

- **Size**: 374 KB. About **97 KB (26%) could go** without losing a rule: my estimate, section by section, in the cut plan
  (sizes before are measured, sizes after are judged from what is history, measurement or a second copy). About 20 KB of it
  moves to notes/ and isn't deleted.
- **Finds**: 24 wrong now (W), 5 contradictions (C), 5 said twice (D), 8 that shouldn't be there (S), 5 hard to use (H),
  2 design (X).
- **SPEC.md's top and sections 1 and 2** still describe the game. Three repairs: section 2 has no exception for trains
  held on screen (W4), the table leaves out two docs (H3), and "open" now points at nothing (W3).
- **code-map.md**: 2 files it names don't exist, and about 160 source files, plus the whole
  `board/` and `mcp/` folders, are missing from it (W5, W6).

## Wrong now, worst first

**W1. aws.md tells an agent to start AWS machines, and AWS is banned.** Line 5: "Paused (Anita, 2026-11-30): no AWS use at
all until she says otherwise" (DECISIONS.md line 775 agrees). Line 48, bold: "Timing runs go here by default (her 11-28):
perf_bench and edit_bench run on AWS, not after a quiet moment at home". Line 50: a daily task "starts it". Line 39: "use
the account now and then". An agent that greps "timing runs" gets line 48. `AwsDailyFuzz` is no longer a scheduled task
(looked up today). bench.py, guard.py and daily_fuzz.py contain no word about the pause, so nothing refuses a run.
Line 48 also contradicts trainworld/CLAUDE.md's testing table (benchmarks run at home under `bench_hold.ps1`).
Fix: delete lines 48 and 50 and the second half of 39.

**W2. How trips are split between demand workers is described the old way in three docs.** The default is split zones: each
zone and the market belongs to one or more solving workers, and any of them may solve any period (`SPLIT` is "plan" in
workers/exactSum.ts, `Holding` in workers/demandPlan.ts). Right in demand-runtime.md "Warm-up and the worker pool" and
memory-breakdown.md. Wrong in:
- architecture.md 573-575 "Worker i owns periods i, i + n, .... Every worker opens only the packs the game needs, each its
  own copy", and 580 "every pack it needs is open in every worker". True only under `?split=0`.
- SPEC.md 337-338 "a pool of demand workers that each own a fixed set of the five periods".
- code-tour.md 113 "hands a copy to each demand worker" and 126 "Each demand worker owns some of the day's five periods".
An agent adding per-zone state would put it in every worker, or look for a zone's figures by period.
Fix: one sentence in each, linking to demand-runtime.md.

**W3. SPEC.md's open questions are not open.** Line 11 says "Where it says **open**, ask Anita", but no section marks
anything **open**. Section 12 is the only list. Its two items, and other lines that read as undecided:

| Line | Says | Now |
|---|---|---|
| 438 | border factor fade (T-273) open | folded into T-1345 on 2026-10-26, a someday task (P4) |
| 438 | how commutes between zones are labelled (T-298) open | a filed someday task (P4) with a stated goal: "Inspectors keep commutes separate" |
| 433 | "Games synced between devices ... come later (T-988 to T-990)" | T-988 done 2026-10-26 (architecture.md 1228 describes it) |
| 433 | "sharing by link come later" | T-989 and T-990 dropped 2026-10-24 (Anita: not needed). Community has Copy link and `?share=` (ui-panels.md 1519, 1543) |
| 398 | M4: "sharing saves by link, accounts" ahead | accounts, cloud saves and Community exist |
| 384 | "Known gaps are open tasks (T-529, T-271, T-216)" | T-529 folded into T-634; T-271 and T-216 folded into T-1345 (P4) |
| 213 | "The data comes with the next rebuild" | 4,873 of 4,925 packs have it (`packs.py`: `everyday_kept` in the header) |

architecture.md has two more: 1305 "Later: sharing a game by link (T-989)" (dropped), and 54 "An idea for later: signals
simulated by clumps" (T-265, dropped 2026-12-21).
Fix: delete section 12, fix the lines above, and change line 11 to say open questions live in `asks.json` and the board.

**W4. "Trains do not block each other: two lines on one track pass through each other"** (architecture.md 41; SPEC.md 56
says the first half). On screen they do hold: `map/trainGuard.ts` keeps a faster train behind a slower one, makes trains
wait at flat crossings, and takes turns on single track. The timetable also moves trains (90 s gaps in `gap_pass.rs`,
waits at passing tracks in `overtake.rs`). An agent told of trains stopping behind each other would call it a bug.
Fix: "No signals: running times never depend on another train's position. The timetable spaces trains, and the map holds a
train back on screen only (`map/trainGuard.ts`)."

**W5. Files code-map.md names that are gone or elsewhere** (names.py, place.py; doc_lint reports the first two):
- 159 `everyday/drives.rs`: no such file. The folder has `selection.rs` and `zone_draw.rs`; the car drives are in
  `everyday.rs` and `intercity/drives.rs`.
- 384 `stationDraw.ts`: gone. Polygon drawing is `buildingDraw.ts`, already on line 373.
- 438-439 `bullet.ts`, `keys.ts`, `blurHold.ts` listed under src/ui/, and 447, 455 `exactRows.ts`, `stopRowGuess.ts`,
  `tripText.ts` under inspector/: all in `src/game/`.

**W6. What code-map.md leaves out.** `missing.py`, tests and checks/ not counted: about 64 app files, 49 sim files, 17
pipeline files, 28 tools files. Whole folders: **`mcp/`** (the play server, 1,770 lines; the map names only the thinner
`tools/mcp_server.mjs`), **`board/`** (Anita's board and `watch.py`), `sim/src/demand/api/`, `sim/src/track/net/spread/`, and
all of `sim/src/track/world/` but `remap.rs` (7,300 lines: apply, undo, load, settle). The files that hurt most, with
wording for the map taken from their own headers:
- `net/cycle.rs` (1,995): the full-cycle route search every rail line runs on; `net/propose.rs`: crossovers it could lay
- `runs.rs` (1,446): each run's stop list, the one writer of `stops`
- `wasm/polylines.rs` (1,513): every track's drawn geometry; `wasm/turns.rs` (1,381): where a line's crossovers come from
- `world/ops.rs`, `history.rs`, `settle.rs`, `load.rs`, `reroute.rs`, `impact.rs`: edit ops, undo and owed services,
  settling, load conversions, rerouting, which lines an edit affects
- `ends.rs`, `lateral.rs`, `net/corridor.rs`: how track ends meet, stored sideways offsets, one corridor across joints
- `stubturn.rs`, `shunt.rs`, `net/turn_end.rs`, `net/xo_room.rs`: reversing on one-way track, shunts, platforms a turn uses,
  room for a crossover
- `daily.rs`: exact daily departures; `invariants.rs` and `wasm/invariants.rs`: the runtime rule checks; `wasm/mend.rs`
- `map/networkLines.ts` (1,617), `networkStations.ts`, `networkEdges.ts`, `networkMarks.ts`, `networkTypes.ts`,
  `networkEval.ts`: what `network.ts` was split into; `trackStrokes.ts`, `bandConstants.ts`, `trafficBands.ts`, `strokeWidth.ts`
- `game/guide.ts` (tutorial), `modes.ts` (the list of transit modes), `crossings.ts`, `capacityKinds.ts`, `worldTotals.ts`
- `workers/railPolylines.ts`, `crowdRefusal.ts`, `clockInvariants.ts`, `clockPatchLines.ts`, `oneRead.ts`
- `demand/border_slice.rs`; `pipeline/border_fit.py`, `borders.py`, `run_report.py`; `tools/builder.py`,
  `worker_allowlist.py`, `goals.py`, `tell.py`; `tools/ops/nightly_backup.py`, `pack_integrity.py`
An agent on a line-routing task finds `gap.rs` and `route_search.rs` in the map, and not the router.

**W7. memory-breakdown.md's description of the aux worker is from before its own Stage 1.** Lines 44 and 66: it holds "a
commute copy of every open zone", "opens every zone the solves cover". Since T-5382 stage 1 it opens only zones on or near
screen or selected (`auxWanted`, demandClientPacks.ts), as the doc's own lines 134 and 319 say. Lines 95-101 and 127 say
the map is made "with no `maxTileCacheSize`"; `mapView.ts` 46 sets it (`map/tileCache.ts`). 134 names `holdersOf`, gone.
The bucket table and scorecard were measured before both. An agent would plan savings already made.

**W8. localization.md, languages.** 4-5: nine languages; the game has 16 (`LANGS`, `OFFERED` in i18n/intl.ts): add fr, ko,
ca, id, it, pl, ar. 170: "Offered languages are ... English, Japanese, Simplified and Traditional Chinese": all 16 are
offered. 160: `<html lang>` "(`en`, `ja`, `zh-Hans`, `zh-TW`)". Nothing says Arabic is right to left (`isRtl` in
intl.ts) or how a panel should handle that: the one missing rule here. Fix: link to `LANGS` and list none.

**W9. localization.md, who translates.** Line 215 (release sweep: one `brief.py --kind translate` job for all languages)
is what publish.md does. Lines 290-294 tell the orchestrator to run "passes 1 to 3 again ... before each deploy".
285-288 plan "15 units for three languages". Fix: the five passes are for a new language only; delete 284-288.

**W10. code-tour.md's sizes and four of its eight "odd things" are false.** Measured today against the doc:

| | Doc | Now |
|---|---|---|
| `sim/src/track` | 54,000 | 196,500 |
| `sim/src/demand` | 35,000 | 50,300 |
| `app/src/map` | 41,000 | 74,700 |
| `app/src/workers` | 23,500 | 46,300 |
| `pipeline/` | 41,000 | 64,800 |
| `tools/` | 10,000 | 53,900 |
| `checks/` | 52,000 | 32,800 |
| `sim/src/diagram.rs` | 1,000 | 5,100 |
| `demandClient.ts` | 5,400 | 826 |
| `world_plan.py` | 3,400 | 1,047 |

So odd things 1 (demandClient is a giant), 4 (the code map is full of task numbers) and 6 (world_plan is one very long
file) are gone. 61: "2,900 English strings with 12 other languages" is 3,958 and 15. 121: "The worker even waits until the
pointer rests" was removed (T-4463, architecture.md 179).

**W11. SPEC.md section 6, achievements** (292-301), against `game/achievements.ts`: "1,000 km long" is 5,000 km (`LONG_M`);
"seventeen firsts" are 18 listed (missing: a 3,000 km line in profit, a city at 50%, 100 hours played); "fourteen
countries" are 21 (`NATIONS`). ui-panels.md has 5,000 km right. Fix: cut to two lines and link to ui-panels.md "Achievements".

**W12. SPEC.md 154**: "car ownership $2.00 a trip plus $0.13 a km". The code has 2.1 and 0.1365 (`car_own_usd_trip`,
`car_own_usd_km` in demand/kernel.rs, T-1755); demand-plain.md is right.

**W13. "Only Anita has saves"**: SPEC.md 424 and architecture.md 1218. The game is published, players' saves are on the
account server, and CLAUDE.md judges on two players' saves and runs `held-saves.mjs`. An agent could break loading and cite
the spec. Fix: use CLAUDE.md's rule, "keeping old ones loading is a nicety, no real migration effort", without the reason,
and name `checks/held-saves.mjs`.

**W14. SPEC.md 369**: "lines sharing track are drawn over each other". They are drawn side by side by default (ui-map.md
279, T-1799, T-2346).

**W15. SPEC.md 352**: "in Zen Maru Gothic". Nunito comes first everywhere; Zen Maru is for kana and kanji (style.css 38).

**W16. SPEC.md 410-411**: "in one of 37 cities can start from its real network". `realNetworks.json` lists 41.
architecture.md 987-989 says 7 plus "the 30 biggest"; `realauto.json` has 34. Fix: no count, name the file.

**W17. SPEC.md 122**: "Japan's 45 packs". The registry has 41 zones in Japan, and the last joint solve
covered those 41 (`solved` in `data/built/pairs/tyo-jp.joint_commutes.json`). zones.md 465 has the same count, and the old
file name `tyo`.

**W18. test-scenes.md 55-56**: `api_no_xo` and `api_hand` don't exist. util.rs has `api_bare`, `api_rich`,
`api_rich_side`, `api_no_auto`. The scenes table itself matches scenes.rs.

**W19. architecture.md 819-839, the save's body levels**, lists 2, 3, 4, 5, 6, 10 and 12. The code is at 17
(`BODY_LEVEL`, track/save.rs), whose comment documents each level. Reads as complete and isn't.

**W20. architecture.md 840-854, trailing blocks**: names about 20; `BLOCKS` in save.rs has 76. Same harm.

**W21. architecture.md 490 `visMaxCars`, 1111 `pastedClips`**: in no code.

**W22. code-health.md 69-71 "Runs"** lists only 2026-11-28; notes/ has 12-13 (track, drawing), 12-18 and 12-22 (workers).
Line 43 says track and drawing wait for T-4521, but the 12-13 run did both. The doc already says the file names are the
record (line 13), so delete "Runs" and line 43's example.

**W23. localization.md 115**: `tPlace(id, latinName)` is `tPlace(id, latin)`. Small.

**W24. root CLAUDE.md "AWS"** (not my share): "for trainworld's timing runs", with no word of the pause.

## Contradictions

- **C1** aws.md 5 against 48 and 50: DECISIONS follows line 5 (W1).
- **C2** Pool size: demand-runtime.md 211 "half the logical cores less one, at most 5"; architecture.md 565 "3 on 12 or more
  threads, 2 on 6 to 11, 1 on fewer". The code follows architecture.md (`poolSize`'s comment, demandClientCores.ts). For the
  demand share.
- **C3** SPEC.md 433 and architecture.md 1305 against architecture.md 1228: cloud saves exist (W3).
- **C4** memory-breakdown.md 44, 66 and 127 against 134, 129 and 319 (W7).
- **C5** localization.md 215 against 290-294 (W9).

## Said in more than one place

- **D1** SPEC.md section 6 (25 KB, 46% of the spec) repeats track-and-service.md and track-rules.md rule by rule, and opens by
  saying track-rules.md wins where they disagree. Keep the detailed docs.
- **D2** SPEC.md section 4's mode choice (132-162) repeats demand-mode.md and demand-plain.md figure by figure. W12 is what
  that costs. Keep the detail docs; the spec keeps the shape: ratio curve, no rail constant, crowding rounds.
- **D3** The pool: architecture.md 565-599 and demand-runtime.md 202-262. Keep demand-runtime.md; architecture.md keeps the
  thread rule and the small-device rules.
- **D4** Restarting demand workers and memory shares: architecture.md 738-775 and demand-runtime.md 221-232. Architecture.md
  keeps restarts, demand-runtime.md keeps the shares.
- **D5** Save level, "newer build" and account rules: SPEC.md section 11 repeats architecture.md 11. The spec's half can be a
  third as long. CLAUDE.md sends new agents to the spec's top and sections 1 and 2, not here.

## Shouldn't be there

- **S1** memory-breakdown.md 115-283 (half the file): one day's measurements (2026-12-04), stage plans, a recommendations list
  with stages 1 and 2 done, and "Anita's product decisions", already in DECISIONS.md 576-577. Move to
  `notes/T-5382-measured-2026-12-04.md`. Stages 3 to 5 are still planned and quote it, so move it whole.
- **S2** memory-breakdown.md 321-336 "Past memory fixes": history with commit hashes. ARCHIVE.md has these tasks.
- **S3** architecture.md: retold changes ("T-4463 removed T-2404's 220 ms pointer-rest hold", "T-1827 had kept deleted slots
  30 days ... Anita removed it the same day", "T-4463 removed T-2766's 500 ms stop-click hold").
- **S4** architecture.md 811-854: byte layouts and block tags the code documents better (W19, W20).
- **S5** code-tour.md 86-102 (sizes) and 131-145 (odd things): stale by nature, and code_health.py prints sizes on demand.
- **S6** test-scenes.md 60-107: the save library mixes a save's path with its bug's story (up to 100 words). The story is in
  the task's note.
- **S7** aws.md 15-23 and code-map.md 586: the retired friend's account and its scripts. guard.py and awslib.py refuse
  them. One line is enough.
- **S8** code-map.md 531-532, 537-538, 630-639: how to run and read a tool, in an index. The tools' own headers say it.

## Hard to use

- **H1 architecture.md 127-409 is one bullet of 283 lines** titled "A state and its trips land together". It holds the whole
  path of an edit: order of answers, clicks owing services, patches, waiting clicks, undo, station names, drawing ahead,
  stop edits, state deltas, regions, kept money. No heading says so and code-map.md doesn't point to it. An agent changing any
  edit must read all of it, or will miss that one kind of message forces the whole follow-up. This is the hardest section in
  the share.
- **H2 SPEC.md section 6**: single lines of 1,000 to 2,600 characters (244-257, 285, 307) with 10 to 20 rules each. Grep
  returns the whole line, so finding one rule costs as much as reading the section.
- **H3 SPEC.md's table** leaves out docs/track-rules.md (the one that wins for track) and docs/ui-diagram.md, and has no row
  for localization.md, test-scenes.md or memory-breakdown.md.
- **H4 architecture.md** covers three subjects under section numbers 2, 7 and 11. Section 11 (saves, 51 KB) has nothing to do
  with section 7. 616-674 "Loading and readiness" is one bullet of 59 lines; 1163-1217 "Demand cache" one of 55.
- **H5 test-scenes.md "Her saves"** is three lists in different forms (two of bullets, one a table), though 77 says "newest first".

## The design itself

- **X1 An edit's answer comes out in up to five overlapping forms**: word, patch, rows state, full state, trips, each with
  its own waiting, forcing and skipping rules (architecture.md 127-409: 283 lines citing 64 tasks). Possible task: one
  numbered change log from the clock worker that map, panels and money each read up to their own number, and one table of
  message kinds with what each waits for (the "every message kind has its answer" rule is already halfway there).
- **X2 code-map.md is kept by hand and drifts**: about 160 files missing. checks/INDEX.md is generated from first comment
  lines and doesn't. Small task: doc_lint.py fails when a source file is in no code-map line (it already reports names that
  don't exist), or the map's file lines are generated from headers and only the folder descriptions are written by hand.
  The lint doesn't scan `board/` or `mcp/` at all today, so it wrongly reports ops-checks.md 31's `board/watch.py` as gone.

## Cut plan

One sitting for one agent each. KB before and after.

| # | Edit | Before | After |
|---|---|---|---|
| 1 | aws.md: keep the pause, no secrets, bench.py only, the $20 stop, one line on the retired account, the commands (W1, S7) | 5.8 | 2.5 |
| 2 | SPEC.md small fixes: W3, W4, W11 to W17, H3; delete section 12 | - | -1.0 |
| 3 | SPEC.md section 6: one short bullet per subject (drawing, stations, lines, schedules, capacity, money, points, buses, ferries), each ending in its track-and-service.md section. First check each rule is there: a rule only the spec has moves, it isn't dropped | 25.0 | 9.0 |
| 4 | SPEC.md sections 4 and 11 (D2, D5) | 12.5 | 8.5 |
| 5 | code-map.md: fix W5, add W6 (about 45 lines), trim S8 | 58.9 | 59.0 |
| 6 | memory-breakdown.md: keep how to measure, the buckets (aux and tile rows corrected, marked as measured before stage 1), what an edit lets go of, the cache table. Rest to notes/ (W7, S1, S2) | 33.0 | 13.0 |
| 7 | architecture.md: split. Section 11 becomes docs/saves.md, with body levels and blocks cut to a pointer at save.rs | 51.1 | 40.0 |
| 8 | architecture.md 127-409 becomes docs/edit-path.md, with headings: order of answers; edits that owe services; patches and waiting clicks; drawing ahead; what a state carries; what the worker reads again. History out | 32.2 | 21.0 |
| 9 | architecture.md, what's left: W2, W4, D3, S3; break "Loading and readiness" into 4 bullets | 50.0 | 40.0 |
| 10 | code-tour.md: drop sizes and odd things (keep the two real second copies: realroute.py and the JS schematic), fix W2, W10 | 16.9 | 10.5 |
| 11 | localization.md: W8, W9, W23; cut 284-288 | 25.7 | 21.0 |
| 12 | test-scenes.md: one table (save, one line on what it shows, task, test), newest first; W18 | 22.1 | 13.0 |
| 13 | code-health.md: W22 | 5.5 | 4.8 |

Not worth an edit: ops-checks.md and changelog-style.md. I found nothing wrong in either (spot checks, not every line).

Order: 1 and 2 first (small, and most of the harm), then 5, then 3. Edits 7 and 8 move headings that about 18 lines in
other docs and 3 code comments cite (`grep "architecture.md"` in docs, app/src): fix those in the same change.

Reasons to move to DECISIONS.md first: none found missing. The aws pause (775) and T-5382's choices (576-577) are there.

## Checked in the code, and taken on trust

**Checked**: every file named in the 11 docs and every name in backticks; code-map.md against the source tree; languages,
fonts; prices, upkeep, loan, points, goals, achievements, real-network list; the mode-choice constants in `Params` and
the purpose table; pool size, split pool, aux worker, tile cache, `snapOn`; save level, body level and block table; test
scenes and start helpers; the server's memory caps behind ops-checks.md;
every save in test-scenes.md (all still on disk); T-numbers behind "later" and "open".

**On trust**: changelog-style.md's list of ops; most of architecture.md 127-409's timing rules (names exist; I didn't follow each path), backups, versions,
account conflicts, damaged saves, panic recovery; SPEC.md section 6's line, loop and one-way rules and section 5 (other
shares cover them); memory figures; Hetzner, Resend, GitHub and Cloudflare limits (no network); the server's behaviour.
