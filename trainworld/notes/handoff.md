# Orchestrator handoff, trainworld

Orchestrator: session 0d3c2fa1-7dac-476e-89d2-6ae29f103749, name trainworld orchestrator 17, account 1, since 2026-12-18 17:33
Updated: 2026-12-18 17:33

## Next (one block, rewritten in place; whole file at most 70 lines; history is in git; state only: lessons and rules go in docs/orchestrator/, never here)
**Core cap: `cores.py list` (14).** **Goals: trainworld/GOALS.md.** Live: beta 0.5.0.3, live 0.4.7.4; no hotfixes unless she calls one. **Next is beta 0.5.0.4, aimed at today** (her ~09:50): notes/plan-0.5.0.4.md "Today" (needs a rewrite for this afternoon's landings). Publish waits for her playtest on 8800 and her yes. Release review done (notes/release-findings.md "0.5.0.4"); changelog passes 1-3 applied; items since (c791-c806+) need a pass at the cut. Freeze 20261218-093247 publishable (newer freezes may exist: freeze.py). Speed: she judges by feel on 8800 vs live.
**8800:** 45564deb6 (16:35): T-6972, T-7008, T-7001; she was told what to try. Landed since: T-7006, T-7012, T-7009 (left: proof bench), T-6946 L1 (left: trace), T-7024 (tram 0.75 in Line view, faint wires). Rebuild 8800 after the next landing round.
**Model split:** sim/ to Neon; Astra app/UI/tooling (Astra back at 18:22). US packs offline: game runs use her Leeds save or Berlin.
**Running (17:35):**
- T-7019 landed c71106cbd (Asia pan mousedown frames 158/136 ms gone, worst 147 -> 67; changelog c814). bench2 done, tree bmaster removed.
- t7011 held, not landed: bench2 (artifacts/trainworld/scratch/bmaster/b2/T-7011-7019-bench.md) shows neither of its owners on master, and t7011's Asia pan run 2 sums 384 ms vs master's 133 (extra clockClient frames 56, 113 ms). Next: an Opus diagnosis of why (master scenario that shows its owners; the clockClient frames), then a re-bench. Not in 0.5.0.4 unless that clears it.
- Neon t7021: T-7021 Code written (r-3117781b: tests pass; Leeds unpaired crossover stretches 4 -> 0). Opus review PASS WITH FIXES (artifacts/trainworld/claude-reviews/t7021-code.md); resumed 18:0x to fix, run full tests and take the z14-18 sweep at Edward St and Lady Lane; then Opus visual review, land.
- 0.5.0.4 cut waits on the drawing tasks (her 17:50 "would lke to try to get these visual changes in"; ~18:00 "prob tomorrow i guess": aim 12-19 morning): notes/plan-0.5.0.4.md "The cut". T-7027 and T-7028 go in one Neon run.
- Standbys: B local_2e2b2a86 and a new one local_9d581b7e (17:51).
- Neon t6998: T-6998 L2 done (r-9dedb0a2: tests and Leeds sweeps done). Opus review PASS WITH FIXES (artifacts/trainworld/claude-reviews/t6998-l2-review.md): resumed to take linesApart = lanes.t > 0 (mid-build call), fold the duplicate traffic look and the second pale-band fade, re-shoot sweeps at one dpr plus a bare-track crossing frame. At landing: DECISIONS (Map) entry on one width rule with VIEW_DIFFERENCES, close T-6909. Then T-7027 + T-7028 in one run.
- Her North America save (Downloads trainsworld-north-america-day-856.save, diagnostics (36)): 42 I5 "drawn gap" breaks, nearly all 2.00 px at pair-stroke piece joints. Opus diagnosis helper running to notes/na-i5-gaps-2026-12-18.md (does T-7021 or T-6998 L2 fix it?).
- Neon t7007: T-7007 Code written (r-2e3360f8; its own test, check and typecheck pass). Opus review PASS WITH FIXES (artifacts/trainworld/claude-reviews/t7007-code.md); its PLAN CHANGE taken as a mid-build call (a branch gives alt only when the line runs over the shared single); resumed for fixes, full tests and held-saves; then land; then T-7005.
- Neon t6517: T-6517 (route_faults one answer; plan and check committed 56f8e7853, check fixes folded in), started 17:47, about 80-90 min. Its new player text gets a Neon text pass before her review. T-6516 waits for it (both edit route_faults, routeMarks.ts). Her E2 "offer both" becomes its own task after it. Plan's "Not asked for": ring other table C rows (ask her), refused-stop notice reads the same row (consistency fix, file a task), "Trams" for tram lines (decide at the text pass).
- Neon t6574: T-6574 review PASS WITH FIXES (artifacts/trainworld/claude-reviews/t6574-code.md); PLAN CHANGE taken (station_windows push margin = loop_run_out for loops); resumed for fixes, full tests, held-saves; shares passloop_tests.rs and capacity.rs with T-7007/T-7005: second to land rebases. Existing loops stay 20 m (her a-32: "leave them").
- t7011, t7019 released from the board (workers done, reviews passed) to free slots; trees kept for landing on bench2's verdict.
**Ready next, in order:**
1. T-7005 (T-7000 L2, plan notes/T-7000-plan.md, checked; E30 rewrite approved a-2026-12-18-24) after T-7007 lands; then T-7026 (Terminal button hover when a scissors leg is missing; wording draft in the task).
2. Her drawing complaints (plan notes/T-7025-plan.md): T-7027 (L1, jitter) after T-6998 L2 lands (same STROKE_VS), then T-7028 (L3, constant high speed middle; pale extra room unless her a-31 says see-through). T-7025 is now L2 only. She approved it (a-31; R38 and GOALS L3 rewritten to her words). L2 plan revised and re-checked (pass with fixes, folded in), committed 455a24eb8; about 90 min Neon. Her 18:10 simplicity call is at the top of its plan. Starts after T-7021 and T-7027 (same STROKE_VS).
3. T-6946: a traced Asia run naming what fills the 98-175 ms drawing frames. T-7009: proof in the next Asia bench. Keep 2-3 track tasks running (she asked 17:40): plan ahead from the 13 open P2 track tasks.
**Master finding:** Vicar Lane grey wedge at z16.4 on Leeds (drawTrack over hsrFill, since T-7004): artifacts/trainworld/scratch/t6998/crop-vicar-16.4.png; not filed yet.
**Today's bench (notes/T-6976-bench.md):** terrain stutter gone on all three saves; T-6976, T-6999 done; what's left grows with save size (T-6946 plan 2).
Owed: NYC figure diffs (US packs offline); fps timing T-6938; T-6959 2b and its Asia bench.
**Her open asks:** none of trainworld's.
**Unchecked:** "I6, found later: off-track pairs [(30048, 30050)]" on asianita in T-6880's run; "I5 parted rails, 4 places, Line 1a" on caracas-day-45 in T-6899's build. Old saves: chase only if a current-build save shows them.
**Worth filing:** perf_bench build of a commit copies the main tree's uncommitted game json (+main-json), which broke T-6924's first bench. The board shows landed-but-not-archived tasks in a round as "in progress" with no agent (she noticed; minor).
**PRs (her 12-17: no added complexity, no design changes):** #57's parts close at the next sync with a link (fix 3 = T-6945, landed).
**Paused for NYC packs:** T-6837, T-6838, T-6275, T-5954.
**Unproven or owed:** gemini_agent.py resume after a stop (T-6194). Publish skill lacks the release-branch step (settings changer).
**Trees kept, no agent:** t6366 paused (hers). t5900 holds the 0.4.7.4 backport. t6837, d6838 parked. t6846 is world data's. t6305/t6431/t6438 and artifacts/trainworld/scratch/figdiff-t5668/A, B: data junctions inside, never delete recursively. d-seoul's scratchpad app/ copy: folder links, rmdir only.
**Never kill:** serve.py (8800), rebuildq.py run. **Uncommitted on purpose:** TODO.md (hers), notes/asks-log.jsonl, notes/board-live.json, notes/orch-messages.jsonl, notes/agent-rounds.json, changelog/roadmap.json, .claude/settings.json, app/src/game/{local-splits,market-rows,registry,zone-aliases,zone-names}.json, pipeline/{world_plan,borders}.json, notes/T-4214.md.
**Standbys:** B = local_2e2b2a86 only (A was used at 17:33 by orchestrator 17; start its replacement on her next turn). **Task ids:** next free T-7029 (T-7013 to T-7018, T-7020, T-7022 given to briefs; world data shares the range and is at T-7040).

## From the questions tab
(Her read-only questions tab writes her decisions here, one line each; the orchestrator acts on each at its next wakeup and deletes it.)

## From world data
Hand-overs from the world-data orchestrator (8800 or WASM rebuild needed, a sim/ or app/ change, a board answer to pass back); delete a line once acted on.
- 12-15 18:30 world data orch 16: T-6694 (P3, after T-6656) is a sim/ task for you: joint_gravity.rs stops reading
  the seamless list (Rust part of notes/T-6656-plan.md; T-6656's Python part is with Astra t6656 now). No rush: a
  missing list already reads as empty.
- 12-11 09:20 world data orch 17: for a publish (her 09:15: "publish is in view i think. maybe this evening"), use
  freeze **20261211-090028** (after Russia's census; freeze.py says publishable). Her call on Bangladesh: "im fine
  shipping with a 130k hole here" (Feni Sadar is in no zone until Bangladesh's rebuild ships, about a day). Thailand,
  Vietnam and Bangladesh rebuild all day; freezes taken while they run carry their rows, so prefer this one.
- 12-10 17:55 world data orch 17: T-5885 is an app/ change, so yours. Fix (Opus review artifacts/trainworld/t5885/opus-review.md,
  finding 1): replace Vite's `/noritetsu` proxy to 8800 in app/vite.config.ts with a configureServer middleware serving
  `<maps>/noritetsu/dist` (HEAD/GET/206 like serve.py). Neon's Playwright-route handler is a start: artifacts/trainworld/t5885/diff.patch,
  with findings 2-7. Not urgent (8800 restarts outside any session since T-6084). World data's t5885 tree is already gone.
