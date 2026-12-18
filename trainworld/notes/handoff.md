# Orchestrator handoff, trainworld

Orchestrator: session c140d76d-f078-4f69-9c8d-4df167ec8554, name trainworld orchestrator 1, account 1, since 2026-12-18 01:09
Updated: 2026-12-18 06:50 (handing over at 500k)

## Next (one block, rewritten in place; whole file at most 70 lines; history is in git; state only: lessons and rules go in docs/orchestrator/, never here)
**Core cap: `cores.py list` (shows 16 since ~00:30; asked her who raised it from 14).** **Goals: trainworld/GOALS.md.** Live: beta 0.5.0.3, live 0.4.7.4; no hotfixes unless she calls one. Next is 0.5.0.4, the next BETA: notes/plan-0.5.0.4.md (her 12-17 must: T-6318, T-6821, T-6668 incl. L3, T-6889, T-6855, T-6618, T-6881). Speed: she judges by feel on 8800 vs live.
**8800:** 0918b91aa (to T-6932, built ~04:30), adding over 03:05's build: T-6932 (crossover refusal names the stops either side), T-6959 (Rebuild quote 28.2 -> 5.9 s native, left: in-game timing and per-try scans), T-6961 (timetables on the way back), T-6962 (Add a track keeps the part that fit), T-6668 L3 (v0.4 turning gone; track rules 107 -> 106 rows, 5746 -> 5697 words; 4 old lines stop on held saves), T-6953 (guard 1.55 -> 1.11 ms, left). Tell her when she wakes what to try: high speed look (T-6900), long pans (T-6948, T-6951, T-6952, T-6953, T-6949), box select of 500 segments (T-6880), exact-line fares (T-6879), undo keeping a line's route (T-6930); memory +13 MB, +0.2% on Asia (T-6924).
**Model split (her 12-17):** sim/ to Neon; Astra app, UI, tooling, mixed. **US packs offline:** tree game checks use a fresh Berlin game; big-save checks use artifacts/trainworld/perfbench/saves/asianita-day633.save. NYC figure diffs owed (T-6632, T-6875, 12-15..18 landings) on freeze data/frozen/20261217-103605/packs.
**Running (07:05):** Neon t6934 (T-6934 second plan, one room test for proposer and placer; Opus review at Code written); Astra t6901 (T-6901; resumed: Leeds Regent St marked one platform, plan expected two; checking whether line 3 really uses both); T-6910 plan+check committed, brief at scratch/orchestrator/brief-t6910.md: launch (Astra) once t6901 lands (both hold stopMarkers.ts; add --files lines.rs#dry_path, vias.rs#via_path, vias_tests.rs#t6910_via_path_is_the_click, lineToolAhead.ts#hoverVia#hoverPath, trackStrokes.ts#pieceStrokes, lineTool.ts#addVia, stopMarkers.ts#StopMarkers). Astra's 5-hour window was 90% used at 07:14, resets 18:22; Neon t6904 (T-6904 snap side; Opus review); Astra t6925 (T-6925, plan+check committed; Neon review; memory perf_bench owed after); T-6905 plan and check committed (pass with fixes: keep T-6904's signatures, same_bundle pub(crate), beside_delta reads stored pushes; edit-time risk: a beside ghost past a station skips partial_cost like Add a track's, so measure a preview on Asia); launch with Neon only after T-6904 lands. gemini_audit --out is relative to the cwd: pass trainworld/notes/.... 8800 at 88c3dc18a (adds T-6963, T-6618: held saves 20 diagonal links to 0; track rules 5699 -> 5700 words, tell her); T-6938 (build tool marks keep their nodes) landed after it, left: fps_bench timing. Left parts: T-6963 far-z9 timing on her Asia save (a Sonnet bench builder with a clean master tree whose Vite the orchestrator starts: workers can't run node in another tree, and bench_hold -Run takes only "node <own scratch>.mjs <plain args>").
**Ready to start, in order (target 5 agents):** T-6945 waits for her OK on R10 (a-2026-12-18-1); T-6959 rest and T-6953 rest (judge worth); T-6938 fps timing, T-6806 and T-6807 (plans checked, but their measure is NYC: offline), T-6609, T-6909, T-6592, T-6910.
**Open asks of hers from tonight:** a-2026-12-18-2 core cap 16 vs 14; -3 street ghost traces the centre line (T-6772 extra); -5 mark skipped segments in Add a track (T-6962 extra); -6 trip figures wait while the map moves (T-6963 extra); -7/-8/-9 snap beside extras (T-6904); -10 Express pair spacing (T-6905); -11 mark the short spot on a room refusal (T-6934).
**Unchecked:** "I6, found later: off-track pairs [(30048, 30050)]" on asianita in T-6880's run; "I5 parted rails, 4 places, Line 1a" on caracas-day-45 in T-6899's build. Old saves: chase only if a current-build save shows them.
**Worth filing:** perf_bench build of a commit copies the main tree's uncommitted game json (+main-json), which broke T-6924's first bench.
**PRs (her 12-17: no added complexity, no design changes):** #57's parts close at the next sync with a link.
**Paused for NYC packs:** T-6837, T-6838, T-6275, T-5954.
**Unproven or owed:** gemini_agent.py resume after a stop (T-6194). Publish skill lacks the release-branch step (settings changer).
**Trees kept, no agent:** t6366 paused (hers). t5900 holds the 0.4.7.4 backport. t6837, d6838 parked. t6846 is world data's (T-6846, visitors from OSM hotels): leave it to them. t6305/t6431/t6438 and artifacts/trainworld/scratch/figdiff-t5668/A, B: data junctions inside, never delete recursively. d-seoul's scratchpad app/ copy: folder links, rmdir only.
**Never kill:** serve.py (8800), rebuildq.py run. **Uncommitted on purpose:** TODO.md (hers), notes/asks-log.jsonl, notes/board-live.json, notes/orch-messages.jsonl, notes/agent-rounds.json, changelog/roadmap.json, .claude/settings.json, app/src/game/{local-splits,market-rows,registry,zone-aliases,zone-names}.json (world data's run, Toronto first), pipeline/{world_plan,borders}.json, notes/T-4214.md.
**Standbys:** none left: A was used at 01:09 and B (local_34632259) is gone from list_sessions (04:20). Orchestrator 1 passed 500k at 04:18 but can't start a successor from an automatic turn: on her next turn, start one with next_orchestrator.py trainworld --advisor fable, then two standbys with --standby. **Task ids:** next free T-6964 (world data shares the range).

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
