# Orchestrator handoff, trainworld

Orchestrator: session f8e69566-5a9a-4d85-bb32-29e853bbb8bc, name trainworld orchestrator 22 (app local_7410011a), account 1, since 2026-12-18 22:46
Updated: 2026-12-18 22:46

## Next (one block, rewritten in place; whole file at most 70 lines; history is in git; state only: lessons and rules go in docs/orchestrator/, never here)
**Core cap: `cores.py list` (14).** **Goals: trainworld/GOALS.md.** Live: beta 0.5.0.3, live 0.4.7.4; no hotfixes unless she calls one. **Next is beta 0.5.0.4, aimed at 12-19 morning**: notes/plan-0.5.0.4.md "The cut" (not yet rewritten for tonight; do it at the cut).
**Her 22:20: "yes i think we can start once current stuff is all landed"**: start release prep (publish skill: Gemini review by area + one fix round, changelog Neon pass, her board read and string OK, translations, freeze, release branch, smoke, perf_bench on three saves) once tdraw and T-6488 have landed (or are cut). T-7067 (menus) and T-7025 re-plan are not in 0.5.0.4 unless she says. Deploy waits for her yes; never overnight.
**8800:** bc52acf59 (21:30). Rebuild (`snap8800.py <master> --log <scratch>`) right after tdraw lands: it brings T-7027/28/29, T-6594, T-6485, T-6516, T-7076; run the Opus visual review of the drawing beside her look, not before.
**Model split:** sim/ to Neon; Astra app/UI/tooling but Astra's 5-hour window was 91% used at 21:25 (Neon took T-6594's rest). US packs offline: game runs use her Leeds or North America save.
**Landed tonight:** T-7005 f7c2a59f7, T-7030, T-7031, T-7058 1321f2cb8, T-6485 4f1730328, T-6594 af4084fdd (rest T-7080), T-6516 2fcae374a (strings to list for her: routeFault.byCrossover "Trains use a crossover to get around this", routeFault.byReversal "Trains reverse to get around this"; Neon text review wanted "switch tracks", kept "crossover", the game's word), T-7076 (landing at handover, scratchpad fin7076b.txt; NYC figure diff owed).
**Running at handover:**
- tdraw (Neon): finish refused 22:43 by T-7028's close check because the switched-off pull stub stayed, against her no-pull call; resumed 22:44 to delete the pull and all its plumbing, rerun tests, NA invariants, Leeds tiles. On its report: `finish tdraw ... --task T-7027,T-7028,T-7029 --rest T-7025`.
- T-7025 re-plan on her call (atop T-7025-plan.md, 88f56f163: no pull; crossovers between tracks of one bundle not drawn when zoomed out; delete the switched-off pull plumbing): Opus planner subagent in orchestrator 19's session writing the plan's top block. If it dies with that session, start a new planner from the call. Then a Neon check, show her the plan with a zoom sweep before building.
- t6488 (Neon): last fix, platforms_at reads the stop occurrence (call atop T-6488-plan.md); then land. Calls made tonight under her one-waypoint-one-run rule: side switch rekeys waypoints; one-way loops convert onto the passed partner; t4035 stops at M allowed on a platform track.
- T-7067 menus (Neon done, r-6273cff1): Opus review running to artifacts/trainworld/claude-reviews/t7067-review.md (orchestrator 19's background job; rerun if it never lands). Then fixes, land. Her open asks a-2026-12-18-47 (Advanced two per line?), -48 (drop box-pick track count and the doubling's second platform?), -49 (Copy icon A/B/C, sheet artifacts/trainworld/review/T-7067/copy-icons.png). Built defaults: Advanced on one line, both dropped, A.
**Filed tonight:** T-7050-T-7061 code-health folds (T-7054, T-7056 in Up next as trivial); T-7062 delete the old node-station builder {after:T-6485}; T-7063, T-7064 attraction display (T-7064 waits on world data's kind column, T-7070); T-7065 level change refresh {after:T-6594}; T-7080 estimate-only zones (T-6594's rest); T-7081 8800 rebuild reuses the landing's WASM; T-7082 her train drawn over the wrong crossover (screenshot artifacts/trainworld/review/T-7082/her-screenshot.png, diagnostics Downloads trainsworld-diagnostics (37).json): needs a diagnosis. TASKS.md lines for T-7080, T-7081, T-7082 are uncommitted (keep_hunks garbled the staging once; commit TASKS.md whole after checking `git diff` holds only main-orchestrator lines).
**Her proposal waiting:** workers run the close check themselves before reporting done (asked 22:30, no answer yet; not filed as an ask).
**Her open asks:** a-47, a-48, a-49 (above). Closed tonight from her words: a-33, a-38..-44, a-41 (R25/R53 wording OK).
**Master finding:** Vicar Lane grey wedge at z16.4 on Leeds (artifacts/trainworld/scratch/t6998/crop-vicar-16.4.png); recheck after tdraw lands, file if still there.
Owed: NYC figure diffs (US packs offline: T-7005, T-6488, T-7076); fps timing T-6938; T-6959 2b; T-6946 traced Asia run; T-7009 proof bench. T-7011 held (notes/T-7011-diagnosis.md), not in 0.5.0.4.
**Unchecked:** "I6 off-track pairs [(30048, 30050)]" on asianita (T-6880's run); "I5 parted rails, 4 places, Line 1a" on caracas-day-45. Old saves: chase only if a current-build save shows them.
**Worth filing:** perf_bench build of a commit copies the main tree's uncommitted game json (+main-json).
**PRs (her 12-17: no added complexity, no design changes):** #57's parts close at the next sync with a link (fix 3 = T-6945, landed).
**Paused for NYC packs:** T-6837, T-6838, T-6275, T-5954.
**Trees kept, no agent:** t7011 held. t6366 paused (hers). t5900 holds the 0.4.7.4 backport. t6837, d6838 parked. t6846 is world data's. t6305/t6431/t6438 and artifacts/trainworld/scratch/figdiff-t5668/A, B: data junctions inside, never delete recursively.
**Never kill:** serve.py (8800), rebuildq.py run. **Uncommitted on purpose:** TODO.md (hers), notes/asks-log.jsonl, notes/board-live.json, notes/orch-messages.jsonl, notes/agent-rounds.json, changelog/roadmap.json, .claude/settings.json, app/src/game/{local-splits,market-rows,registry,zone-aliases,zone-names}.json, pipeline/{world_plan,borders}.json, notes/T-4214.md.
**Standbys:** A = local_a0f89f0a (started 22:47 by orchestrator 22); B = local_2e2b2a86 (message by id). Standbys now pre-read the orchestrator docs (her 22:50; next_orchestrator.py, uncommitted).
**Orchestrator 22 at takeover (22:46):** orchestrator 19 done 22:58 (T-7076 landed 2acbc500a). To land: t6488 r-e683f4ce (done). t7067 resumed 22:50 by 19 for the phone 300 px cap (Opus review FAIL, one line); on its report: Opus visual review + Neon text review, then land. Her yes 22:55: workers run the close check themselves before reporting (task filed by 22). TASKS.md has a large uncommitted diff mixing world data lines: don't commit it whole. Helper explaining her station-box line bends (her 22:40 screenshots) writes notes/station-box-lines-2026-12-18.md. **Task ids:** next free T-7083 (world data shares the range).

## From the questions tab
(Her read-only questions tab writes her decisions here, one line each; the orchestrator acts on each at its next wakeup and deletes it.)

## From world data
Hand-overs from the world-data orchestrator (8800 or WASM rebuild needed, a sim/ or app/ change, a board answer to pass back); delete a line once acted on.
- 12-18 21:10 world data orch 0, for T-7064: attractions.json rows carry no kind today ([id, name, lon, lat, visits a
  year, source]). T-7070's builder (t7070, running) appends a kind column (one icon group per place, about 10-15
  groups) in the attractions rebuild it is doing anyway; its report gives the groups with row counts, which I pass on
  here. T-7070 also changes visits (each country's tourists to its own places; Rome down, Mecca and Medina up), so
  T-7063's top-15 by visitors reads better after it.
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
