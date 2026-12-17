# Orchestrator handoff, trainworld

Orchestrator: session 91978cbe-9def-41f8-a6f3-e166d9dd7df8, name trainworld orchestrator 11, account 1, since 2026-12-17 11:07
Previous: session c9032758-f798-4572-9655-7f747929ab3f, name trainworld orchestrator 8, handed over 2026-12-17 11:07, finishing in-flight work
Updated: 2026-12-17 11:07

## Next (one block, rewritten in place; whole file at most 70 lines; history is in git; state only: lessons and rules go in docs/orchestrator/, never here)
**Core cap 14.** **Goals: trainworld/GOALS.md.** Live: beta 0.5.0.3, live game 0.4.7.4; no hotfixes unless she calls one. Next release 0.5.0.4: notes/plan-0.5.0.4.md (stale since 12-16). Exit list for 0.5 replacing 0.4.7: DECISIONS Track 12-12 entry (memory added 12-17); status write-up artifacts/trainworld/review/v05-status-2026-12-17.md (speed is the only unmet line).
**Her 12-16 direction:** "lets not start any new ideas unless they make this code simpler." New track features held (T-5456, T-6545, T-6632, T-6195, T-6318): still to mark the holds on the tasks.
**8800:** 8e3337ac9 (rebuilt 11:00, her ask). Smoke on 8800 was running in orchestrator 8's shell (output lost with that session: rerun `node trainworld/checks/smoke.mjs` if no result). Her worry: "my main concern is that the edit speed fixes have broken stuff, cuz thats whta happened last playtest." Sonnet builder bplay (tree bplay, orchestrator 8's subagent) game-checks today's undo/edit landings on NYC and her NA save with ?patch=check; result in the tree's notes/play-check-2026-12-17.md: read it, tell her, remove the tree.
**Edit speed (her 12-16 ask, exit list):** T-6804 landed part 1 (094a7fb09), left: undo after-run vs live, then the worker legs (notes/T-6804-split.md). T-6807: Astra fix in tree t6807 passed Neon review (artifacts/trainworld/gemini/t6807-review.md, PASS); Sonnet b6807b (orchestrator 8's subagent, in tree t6807) runs the correctness check and benches (dists perfbench/dist/t6807, 1d2c23475 = master, v0474-bench): result in t6807's notes/T-6807-bench.md, also gives T-6804's undo after-run and T-6275's station removal; then finish t6807 (change fix; changelog t6807-1 exists). T-6806: wait for T-6807, then re-measure (notes/T-6806-split.md: 120 vs 69 ms, extra in the worker's network build) before building its name-restart plan. T-6805: no native gap (notes/T-6805-probe.md); re-measure after T-6807. Benches go to a Claude bench builder, never Astra (its sandbox can't take the core hold).
**Track, her calls today:** R105 + the Y merge (a-2026-12-17-10, -12, plan notes/T-6821-plan.md, Fable review notes/T-6821-review.md): T-6820 = L1, Astra t6820 reported Code written 16:04Z (r-360f7409): Neon code review running (orchestrator 11, artifacts/trainworld/gemini/t6820-review.md), then full suite and a bench builder's game run (bent single, spread station, Y deletion, NYC hover vs master). Short segments and all-slope strokes link directly, no Y (settled, a-2026-12-17-15, -21). T-6821 = L2 after T-6820. T-6483 (Up next): delete click guesses + fold R57/R69 into R66 (her OK a-2026-12-17-11); after T-6820 (both near route.rs). Construct and Add a track stay as today (her "whichever is simpler").
**T-6822 (P1, her Berlin playtest):** a crossover between the two singles a double splits into is never a crossover for turnbacks (compile.rs host_run, stubturn.rs stub_at/stub_walk/stub_links count tracks per piece). Plan notes/T-6822-plan.md in (uncommitted, VERDICT simplest: branch-leg crossover test in stubturn.rs, piece-count gates gone, 0 rule rows); ack a-2026-12-17-23 filed; Neon plan check running (notes/T-6822-check.md); then Astra, 60-75 min. Her save: Downloads/trainsworld-berlin-day-48.save; write-up artifacts/trainworld/review/xover-turnback-2026-12-17.md. Her 11:05: with the split singles one-way no second stop can be added at all ("no room for a turnback crossover at friesenstrase"); two-way works. T-6823 (P3) automatic crossover there, after T-6822 (2-3 h).
**Berlin, her 11:08:** simple model fixes only, no quick patches that add complexity (passed to both helpers).
**Berlin exact stops (her 11:00):** diagnosis artifacts/trainworld/review/berlin-stops-2026-12-17.md; filed T-6825 (P1, run split follows the routed turn; Opus planner plan-t6825 running, orchestrator 11's subagent, writes notes/T-6825-plan.md), T-6826 (P1, a stop is one arrival; waits on R67 ask a-2026-12-17-24, after T-6825), T-6827 (P2, keep or drop D5, ask a-2026-12-17-25).
**Up next:** T-6275 and T-5954 (bench tasks: b6807b covers T-6275's timing; T-5954 needs a game probe), T-6483.
**Unproven or owed:** T-6705's shortenings (Helsinki 50 L7 on 8800). gemini_agent.py resume after a stop (T-6194). The publish skill lacks the release-branch step (settings changer). NYC figure diff for 12-15/16 landings. List her NA save under "Her saves" in docs/test-scenes.md. T-6772 waits on her (which tool, save). a-2026-12-17-7 (World Sandbox save location) open.
**World data:** China packs out on purpose; the watch's "missing: ... cells.bin" lines are expected.
**Trees kept, no agent:** t6366 paused (hers). t5900 holds the 0.4.7.4 backport. t6305/t6431/t6438 and artifacts/trainworld/scratch/figdiff-t5668/A, B: data junctions inside, never delete recursively. bplay and t6807 are in use (see above).
**Never kill:** serve.py (8800), rebuildq.py run. **Uncommitted on purpose:** TODO.md (hers), notes/asks-log.jsonl, notes/board-live.json, notes/orch-messages.jsonl, notes/agent-rounds.json, changelog/roadmap.json, .claude/settings.json, app/src/game/{local-splits,market-rows,registry,zone-aliases,zone-names}.json, pipeline/{world_plan,borders}.json, notes/T-4214.md.
**Standbys:** local_34632259 (B) and local_54613c15 (new 11:10, takes A).
**T-6824 (P2, her 11:08):** map won't pan while page text is selected; small, unplanned yet.
**Task ids:** next free T-6824 (world data uses ids in the same range: check TASKS.md and ARCHIVE.md).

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
