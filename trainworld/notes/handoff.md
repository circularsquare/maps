# Orchestrator handoff, trainworld

Orchestrator: session 3c527127-2b97-4428-9524-67c9560c400b, name trainworld orchestrator 9, account 1, since 2026-12-18 09:35
Updated: 2026-12-18 11:35 (handing over at 500k)

## Next (one block, rewritten in place; whole file at most 70 lines; history is in git; state only: lessons and rules go in docs/orchestrator/, never here)
**Core cap: `cores.py list` (14).** **Goals: trainworld/GOALS.md.** Live: beta 0.5.0.3, live 0.4.7.4; no hotfixes unless she calls one. **Next is beta 0.5.0.4, aimed at TODAY** (her ~09:50: "i'd like to try to get a beta release at some point today"): notes/plan-0.5.0.4.md "Today". She is out since ~11:15 ("just keep going and finish with what you were doign"); publish waits for her playtest on 8800 and her yes. Release review done (notes/release-findings.md "0.5.0.4"; T-6978 landed, T-6979 next beta); changelog passes 1-3 applied (artifacts/trainworld/gemini/rel0504-cl-preview3.md); items since (c791-c797+) need a pass at the cut; start-menu line unset. Freeze 20261218-093247 publishable. shonei-server deployed and pushed 10:45 (af1805b). Speed: she judges by feel on 8800 vs live.
**8800:** 34d2ef4fa (09:10). Landed since: T-6905, T-6955, T-6959 2a, T-6945, T-6978, T-6974, T-6967 part 1 + T-6968, and T-6934 (landing now). **Rebuild 8800 right after T-6934 lands** (publish.md) and tell her what to try.
**Model split (her 12-17):** sim/ to Neon; Astra app/UI/tooling (Astra 91% used until 18:22, so Neon took app work today). **US packs offline:** tree game checks use Berlin; big saves artifacts/trainworld/perfbench/saves/asianita-day633.save. NYC figure diffs owed (T-6632, T-6875, 12-15..18 landings) on freeze data/frozen/20261217-103605/packs.
**In flight (11:35):**
- T-6934 landing: artifacts/trainworld/scratch/orchestrator/land-t6934.ps1 (--left T-6934, --pin trainsworld-game-day-324.save:119 with why: L119 now turns at Furano-Chuo instead of running 438 m past its last stop). Log finish-t6934.log. Then: launch T-6973 (P1, Up next, plan + check pass with fixes; functions moved to net/xo_room.rs), then T-6972 (plan + check pass with fixes: StopMemo must not store money refusals; closes T-6934 when it lands), then T-6966 (brief ready, scratch/orchestrator/brief-t6966.md; shares terminal_alt_ends with T-6973).
- T-6609 ready to land after T-6934: artifacts/trainworld/scratch/orchestrator/land-t6609.ps1 (track rules 5,705 to 4,696 words, 106 to 102 rows; tell her the counts).
- Neon t6967b (11:29): T-6967 plan 2 (notes/T-6967-plan2.md: each high speed track carries its own white third, a high speed line looks exactly like a regular line zoomed in; her 11:10 words in notes/T-6967-next.md). Then Opus visual review, land, 8800. Settled: Traffic's pale band behind parted tracks carries no white.
- Neon t6970 (11:30): T-6970 (no 'no clean line'; a fold is refused as curve too tight). T-6971 next in the same tree (plans + one check, notes/T-6970-check.md).
- T-6976 (P1 pan stutter): plan notes/T-6976-plan.md (option 2: flat mask in the demFlat worker; option 1 priced at 258 GB, $26 per rebuild + $12-57/month, so not taken, told her). Neon plan check running -> notes/T-6976-check.md; then a Claude Sonnet builder (vite-node is Claude-only), 60-80 min; done when no long frame is in flattenDem on the diagnosis's scenarios.
- Opus planner p6999 (Agent of orch 9): save-size stalls: T-6999 (Lines tab), T-6963 plan2 (demand apply), T-6946 plan (re-anchor). Her words: "we should look more into lines tab and applying new trip figures".
- T-6998 (width clean-up, her 11:30 "thanks, looks good. the visible change in line view also seems good"): plan + Neon check pass with fixes (notes/T-6998-check.md); 2 landings after T-6967 plan 2; landing 1 is T-6592 L2 (her yes: "trains can stick out past theirdrawn lines"). Pale band kept (a-2026-12-17-72).
- T-7000 filed (her: "why do we have two methods for this that can disagree when picking the A? should these be unified"): one owner for which platforms a turning end uses; plan after T-6973.
Owed: NYC figure diff and perf_bench NYC for T-6934; memory perf_bench on Asia for T-6925; fps timing T-6938; T-6959 2b and its Asia bench. Filed today: T-6976..T-6979, T-6998..T-7000.
**Ready to start (no plan yet):** T-6969, T-6938 fps timing, T-6806/T-6807 (NYC offline).
**Her open asks:** none of trainworld's.
**Unchecked:** "I6, found later: off-track pairs [(30048, 30050)]" on asianita in T-6880's run; "I5 parted rails, 4 places, Line 1a" on caracas-day-45 in T-6899's build. Old saves: chase only if a current-build save shows them.
**Worth filing:** perf_bench build of a commit copies the main tree's uncommitted game json (+main-json), which broke T-6924's first bench. The board shows landed-but-not-archived tasks in a round as "in progress" with no agent (she noticed; minor).
**PRs (her 12-17: no added complexity, no design changes):** #57's parts close at the next sync with a link (fix 3 = T-6945, landed).
**Paused for NYC packs:** T-6837, T-6838, T-6275, T-5954.
**Unproven or owed:** gemini_agent.py resume after a stop (T-6194). Publish skill lacks the release-branch step (settings changer).
**Trees kept, no agent:** t6366 paused (hers). t5900 holds the 0.4.7.4 backport. t6837, d6838 parked. t6846 is world data's. t6305/t6431/t6438 and artifacts/trainworld/scratch/figdiff-t5668/A, B: data junctions inside, never delete recursively. d-seoul's scratchpad app/ copy: folder links, rmdir only.
**Never kill:** serve.py (8800), rebuildq.py run. **Uncommitted on purpose:** TODO.md (hers), notes/asks-log.jsonl, notes/board-live.json, notes/orch-messages.jsonl, notes/agent-rounds.json, changelog/roadmap.json, .claude/settings.json, app/src/game/{local-splits,market-rows,registry,zone-aliases,zone-names}.json, pipeline/{world_plan,borders}.json, notes/T-4214.md.
**Standbys:** B = local_2e2b2a86; local_038ce964 started 09:55 (took A). **Task ids:** next free T-7001 (world data shares the range).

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
