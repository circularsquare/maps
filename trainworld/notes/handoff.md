# Orchestrator handoff, trainworld

Orchestrator: session 881c4fad-4f29-4b31-b764-8c36ea13b7f2, name trainworld orchestrator 19, account 1, since 2026-12-16 19:24
Updated: 2026-12-16 19:24

## Next (one block, rewritten in place; whole file at most 70 lines; history is in git; state only: lessons and rules go in docs/orchestrator/, never here)
**Core cap 14.** **Goals: trainworld/GOALS.md.** Her 12-15: track rework and edit speed first; 2-3 track tasks at once. Live: beta 0.5.0.3, live game 0.4.7.4; no hotfixes unless she calls one. Next release 0.5.0.4: notes/plan-0.5.0.4.md (not updated for 12-16's landings).
**8800:** 63b2ceb0a (freeze 20261216-020638). Since: T-6759, T-6647, T-6760 (landing now). Rebuild after the next round; tell her: waypoint-row add buttons, Add a track at stations, faster later clicks, lengthening onto curved track.
**Landing now:** t6760 (T-6760, finish running in orch 16's session, log artifacts/trainworld/scratch/orchestrator/finish-t6760.log; Asia later clicks 145 -> 87 ms median, 293 -> 112 max). Then push master (50+ unpushed).
**Running (reports reach the inbox):**
- t6491 (T-6491, Astra): R90 her 30-word wording (a-2026-12-16-43): 'Adding a track takes its neighbour's drawn shape and spacing (10 m or more beside an outward platform); its ends join free ends they line up with, taking their way.' Done 19:30 (r-b76c9e6b): full suite 2197 passed, R90 updated, changelog t6491-1. Land after 16's T-6760 landing ends; add the DECISIONS line reversing the manual-only rule; tell her R90 row and word counts.
- t6705c (T-6705, Astra, 19:21): plan notes/T-6705-plan4.md (her direction: auto crossovers at the nearest place along the line; R27 unchanged with its lent clause; R80 her approved wording, a-2026-12-16-46). Land with finish --goal-ok a-2026-12-16-46. R80 as approved is 35 words (gate cap 30): worker told to use a 29-word version; her OK asked (a-2026-12-16-48). The watch's t6491/t6764 reroute.rs clash is p6764's temporary timers (never land). Its held-saves run counts run-pasts removed: tell her. t6705b is obsolete: remove after reading its diff.
- T-6595 ready to land (tree t6595; review fixed, r-b24a0756; bench b6595 done: NYC memory flat or better, bytes same, rail identical, load +10% one busy run, artifacts/trainworld/perfbench/compare-2026-12-170020.json). Add its DECISIONS lines from notes/T-6595.md; remove the hold file .tw-trees/t6595/artifacts/trainworld/benchhold/20261216-192041.json first.
- p6764 (T-6764, Opus builder, tree t6764, 19:27, orch 19): native profile of the station hover check, Asia and NYC; report names which step grew. Then plan.
- plan6762 (T-6762, Opus planner helper, 19:28, orch 19): design round, writes notes/T-6762-plan.md; then a Neon plan check.
- t6705b obsolete, not yet removed: `agent-tree.mjs remove t6705b --force` was refused by auto mode (19:26); its three notes copied to notes/. Needs her OK or her own run.
- Helper (orch 16, 19:40): moving "Only a person knows" lessons into docs; the section itself was dropped from this file (her 19:40 "yes drop 'only a person knows'").
**Up next (planned + checked):** T-6761 (track first on load; starts after t6760 lands; her -44 "no": only track and station boxes early), T-6758 (edit_bench click run on --dist; after t6760, shares edit_bench.mjs), T-6763 (station tool sends no hover check while its click is on its way; plan 8e7214520, check PASS, commit notes/T-6763-check.md first).
**To plan:** T-6764 and T-6762 (running above). T-6750 left: Asia pair once T-6758 lands. T-6603 left: one native World Sandbox day-73 load, master vs pre-T-6551.
- t6765 (T-6765, Astra, 19:33, orch 19): the two brief.py fixes she approved ("yes can do the 2 fbrief fixes"); tooling, no review needed.
**Uncommitted from orch 19:** handoff cap 70: tasks.py HANDOFF_LINES and docs/orchestrator.md item 9 done (uncommitted, commit after 16 is done); handoff skill done (c17ab4d6f).
**Unproven or owed (from orch 16):** gemini_agent.py resume after a stop is not yet proven live (T-6194's landing check proves it). A stale worktree entry for an old scratchpad `before` folder: `git worktree prune` clears it (after 16 is done). The publish skill still lacks the release-branch step (via the settings changer).
**Waiting on her:** none open in asks.py; T-6553 strings acknowledged ("6553 ack").
**Owed:** NYC figure diff for the 12-15/16 landings (list in git: this file at 2322f431a). T-6668 open though its main change landed; close with T-6705.
**World data:** T-6732 lands from t6732 after world data's market-only pass ("From world data" below). China packs out on purpose (a "missing: data/packs" China line is expected).
**Trees kept, no agent:** t6366 paused (hers). t5900 holds the 0.4.7.4 backport. t5960l, t6720, t6731, t6732 world data's. t6305/t6431/t6438 and artifacts/trainworld/scratch/figdiff-t5668/A, B: data junctions inside, never delete recursively.
**Never kill:** serve.py (8800), rebuildq.py run. **Uncommitted on purpose:** TODO.md (hers), notes/asks-log.jsonl, notes/board-live.json, notes/orch-messages.jsonl, notes/agent-rounds.json, changelog/roadmap.json, .claude/settings.json, app/src/game/{local-splits,market-rows,registry,zone-aliases,zone-names}.json, pipeline/{world_plan,borders}.json, notes/T-4214.md. Also uncommitted from orch 16: TASKS.md lines for T-6758 to T-6764 (commit with keep_hunks).
**Standbys:** D local_7d83234a taken by orch 16's successor (20:05); E local_ee8b063d, F local_9127cd21 remain. Replacements wait for her own turn.
**Task ids:** next free T-6765 (check TASKS.md and ARCHIVE.md; world data files in the same range).

## From the questions tab
(Her read-only questions tab writes her decisions here, one line each; the orchestrator acts on each at its next wakeup and deletes it.)

## From world data
Hand-overs from the world-data orchestrator (8800 or WASM rebuild needed, a sim/ or app/ change, a board answer to pass back); delete a line once acted on.
- 12-16 15:5x world data orch 14: T-6732 (tree t6732, green, r-28ad6677) needs a 2.3 h market-only pass before its code can land. Agreed: world data runs the pass from t6732's code after China's solve (first confirming master reads packs with zone_dg/zone_dt), then messages; I land t6732 code + WASM at once in one finish. If master can't read them, one finish with the pass output copied in.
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
