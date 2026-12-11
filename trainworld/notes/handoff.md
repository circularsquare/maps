# Orchestrator handoff, trainworld

Orchestrator: session 3ba574e3-d8fa-47be-86a1-7740d0117a59, name trainworld orchestrator 20 (was "standby: trainworld A"), account 1, since 2026-12-10 20:23
Updated: 2026-12-10 22:10

## Next (what is true now; rewritten in place, history is in git)
Running, one line per worker (stage), 22:10:
- t6080 (Neon, T-6080 landing 2: arrows + copy-when-laid): Opus review FAIL (artifacts/trainworld/claude-reviews/t6080-review.md); resumed to fix findings 1, 2, 5, 6, the string 'runs both ways', and finding 3 by notes/T-6080-design3.md (Network::carried_ways; also covers T-6108's L1 shapes: t5186 part 2 quad, 3+ off a reversed double). Then a second Opus look at what changed, and land. Ack a-2026-12-10-24 (copy rule) filed.
- t6081 (Neon, T-6081 L2 quad rejoin): Code-written review FAIL (artifacts/trainworld/claude-reviews/t6081-code-written.md: pointer can't pick the window, T-5186 zip lost at non-loose nodes, no badge on 2+ opposite joins). Design round running (Opus helper design-t6081, writes the top of notes/T-6081-plan.md); then resume t6081 with it (a failed approach: no code run before the design).
- t5862 (Neon, T-5862 landing B, delete slot stations): started 21:18; Opus review at Code written.
- t6080: fix round done (r-a1c60356, 1195 tests pass); second Opus review running (artifacts/trainworld/claude-reviews/t6080-review2.md): watch its verdict on the saved pre-batch bundle_ways copy in reroute.rs and the changed Shape 2a/2b expectations.
- t6081: building the design round; answered its crossover-single question (Option A, as part of the invariant).
- t5862: Opus PASS, fixing findings 1-4, then full tests and landing.
- Planners running: T-6111 (ghost X links, P1; confirm on her helsinki-day-105 save), T-5881 L1 (one Rail), T-6115 (per-track carry-on from a station's curve, P1). T-6112 plan done, Neon check running (notes/T-6112-check.md); ask a-2026-12-10-29 (drops her 11-10 T-3136 blueprint width rule) open; T-6116 filed after it.
- Queued: T-6102 (loop close, P1, diagnosis is the plan, --trivial) first when a track slot frees; T-6107, T-6070 (after T-5862; must use T-6115's per-track rule), T-6108 (after T-6080).
- Sizing notes for her: notes/T-5881-sizing.md (pulled into 0.5 as T-5881, T-6113, T-6114), notes/T-5489-sizing.md (single-rail track: ~50 landings, 1-2 weeks; her call after 0.5), notes/her-8800-2026-12-10-evening.md (her six reports), notes/T-5880-quad-branch-question.md.
- t5779: world data's.
- Landed tonight by orchestrator 20: T-5687, T-6092 (cores.py by hand, 34cef941e), T-6104, T-6109. T-5537 closed (last stage). T-5900 closed: her 12-10 22:00 "lets skip it" (no 0.4.7.3; built backport kept in tree t5900 until 0.5 ships, then release the tree).

1. **8800 rebuilt at 63322ce25** (T-6082 and T-6067 in), save level 13: a save made there may not load if T-6082 is reverted. What she'll look for: white stop candidates (T-5683), loop stop order (T-6073), turnback flicker (T-6088, her check closes it), line slots (T-6077), the Bastioni switch at node 419 (T-6098), stations on blueprint (T-6099), the station notices (T-6067), the click wording. If stop candidates are still grey, or the exact-mode arrows' grey doesn't match what a click does, file a task (her 12-10: cheap, not exact) and ask for her save.
2. **Up next:** T-6107 (structural: LineSvc field; starts when a track slot frees, three track stages at most), T-6070 (structural: Network field; shares save.rs/store.rs with t5862, so after T-5862 lands; builder looks for her island end in docs/test-scenes.md "Her saves" first). Then T-6110 after T-6107, T-6108 after T-6080, T-6069 (Direction view: needs a design and her look), T-6094 re-check on her save. Beside track: the owed bench builder once landings are quiet. T-5885 (below) not urgent. T-5548 is world data's (demand fit).
3. **Owed:** one Sonnet bench builder (bench_hold): edit_bench + perf_bench NYC for T-6076, T-6079, T-6077, T-6078, T-5683; older: T-5971, T-5854, T-5875 edit_bench, T-5854 and T-5958 perf_bench. Note from T-6108's plan: perf_bench's NYC save is below body level 14, so once T-6108 lands every bench load pays its one-time load step.
6. **0.5 timing:** she expects 0.5 within days; my read to her (12-10 22:00) was 3-5 days: about 13 open track tasks not after 0.5, plus her playtest of the direction rework, plus release prep.
4. Since T-6103, finish and reports.py read refuse while a report's Ask Anita line is unfiled: file it, then asks.py answer.
5. Trees made before 18:00 may lack the `test:ts` script (T-6097).

## From the questions tab
(Her read-only questions tab writes her decisions here, one line each; the orchestrator acts on each at its next wakeup and deletes it.)

## From world data
Hand-overs from the world-data orchestrator (8800 or WASM rebuild needed, a sim/ or app/ change, a board answer to pass back); delete a line once acted on.
- 12-10 17:55 world data orch 17: T-5885 is an app/ change, so yours. Fix (Opus review artifacts/trainworld/t5885/opus-review.md,
  finding 1): replace Vite's `/noritetsu` proxy to 8800 in app/vite.config.ts with a configureServer middleware serving
  `<maps>/noritetsu/dist` (HEAD/GET/206 like serve.py). Neon's Playwright-route handler is a start: artifacts/trainworld/t5885/diff.patch,
  with findings 2-7. Not urgent (8800 restarts outside any session since T-6084). World data's t5885 tree is already gone.

## Only a person knows
- In the app (her 22:34 "ok all moved over"): Monitor and background commands work; a held cross-session message drops after 5 min, so keep sessions in one permission mode; never tick the app's Worktree box (trees only via agent-tree.mjs); the terminal `claude` must stay on PATH for claude_agent.py workers.
- Bench and measuring briefs: never tell a worker to run `reports.py show` (orchestrator-only; tree_guard refuses it). Twice on 12-08 (t5837b, t5835b) a bench worker stopped on it; brief only the commands it runs.
- Leftover worktrees with a data JUNCTION inside (never delete recursively; T-5804 cases): artifacts/trainworld/scratch/figdiff-t5668/A and B. A worktree entry for C:\Users\anita\AppData\Local\Temp\claude\s\996424601333\scratchpad\before remains though its folder is gone (`git worktree prune` clears it).
- gemini_agent.py stop loses the run's conversation: resume then fails ("no conversation"), so a spinning Gemini worker gets a new run on the same tree (counts as a try) with the diagnosis in its brief (12-08, t5777). Prefer letting a spinning run end on its own report when the diagnosis can wait.
- Persistent processes, don't kill: `serve.py` (8800), `rebuildq.py run`.
- Agent-tool subagents run with the orchestrator's permissions (can `git apply`, rebase); claude_agent.py workers rebase their own tree (T-5551).
- Agents keep adding task ids in code comments; landing's branch-delta gate catches it; a one-line fix via a small subagent.
- Uncommitted on purpose: `TODO.md` (hers), `notes/asks-log.jsonl`, `notes/board-live.json`, `notes/orch-messages.jsonl`, `changelog/roadmap.json`, `.claude/settings.json`, `app/src/game/{local-splits,market-rows,registry,zone-aliases,zone-names}.json`, `pipeline/{world_plan,borders}.json`, `notes/T-4214.md`.
