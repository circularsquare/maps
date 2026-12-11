# Orchestrator handoff, trainworld

Orchestrator: session c6e614ba-95d4-484c-9846-be0fa1d8b1bb, name trainworld orchestrator 18 (was "standby: trainworld B"), account 1, since 2026-12-10 18:10
Updated: 2026-12-10 19:05

## Next (what is true now; rewritten in place, history is in git)
Running, one line per worker (stage), 19:05:
- t6082 (Neon, T-6082, landing 1 of notes/T-6080-plan.md): redo-simpler review -> design round at the plan's top (c223afe88); resumed to build it, ~90 min; must rebase on T-6099 (told).
- t5683 (Neon, T-5683): building; two mid-build calls at its plan's top. Then T-5687 (plan + check folded) joins Up next.
- t6098 (Neon, T-6098, I5 on her Bastioni save): started 19:00; plan + check folded.
- t6103 (Neon, T-6103, asks and acks filed; tooling, her yes): started 19:00. Landing: run 	asks.py check and 
eports.py list yourself (workers are refused).
- t5779: world data's.

1. **Track, in order:** T-5862 (landing B; brief artifacts/trainworld/t5862/brief.md) waits for t6082 (both change save.rs); drop PlatformsAt from its --files (no such fn). T-6080 after T-6082, then T-6081, T-6069. T-6067 (Opus builder; her wording at its plan's top) now startable when a track slot frees: re-read draw.rs first. T-6104 (lines step outward at a short single track, map-look, from T-6078) needs a plan. T-6094 re-checked on her save after T-6082. T-5885 (below) not urgent. Ask a-2026-12-10-13 (T-5687's D5 row) open with her.
2. **Waiting:** 8800 is 47a414bbf (~16:30), no rebuild before 22:30 unless she asks; after it, her check of T-6088's turnback. T-6102 waits for her repro.
3. **Owed:** one Sonnet bench builder (bench_hold): edit_bench + perf_bench NYC for T-6076, T-6079, T-6077, T-6078; older: T-5971, T-5854, T-5875 edit_bench, T-5854 and T-5958 perf_bench. T-6092 (reused pids) unstarted, P2.
4. **Landed by orchestrator 18:** T-6078, T-6099 (WASM rebuilt in the main tree).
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
