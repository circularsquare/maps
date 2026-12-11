# Orchestrator handoff, trainworld

Orchestrator: session 3ba574e3-d8fa-47be-86a1-7740d0117a59, name trainworld orchestrator 20 (was "standby: trainworld A"), account 1, since 2026-12-10 20:23
Previous: session c6e614ba-95d4-484c-9846-be0fa1d8b1bb, name trainworld orchestrator 18, handed over 2026-12-10 20:23, finishing in-flight work (T-6082 landing, T-6067 landing, the 8800 rebuild)
Updated: 2026-12-10 20:23

## Next (what is true now; rewritten in place, history is in git)
Running, one line per worker (stage), 20:30:
- T-6082 (track ways landing 1, her yes to notes/T-6080-design2.md passes 2 and 3): landing by orchestrator 18 (in flight).
- t6067 (Opus tw-builder subagent of orchestrator 18, T-6067 station room notices): orchestrator 18 lands it after T-6082, then rebuilds 8800, then messages orchestrator 20.
- t5687 (Neon, T-5687, delete the rest of the stop router; a partly built line is Planned until Construct, her 12-10 yes): Code written (r-286a94e6, -1331 lines); Opus review PASS (artifacts/trainworld/claude-reviews/t5687-code-written.md: fix finding 1, report finding 2's moved upkeep figures); resumed 20:50 to fix, run full tests and gates, report. Landing after.
- t6080 (Neon, T-6080 landing 2: arrows when placing + copy-when-laid): started 20:42, brief artifacts/trainworld/scratch/orchestrator/brief-t6080.md; i18n json left out of --files (t6067 held them; additive). Opus review at Code written.
- T-6081 (L2 quad rejoin): brief ready (artifacts/trainworld/scratch/orchestrator/brief-t6081.md); launch after T-6067 lands (shares net.rs Issue, wasm.rs issue_kind, copy.rs named, issues.ts). --files: sim/src/track/net/conns.rs#bundle_pick#nearest_pairs, sim/src/track/wasm/route.rs#end_target_offs#bundle_ends#route_op, net.rs#Issue, wasm.rs#issue_kind, wasm/copy.rs#named, app/src/game/issues.ts#*.
- T-6104 plan and Neon check pass (notes/T-6104-plan.md, -check.md; Neon builder, ~35 min); on Up next, launches once the plan is committed (after orchestrator 18's landings).
- T-6092 plan fixed for its check's gaps (notes/T-6092-plan.md; Neon, ~25 min); on Up next, same wait for the commit.
- t5779: world data's.

1. **8800: rebuild after T-6082 and T-6067 land** (her 12-10 ~21:00 "ya lets do a rebuild"). It raises the save level (13): tell her a save made there may not load if T-6082 is reverted. What she'll look for: white stop candidates (T-5683), loop stop order (T-6073), turnback flicker (T-6088, her check closes it), line slots (T-6077), the Bastioni switch at node 419 (T-6098), stations on blueprint (T-6099), the station notices (T-6067), the click wording. If stop candidates are still grey, or the exact-mode arrows' grey doesn't match what a click does, file a task (her 12-10: cheap, not exact) and ask for her save.
2. **Track, in order:** once T-6082 lands, T-6080 (landing 2: placing arrows plus copy-when-laid, pass 3 of notes/T-6080-design2.md) and T-6081 (L2, quad rejoin) start together beside t5687 (by functions they share none; the launch's --files check decides; if they clash T-6080 goes first, head of the longer chain). T-5862 when t5687 lands (three track stages at once at most). Then T-6108 (3+ track on the double's rule, her yes) after T-6080, T-6069. Beside track: T-6104, T-6092 once planned and checked, the owed bench builder once landings are quiet. Shift right click on a copied AA double giving one track each way is fine (her 12-10 20:40). T-5862 (landing B) after T-6082 (both touch save.rs; drop PlatformsAt from its --files). T-6107 (dead part-built model) after T-5687. T-6104 (lines step outward at a short single track, map-look) needs a plan. T-6094 re-check on her save after T-6082. T-5885 (below) not urgent.
3. **Owed:** one Sonnet bench builder (bench_hold): edit_bench + perf_bench NYC for T-6076, T-6079, T-6077, T-6078, T-5683; older: T-5971, T-5854, T-5875 edit_bench, T-5854 and T-5958 perf_bench. T-6092 (reused pids) unstarted, P2.
4. **Landed by orchestrator 18:** T-6078, T-6099, T-6103, T-6106, T-5683, T-6098. Since T-6103, finish and reports.py read refuse while a report's Ask Anita line is unfiled: file it, then asks.py answer.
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
